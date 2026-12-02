"""Infill worker process (M4/T06): the second GPU worker, next to the depth worker.

Same protocol as ``nvs.worker`` (``Request`` / ``Event`` / ``Cancel`` / ``WorkerStatus``, reader thread, cooperative
cancel) with its own handler registry. Started lazily by the scheduler (T07); after ``idle_seconds`` without a job
it unloads the model and **exits** (which frees the CUDA context too) after telling the client it left on purpose.

Heavy data moves as files under ``<sessions_root>/<session>/work/<job>/``: ``fill.png`` (the stand-in), ``mask.png``
(255 = fill), written back as ``current.png`` after every crop (a crash keeps partial work), ``filled.png`` and
``fill_alpha.png`` at the end. Torch is imported only by the SDXL backend; the stub path never imports it.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from nvs.infill.backends.base import InfillCancelled, InfillError, InfillOOM, InfillParams
from nvs.infill.composite import CompositeOptions, paste_crop
from nvs.infill.tiling import Crop
from nvs.worker.main import (
    _EOF,
    Handler,
    JobCancelled,
    JobContext,
    JobError,
    _reader,
    _run_job,
)
from nvs.worker.protocol import EXITED, READY, STARTING, Shutdown, WorkerStatus

log = logging.getLogger("nvs.infill.worker")

DEFAULT_IDLE_MINUTES = 10.0


@dataclass(frozen=True)
class InfillWorkerConfig:
    sessions_root: str  # work directories must lie under <sessions_root>/<session>/work/
    stub: bool = False
    idle_seconds: float = DEFAULT_IDLE_MINUTES * 60
    model: str | None = None  # path or id (default: the pinned snapshot)
    step_delay_s: float = 0.0  # stub only
    vram_fraction: float = 0.92


class InfillState:
    def __init__(self, config: InfillWorkerConfig):
        self.config = config
        self.backend: Any = None
        self.last_used = time.monotonic()
        self.loaded_at: float | None = None

    def make_backend(self) -> Any:
        if self.config.stub:
            from nvs.infill.backends.stub import StubBackend

            return StubBackend(step_delay_s=self.config.step_delay_s)
        from nvs.infill.backends.sdxl import SdxlBackend

        return SdxlBackend(path=self.config.model)

    def ensure_loaded(self, progress: Any = None) -> Any:
        if self.backend is None:
            self.backend = self.make_backend()
        if not self.backend.is_loaded():
            t0 = time.perf_counter()
            self.backend.load(progress)
            self.loaded_at = time.perf_counter() - t0
        return self.backend


HANDLERS: dict[str, Handler] = {}


def handler(kind: str):
    def register(fn: Handler) -> Handler:
        HANDLERS[kind] = fn
        return fn

    return register


def resolve_work_dir(config: InfillWorkerConfig, raw: str) -> Path:
    """The work directory, only if it is ``<sessions_root>/<session>/work/<job>`` (or deeper in ``work``)."""
    root = Path(config.sessions_root).resolve()
    p = Path(raw).resolve()
    try:
        rel = p.relative_to(root)
    except ValueError:
        raise JobError("bad_path", "work directory is outside the sessions root") from None
    if len(rel.parts) < 3 or rel.parts[1] != "work":
        raise JobError("bad_path", "work directory must be <session>/work/<job>")
    return p


@handler("ping")
def _ping(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    return {"pong": True, "pid": os.getpid(), "stub": ctx.state.config.stub}


@handler("infill.load")
def _load(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    st: InfillState = ctx.state
    already = st.backend is not None and st.backend.is_loaded()
    t0 = time.perf_counter()
    try:
        st.ensure_loaded(lambda stage, pct: ctx.progress(100.0 * pct, stage=stage))
    except Exception as e:
        raise JobError("model_missing", f"the infill model could not be loaded: {e}") from e
    st.last_used = time.monotonic()
    return {"loaded": True, "already": already, "ms": round((time.perf_counter() - t0) * 1e3)}


@handler("infill.unload")
def _unload(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    st: InfillState = ctx.state
    if st.backend is not None:
        st.backend.unload()
        st.backend = None
    return {"loaded": False}


@handler("infill.status")
def _status(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    st: InfillState = ctx.state
    loaded = st.backend is not None and st.backend.is_loaded()
    vram = None
    if loaded and not st.config.stub:
        import torch

        vram = round(torch.cuda.memory_allocated() / 2**30, 3)
    return {
        "loaded": loaded,
        "vram_gib": vram,
        "idle_s": round(time.monotonic() - st.last_used, 1),
        "backend": st.backend.name if st.backend else None,
        "revision": st.backend.revision if st.backend else None,
        "load_s": st.loaded_at,
        "pid": os.getpid(),
    }


@handler("infill.crash")
def _crash(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    if not ctx.state.config.stub:
        raise JobError("unknown_job", "not available")
    os._exit(23)  # test hook: simulates a segfault or a driver reset


def cut_crop(image: np.ndarray, mask: np.ndarray, crop: Crop) -> tuple[np.ndarray, np.ndarray]:
    """The crop the model sees: box + reflect padding, resized to ``crop.size`` (T04 semantics)."""
    x0, y0, x1, y1 = crop.box
    pl, pt, pr, pb = crop.pad
    img = image[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1]
    if any((pl, pt, pr, pb)):
        img = np.pad(img, ((pt, pb), (pl, pr), (0, 0)), mode="reflect")
        m = np.pad(m, ((pt, pb), (pl, pr)), mode="constant")  # padding is never filled
    if img.shape[0] != crop.size or img.shape[1] != crop.size:
        img = np.asarray(Image.fromarray(img).resize((crop.size, crop.size), Image.Resampling.LANCZOS))
        # any covered pixel of a block stays masked, so thin bands survive the downscale
        m = np.asarray(Image.fromarray(m).resize((crop.size, crop.size), Image.Resampling.BOX))
        m = np.where(m > 0, 255, 0).astype(np.uint8)
    return np.ascontiguousarray(img), np.ascontiguousarray(m)


def _save_png(arr: np.ndarray, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    Image.fromarray(arr).save(tmp, format="PNG")
    os.replace(tmp, path)


def _crop_from_dict(d: dict[str, Any]) -> Crop:
    return Crop(
        box=tuple(d["box"]),
        size=int(d["size"]),
        scale=float(d["scale"]),
        hole_frac=float(d.get("hole_frac", 0.0)),
        pad=tuple(d.get("pad", (0, 0, 0, 0))),
    )


@handler("infill.run_crops")
def _run_crops(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    st: InfillState = ctx.state
    work = resolve_work_dir(st.config, str(payload["work_dir"]))
    crops = [_crop_from_dict(c) for c in payload["plan"]]
    base = payload.get("params", {})
    options = CompositeOptions(**payload.get("composite", {}))
    spc = float(payload.get("seconds_per_crop", 7.0))
    try:
        image = np.array(Image.open(work / "fill.png").convert("RGB"))
        mask = np.array(Image.open(work / "mask.png").convert("L"))
    except OSError as e:
        raise JobError("bad_input", f"cannot read the work files: {e}") from e
    if image.shape[:2] != mask.shape:
        raise JobError("bad_input", "fill.png and mask.png differ in size")
    fill_alpha = np.zeros(mask.shape, np.float32)
    try:
        backend = st.ensure_loaded(lambda stage, pct: ctx.progress(0.0, stage=stage, load=pct))
    except Exception as e:
        raise JobError("model_missing", f"the infill model could not be loaded: {e}") from e
    done_s: list[float] = []
    n = len(crops)
    for k, crop in enumerate(crops):
        ctx.check_cancel()
        x0, y0, x1, y1 = crop.box
        if not (mask[y0:y1, x0:x1] > 0).any():
            continue  # an earlier, overlapping crop already filled everything here
        c_rgb, c_mask = cut_crop(image, mask, crop)
        params = InfillParams(**{**base, "crop_size": crop.size})
        t0 = time.perf_counter()

        def on_step(step: int, total: int, preview: Any, k: int = k, t0: float = t0) -> None:
            avg = sum(done_s) / len(done_s) if done_s else spc
            elapsed = time.perf_counter() - t0
            this = max(avg - elapsed, 0.0) if step < total else 0.0
            eta = this + avg * (n - k - 1)
            ctx.progress(
                100.0 * (k + step / total) / n,
                stage="crop",
                crop=k + 1,
                crops=n,
                step=step,
                steps=total,
                eta_s=round(eta, 1),
            )

        try:
            out = backend.run(c_rgb, c_mask, params, on_step=on_step, cancel=lambda: ctx.cancelled)
        except InfillCancelled:
            raise JobCancelled from None
        except InfillOOM as e:
            raise JobError("gpu_oom", str(e)) from e
        except InfillError as e:
            raise JobError(e.code, str(e)) from e
        paste_crop(image, mask, crop, out, options, fill_alpha=fill_alpha, inplace=True)
        mask[y0:y1, x0:x1] = 0  # filled: later crops see it as context
        done_s.append(time.perf_counter() - t0)
        _save_png(image, work / "current.png")
    _save_png(image, work / "filled.png")
    _save_png(np.rint(fill_alpha * 255).astype(np.uint8), work / "fill_alpha.png")
    st.last_used = time.monotonic()
    return {
        "out": str(work / "filled.png"),
        "fill_alpha": str(work / "fill_alpha.png"),
        "ms_per_crop": [round(s * 1e3) for s in done_s],
        "crops": n,
    }


def infill_worker_main(conn_requests: Any, conn_events: Any, config: InfillWorkerConfig) -> None:
    """``multiprocessing`` (spawn) entry point."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    send_lock = threading.Lock()

    def send(obj: Any) -> None:
        with send_lock:
            conn_events.send(obj)

    state = InfillState(config)
    inbox: queue.Queue = queue.Queue()
    cancel_flags: dict[str, threading.Event] = {}
    flags_lock = threading.Lock()
    threading.Thread(
        target=_reader, args=(conn_requests, inbox, cancel_flags, flags_lock), daemon=True, name="reader"
    ).start()
    try:
        send(WorkerStatus(STARTING, "infill worker starting"))
        send(WorkerStatus(READY, "infill worker ready (model loads on the first job)"))
        while True:
            try:
                item = inbox.get(timeout=config.idle_seconds)
            except queue.Empty:
                log.info("idle for %.0f s: unloading and exiting", config.idle_seconds)
                send(WorkerStatus(EXITED, "idle"))
                break
            if item is _EOF or isinstance(item, Shutdown):
                break
            _run_job(item, state, cancel_flags, flags_lock, send, handlers=HANDLERS)
            state.last_used = time.monotonic()
    except (BrokenPipeError, OSError):
        pass
    finally:
        if state.backend is not None:
            try:
                state.backend.unload()
            except Exception:
                log.exception("unload failed")
