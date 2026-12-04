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

from nvs.infill.backends.base import InfillCancelled, InfillError, InfillOOM
from nvs.infill.composite import CompositeOptions
from nvs.infill.ladder import FREEING_NOTE, Ladder, need_gib, preflight
from nvs.infill.runner import cut_crop, run_plan  # noqa: F401  (cut_crop is re-exported for tests)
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
    stub_oom_runs: int = 0  # stub only: the first N runs raise out-of-memory (ladder tests)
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

            return StubBackend(step_delay_s=self.config.step_delay_s, oom_runs=self.config.stub_oom_runs)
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


def _free_gib() -> float:
    import torch

    return torch.cuda.mem_get_info()[0] / 2**30


def _preflight(ctx: JobContext, ladder: Ladder, size: int) -> None:
    """Check free device memory (not totals: other programs count) before starting; cheap remedies first."""
    short, free = preflight(size, _free_gib, ladder.reclaim)
    if not short:
        return
    log.warning(
        "only %.1f GiB free, %d px needs %.1f: starting in low-memory mode", free, size, need_gib(size)
    )
    ctx.progress(0.0, stage="crop", note=FREEING_NOTE)
    ladder.set_low_memory(True)
    ladder.low_memory = True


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

    def on_progress(d: dict[str, Any]) -> None:
        ctx.progress(d.pop("pct"), stage="crop", **d)

    def on_preview(d: dict[str, Any]) -> None:
        d = dict(d)
        ctx.progress(d.pop("pct"), stage="crop", **d)

    ladder = Ladder(
        backend.reclaim,
        backend.set_low_memory,
        notify=lambda note: ctx.progress(0.0, stage="crop", note=note),
    )
    if not st.config.stub:
        _preflight(ctx, ladder, max((c.size for c in crops), default=1024))
    try:
        run = run_plan(
            image,
            mask,
            crops,
            backend,
            base,
            options,
            spc,
            on_progress=on_progress,
            cancel=lambda: ctx.cancelled,
            on_crop_done=lambda img: _save_png(img, work / "current.png"),
            on_preview=on_preview if int(base.get("preview_every", 4)) > 0 else None,
            ladder=ladder,
        )
    except InfillCancelled:
        raise JobCancelled from None
    except InfillOOM as e:
        raise JobError("gpu_oom", str(e)) from e
    except InfillError as e:
        raise JobError(e.code, str(e)) from e
    fill_alpha, done_s, n = run.fill_alpha, run.seconds_per_crop, len(crops)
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
