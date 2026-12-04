"""Worker jobs on an analysed session: ``coverage``, ``limit`` and ``render``.

They use the session's depth from the depth cache, kept in a small LRU (``SessionGpuCache``) so repeated calls
do not reload it. Payload common to all three: ``{session_dir, cache_dir}``; the target camera always uses the
session's own size and focal length (never the client's). Imported by ``worker_main``; imports torch.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from nvs.cache import DepthCache, cache_key
from nvs.core.camera import make_camera
from nvs.core.depthmap import apply_relief
from nvs.core.imageio import LoadedImage, load_image, save_image
from nvs.core.types import DepthResult
from nvs.core.view import ViewParams
from nvs.pipeline import PRECISION
from nvs.preview.layout import BACKGROUND_VERSION
from nvs.render.compose import compose_background_layer
from nvs.render.holes import classify_holes, fill_specks
from nvs.render.limits import estimate_coverage, limit_orbit
from nvs.render.splat import SplatOptions, splat
from nvs.worker.main import JobContext, JobError, handler

HOLE_COLOURS = {"black": (0.0, 0.0, 0.0), "magenta": (1.0, 0.0, 1.0)}
RESULT_JSON = ".json"


@dataclass
class SessionEntry:
    stamp: tuple  # (meta.json mtime_ns, size): a re-analysis invalidates the entry
    meta: dict
    depth: torch.Tensor  # [H, W] float32 on the job device, full resolution
    f_px: float
    source: tuple[torch.Tensor, LoadedImage] | None = None  # (rgb on CPU, image metadata) for full renders
    preview: tuple[torch.Tensor, torch.Tensor] | None = None  # (rgb, depth) at preview size
    layer: tuple[torch.Tensor, torch.Tensor] | None = None  # background layer (rgb, depth), padded size


class SessionGpuCache:
    """LRU of per-session depth (on the job device) and, lazily, the decoded source image (on the CPU)."""

    def __init__(self, max_items: int = 3):
        self.max_items = max_items
        self._items: OrderedDict[str, SessionEntry] = OrderedDict()

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, session: str) -> bool:
        return session in self._items

    def get(self, session: str, session_dir: Path, cache_dir: Path | None, device: str) -> SessionEntry:
        meta_path = session_dir / "preview" / "meta.json"
        try:
            st = meta_path.stat()
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError as e:
            raise JobError("not_ready", "the session has no analysed preview yet") from e
        entry = self._items.get(session)
        if entry is not None and entry.stamp == stamp:
            self._items.move_to_end(session)
            return entry
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        key = (meta.get("depth") or {}).get("cache_key") or cache_key(
            session, meta["depth"]["model"], PRECISION, meta["f_px_source"]
        )
        result: DepthResult | None = DepthCache(cache_dir).get(key, device=device) if cache_dir else None
        if result is None:
            raise JobError(
                "depth_missing",
                "the stored depth for this photo is gone: upload the photo again to analyse it",
            )
        entry = SessionEntry(stamp, meta, result.depth, float(result.f_px))
        self._items[session] = entry
        self._items.move_to_end(session)
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        return entry

    # -------------------------------------------------------------------------------- lazy extras
    @staticmethod
    def source(entry: SessionEntry, original: Path) -> tuple[torch.Tensor, LoadedImage]:
        if entry.source is None:
            img = load_image(original, device="cpu")
            rgb = img.rgb
            u8 = (rgb * 255).round().to(torch.uint8)
            exact = bool(torch.equal(u8.float() / 255.0, rgb))  # 16-bit sources are not multiples of 1/255
            entry.source = (u8 if exact else rgb, replace(img, rgb=torch.empty(0)))
        return entry.source

    @staticmethod
    def preview(entry: SessionEntry, preview_dir: Path, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        if entry.preview is None:
            meta = entry.meta
            pw, ph = meta["preview_width"], meta["preview_height"]
            with Image.open(preview_dir / "color.jpg") as im:
                rgb = torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1).float() / 255
            depth = np.frombuffer((preview_dir / "depth.f16").read_bytes(), dtype="<f2").reshape(ph, pw)
            entry.preview = (rgb, torch.from_numpy(depth.astype(np.float32)))
        rgb, depth = entry.preview
        return rgb.to(device), depth.to(device)

    @staticmethod
    def layer(entry: SessionEntry, preview_dir: Path, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        """The background layer (padded colour and depth); ``background_missing`` if the session has none."""
        bg = entry.meta.get("background")
        if not isinstance(bg, dict) or int(bg.get("version", 0)) < BACKGROUND_VERSION:
            raise JobError(
                "background_missing",
                "this photo has no background layer yet: request it with POST /api/sessions/<id>/background",
            )
        if entry.layer is None:
            w, h = int(bg["width"]), int(bg["height"])
            with Image.open(preview_dir / "bg_color.jpg") as im:
                rgb = torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1).float() / 255
            depth = np.frombuffer((preview_dir / "bg_depth.f16").read_bytes(), dtype="<f2").reshape(h, w)
            entry.layer = (rgb, torch.from_numpy(depth.astype(np.float32)))
        rgb, depth = entry.layer
        return rgb.to(device), depth.to(device)


CACHE = SessionGpuCache()


def _vram_gib() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"free": 0.0, "total": 0.0, "allocated": 0.0, "reserved": 0.0}
    free, total = torch.cuda.mem_get_info()
    return {
        "free": round(free / 2**30, 3),
        "total": round(total / 2**30, 3),
        "allocated": round(torch.cuda.memory_allocated() / 2**30, 3),
        "reserved": round(torch.cuda.memory_reserved() / 2**30, 3),
    }


@handler("release_gpu_cache")
def _release_gpu_cache(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    """Residency hook (M4/T07): drop the GPU session caches so SDXL has real headroom (depth stays loaded).
    The next coverage request re-uploads lazily."""
    before = _vram_gib()
    CACHE.clear()
    if not ctx.state.config.stub and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"before": before, "after": _vram_gib()}


@handler("release_depth_model")
def _release_depth_model(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    """Rung 4 of the infill OOM ladder: drop the depth model too (it reloads lazily on the next job)."""
    CACHE.clear()
    backend = ctx.state.backend
    if backend is not None:
        backend.unload()
        ctx.state.backend = None
    if not ctx.state.config.stub and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _vram_gib()


@handler("gpu_free")
def _gpu_free(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    return _vram_gib()


# ------------------------------------------------------------------------------------------------ helpers
def _device(ctx: JobContext) -> str:
    return "cpu" if ctx.state.config.stub else "cuda"


def _entry(ctx: JobContext, payload: dict[str, Any]) -> tuple[SessionEntry, Path]:
    session_dir = Path(payload["session_dir"])
    cache_dir = Path(payload["cache_dir"]) if payload.get("cache_dir") else None
    entry = CACHE.get(payload["session"], session_dir, cache_dir, _device(ctx))
    return entry, session_dir


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _view(payload: dict[str, Any]) -> ViewParams:
    try:
        return ViewParams.from_dict(payload.get("view"))
    except (ValueError, TypeError) as e:
        raise JobError("invalid_request", str(e)) from e


def _pivot_ref(entry: SessionEntry) -> float:
    """The reference depth of the relief remap: the session pivot (``meta.pivot_z``)."""
    return float(entry.meta.get("pivot_z") or 1.0)


def _pose(payload: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.tensor(payload["R"], dtype=torch.float32), torch.tensor(payload["t"], dtype=torch.float32)


def compose_background(
    entry: SessionEntry,
    session_dir: Path,
    device: str,
    rgb,
    depth,
    cam,
    fill_specks_on=True,
    f_src: float | None = None,
    view: ViewParams | None = None,
):
    """Holes of the render from ``cam`` filled with the background layer of the session.

    Returns a ``Composite`` (``image``, ``mask``, ``holes``, ``stats``). ``rgb`` and ``depth`` are the source
    at the size of ``cam``. Reusable by the M4 infill job.
    """
    layer_rgb, layer_depth = CACHE.layer(entry, session_dir / "preview", device)
    if view is not None and view.relief != 1.0:
        layer_depth = apply_relief(layer_depth, _pivot_ref(entry), view.relief)
    meta = entry.meta
    return compose_background_layer(
        rgb,
        depth,
        cam,
        layer_rgb,
        layer_depth,
        (int(meta["preview_width"]), int(meta["preview_height"])),
        float(meta["f_px_preview"]),
        fill_specks_enabled=fill_specks_on,
        f_src=f_src,
        f_scale=(view or ViewParams()).f_scale,
    )


# -------------------------------------------------------------------------------------------------- jobs
@handler("coverage")
def coverage(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    entry, _ = _entry(ctx, payload)
    dev = _device(ctx)
    R, t = _pose(payload)
    _sync(dev)
    t0 = time.perf_counter()
    try:
        cov = estimate_coverage(
            entry.depth, entry.f_px, R, t, view=_view(payload), relief_ref=_pivot_ref(entry)
        )  # reduces to 0.25 MP
    except ValueError as e:
        raise JobError("invalid_request", str(e)) from e
    _sync(dev)
    return {"coverage": cov, "ms": round((time.perf_counter() - t0) * 1000, 2)}


@handler("limit")
def limit(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    entry, _ = _entry(ctx, payload)
    dev = _device(ctx)
    o = payload["orbit"]
    _sync(dev)
    t0 = time.perf_counter()
    try:
        res = limit_orbit(
            entry.depth,
            entry.f_px,
            float(o["yaw_deg"]),
            float(o["pitch_deg"]),
            float(o["pivot_z"]),
            max_hole_fraction=float(payload.get("max_hole_fraction") or 0.12),
            count_out_of_frame=bool(payload.get("count_out_of_frame", True)),
            dolly=float(o.get("dolly", 0.0)),
            pan=(float(o["pan"][0]), float(o["pan"][1])) if o.get("pan") else (0.0, 0.0),
            view=_view(payload),
            relief_ref=_pivot_ref(entry),
        )
    except ValueError as e:
        raise JobError("invalid_request", str(e)) from e
    _sync(dev)
    return {
        "scale": res.scale,
        "yaw_deg": res.yaw_deg,
        "pitch_deg": res.pitch_deg,
        "dolly": res.dolly,
        "pan": list(res.pan),
        "hole_fraction": res.hole_fraction,
        "limited": res.limited,
        "ms": round((time.perf_counter() - t0) * 1000, 2),
    }


@handler("render")
def render(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    dev = _device(ctx)
    timings: dict[str, float] = {}
    t_start = time.perf_counter()

    def stage(name: str, t0: float) -> float:
        _sync(dev)
        now = time.perf_counter()
        timings[name] = round((now - t0) * 1000, 1)
        return now

    entry, session_dir = _entry(ctx, payload)
    meta = entry.meta
    size = payload.get("size", "source")
    t0 = time.perf_counter()
    if size == "preview":
        rgb, depth = CACHE.preview(entry, session_dir / "preview", dev)
        f_px, W, H = float(meta["f_px_preview"]), meta["preview_width"], meta["preview_height"]
        source = None
    else:
        original = Path(payload["original"])
        src_rgb, source = CACHE.source(entry, original)
        rgb = src_rgb.to(dev).float()
        if src_rgb.dtype == torch.uint8:
            rgb = rgb / 255.0
        depth, f_px, W, H = entry.depth, entry.f_px, meta["width"], meta["height"]
    t0 = stage("load", t0)
    ctx.check_cancel()

    R, t = _pose(payload)
    view = _view(payload)
    if view.relief != 1.0:  # true depth stays in the cache and the assets; the remap is applied here only
        depth = apply_relief(depth, _pivot_ref(entry), view.relief)
    try:
        cam = make_camera(R, t, f_px * view.f_scale, W, H)  # the camera carries the *target* focal length
    except ValueError as e:
        raise JobError("invalid_request", str(e)) from e
    mode = payload.get("hole", "alpha")
    alpha = None
    mask_img = None
    if mode == "background":
        comp = compose_background(
            entry, session_dir, dev, rgb, depth, cam, bool(payload.get("fill_specks", True)), f_px, view
        )
        hm = comp.holes
        image = comp.image
        mask_img = comp.mask
        timings.update({f"bg_{k}": v for k, v in comp.stats["ms"].items()})
        t0 = stage("compose", t0)
    else:
        res = splat(rgb, depth, cam, options=SplatOptions(extra_channels=True), src_f_px=f_px)
        t0 = stage("splat", t0)
        ctx.check_cancel()
        hm = classify_holes(res, depth, cam, f_src=f_px)
        image = fill_specks(res.image, res.hole, hm.speck) if payload.get("fill_specks", True) else res.image
        t0 = stage("classify", t0)
        hole = hm.classes > 0
        if mode == "alpha":
            alpha = res.alpha * (~hole).float()
        else:
            colour = torch.tensor(HOLE_COLOURS[mode], device=image.device)[:, None, None]
            image = torch.where(hole[None], colour, image)
        t0 = stage("compose", t0)

    orbit = payload.get("orbit")
    if orbit:
        comment = (
            f"nvs render yaw={orbit['yaw_deg']:g} pitch={orbit['pitch_deg']:g} "
            f"dolly={orbit.get('dolly', 0):g} pivot={orbit['pivot_z']:.2f} "
            f"f_px={f_px:.1f} ({meta['intrinsics']['source']})"
        )
    else:
        t_txt = ",".join(f"{v:.3f}" for v in payload["t"])
        comment = f"nvs render t=({t_txt}) f_px={f_px:.1f} ({meta['intrinsics']['source']})"

    out_dir = session_dir / "results"
    out_dir.mkdir(exist_ok=True)
    name = payload["name"]  # e.g. "<hash>.png", validated by the server
    final = out_dir / name
    tmp = (
        out_dir / f"tmp-{os.getpid()}-{name}"
    )  # keeps the real extension: save_image picks the format from it
    ctx.check_cancel()
    try:
        save_image(tmp, image, alpha=alpha, source=source, quality=95, comment=comment)
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)
    stage("save", t0)
    timings["total"] = round((time.perf_counter() - t_start) * 1000, 1)
    out = {
        "name": name,
        "width": W,
        "height": H,
        "coverage": hm.coverage,
        "ms": timings,
    }
    if mask_img is not None:
        mask_name = name.rsplit(".", 1)[0] + ".mask.png"
        mask_tmp = out_dir / f"tmp-{os.getpid()}-{mask_name}"
        try:
            mask_u8 = (mask_img.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
            Image.fromarray(mask_u8, "L").save(mask_tmp, "PNG", compress_level=3)
            os.replace(mask_tmp, out_dir / mask_name)
        finally:
            mask_tmp.unlink(missing_ok=True)
        out["mask_name"] = mask_name
    sidecar = final.with_suffix(RESULT_JSON)
    side_tmp = sidecar.with_name(f"tmp-{os.getpid()}-{sidecar.name}")
    side_tmp.write_text(json.dumps(out), encoding="utf-8")
    os.replace(side_tmp, sidecar)
    if dev.startswith("cuda") and W * H > 16_000_000:
        torch.cuda.empty_cache()  # very large images: give the memory back
    return out
