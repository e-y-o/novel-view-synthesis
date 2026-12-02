"""Package the preview assets the browser needs (contract: ``docs/tickets/m2/README.md``).

Files written to the output directory: ``color.jpg`` (sRGB, oriented, long side <= 2048, JPEG q92, metadata
stripped), ``depth.f16`` (little-endian float16 metres, row-major, ``preview_width x preview_height``),
``sky.u8`` (255 sky / 0 else, same size) and ``meta.json``. The directory is published atomically: files are
written to ``<dir>.tmp``, validated, and only then renamed to ``<dir>``.

Depth filter (decided by test, ``tests/test_preview_assets.py::test_depth_filter_*``). A synthetic step edge
(foreground 2 m, background 6 m, sub-pixel edge positions, four common photo sizes down to <= 2048 px) was
downscaled with each candidate and the edge was read back as "pixels closer to the foreground". Worst case
over all sizes and edge positions, error in preview pixels / number of intermediate "bridge" pixels::

    bilinear on inverse depth   0.49 px / 1 bridge     <- chosen
    area average on depth       0.67 px / 1 bridge     (exceeds 0.5 px at non-integer ratios)
    min-pool                    0.98 px / 0 bridges    (dilates the foreground by up to a pixel)

Bilinear on *inverse* depth is also exact for planar surfaces (inverse depth is linear in image space), so
ground planes and walls keep their shape. The single bridge pixel per edge is cut by the viewer's adaptive cut
test (T10). float16 stores depths from 0.3 m to the ~1 km sky clamp with a relative error of at most 2^-11
(0.049 %), well inside the 0.2 % budget, so no log-depth encoding is needed.

The sky mask is max-pooled when downscaling so thin sky gaps between branches survive.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nvs.core.camera import choose_pivot
from nvs.core.exif import ImageMeta
from nvs.core.types import DepthResult, Intrinsics
from nvs.preview.layout import BACKGROUND_VERSION, SCHEMA, validate_dir

log = logging.getLogger("nvs.preview")
MAX_PREVIEW_SIDE = 2048
BG_JPEG_QUALITY = 90
JPEG_QUALITY = 92
MAKE_TAG, MODEL_TAG = 0x010F, 0x0110
_STAT_SAMPLES = 1_000_000


class PreviewError(Exception):
    """The assets are inconsistent or could not be written."""


def preview_size(width: int, height: int) -> tuple[int, int, float]:
    """``(preview_width, preview_height, scale)`` with ``scale = preview_width / width`` (<= 1)."""
    k = min(1.0, MAX_PREVIEW_SIDE / max(width, height))
    pw, ph = max(1, round(width * k)), max(1, round(height * k))
    return pw, ph, pw / width


# ------------------------------------------------------------------------------------------- resampling
def resample_depth(depth: torch.Tensor, ph: int, pw: int) -> torch.Tensor:
    """Depth [H, W] -> [ph, pw], bilinear in inverse depth (see module docstring)."""
    if tuple(depth.shape) == (ph, pw):
        return depth.float()
    inv = (1.0 / depth.float())[None, None]
    out = F.interpolate(inv, size=(ph, pw), mode="bilinear", align_corners=False)
    return (1.0 / out[0, 0]).contiguous()


def resample_sky(sky: torch.Tensor, ph: int, pw: int) -> torch.Tensor:
    """Bool sky mask [H, W] -> [ph, pw]; a block is sky if any of its pixels is (max-pool)."""
    if tuple(sky.shape) == (ph, pw):
        return sky.bool()
    return F.adaptive_max_pool2d(sky.float()[None, None], (ph, pw))[0, 0] > 0.5


def resample_color(rgb: torch.Tensor, ph: int, pw: int) -> np.ndarray:
    """rgb [3, H, W] float in [0, 1] -> uint8 [ph, pw, 3], Lanczos (antialiased)."""
    arr = (rgb.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    if arr.shape[:2] == (ph, pw):
        return arr
    return np.asarray(Image.fromarray(arr).resize((pw, ph), Image.Resampling.LANCZOS))


# ------------------------------------------------------------------------------------------------- meta
def _clean_text(value: Any, limit: int = 64) -> str | None:
    if not isinstance(value, str):
        return None
    text = "".join(c for c in value if unicodedata.category(c)[0] != "C").strip()
    return text[:limit] or None


def exif_summary(meta: ImageMeta | None, exif_bytes: bytes | None) -> dict[str, Any]:
    """Whitelisted EXIF subset. Never GPS, serial numbers or dates."""
    make = model = None
    if exif_bytes:
        try:
            ex = Image.Exif()
            ex.load(exif_bytes)
            make, model = _clean_text(ex.get(MAKE_TAG)), _clean_text(ex.get(MODEL_TAG))
        except Exception:  # malformed EXIF is not worth failing for
            pass
    raw = meta.raw if meta is not None else {}
    f35 = raw.get("FocalLengthIn35mmFilm")
    orientation = raw.get("Orientation")
    return {
        "make": make,
        "model": model,
        "f35": float(f35) if isinstance(f35, int | float) and np.isfinite(f35) else None,
        "orientation": int(orientation) if isinstance(orientation, int | float) else None,
    }


def _depth_stats(depth: torch.Tensor, sky: torch.Tensor) -> dict[str, float | None]:
    valid = depth[~sky & torch.isfinite(depth)]
    if valid.numel() == 0:
        valid = depth[torch.isfinite(depth)].flatten()
    if valid.numel() > _STAT_SAMPLES:  # deterministic strided subsample (quantile of 12 MP is slow)
        valid = valid[:: valid.numel() // _STAT_SAMPLES + 1]
    sky_depth = float(depth[sky].max()) if bool(sky.any()) else None
    return {
        "min": float(valid.min()),
        "max": float(valid.max()),
        "p20": float(torch.quantile(valid.float().cpu(), 0.2)),
        "sky_depth": sky_depth,
    }


# ----------------------------------------------------------------------------------------------- package
def package_preview(
    rgb: torch.Tensor,
    depth_result: DepthResult,
    intrinsics: Intrinsics,
    out_dir: str | Path,
    *,
    filename: str = "image",
    meta: ImageMeta | None = None,
    exif_bytes: bytes | None = None,
    cached: bool = False,
    cache_key: str | None = None,
    warnings: list[str] | None = None,
    background: bool = True,
    progress: Callable[[str, float], None] | None = None,
) -> dict:
    """Write the assets into ``out_dir`` (atomically): the four M2 files plus, with ``background``, the layer.

    Returns the ``meta.json`` content.

    ``rgb`` [3, H, W] float, ``depth_result.depth`` [H, W] metres at the same size. Raises ``PreviewError``
    if the written set fails validation; ``out_dir`` is then left as it was.
    """
    out_dir = Path(out_dir)
    _, H, W = rgb.shape
    if tuple(depth_result.depth.shape) != (H, W):
        raise PreviewError(f"depth {tuple(depth_result.depth.shape)} does not match the image {H}x{W}")
    pw, ph, scale = preview_size(W, H)

    depth_p = resample_depth(depth_result.depth, ph, pw)
    sky_p = resample_sky(depth_result.sky_mask, ph, pw)
    if not bool(torch.isfinite(depth_p).all()):
        raise PreviewError("preview depth contains non-finite values")
    depth_f16 = depth_p.clamp(1e-3, 60000.0).cpu().numpy().astype("<f2")
    sky_u8 = (sky_p.cpu().numpy().astype(np.uint8)) * 255
    color = resample_color(rgb, ph, pw)

    stats = _depth_stats(depth_result.depth, depth_result.sky_mask)
    pivot_z = float(choose_pivot(depth_result.depth, depth_result.sky_mask))
    layer = None
    warn = list(warnings or [])
    if background:
        if progress:
            progress("background", 80.0)
        try:
            layer = _build_layer(
                color, depth_f16, sky_u8, float(depth_result.f_px) * scale, pivot_z, rgb.device
            )
        except Exception as e:  # the viewer works without the layer: never fail the analysis for it
            log.warning("background layer failed (%s): %s", type(e).__name__, e, exc_info=True)
            warn.append("background_failed")
        if progress:
            progress("background", 88.0)
            progress("package", 90.0)
    f_src = float(depth_result.f_px)
    info = {
        "schema": SCHEMA,
        "filename": filename,
        "width": W,
        "height": H,
        "preview_width": pw,
        "preview_height": ph,
        "scale": scale,
        "f_px_source": f_src,
        "f_px_preview": f_src * scale,
        "intrinsics": {
            "source": intrinsics.source,
            "assumed": bool(intrinsics.assumed),
            "warnings": list(intrinsics.warnings),
        },
        "depth": {
            **stats,
            "model": depth_result.model,
            "infer_size": [int(v) for v in depth_result.infer_size],
            "cached": bool(cached),
            "cache_key": cache_key,  # lets render jobs find the full-resolution depth in the depth cache
        },
        "pivot_z": pivot_z,
        "exif": exif_summary(meta, exif_bytes),
        "warnings": warn,
    }
    if layer is not None:
        info["background"] = background_info(layer)

    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        Image.fromarray(color).save(tmp / "color.jpg", "JPEG", quality=JPEG_QUALITY, optimize=True)
        (tmp / "depth.f16").write_bytes(depth_f16.tobytes())
        (tmp / "sky.u8").write_bytes(sky_u8.tobytes())
        if layer is not None:
            write_background_files(tmp, layer, pw, ph)
        (tmp / "meta.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        if validate_dir(tmp) is None:
            raise PreviewError("written preview assets failed validation")
        publish_dir(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return info


# ------------------------------------------------------------------------------------ background layer
def _build_layer(
    color: np.ndarray, depth_f16: np.ndarray, sky_u8: np.ndarray, f_px: float, pivot_z: float, device
):
    """Build the layer from the preview arrays exactly as the browser sees them (float16-rounded depth)."""
    from nvs.render.bglayer import build_background

    ph, pw = color.shape[:2]
    dev = device if torch.cuda.is_available() and str(device).startswith("cuda") else "cpu"
    rgb = torch.from_numpy(np.array(color)).to(dev).permute(2, 0, 1).float() / 255.0
    depth = torch.from_numpy(depth_f16.reshape(ph, pw).astype(np.float32)).to(dev)
    sky = torch.from_numpy(sky_u8.reshape(ph, pw) > 0).to(dev)
    layer = build_background(rgb, depth, sky, f_px, pivot_z)
    if not (bool(torch.isfinite(layer.c_pad).all()) and bool(torch.isfinite(layer.d_pad).all())):
        raise PreviewError("background layer contains non-finite values")
    return layer


def background_info(layer) -> dict[str, Any]:
    h, w = layer.d_pad.shape
    return {
        "version": BACKGROUND_VERSION,
        "pad_frac": layer.pad_frac,
        "pad_x": layer.pad_x,
        "pad_y": layer.pad_y,
        "width": int(w),
        "height": int(h),
        "params": layer.params,
        "ms": layer.ms,
    }


def write_background_files(directory: Path, layer, pw: int, ph: int) -> None:
    """``bg_color.jpg`` (padded, q90), ``bg_depth.f16`` (padded) and ``bg_mask.u8`` (unpadded, 255 = M_fg)."""
    Image.fromarray(layer.color_u8()).save(
        directory / "bg_color.jpg", "JPEG", quality=BG_JPEG_QUALITY, optimize=True
    )
    d = layer.d_pad.clamp(1e-3, 60000.0).cpu().numpy().astype("<f2")
    (directory / "bg_depth.f16").write_bytes(d.tobytes())
    mask = layer.m_fg.cpu().numpy().astype(np.uint8) * 255
    if mask.shape != (ph, pw):
        raise PreviewError("background mask does not match the preview size")
    (directory / "bg_mask.u8").write_bytes(mask.tobytes())


def publish_dir(tmp: Path, out_dir: Path) -> None:
    """Replace ``out_dir`` by ``tmp``. Readers see the old or the new directory, never a half-written one."""
    if out_dir.exists():
        old = out_dir.with_name(out_dir.name + ".old")
        shutil.rmtree(old, ignore_errors=True)
        _replace_retrying(out_dir, old)
        try:
            _replace_retrying(tmp, out_dir)
        except BaseException:
            _replace_retrying(old, out_dir)
            raise
        shutil.rmtree(old, ignore_errors=True)
    else:
        _replace_retrying(tmp, out_dir)


def _replace_retrying(src: Path, dst: Path, attempts: int = 40, delay_s: float = 0.05) -> None:
    """``os.replace`` that waits out Windows sharing violations (a reader holds a file in the directory)."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay_s)


def backfill_background(preview_dir: str | Path, device: str = "cuda") -> dict[str, Any]:
    """Build (or rebuild) the layer of an existing preview directory and republish it atomically.

    Reads only the preview files (no depth model, no original). Returns the new ``meta.background`` dict.
    Raises ``PreviewError`` when the directory is not a valid asset set or the layer cannot be built.
    """
    out_dir = Path(preview_dir)
    meta = validate_dir(out_dir)
    if meta is None:
        raise PreviewError("preview assets are missing or invalid")
    pw, ph = int(meta["preview_width"]), int(meta["preview_height"])
    with Image.open(out_dir / "color.jpg") as im:
        color = np.asarray(im.convert("RGB"))
    depth = np.fromfile(out_dir / "depth.f16", dtype="<f2")
    sky = np.fromfile(out_dir / "sky.u8", dtype=np.uint8)
    layer = _build_layer(color, depth, sky, float(meta["f_px_preview"]), float(meta["pivot_z"]), device)
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        for name in ("color.jpg", "depth.f16", "sky.u8"):
            shutil.copyfile(out_dir / name, tmp / name)
        write_background_files(tmp, layer, pw, ph)
        meta = {**meta, "background": background_info(layer)}
        meta["warnings"] = [w for w in meta.get("warnings", []) if w != "background_failed"]
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        if validate_dir(tmp) is None:
            raise PreviewError("written preview assets failed validation")
        publish_dir(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return meta["background"]
