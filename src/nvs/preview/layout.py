"""Preview asset set: names, schema version and validation. Torch-free (the web process uses it)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image

SCHEMA = 1
ASSET_NAMES = ("color.jpg", "depth.f16", "sky.u8", "meta.json")
BACKGROUND_ASSETS = ("bg_color.jpg", "bg_depth.f16", "bg_mask.u8")
ALL_ASSET_NAMES = ASSET_NAMES + BACKGROUND_ASSETS
BACKGROUND_VERSION = (
    1  # bump when the layer algorithm changes: older sessions become "stale" and are backfilled
)
PAD_FRAC = 0.15


def pad_sizes(width: int, height: int, frac: float = PAD_FRAC) -> tuple[int, int]:
    """``(pad_x, pad_y)`` = ceil(frac * size): the contract in the M3 README."""
    return math.ceil(frac * width), math.ceil(frac * height)


def background_state(meta: dict | None) -> str:
    """``ready`` | ``missing`` | ``stale`` | ``failed`` from a parsed ``meta.json`` (no file access)."""
    if not meta:
        return "missing"
    bg = meta.get("background")
    if isinstance(bg, dict):
        v = bg.get("version")
        return "ready" if isinstance(v, int) and v >= BACKGROUND_VERSION else "stale"
    return "failed" if "background_failed" in (meta.get("warnings") or []) else "missing"


def validate_dir(directory: Path) -> dict | None:
    """The parsed ``meta.json`` if ``directory`` holds a complete, consistent, current-schema asset set."""
    try:
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if meta.get("schema") != SCHEMA:
            return None
        pw, ph = int(meta["preview_width"]), int(meta["preview_height"])
        if (directory / "depth.f16").stat().st_size != pw * ph * 2:
            return None
        if (directory / "sky.u8").stat().st_size != pw * ph:
            return None
        with Image.open(directory / "color.jpg") as im:
            if im.size != (pw, ph):
                return None
        bg = meta.get("background")
        if bg is not None and not _valid_background(directory, bg, pw, ph):
            return None
        return meta
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _valid_background(directory: Path, bg: dict, pw: int, ph: int) -> bool:
    px, py = int(bg["pad_x"]), int(bg["pad_y"])
    w, h = int(bg["width"]), int(bg["height"])
    if (px, py) != pad_sizes(pw, ph) or (w, h) != (pw + 2 * px, ph + 2 * py):
        return False
    depth_file = directory / "bg_depth.f16"
    if depth_file.stat().st_size != w * h * 2:
        return False
    if (directory / "bg_mask.u8").stat().st_size != pw * ph:
        return False
    with Image.open(directory / "bg_color.jpg") as im:
        if im.size != (w, h):
            return False
    import numpy as np  # light; the web process already depends on it through Pillow users

    depth = np.fromfile(depth_file, dtype="<f2")
    return bool(np.isfinite(depth).all() and (depth > 0).all())
