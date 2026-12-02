"""Torch-free (the web process imports it). View parameters that change how a pose is rendered without moving the camera (M3 T08, T09).

``f_scale = f_target / f_source`` in [0.5, 2]: the target canvas keeps the size of the source (output keeps the
source resolution) and the principal point stays at the centre. ``f_scale > 1`` zooms in (a central crop,
magnified: resolution drops), ``f_scale < 1`` widens (new area outside the frame: class 3 holes, filled from the
background layer pad). ``CameraSpec.f_px`` is always the **target** focal length; the source focal length comes
from the session (``meta.f_px_source``) and is passed to ``splat(..., src_f_px=...)`` and ``classify_holes``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

F_SCALE_MIN, F_SCALE_MAX = 0.5, 2.0
RELIEF_MIN, RELIEF_MAX = 0.0, 2.0  # depth strength, see nvs.core.depthmap


def check_relief(s: float) -> float:
    if not (math.isfinite(s) and RELIEF_MIN <= s <= RELIEF_MAX):
        raise ValueError(f"relief must be a finite number in [{RELIEF_MIN:g}, {RELIEF_MAX:g}]")
    return float(s)


def check_f_scale(v: float) -> float:
    if not (math.isfinite(v) and F_SCALE_MIN <= v <= F_SCALE_MAX):
        raise ValueError(f"f_scale must be a finite number in [{F_SCALE_MIN:g}, {F_SCALE_MAX:g}]")
    return float(v)


@dataclass(frozen=True)
class ViewParams:
    f_scale: float = 1.0
    relief: float = 1.0  # depth strength s in [0, 2]: z' = p * (z / p) ** s, see nvs.core.depthmap

    def __post_init__(self) -> None:
        check_f_scale(self.f_scale)
        check_relief(self.relief)

    @classmethod
    def from_dict(cls, d: dict | None) -> ViewParams:
        d = d or {}
        return cls(f_scale=float(d.get("f_scale", 1.0)), relief=float(d.get("relief", 1.0)))

    def as_dict(self) -> dict:
        return {"f_scale": self.f_scale, "relief": self.relief}

    @property
    def is_default(self) -> bool:
        return self.f_scale == 1.0 and self.relief == 1.0
