"""Per-pixel depth remaps that the viewer exposes as sliders (M3 T09).

Relief (depth strength)
-----------------------
``z' = p * (z / p) ** s`` with ``s`` in [0, 2] and ``p`` the session's reference depth (``meta.pivot_z``, *not* the
interactively picked pivot, so picking a focus point does not rescale the scene).

* ``s = 1`` is the identity, ``s = 0`` flattens everything to ``p`` (a card), ``s = 2`` exaggerates relief.
* It is positive for every positive input and monotone in ``z``; ``relief(relief(z, a), b) == relief(z, a * b)``.
* Why not inverse depth (``1/z' = 1/p + s (1/z - 1/p)``): for ``s > 1`` far points (``1/z < 1/p``) would cross zero
  and go negative; the log form cannot.
* Applied to the photo depth, the background layer depth and the clamped sky depth alike. The result is clamped to
  ``[RELIEF_MIN_Z, RELIEF_MAX_Z]`` = [0.05, 5000] m: ``s = 2`` on a 4 * p99 sky clamp can reach 16 * p99 / p, which
  stays below float16's 65504 and the renderer's far plane for any real photo, and the clamp makes that a guarantee.
* The orbit centre follows the remap: the scene point the user orbits around keeps its place on screen when the
  pivot is passed through the same function (``pivot' = relief(pivot)``); ``orbit_pivot_for_relief`` does that.

The depth cache and the preview assets always hold the true depth; relief is applied at use time only.
"""

from __future__ import annotations

import math

import torch

RELIEF_MIN, RELIEF_MAX = 0.0, 2.0
RELIEF_MIN_Z, RELIEF_MAX_Z = 0.05, 5000.0


def check_relief(s: float) -> float:
    if not (math.isfinite(s) and RELIEF_MIN <= s <= RELIEF_MAX):
        raise ValueError(f"relief must be a finite number in [{RELIEF_MIN:g}, {RELIEF_MAX:g}]")
    return float(s)


def apply_relief(depth: torch.Tensor, p: float, s: float) -> torch.Tensor:
    """``p * (depth / p) ** s`` in float32, clamped to [0.05, 5000] m; ``s == 1`` returns ``depth`` unchanged."""
    if p <= 0 or not math.isfinite(p):
        raise ValueError("the reference depth p must be a positive finite number")
    check_relief(s)
    if s == 1.0:
        return depth
    z = depth.to(torch.float32)
    out = p * torch.exp(s * torch.log((z / p).clamp_min(1e-12)))
    return out.clamp(RELIEF_MIN_Z, RELIEF_MAX_Z)


def orbit_pivot_for_relief(pivot_z: float, p: float, s: float) -> float:
    """The pivot depth to build the orbit pose from when relief ``s`` is active (same scene point)."""
    check_relief(s)
    if s == 1.0:
        return pivot_z
    return min(max(p * (pivot_z / p) ** s, RELIEF_MIN_Z), RELIEF_MAX_Z)
