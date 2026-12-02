"""Crop planner (M4/T04): which square crops SDXL has to run to cover a binary hole mask.

Pure NumPy, deterministic, no GPU, no model. Policy (numbers in ``PlanOptions`` and the constants below):

1. The mask is clustered on a coarse grid (blocks of ``BLOCK`` px, dilated by half ``merge_gap_px``, 8-connected, so
   clusters closer than ``merge_gap_px`` merge). Cells are a superset of the mask pixels, so every mask pixel of a
   kept cluster lies inside its box. Clusters with fewer than ``min_hole_px`` mask pixels are dropped (specks).
2. A cluster box grows by ``margin_frac`` per side (at least ``MIN_SIDE`` px), becomes a square centred on the cluster,
   is snapped up to a multiple of ``multiple`` and shifted (not shrunk) into the image. If the image is smaller than the
   square, the box is the whole extent and ``pad`` records the reflect padding.
3. A square larger than ``crop_max`` is downscaled to ``crop_max`` (``scale < 1``); there is no tiling (M0 policy).
4. Crops overlapping by more than ``OVERLAP_MERGE`` of the smaller one are merged; more than ``max_crops`` merges the
   nearest pair until the limit holds.
5. Crops run largest hole first (later crops see earlier results as context).
6. Warnings are codes (``WARNINGS``). The plan is refused when the mask covers more than ``REFUSE_FRAC`` of the
   image, or a crop needs ``scale < REFUSE_SCALE`` while its holes fill more than ``REFUSE_HOLE`` of its box (thin
   bands over a large box are only ``soft_result``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

PLANNER_VERSION = 1

BLOCK = 8  # clustering grid cell, source px
MIN_SIDE = 512  # SDXL wants context
OVERLAP_MERGE = 0.5
LARGE_CROP_FRAC = 0.25  # hole share of a crop that is hallucinated by every model (M0)
LARGE_TOTAL_FRAC = 0.40
REFUSE_FRAC = 0.70
REFUSE_SCALE = 0.25
REFUSE_HOLE = 0.15
SOFT_SCALE = 0.5
MANY_CROPS = 3
OUT_OF_FRAME_CLASS = 3

WARNINGS = (
    "soft_result",  # a crop is downscaled below SOFT_SCALE
    "large_hole",  # a crop has >= 25 % hole
    "large_total",  # more than 40 % of the image is hole
    "many_crops",  # more than 3 crops: the time estimate grows
    "merged_crops",  # crops were merged to respect max_crops
    "out_of_frame",  # most of the hole is outside the photo (class 3)
)


@dataclass(frozen=True)
class PlanOptions:
    crop_max: int = 1024  # 1024 | 1280 | 1536
    margin_frac: float = 0.35  # context on each side of a cluster's box
    merge_gap_px: int = 96  # merge clusters closer than this (source px)
    min_hole_px: int = 4  # ignore specks
    max_crops: int = 6
    multiple: int = 64


@dataclass(frozen=True)
class Crop:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in output pixels, clipped to the image
    size: int  # model input side (the padded square is resized to this)
    scale: float  # size / padded side (< 1 = downscaled; pasted back upscaled inside the mask)
    hole_frac: float  # mask pixels / padded square area
    pad: tuple[
        int, int, int, int
    ]  # reflect padding (left, top, right, bottom) when the box touched the border


@dataclass
class Plan:
    crops: list[Crop] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    est_seconds: float = 0.0
    refused: str | None = None


# ---------------------------------------------------------------------------------------------------------------
def _block_counts(m: np.ndarray, b: int) -> np.ndarray:
    """Mask pixels per ``b x b`` cell, ``uint32`` [ceil(H/b), ceil(W/b)]."""
    H, W = m.shape
    rows = np.add.reduceat(m.view(np.uint8), np.arange(0, H, b), axis=0, dtype=np.uint32)
    return np.add.reduceat(rows, np.arange(0, W, b), axis=1)


def _dilate(a: np.ndarray, r: int) -> np.ndarray:
    """Box dilation of a bool array by ``r`` cells (square window), via cumulative sums."""
    if r <= 0:
        return a.copy()
    out = a
    for axis in (0, 1):
        pad = [(r + 1, r) if i == axis else (0, 0) for i in range(2)]
        c = np.cumsum(np.pad(out.astype(np.int32), pad), axis=axis)
        n = out.shape[axis]
        hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
        lo = np.take(c, np.arange(0, n), axis=axis)
        out = (hi - lo) > 0
    return out


def _label(a: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected components of a bool grid by row runs and union-find. Returns (labels, count); 0 = background."""
    h, w = a.shape
    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = a
    d = np.diff(padded, axis=1)
    sr, sc = np.nonzero(d == 1)  # run starts
    er, ec = np.nonzero(d == -1)  # run ends (exclusive)
    n = len(sr)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    row_start = np.searchsorted(sr, np.arange(h + 1))
    for y in range(1, h):
        i, j = int(row_start[y - 1]), int(row_start[y])
        iend, jend = j, int(row_start[y + 1])
        while i < iend and j < jend:
            # 8-neighbourhood: runs touch when [s0, e0) and [s1, e1) overlap after widening by one column
            if sc[i] <= ec[j] and sc[j] <= ec[i]:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
            if ec[i] < ec[j]:
                i += 1
            else:
                j += 1
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    uniq, lab = np.unique(roots, return_inverse=True)
    labels = np.zeros((h, w), dtype=np.int32)
    for k in range(n):
        labels[sr[k], sc[k] : ec[k]] = lab[k] + 1
    return labels, len(uniq)


def _clusters(mask: np.ndarray, o: PlanOptions) -> list[tuple[int, int, int, int, int]]:
    """``[(x0, y0, x1, y1, pixels)]`` boxes in source px of the clusters with at least ``min_hole_px`` pixels."""
    H, W = mask.shape
    b = BLOCK
    counts = _block_counts(mask, b)
    occ = counts > 0
    if not occ.any():
        return []
    r = max(0, math.ceil(o.merge_gap_px / 2 / b))
    labels, n = _label(_dilate(occ, r))
    out = []
    ys, xs = np.nonzero(occ)
    lab = labels[ys, xs]
    cnt = counts[ys, xs].astype(np.int64)
    for k in range(1, n + 1):
        sel = lab == k
        if not sel.any():
            continue
        px = int(cnt[sel].sum())
        if px < o.min_hole_px:
            continue
        x0, x1 = int(xs[sel].min()) * b, min(W, (int(xs[sel].max()) + 1) * b)
        y0, y1 = int(ys[sel].min()) * b, min(H, (int(ys[sel].max()) + 1) * b)
        out.append((x0, y0, x1, y1, px))
    return out


def _axis(c: float, s: int, dim: int) -> tuple[int, int, int, int]:
    """Interval of side ``s`` centred on ``c`` inside ``[0, dim]``: ``(lo, hi, pad_lo, pad_hi)``."""
    if s >= dim:
        extra = s - dim
        return 0, dim, extra // 2, extra - extra // 2
    lo = int(round(c - s / 2))
    lo = max(0, min(dim - s, lo))
    return lo, lo + s, 0, 0


def _make_crop(box: tuple[int, int, int, int], m: np.ndarray, o: PlanOptions) -> tuple[Crop, int]:
    """Crop for a cluster box and its hole pixel count."""
    H, W = m.shape
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0)
    s = max(MIN_SIDE, math.ceil(side * (1 + 2 * o.margin_frac)))
    s = math.ceil(s / o.multiple) * o.multiple
    size = min(s, o.crop_max)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax0, ax1, pl, pr = _axis(cx, s, W)
    ay0, ay1, pt, pb = _axis(cy, s, H)
    holes = int(m[ay0:ay1, ax0:ax1].sum())
    crop = Crop(
        box=(ax0, ay0, ax1, ay1),
        size=size,
        scale=size / s,
        hole_frac=holes / float(s * s),
        pad=(pl, pt, pr, pb),
    )
    return crop, holes


def _area(c: Crop) -> int:
    return (c.box[2] - c.box[0]) * (c.box[3] - c.box[1])


def _overlap(a: tuple, b: tuple) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / area if area else 0.0


def _union(a: tuple, b: tuple) -> tuple[int, int, int, int]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _centre(it: tuple) -> tuple[float, float]:
    bx = it[0].box
    return ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2)


def plan_crops(
    mask: np.ndarray,
    options: PlanOptions = PlanOptions(),
    seconds_per_crop: float = 7.0,
    classes: np.ndarray | None = None,
) -> Plan:
    """Plan the crops for ``mask`` (``[H, W]``, non-zero = fill). ``classes`` (optional, same shape, value 3 = out of
    frame) only feeds the ``out_of_frame`` warning."""
    o = options
    m = np.ascontiguousarray(mask > 0)
    H, W = m.shape
    total = int(m.sum())
    plan = Plan()
    if total == 0:
        return plan
    if total / float(H * W) > REFUSE_FRAC:
        plan.refused = "holes_too_large"
        return plan
    boxes = [c[:4] for c in _clusters(m, o)]
    if not boxes:
        return plan
    items = [(*_make_crop(bx, m, o), bx) for bx in boxes]  # (crop, holes, cluster box)

    merged = False
    while True:  # crops overlapping by more than half: one crop for both clusters
        pair = next(
            (
                (i, j)
                for i in range(len(items))
                for j in range(i + 1, len(items))
                if _overlap(items[i][0].box, items[j][0].box) > OVERLAP_MERGE
            ),
            None,
        )
        if pair is None:
            break
        bx = _union(items[pair[0]][2], items[pair[1]][2])
        items = [it for k, it in enumerate(items) if k not in pair] + [(*_make_crop(bx, m, o), bx)]
    while len(items) > o.max_crops:  # nearest pair of crops (by centre distance) merges
        best = min(
            ((i, j) for i in range(len(items)) for j in range(i + 1, len(items))),
            key=lambda ij: math.dist(_centre(items[ij[0]]), _centre(items[ij[1]])),
        )
        bx = _union(items[best[0]][2], items[best[1]][2])
        items = [it for k, it in enumerate(items) if k not in best] + [(*_make_crop(bx, m, o), bx)]
        merged = True
    items.sort(key=lambda it: (-it[1], it[0].box[1], it[0].box[0]))
    crops = [it[0] for it in items]
    if any(c.scale < REFUSE_SCALE and it[1] / _area(c) > REFUSE_HOLE for it in items for c in [it[0]]):
        plan.refused = "holes_too_large"
        return plan
    w = plan.warnings
    if min(c.scale for c in crops) < SOFT_SCALE:
        w.append("soft_result")
    if any(it[1] / _area(it[0]) >= LARGE_CROP_FRAC for it in items):
        w.append("large_hole")
    if total / float(H * W) > LARGE_TOTAL_FRAC:
        w.append("large_total")
    if len(crops) > MANY_CROPS:
        w.append("many_crops")
    if merged:
        w.append("merged_crops")
    if classes is not None and (classes == OUT_OF_FRAME_CLASS)[m].mean() > 0.5:
        w.append("out_of_frame")
    plan.crops = crops
    plan.est_seconds = len(crops) * seconds_per_crop
    return plan
