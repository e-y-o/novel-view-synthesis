"""Crop planner (M4/T04, rewritten after T12): which square crops SDXL has to run to cover a binary hole mask.

Pure NumPy, deterministic, no GPU, no model. Real disocclusion masks connect into one region as large as the photo
(out-of-frame strips plus object contours), so the planner covers the **hole pixels** with square windows instead of
boxing connected regions (the first version did that and made one 3.5x to 9x downscaled crop, or refused). Policy
(numbers in ``PlanOptions`` and the constants below):

1. Mask pixels are counted on a coarse grid. Groups closer than ``merge_gap_px`` with fewer than ``min_hole_px``
   pixels are specks and ignored.
2. Windows are chosen greedily (most uncovered hole pixels first, or sweeping from one end of a hole; the strategy
   that needs the fewest windows wins). A window covers only its
   core (``CONTEXT_FRAC`` of its side is kept as context on every side that is not the image border).
3. The highest resolution that fits is used: windows of ``crop_max`` source pixels (scale 1) if at most ``max_crops``
   of them cover everything, else larger windows downscaled to ``crop_max``, step by step (``SCALES``).
4. A window whose holes are small shrinks around them (``margin_frac`` context, at least ``MIN_SIDE`` px).
5. If the image is smaller than the window, the box is the whole extent and ``pad`` records the reflect padding.
6. Crops run largest hole first (later crops see earlier results as context).
7. Warnings are codes (``WARNINGS``). The plan is refused only when the mask covers more than ``REFUSE_FRAC``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

PLANNER_VERSION = 2

BLOCK = 8  # clustering grid cell, source px
MIN_SIDE = 512  # SDXL wants context
CONTEXT_FRAC = 0.125  # of the window side, kept as context around the covered core
SCALES = (1.0, 0.8, 0.667, 0.5, 0.4, 0.333, 0.25, 0.2, 0.167, 0.125, 0.1)
LARGE_CROP_FRAC = 0.25  # hole share of a crop that is hallucinated by every model (M0)
LARGE_TOTAL_FRAC = 0.40
REFUSE_FRAC = 0.70
SOFT_SCALE = 0.5
MANY_CROPS = 3
OUT_OF_FRAME_CLASS = 3

WARNINGS = (
    "soft_result",  # a crop is downscaled below SOFT_SCALE
    "large_hole",  # a crop has >= 25 % hole
    "large_total",  # more than 40 % of the image is hole
    "many_crops",  # more than 3 crops: the time estimate grows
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


def _kept_cells(mask: np.ndarray, o: PlanOptions, b: int) -> np.ndarray:
    """Hole pixels per ``b x b`` cell with specks (groups below ``min_hole_px``) removed."""
    counts = _block_counts(mask, b).astype(np.int64)
    occ = counts > 0
    if not occ.any():
        return counts
    r = max(0, math.ceil(o.merge_gap_px / 2 / b))
    labels, n = _label(_dilate(occ, r))
    totals = np.bincount(labels.ravel(), weights=counts.ravel(), minlength=n + 1)
    counts[totals[labels] < o.min_hole_px] = 0
    return counts


def _axis(c: float, s: int, dim: int) -> tuple[int, int, int, int]:
    """Interval of side ``s`` centred on ``c`` inside ``[0, dim]``: ``(lo, hi, pad_lo, pad_hi)``."""
    if s >= dim:
        extra = s - dim
        return 0, dim, extra // 2, extra - extra // 2
    lo = int(round(c - s / 2))
    lo = max(0, min(dim - s, lo))
    return lo, lo + s, 0, 0


def _positions(cells: int, window: int, stride: int) -> np.ndarray:
    last = cells - window
    pos = np.arange(0, last + 1, stride)
    return pos if pos[-1] == last else np.append(pos, last)


def _cover(
    counts: np.ndarray, side: int, b: int, limit: int, sweep: str | None = None
) -> list[tuple[int, int, tuple]] | None:
    """Greedy cover of the hole cells with windows of ``side`` source px: ``[(cell_x, cell_y, bbox_px)]`` in the
    order chosen, or ``None`` if more than ``limit`` windows are needed. ``bbox_px`` bounds the cells each covers.

    ``sweep=None`` takes the window with the most uncovered pixels. ``"row"`` / ``"col"`` take the best window among
    those that contain the first uncovered cell (scanning by rows / columns), which works inwards from one end of a
    long hole instead of starting in its middle and leaving a sliver at both ends."""
    gh, gw = counts.shape
    tw, th = min(gw, max(1, side // b)), min(gh, max(1, side // b))
    cm = int(round(side * CONTEXT_FRAC / b))
    xs = _positions(gw, tw, max(1, tw // 16))
    ys = _positions(gh, th, max(1, th // 16))
    # core of the window at each position: no context margin on a side that is the image border
    cx0 = xs + np.where(xs > 0, cm, 0)
    cx1 = xs + tw - np.where(xs + tw < gw, cm, 0)
    cy0 = ys + np.where(ys > 0, cm, 0)
    cy1 = ys + th - np.where(ys + th < gh, cm, 0)
    left = counts.copy()
    chosen: list[tuple[int, int, tuple]] = []
    while left.any():
        if len(chosen) == limit:
            return None
        integral = np.zeros((gh + 1, gw + 1), np.int64)
        np.cumsum(np.cumsum(left, axis=0), axis=1, out=integral[1:, 1:])
        score = (
            integral[np.ix_(cy1, cx1)]
            - integral[np.ix_(cy0, cx1)]
            - integral[np.ix_(cy1, cx0)]
            + integral[np.ix_(cy0, cx0)]
        )
        if sweep is not None:
            if sweep == "row":
                ay = int(np.argmax(left.any(axis=1)))
                ax = int(np.argmax(left[ay] > 0))
            else:
                ax = int(np.argmax(left.any(axis=0)))
                ay = int(np.argmax(left[:, ax] > 0))
            holds = ((cy0 <= ay) & (ay < cy1))[:, None] & ((cx0 <= ax) & (ax < cx1))[None, :]
            score = np.where(holds, score, -1)
        best = int(score.max())
        if best <= 0:
            return None  # a hole no core can reach (window smaller than the context margins)
        ties = np.argwhere(score == best)
        iy, ix = ties[len(ties) // 2]  # the middle of the plateau: the holes sit away from the window edge
        core = (slice(cy0[iy], cy1[iy]), slice(cx0[ix], cx1[ix]))
        rows, cols = np.nonzero(left[core])
        bbox = (
            int(cx0[ix] + cols.min()) * b,
            int(cy0[iy] + rows.min()) * b,
            int(cx0[ix] + cols.max() + 1) * b,
            int(cy0[iy] + rows.max() + 1) * b,
        )
        chosen.append((int(xs[ix]), int(ys[iy]), bbox))
        left[core] = 0
    return chosen


def _crop_at(centre: tuple[float, float], s: int, m: np.ndarray, o: PlanOptions) -> tuple[Crop, int]:
    """A crop of padded side ``s`` source px centred on ``centre`` (shifted into the image) and its hole pixels."""
    H, W = m.shape
    size = min(s, o.crop_max)
    ax0, ax1, pl, pr = _axis(centre[0], s, W)
    ay0, ay1, pt, pb = _axis(centre[1], s, H)
    holes = int(np.count_nonzero(m[ay0:ay1, ax0:ax1]))
    crop = Crop(
        box=(ax0, ay0, ax1, ay1),
        size=size,
        scale=size / s,
        hole_frac=holes / float(s * s),
        pad=(pl, pt, pr, pb),
    )
    return crop, holes


def _snap(value: float, multiple: int) -> int:
    return math.ceil(value / multiple) * multiple


def _area(c: Crop) -> int:
    return (c.box[2] - c.box[0]) * (c.box[3] - c.box[1])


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
    total = int(np.count_nonzero(m))
    plan = Plan()
    if total == 0:
        return plan
    if total / float(H * W) > REFUSE_FRAC:
        plan.refused = "holes_too_large"
        return plan
    b = BLOCK if H * W <= 8_000_000 else 2 * BLOCK
    counts = _kept_cells(m, o, b)
    if not counts.any():
        return plan
    # all holes fit around one point: one crop sized to them (never larger than needed)
    ys, xs = np.nonzero(counts)
    bbox = (
        int(xs.min()) * b,
        int(ys.min()) * b,
        min(W, int(xs.max() + 1) * b),
        min(H, int(ys.max() + 1) * b),
    )
    extent = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    whole = max(MIN_SIDE, _snap(extent * (1 + 2 * o.margin_frac), o.multiple))
    centre = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    items: list[tuple[Crop, int]] = []
    if whole <= o.crop_max:
        items = [_crop_at(centre, whole, m, o)]
    else:
        for scale in SCALES:
            side = _snap(o.crop_max / scale, o.multiple)
            covers = [_cover(counts, side, b, o.max_crops, sweep) for sweep in (None, "row", "col")]
            cover = min((c for c in covers if c is not None), key=len, default=None)  # fewest windows wins
            if cover is None:
                continue
            for cx, cy, (x0, y0, x1, y1) in cover:
                need = max(x1 - x0, y1 - y0)
                small = max(MIN_SIDE, _snap(need * (1 + 2 * o.margin_frac), o.multiple))
                if small < side:  # the holes of this window are compact: look closer
                    items.append(_crop_at(((x0 + x1) / 2, (y0 + y1) / 2), small, m, o))
                else:
                    middle = (cx * b + min(side, W) / 2, cy * b + min(side, H) / 2)
                    items.append(_crop_at(middle, side, m, o))
            break
        if not items:
            plan.refused = "holes_too_large"
            return plan
    items.sort(key=lambda it: (-it[1], it[0].box[1], it[0].box[0]))
    crops = [it[0] for it in items]
    w = plan.warnings
    if min(c.scale for c in crops) < SOFT_SCALE:
        w.append("soft_result")
    if any(holes / _area(c) >= LARGE_CROP_FRAC for c, holes in items):
        w.append("large_hole")
    if total / float(H * W) > LARGE_TOTAL_FRAC:
        w.append("large_total")
    if len(crops) > MANY_CROPS:
        w.append("many_crops")
    if classes is not None and (classes == OUT_OF_FRAME_CLASS)[m].mean() > 0.5:
        w.append("out_of_frame")
    plan.crops = crops
    plan.est_seconds = len(crops) * seconds_per_crop
    return plan
