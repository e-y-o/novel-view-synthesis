"""Classical background layer ("L1"): what lies behind foreground edges (design plan section 6).

This module builds the **geometry** (``background_geometry``: ``M_fg`` and ``d_bg``), the **colour**
(``background_colour``, T02) and the **padding** (``pad_layer``, T03). Everything is pure PyTorch on the arrays the
browser sees (preview resolution, float16-rounded depth decoded back to float32) and runs on GPU or CPU.

Geometry algorithm
------------------
1. *Edges.* For each pixel and each of its four neighbours the log-depth step ``ln d_b - ln d_a`` is computed; the
   nearer pixel of a pair owns the edge. Strong edge: step > ``ln(1 + edge_ratio)``; weak: > ``ln(1 + edge_ratio_weak)``
   and 8-connected (geodesic dilation, 8 steps) to a strong edge. Sky/non-sky pairs are always strong (the sky depth is
   an artificial clamp, so ratios there mean nothing); sky/sky pairs are never edges.
2. *Uncover radius.* ``r = clamp(f_px * b_max * (1/z_near - 1/z_far), r_min_px, r_max_frac * W)`` with
   ``b_max = max_baseline_frac * pivot_z``: the largest parallax shift the elastic limit allows, i.e. the widest strip
   behind the edge that can ever become visible.
3. *``M_fg``.* Every edge pixel carries ``(r, ln z_near)`` outwards over the near surface by repeated 3x3 max-pooling of
   one packed float key ``(remaining radius + 1) * 4096 + quantised ln z`` (one ``max_pool2d`` per step, no per-edge
   loops). A pixel accepts the key only when it lies on the same surface (not farther than ``ln(1 + 0.9 * edge_ratio)``
   beyond the edge's near depth, not more than 0.15 nearer) and is not sky. The strongest source wins; a
   second, weaker source behind it is not tracked (rare: two overhangs on top of each other).
4. *``d_bg``.* Far-side pixels beside an edge seed the fill; their depth is spread into ``M_fg`` by masked grey-scale
   dilation (max over filled neighbours), then a 3x3 median over band pixels. Outside ``M_fg`` ``d_bg == d`` exactly
   and inside ``d_bg >= d`` always.

Defaults (justified on the synthetic scenes and on real photos)
---------------------------------------------------------------
* ``edge_ratio = 0.08``: +-3 % multiplicative noise on a plane makes pair steps of up to 6 %; 8 % keeps textured
  surfaces edge-free while a 1.5 m / 4 m step is 167 %. A 60 degree slanted surface steps about 0.5 % per pixel.
* ``edge_ratio_weak = 0.04``: catches the soft shoulder of a real occlusion edge (depth models blur edges over 2-3 px)
  but only next to a strong edge.
* ``max_baseline_frac = 0.25``: the M1 elastic limit lets the camera move about a quarter of the pivot depth.
* ``r_min_px = 4``: a pole 3 px wide must still be covered on both sides; ``r_max_frac = 0.06``: a 123 px band at
  2048 px, beyond which uncovered area is reported as a hole anyway.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

_Q_BITS = 4096  # quantisation steps of ln z inside the packed key
_LN_LO, _LN_HI = math.log(1e-3), math.log(1e5)
_SURFACE_NEAR = 0.15  # an accepted pixel may be this much (in ln) nearer than the edge's near side


@dataclass(frozen=True)
class BgParams:
    edge_ratio: float = 0.08  # relative depth step that makes an edge
    edge_ratio_weak: float = 0.04  # hysteresis lower bound
    max_baseline_frac: float = 0.25  # b_max = frac * pivot_z (metres)
    r_min_px: float = 4.0
    r_max_frac: float = 0.06  # of the image width


@dataclass
class BgGeometry:
    m_fg: torch.Tensor  # [H, W] bool, near-side pixels that a plausible move can uncover behind
    d_bg: torch.Tensor  # [H, W] float32 metres, == d outside m_fg
    edges: torch.Tensor  # [H, W] bool, debug
    radius: (
        torch.Tensor
    )  # [H, W] float32, remaining uncover reach in px at each band pixel (0 outside m_fg), debug
    seeds: torch.Tensor | None = None  # [H, W] bool, far-side pixels beside an edge (used by the colour fill)


_DIRS = ((0, 1), (0, -1), (1, 0), (-1, 0))


def shift(x: torch.Tensor, dy: int, dx: int, fill) -> torch.Tensor:
    """``out[y, x] = x[y + dy, x + dx]`` with ``fill`` outside the image."""
    H, W = x.shape
    out = torch.full_like(x, fill)
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[ys, xs] = x[yd, xd]
    return out


def _pool3(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(x[None, None], 3, 1, 1)[0, 0]


def background_geometry(
    depth: torch.Tensor,
    sky_mask: torch.Tensor,
    f_px: float,
    pivot_z: float,
    params: BgParams = BgParams(),
) -> BgGeometry:
    """Foreground overhang mask and background depth for ``depth`` [H, W] (metres) and ``sky_mask`` [H, W] bool."""
    p = params
    d = depth.to(torch.float32)
    sky = sky_mask.to(device=d.device, dtype=torch.bool)
    H, W = d.shape
    dev = d.device
    ld = torch.log(d.clamp_min(1e-6))
    inv = 1.0 / d.clamp_min(1e-6)
    thr_s = math.log1p(p.edge_ratio)
    thr_w = math.log1p(p.edge_ratio_weak)
    b_max = p.max_baseline_frac * float(pivot_z)
    r_hi = max(p.r_min_px, p.r_max_frac * W)
    ones = torch.ones(H, W, dtype=torch.bool, device=dev)

    strong = torch.zeros(H, W, dtype=torch.bool, device=dev)
    weak = torch.zeros_like(strong)
    r_edge = torch.zeros(H, W, dtype=torch.float32, device=dev)
    for dy, dx in _DIRS:
        ld_n = shift(ld, dy, dx, 0.0)
        inv_n = shift(inv, dy, dx, 0.0)
        sky_n = shift(sky, dy, dx, True)
        inside = shift(ones, dy, dx, False)
        gap = ld_n - ld  # > 0: the neighbour is farther, so this pixel is the near side
        sky_edge = inside & ~sky & sky_n
        s = (inside & ~sky & ~sky_n & (gap > thr_s)) | sky_edge
        w = inside & ~sky & ~sky_n & (gap > thr_w)
        strong |= s
        weak |= w | s
        r_pair = (f_px * b_max * (inv - inv_n)).clamp(p.r_min_px, r_hi)
        r_edge = torch.maximum(r_edge, torch.where(s | w, r_pair, torch.zeros_like(r_pair)))

    # hysteresis: weak edges survive only when 8-connected to a strong one
    edges = strong.clone()
    for _ in range(8):
        grown = ((_pool3(edges.float()) > 0) & weak) | edges
        if bool((grown == edges).all()):
            break
        edges = grown
    r_edge = torch.where(edges, r_edge, torch.zeros_like(r_edge))

    # far-side seeds: neighbours of an accepted edge pixel that are farther than the weak threshold (or sky)
    seeds = torch.zeros_like(edges)
    for dy, dx in _DIRS:
        ld_n = shift(ld, dy, dx, 0.0)
        sky_n = shift(sky, dy, dx, True)
        inside = shift(ones, dy, dx, False)
        far = edges & inside & ((ld_n - ld > thr_w) | (sky_n & ~sky))
        seeds |= shift(far, -dy, -dx, False)  # seeds[y+dy, x+dx] |= far[y, x]
    seeds &= ~edges

    # ---- M_fg: carry (remaining radius, ln z_near) over the near surface ------------------------------------
    scale = (_Q_BITS - 1) / (_LN_HI - _LN_LO)
    q = ((ld.clamp(_LN_LO, _LN_HI) - _LN_LO) * scale).round()
    rem0 = r_edge.ceil().clamp(0, 253)
    key = torch.where(edges, (rem0 + 1) * _Q_BITS + q, torch.zeros_like(q))
    up_tol = math.log1p(0.9 * p.edge_ratio)
    steps = int(rem0.max().item()) if bool(edges.any()) else 0
    for i in range(steps):
        pooled = _pool3(key)
        rem_p = torch.div(pooled, _Q_BITS, rounding_mode="floor")  # remaining + 1 of the best source
        cand = torch.where(rem_p >= 2, pooled - _Q_BITS, torch.zeros_like(pooled))
        ln_zn = (pooled - rem_p * _Q_BITS) / scale + _LN_LO
        on_surface = ((ld - ln_zn) < up_tol) & ((ln_zn - ld) < _SURFACE_NEAR)
        ok = (cand > key) & on_surface & ~sky
        key = torch.where(ok, cand, key)
        if i % 8 == 7 and not bool(ok.any()):  # a sync only every 8 steps
            break
    m_fg = key > 0
    radius = torch.where(m_fg, torch.div(key, _Q_BITS, rounding_mode="floor") - 1, torch.zeros_like(key))

    # ---- d_bg: far-side depth continued into the band -------------------------------------------------------
    far_seed = seeds & ~m_fg
    val = torch.where(far_seed, d, torch.zeros_like(d))
    filled = far_seed.clone()
    for i in range(int(r_hi) * 2 + 4):
        pooled = _pool3(val)
        new = m_fg & ~filled & (pooled > 0)
        val = torch.where(new, pooled, val)
        filled |= new
        if i % 8 == 7 and not bool(new.any()):
            break
    use = m_fg & filled
    d_bg = torch.where(use, torch.maximum(val, d), d)

    # 3x3 median over band pixels, using only neighbours that are filled band pixels or seeds
    ys, xs = torch.nonzero(use, as_tuple=True)
    if ys.numel():
        valid = use | far_seed
        nan = float("nan")
        src = torch.where(valid, d_bg, torch.full_like(d, nan))
        padded = F.pad(src[None, None], (1, 1, 1, 1), value=nan)[0, 0]
        stack = torch.stack(
            [padded[ys + 1 + dy, xs + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], dim=-1
        )
        med = torch.nanmedian(stack, dim=-1).values
        d_bg[ys, xs] = torch.maximum(med, d[ys, xs])
    return BgGeometry(m_fg=m_fg, d_bg=d_bg, edges=edges, radius=radius.to(torch.float32), seeds=seeds)
