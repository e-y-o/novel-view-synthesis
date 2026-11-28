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

Colour algorithm (T02)
----------------------
Sources are the far-surface pixels within 16 px of the band (``_far_halo``: the band's ``d_bg`` is spread outward and
a pixel is claimed when its depth matches). A premultiplied pyramid of ``(w c, w ln d, w ln d^2, w)`` is built and
filled coarse to fine; a cell is accepted at a pixel when its mean ln d is within 0.10 of ``ln d_bg`` and its depth
spread is small, the finest accepted level wins. The fill is then blurred by a bank of normalised (band-only)
Gaussians, sigma = 1 + 0.35 * distance-to-far-side, blended in log-sigma, and desaturated toward luma by up to 15 %.
Measured on the synthetic scenes (PSNR inside the band against the scene rendered without the foreground):
card on textured plane 17.4 dB (fallback 16.9, whole-image blur 7.9), pole on sky 20.1 (18.6, 11.7), room 18.2
(16.9, 13.6). Rejected: letting every non-band pixel feed the pyramid (the depth test alone passes cells mixing the
red card with the plane; 15.3 dB and visible red). Failure modes: the fill is smooth by design, so fences,
foliage and reflections give blurry, not wrong, content; bands wider than the halo use coarse cells only.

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
    dist: torch.Tensor | None = (
        None  # [H, W] float32, px from the nearest far-side seed inside M_fg (0 outside)
    )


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
    dist = torch.zeros_like(d)
    for i in range(int(r_hi) * 2 + 4):
        pooled = _pool3(val)
        new = m_fg & ~filled & (pooled > 0)
        val = torch.where(new, pooled, val)
        dist = torch.where(new, torch.full_like(dist, i + 1.0), dist)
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
    return BgGeometry(
        m_fg=m_fg, d_bg=d_bg, edges=edges, radius=radius.to(torch.float32), seeds=seeds, dist=dist
    )


# =====================================================================================================
# Colour (T02)
# =====================================================================================================
@dataclass(frozen=True)
class ColourParams:
    sigma0_px: float = 1.0  # blur at the mask boundary
    sigma_slope: float = 0.35  # extra sigma per px of distance from the boundary
    desaturate_max: float = 0.15
    levels: int = 6  # pyramid depth for the fill
    depth_tol: float = 0.10  # |mean ln d of a cell - ln d_bg| accepted as the same (far) surface
    depth_std: float = 0.06  # std of ln d inside a cell above which it is a mixture of surfaces
    dist_ref_px: float = 16.0  # distance at which the desaturation reaches its maximum


_SIGMAS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def _gauss_kernel(sigma: float, device) -> torch.Tensor:
    r = max(1, math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian on [1, C, H, W] with replicate-free zero padding (used with weights, so that is fine)."""
    k = _gauss_kernel(sigma, x.device)
    C = x.shape[1]
    r = (k.numel() - 1) // 2
    kx = k.view(1, 1, 1, -1).expand(C, 1, 1, -1)
    ky = k.view(1, 1, -1, 1).expand(C, 1, -1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0)), kx, groups=C)
    return F.conv2d(F.pad(x, (0, 0, r, r)), ky, groups=C)


def _blur_normalised(x: torch.Tensor, w: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur of ``x`` [C,H,W] using only pixels with weight ``w`` [H,W] (normalised convolution).

    Large sigmas run on a downsampled copy (factor ~ sigma / 1.5), so the cost is independent of sigma.
    """
    C, H, W = x.shape
    f = max(1, int(sigma / 1.5))
    xw = torch.cat([x * w, w[None]], dim=0)[None]
    if f > 1:
        xw = F.avg_pool2d(xw, f, f, ceil_mode=True)
    xw = _gauss(xw, max(sigma / f, 0.5))
    if f > 1:
        xw = F.interpolate(xw, size=(H, W), mode="bilinear", align_corners=False)
    xw = xw[0]
    return xw[:C] / xw[C:].clamp_min(1e-6)


def _fill_pyramid(
    color: torch.Tensor, ld: torch.Tensor, ld_bg: torch.Tensor, valid: torch.Tensor, p: ColourParams
):
    """Depth-aware push-pull. Returns (filled colour [3,H,W], level [H,W] of the accepted estimate, 0 = none)."""
    _, H, W = color.shape
    w = valid.float()
    prem = torch.cat([color * w, (ld * w)[None], (ld * ld * w)[None], w[None]], dim=0)[None]  # [1,6,H,W]
    pyr = []
    cur = prem
    for _ in range(p.levels):
        cur = F.avg_pool2d(cur, 2, 2, ceil_mode=True)
        pyr.append(cur)
    out = color.clone()
    lvl = torch.zeros(H, W, dtype=torch.int16, device=color.device)
    for lv in range(p.levels, 0, -1):
        up = F.interpolate(pyr[lv - 1], size=(H, W), mode="bilinear", align_corners=False)[0]
        wt = up[5]
        ok_w = wt > 0.02
        denom = wt.clamp_min(1e-6)
        mean = up[3] / denom
        var = (up[4] / denom - mean * mean).clamp_min(0)
        ok = ok_w & ((mean - ld_bg).abs() < p.depth_tol) & (var < p.depth_std**2)
        if lv == p.levels:  # coarsest level: accept anything with support so every pixel gets some colour
            ok = ok_w
        out = torch.where(ok[None], up[:3] / denom, out)
        lvl = torch.where(ok, torch.full_like(lvl, lv), lvl)
    return out, lvl


def _far_halo(d_bg: torch.Tensor, m_fg: torch.Tensor, p: ColourParams, steps: int = 16) -> torch.Tensor:
    """Pixels outside the band that lie on the band's far surface, up to ``steps`` px away from it.

    The band's ``d_bg`` is spread outwards by max-pooling; a pixel is claimed when its own depth matches the
    spread value within ``depth_tol`` (same surface). Near-side pixels (the interior of the foreground object) differ
    by more than the tolerance and are never claimed, so they cannot feed the colour fill.
    """
    ref = torch.where(m_fg, d_bg, torch.zeros_like(d_bg))
    claimed = torch.zeros_like(m_fg)
    for i in range(steps):
        pooled = _pool3(ref)
        ok = (
            ~m_fg
            & ~claimed
            & (pooled > 0)
            & ((torch.log(d_bg.clamp_min(1e-6)) - torch.log(pooled.clamp_min(1e-6))).abs() < p.depth_tol)
        )
        claimed |= ok
        ref = torch.where(ok, d_bg, ref)
        if i % 8 == 7 and not bool(ok.any()):
            break
    return claimed


def background_colour(
    color: torch.Tensor, geom: BgGeometry, params: ColourParams = ColourParams()
) -> torch.Tensor:
    """``c_bg`` [3, H, W] float in [0, 1]: far-side colour continued into ``geom.m_fg``, blurred by distance.

    Outside ``m_fg`` the result is ``color`` exactly. Near-side pixels never feed the fill: a source cell is accepted
    only when its mean ln-depth is within ``depth_tol`` of ``ln d_bg`` at the target and its depth spread is small.
    """
    p = params
    c = color.to(torch.float32)
    m = geom.m_fg
    if not bool(m.any()):
        return c.clone()
    # depth of the band's own surface: the far-side continuation; sources must match it
    ld_bg = torch.log(geom.d_bg.clamp_min(1e-6))
    # ln d of the image itself, from d = d_bg outside the band (identity there)
    ld = ld_bg  # outside the band d_bg == d; inside, w = 0 so the value is never read
    valid = _far_halo(geom.d_bg, m, p)
    filled, _ = _fill_pyramid(c, ld, ld_bg, valid, p)

    dist = geom.dist if geom.dist is not None else torch.full_like(ld, 4.0)
    dist = torch.where(m & (dist == 0), torch.full_like(dist, 8.0), dist)
    sigma_px = p.sigma0_px + p.sigma_slope * dist
    wm = m.float()
    # blur bank (normalised over the band only), blended in log-sigma
    bank = [_blur_normalised(filled, wm, s) for s in _SIGMAS]
    t = (torch.log2(sigma_px.clamp(_SIGMAS[0], _SIGMAS[-1])) - math.log2(_SIGMAS[0])).clamp(
        0, len(_SIGMAS) - 1 - 1e-4
    )
    i0 = t.floor().long()
    frac = (t - i0.float())[None]
    stack = torch.stack(bank, dim=0)  # [K,3,H,W]
    a = torch.gather(stack, 0, i0[None, None].expand(1, 3, -1, -1))[0]
    b = torch.gather(stack, 0, (i0 + 1)[None, None].expand(1, 3, -1, -1))[0]
    blurred = a * (1 - frac) + b * frac
    # sigma below the first bank entry: blend from the unblurred fill
    low = (sigma_px < _SIGMAS[0]).float()[None]
    blurred = blurred * (1 - low) + filled * low
    # slight desaturation toward luma with distance
    luma = (0.2126 * blurred[0] + 0.7152 * blurred[1] + 0.0722 * blurred[2])[None]
    amt = (p.desaturate_max * (dist / p.dist_ref_px).clamp(0, 1))[None]
    blurred = blurred * (1 - amt) + luma * amt
    return torch.where(m[None], blurred.clamp(0, 1), c)


def background_colour_fallback(
    color: torch.Tensor, geom: BgGeometry, params: ColourParams = ColourParams()
) -> torch.Tensor:
    """The documented fallback: spread far-side seed colours into the band by repeated 3x3 averaging of filled
    neighbours (no pyramid, no depth test beyond the seeds), then one Gaussian blur of fixed sigma per band."""
    c = color.to(torch.float32)
    m = geom.m_fg
    if not bool(m.any()) or geom.seeds is None:
        return c.clone()
    far = geom.seeds & ~m
    val = c * far.float()
    wgt = far.float()
    filled = far.clone()
    for _ in range(int(0.06 * c.shape[2]) * 2 + 4):
        num = F.avg_pool2d(val[None], 3, 1, 1)[0] * 9
        den = F.avg_pool2d(wgt[None, None], 3, 1, 1)[0, 0] * 9
        new = m & ~filled & (den > 0)
        if not bool(new.any()):
            break
        val = torch.where(new[None], num / den.clamp_min(1e-6), val)
        wgt = torch.where(new, torch.ones_like(wgt), wgt)
        filled |= new
    blurred = _blur_normalised(torch.where(filled[None], val, c), m.float(), 4.0)
    return torch.where(m[None], blurred.clamp(0, 1), c)
