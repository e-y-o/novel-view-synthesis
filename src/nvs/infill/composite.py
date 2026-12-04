"""Composite (M4/T05): blend a generated crop into the working image inside the inpaint mask only.

The model output is never the result: SDXL changes pixels outside the mask (7 to 10 grey levels on average in M0) and
tints flat areas, so the crop is *material*. For each crop:

1. undo the resize (Lanczos to the padded square) and the reflect padding;
2. match colour: mean and std per channel in Lab of a context ring *outside* the mask, generated crop versus the
   working image (the image is the truth), std gain clamped to ``[0.5, 2]``, applied to the whole crop (the drift is
   global). ``match="poisson"`` instead interpolates the boundary difference harmonically into the hole (membrane
   fill, coarse Jacobi solve), which also removes low-frequency drift inside large holes;
3. feather: ``alpha`` rises from 0 at the mask edge to 1 at ``feather_px`` inside the mask (smoothstep); outside the
   mask ``alpha`` is exactly 0 and the pixels are copied byte for byte.

Default ``lab_meanstd``: measured in ``tests/test_composite.py`` (tone step across a flat-sky seam) against ``none``
and ``poisson`` (flat sky tinted by +8/-6/+12: step 8.7 grey levels without matching, 0.0 with ``lab_meanstd``,
0.3 with ``poisson``). 12 MP, 3 crops of 1024: 156 ms on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from nvs.infill.tiling import Crop

COMPOSITE_VERSION = 2  # 2: the inpaint mask is dilated by 4 px (was 2), so cached results are not reused
GAIN_MIN, GAIN_MAX = 0.5, 2.0
RING_SAMPLE = 200_000  # ring pixels used for the statistics (random but fixed-seed subsample above this)


@dataclass(frozen=True)
class CompositeOptions:
    feather_px: float = 6.0  # inside the mask, in output pixels
    ring_px: int = 24  # context ring outside the mask for the colour statistics
    match: str = "lab_meanstd"  # "none" | "lab_meanstd" | "poisson"
    match_strength: float = 1.0
    poisson_above_frac: float = (
        0.15  # with match="poisson": below this hole share the Lab match is used instead
    )


# ---------------------------------------------------------------------------------------------------------------
_M = np.array(
    [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]],
    np.float32,
)
_WHITE = np.array([0.95047, 1.0, 1.08883], np.float32)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """``[..., 3]`` uint8 or float 0-255 sRGB to Lab (D65), float32."""
    c = rgb.astype(np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = (lin @ _M.T) / _WHITE
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1
    ).astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rgb_to_lab`; float32 0-255, not clipped."""
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    xyz = np.where(f**3 > 216 / 24389, f**3, (116 * f - 16) / (24389 / 27)) * _WHITE
    lin = xyz @ np.linalg.inv(_M).T
    lin = np.clip(lin, 0, 1)
    c = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return (c * 255.0).astype(np.float32)


def _dilate(a: np.ndarray, r: int) -> np.ndarray:
    """Square dilation of a bool array by ``r`` px (cumulative sums)."""
    out = a
    for axis in (0, 1):
        pad = [(r + 1, r) if i == axis else (0, 0) for i in range(2)]
        c = np.cumsum(np.pad(out.astype(np.int32), pad), axis=axis)
        n = out.shape[axis]
        out = (
            np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis) - np.take(c, np.arange(n), axis=axis)
        ) > 0
    return out


def _dist_inside(m: np.ndarray, limit: int) -> np.ndarray:
    """Approximate distance (px, octagonal) from each mask pixel to the nearest non-mask pixel, capped at ``limit``.

    Outside the array counts as mask (the hole continues beyond a crop box or the image border)."""
    dist = np.zeros(m.shape, np.float32)
    cur = m.copy()
    for step in range(1, limit + 1):
        dist[cur] = step
        p = np.pad(cur, 1, constant_values=True)
        er = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        if step % 2 == 0:  # alternate cross and square: octagonal metric
            er &= p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:]
        cur = er
        if not cur.any():
            break
    return dist


def feather_alpha(m: np.ndarray, feather_px: float) -> np.ndarray:
    """Smoothstep ramp inside the mask; exactly 0 outside."""
    if feather_px <= 0:
        return m.astype(np.float32)
    d = _dist_inside(m, int(np.ceil(feather_px)) + 1)
    t = np.clip(d / feather_px, 0, 1)
    a = (t * t * (3 - 2 * t)).astype(np.float32)
    a[~m] = 0.0
    return a


def match_lab_meanstd(
    gen: np.ndarray, img: np.ndarray, ring: np.ndarray, m: np.ndarray, strength: float
) -> np.ndarray:
    """Colour match of the generated crop to the image's context ring; float32 RGB 0-255, valid where ``m``.

    Only ring and hole pixels are converted to Lab (the rest of the crop is never used)."""
    g = gen.astype(np.float32)
    if strength <= 0 or ring.sum() < 16:
        return g
    ring_idx = np.flatnonzero(ring)
    if len(ring_idx) > RING_SAMPLE:
        ring_idx = np.random.default_rng(0).choice(ring_idx, RING_SAMPLE, replace=False)
    lg = rgb_to_lab(gen.reshape(-1, 3)[ring_idx])
    li = rgb_to_lab(img.reshape(-1, 3)[ring_idx])
    mg, sg = lg.mean(0), lg.std(0)
    mi, si = li.mean(0), li.std(0)
    gain = np.clip((si + 1.0) / (sg + 1.0), GAIN_MIN, GAIN_MAX)  # +1 Lab unit: flat rings give gain ~1
    lab = rgb_to_lab(gen[m])
    new = (lab - mg) * gain + mi
    new = lab + (new - lab) * strength
    g[m] = lab_to_rgb(new)
    return g


def match_membrane(
    gen: np.ndarray, img: np.ndarray, m: np.ndarray, ring: np.ndarray, strength: float
) -> np.ndarray:
    """Harmonic interpolation of ``img - gen`` from the ring into the hole, added to ``gen`` (gradient-domain blend).

    Solved with Jacobi iterations on a coarse grid (at most 96 px on the long side) and upsampled bilinearly."""
    import torch
    import torch.nn.functional as F

    if strength <= 0 or ring.sum() < 16:
        return gen.astype(np.float32)
    h, w = m.shape
    k = max(1, int(np.ceil(max(h, w) / 96)))
    hc, wc = -(-h // k), -(-w // k)
    diff = img.astype(np.float32) - gen.astype(np.float32)
    bm = np.zeros((hc * k, wc * k), np.float32)
    bm[:h, :w] = (ring & ~m).astype(np.float32)
    bd = np.zeros((hc * k, wc * k, 3), np.float32)
    bd[:h, :w] = diff * ring[..., None]
    wt = torch.from_numpy(bm)[None, None]
    wsum = F.avg_pool2d(wt, k)[0, 0].numpy()
    dsum = F.avg_pool2d(torch.from_numpy(bd).permute(2, 0, 1)[None], k)[0].permute(1, 2, 0).numpy()
    known = wsum > 1e-6
    val = np.where(known[..., None], dsum / np.maximum(wsum, 1e-6)[..., None], 0.0).astype(np.float32)
    free = ~known
    if free.any():
        # coarse unknown cells: all those without ring pixels (the hole interior and cells outside both)
        v = torch.from_numpy(val).permute(2, 0, 1)[None].clone()
        kn = torch.from_numpy(known)[None, None]
        kv = v.clone()
        ker = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=torch.float32)[None, None]
        cnt = F.conv2d(F.pad(torch.ones_like(kn, dtype=torch.float32), (1, 1, 1, 1), mode="replicate"), ker)
        for _ in range(400):
            nb = (
                F.conv2d(F.pad(v.reshape(3, 1, hc, wc), (1, 1, 1, 1), mode="replicate"), ker).reshape(
                    1, 3, hc, wc
                )
                / cnt
            )
            v = torch.where(kn, kv, nb)
        val = v[0].permute(1, 2, 0).numpy()
    up = F.interpolate(
        torch.from_numpy(val).permute(2, 0, 1)[None],
        size=(hc * k, wc * k),
        mode="bilinear",
        align_corners=False,
    )
    corr = up[0].permute(1, 2, 0).numpy()[:h, :w]
    return gen.astype(np.float32) + strength * corr


# ---------------------------------------------------------------------------------------------------------------
def paste_crop(
    image: np.ndarray,
    mask: np.ndarray,
    crop: Crop,
    generated: np.ndarray,
    options: CompositeOptions | None = None,
    *,
    fill_alpha: np.ndarray | None = None,
    inplace: bool = False,
) -> np.ndarray:
    """Blend ``generated`` ([size, size, 3] uint8) into ``image`` ([H, W, 3] uint8) inside ``mask`` (non-zero = fill).

    Pixels where ``mask == 0`` are returned byte for byte. ``fill_alpha`` (float32 [H, W], optional) accumulates the
    blend weight (max over crops) for the UI and ``<job>.mask.png``. Returns the updated image (a copy unless
    ``inplace``)."""
    o = options or CompositeOptions()
    out = image if inplace else image.copy()
    x0, y0, x1, y1 = crop.box
    pl, pt, pr, pb = crop.pad
    bw, bh = x1 - x0, y1 - y0
    s = bw + pl + pr  # side of the padded square in output pixels
    if bh + pt + pb != s:
        raise ValueError("crop box and padding do not describe a square")
    gen = generated
    if gen.shape[:2] != (s, s):  # undo the resize
        gen = np.asarray(Image.fromarray(gen).resize((s, s), Image.Resampling.LANCZOS))
    gen = gen[pt : pt + bh, pl : pl + bw]
    m_full = mask[y0:y1, x0:x1] > 0
    if not m_full.any():
        return out
    # work on the bounding box of the hole plus the margin the ring and the feather need
    margin = max(o.ring_px, int(np.ceil(o.feather_px)) + 2, 1)
    ys, xs = np.nonzero(m_full.any(1))[0], np.nonzero(m_full.any(0))[0]
    sy0, sy1 = max(0, int(ys[0]) - margin), min(bh, int(ys[-1]) + 1 + margin)
    sx0, sx1 = max(0, int(xs[0]) - margin), min(bw, int(xs[-1]) + 1 + margin)
    m = m_full[sy0:sy1, sx0:sx1]
    gen = gen[sy0:sy1, sx0:sx1]
    img = image[y0 + sy0 : y0 + sy1, x0 + sx0 : x0 + sx1]
    ring = _dilate(m, o.ring_px) & ~m if o.ring_px > 0 else np.zeros_like(m)
    method = o.match
    if method == "poisson" and m_full.mean() < o.poisson_above_frac:
        method = "lab_meanstd"
    if method == "none":
        g = gen.astype(np.float32)
    elif method == "poisson":
        g = match_membrane(gen, img, m, ring, o.match_strength)
    elif method == "lab_meanstd":
        g = match_lab_meanstd(gen, img, ring, m, o.match_strength)
    else:
        raise ValueError(f"unknown match method {o.match!r}")
    alpha = feather_alpha(m, o.feather_px)
    blended = alpha[m][:, None] * g[m] + (1 - alpha[m][:, None]) * img[m].astype(np.float32)
    region = out[y0 + sy0 : y0 + sy1, x0 + sx0 : x0 + sx1]
    region[m] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    if fill_alpha is not None:
        fa = fill_alpha[y0 + sy0 : y0 + sy1, x0 + sx0 : x0 + sx1]
        np.maximum(fa, alpha, out=fa)
    return out
