"""Fill the holes of a render with the classical background layer (M3 T07; the input of the M4 infill stage).

``compose_background_layer`` takes the photo splat (L0, full target resolution) and the background layer (L1,
padded, preview resolution) and returns an opaque image plus the soft hole mask it used:

1. splat L0 and classify holes exactly as ``nvs render`` does (``classify_holes``, specks painted over);
2. splat L1 at preview scale (same focal length: both canvases keep their principal point at the centre, so
   ``splat(..., out_size=...)`` needs no offset logic), fill holes left in it by nearest-valid diffusion, and
   upsample to the target size (bicubic: the content is blurred anyway);
3. shift L1 by the mean colour difference to L0 over a ring just outside the hole mask (avoids visible patch
   edges); the ring is the ``ring_px`` pixels around the binarised mask that are not holes themselves;
4. ``out = L0 * (1 - m) + L1' * m`` with ``m`` the post-processed, dilated, feathered mask (``make_mask``).

The mask is returned as produced (255 = to be filled when written as 8-bit) so a later stage can use the same
``(rgb, mask)`` pair without reading any splat code.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from nvs.core.camera import CameraSpec, make_camera
from nvs.render.holes import HoleMap, classify_holes, fill_specks
from nvs.render.splat import SplatOptions, splat

RING_PX = 6
MIN_RING_PIXELS = 200


@dataclass
class Composite:
    image: torch.Tensor  # [3, H, W] float in [0, 1], no holes
    mask: torch.Tensor  # [H, W] float in [0, 1]: the post-processed hole mask (1 = filled from the layer)
    holes: HoleMap
    l0: torch.Tensor  # [3, H, W] the photo splat (specks filled), holes unpainted (zeros)
    l1: torch.Tensor  # [3, H, W] the colour-matched background at target size
    stats: dict = field(default_factory=dict)


def fill_nearest(image: torch.Tensor, hole: torch.Tensor, max_iter: int = 256) -> torch.Tensor:
    """Fill ``hole`` [H, W] of ``image`` [C, H, W] with the mean of the nearest valid pixels (diffusion)."""
    if not bool(hole.any()):
        return image
    if bool(hole.all()):
        return torch.full_like(image, 0.5)
    valid = (~hole).float()
    out = image * valid
    filled = ~hole
    for i in range(max_iter):
        num = F.avg_pool2d((out * filled.float())[None], 3, 1, 1)[0] * 9
        den = F.avg_pool2d(filled.float()[None, None], 3, 1, 1)[0, 0] * 9
        new = ~filled & (den > 0)
        out = torch.where(new[None], num / den.clamp_min(1e-6), out)
        filled = filled | new
        if i % 8 == 7 and bool(filled.all()):
            break
    if not bool(filled.all()):  # unreachable in practice; never leave holes
        out = torch.where(filled[None], out, out[:, filled].mean(dim=1, keepdim=True).unsqueeze(-1))
    return out


def _dilate(m: torch.Tensor, r: int) -> torch.Tensor:
    return F.max_pool2d(m.float()[None, None], 2 * r + 1, 1, r)[0, 0] > 0.5


def compose_background_layer(
    rgb: torch.Tensor,
    depth: torch.Tensor,
    cam: CameraSpec,
    layer_rgb: torch.Tensor,
    layer_depth: torch.Tensor,
    preview_wh: tuple[int, int],
    f_preview: float,
    *,
    fill_specks_enabled: bool = True,
    colour_match: bool = True,
    ring_px: int = RING_PX,
    f_src: float | None = None,
    f_scale: float = 1.0,
) -> Composite:
    """Composite ``rgb`` [3, H, W] with the layer ``layer_rgb`` [3, Hp, Wp] / ``layer_depth`` [Hp, Wp].

    The layer has the padded preview size and is seen from ``cam``: a camera of the source size whose focal
    length is the target one (``f_src * f_scale``). ``f_preview`` is the source focal length at preview scale.
    """
    dev = rgb.device
    _, H, W = rgb.shape
    pw, ph = preview_wh
    ms: dict[str, float] = {}

    def lap(name: str, t0: float) -> float:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        now = time.perf_counter()
        ms[name] = round((now - t0) * 1000, 1)
        return now

    t0 = time.perf_counter()
    f_src = cam.f_px if f_src is None else f_src  # ``cam.f_px`` is the target focal length (f_src * f_scale)
    res = splat(rgb, depth, cam, options=SplatOptions(extra_channels=True), src_f_px=f_src)
    hm = classify_holes(res, depth, cam, f_src=f_src)
    l0 = fill_specks(res.image, res.hole, hm.speck) if fill_specks_enabled else res.image
    t0 = lap("l0", t0)

    cam_p = make_camera(cam.R, cam.t, f_preview * f_scale, pw, ph)
    res1 = splat(layer_rgb, layer_depth, cam_p, src_f_px=f_preview, out_size=(pw, ph))
    l1 = fill_nearest(res1.image, res1.hole)
    if (pw, ph) != (W, H):
        l1 = F.interpolate(l1[None], size=(H, W), mode="bicubic", align_corners=False)[0].clamp(0, 1)
    t0 = lap("l1", t0)

    m = hm.mask.to(dev)
    shift = torch.zeros(3, 1, 1, device=dev)
    ring_n = 0
    if colour_match:
        binary = m > 0.5
        ring = _dilate(binary, ring_px) & ~binary & ~res.hole
        ring_n = int(ring.sum())
        if ring_n >= MIN_RING_PIXELS:
            shift = (l0[:, ring] - l1[:, ring]).mean(dim=1).view(3, 1, 1)
    l1m = (l1 + shift).clamp(0, 1)
    out = (l0 * (1 - m)[None] + l1m * m[None]).clamp(0, 1)
    lap("composite", t0)
    stats = {
        "ms": ms,
        "ring_pixels": ring_n,
        "colour_shift": [round(float(v), 4) for v in shift.flatten()],
        "l1_holes": float(res1.hole.float().mean()),
    }
    return Composite(image=out, mask=m, holes=hm, l0=l0, l1=l1m, stats=stats)
