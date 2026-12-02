"""Draw the crop plan (M4/T04) over a hole mask: ``python scripts/plan_crops.py mask.png [photo.png] -o out.png``.

``mask.png`` is any image whose non-zero pixels are holes (for example the ``<job>.mask.png`` result). Without
arguments a synthetic demo (thin bands, blob, two clusters, border) is written to ``plan_demo_*.png``.
"""

from __future__ import annotations

import argparse

import numpy as np
from PIL import Image, ImageDraw

from nvs.infill.tiling import PlanOptions, plan_crops


def draw(mask: np.ndarray, photo: np.ndarray | None, options: PlanOptions) -> tuple[Image.Image, str]:
    plan = plan_crops(mask, options)
    base = photo if photo is not None else np.full((*mask.shape, 3), 40, np.uint8)
    img = base.copy()
    img[mask > 0] = (img[mask > 0] * 0.4 + np.array([255, 0, 255]) * 0.6).astype(np.uint8)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for i, c in enumerate(plan.crops):
        d.rectangle(c.box, outline=(255, 220, 0), width=max(3, mask.shape[1] // 500))
        d.text(
            (c.box[0] + 8, c.box[1] + 8),
            f"{i + 1}: {c.size}px x{c.scale:.2f} {100 * c.hole_frac:.0f}%",
            fill=(255, 220, 0),
        )
    return (
        im,
        f"{len(plan.crops)} crops, {plan.est_seconds:.0f} s, warnings={plan.warnings}, refused={plan.refused}",
    )


def demo() -> dict[str, np.ndarray]:
    h, w = 1536, 2048
    out = {}
    m = np.zeros((h, w), np.uint8)
    m[300:1300, 700:706] = 255
    m[300:1300, 1500:1510] = 255
    out["bands"] = m
    m = np.zeros((h, w), np.uint8)
    yy, xx = np.mgrid[:h, :w]
    m[((yy - 700) ** 2 + (xx - 1000) ** 2) < 220**2] = 255
    out["blob"] = m
    m = np.zeros((h, w), np.uint8)
    m[100:160, 100:260] = 255
    m[1200:1400, 1700:1760] = 255
    out["two"] = m
    m = np.zeros((h, w), np.uint8)
    m[:, w - 90 :] = 255
    m[0:60, :] = 255
    out["border"] = m
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mask", nargs="?")
    ap.add_argument("photo", nargs="?")
    ap.add_argument("-o", "--out", default="plan.png")
    ap.add_argument("--crop-max", type=int, default=1024)
    a = ap.parse_args()
    opt = PlanOptions(crop_max=a.crop_max)
    if a.mask:
        mask = np.array(Image.open(a.mask).convert("L"))
        photo = np.array(Image.open(a.photo).convert("RGB")) if a.photo else None
        im, info = draw(mask, photo, opt)
        im.save(a.out)
        print(a.out, info)
        return
    for name, m in demo().items():
        im, info = draw(m, None, opt)
        im.save(f"plan_demo_{name}.png")
        print(name, info)


if __name__ == "__main__":
    main()
