"""Contact sheets of the classical background layer (M3 T01 to T03).

    uv run python scripts/bg_contact_sheet.py [IMAGE_DIR] [--out bench/bg_sheets] [--stub] [--limit 5]

For each synthetic scene of ``tests/synth.py`` and each photo in ``IMAGE_DIR`` (depth from the real model through the
depth cache, or the stub with ``--stub``) one PNG row is written: photo | edges | radius | M_fg | d vs d_bg | c_bg
(padded) | c_bg difference. The default output folder is git-ignored. Photos are never copied anywhere else.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))


def _gray(x: torch.Tensor, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    x = x.float().cpu()
    lo = float(x.min()) if lo is None else lo
    hi = float(x.max()) if hi is None else hi
    return ((x - lo) / max(hi - lo, 1e-9)).clamp(0, 1).mul(255).byte().numpy()


def _rgb(a: np.ndarray) -> np.ndarray:
    return np.repeat(a[..., None], 3, axis=-1) if a.ndim == 2 else a


def sheet_row(
    rgb: torch.Tensor, depth: torch.Tensor, sky: torch.Tensor, f_px: float, pivot_z: float
) -> np.ndarray:
    """One row of panels for a preview-sized photo ``rgb`` [3,H,W] float, ``depth`` [H,W], ``sky`` [H,W] bool."""
    from nvs.render import bglayer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    depth, sky, rgb = depth.to(dev), sky.to(dev), rgb.to(dev)
    g = bglayer.background_geometry(depth, sky, f_px, pivot_z)
    photo = (rgb.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
    edges = _rgb(g.edges.cpu().numpy().astype(np.uint8) * 255)
    radius = _rgb(_gray(g.radius, 0, max(float(g.radius.max()), 1.0)))
    over = photo.copy()
    over[g.m_fg.cpu().numpy()] = (0.5 * over[g.m_fg.cpu().numpy()] + 0.5 * np.array([255, 0, 80])).astype(
        np.uint8
    )
    ld = torch.log(depth)
    lo, hi = float(ld.min()), float(ld.max())
    dd = _rgb(_gray(ld, lo, hi))
    dbg = _rgb(_gray(torch.log(g.d_bg), lo, hi))
    panels = [photo, edges, radius, over, np.concatenate([dd, dbg], axis=1)]
    if hasattr(bglayer, "build_background"):
        layer = bglayer.build_background(rgb, depth, sky, f_px, pivot_z)
        panels.append(layer.color_u8())
    h = min(p.shape[0] for p in panels)
    out = []
    for p in panels:
        w = round(p.shape[1] * h / p.shape[0])
        out.append(np.asarray(Image.fromarray(p).resize((w, h), Image.Resampling.BILINEAR)))
    return np.concatenate(out, axis=1)


def _synthetic(name: str, size=(640, 480)):
    import synth

    from nvs.core.camera import make_camera
    from nvs.depth.refine import sky_and_clamp

    W, H = size
    f = 0.9 * max(W, H)
    scene = getattr(synth, f"scene_{name}")()
    color, depth, _ = synth.render(scene, make_camera(torch.eye(3), torch.zeros(3), f, W, H), W, H)
    depth, sky, _ = sky_and_clamp(depth)
    p99 = float(depth[~sky].quantile(0.99)) if (~sky).any() else 5.0
    return color, depth, sky, f, p99 * 0.5


def _photo(path: Path, stub: bool, limit_side: int = 1536):
    from nvs.cache import DepthCache
    from nvs.core.camera import choose_pivot
    from nvs.pipeline import analyze_image
    from nvs.preview.assets import preview_size, resample_color, resample_depth, resample_sky

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if stub:
        from nvs.depth.stub import StubDepthBackend

        backend = StubDepthBackend()
        model = "stub"
    else:
        from nvs.depth.depthpro2 import DepthPro2Backend
        from nvs.licence import ensure_license

        ensure_license(accept=True)

        model = "depthpro2-h"
        backend = DepthPro2Backend(model=model)
        backend.load()
    res = analyze_image(path, backend, DepthCache(), model_name=model, device=device)
    pw, ph, scale = preview_size(res.image.rgb.shape[2], res.image.rgb.shape[1])
    d = resample_depth(res.depth.depth, ph, pw).half().float()
    sky = resample_sky(res.depth.sky_mask, ph, pw)
    rgb = torch.from_numpy(resample_color(res.image.rgb, ph, pw)).permute(2, 0, 1).float() / 255
    return rgb, d, sky, res.depth.f_px * scale, float(choose_pivot(res.depth.depth, res.depth.sky_mask))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image_dir", nargs="?", default=None)
    ap.add_argument("--out", default=str(ROOT / "bench" / "bg_sheets"))
    ap.add_argument("--stub", action="store_true", help="stub depth instead of the real model")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--no-synthetic", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, np.ndarray]] = []
    if not args.no_synthetic:
        for name in ("two_layers", "room", "sky_tree"):
            rows.append((name, sheet_row(*_synthetic(name))))
    if args.image_dir:
        files = sorted(
            p
            for p in Path(args.image_dir).iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"}
        )
        for p in files[: args.limit]:
            rows.append((p.stem, sheet_row(*_photo(p, args.stub))))
    for name, row in rows:
        Image.fromarray(row).save(out / f"{name}.png")
        print(f"wrote {out / (name + '.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
