"""End-to-end cost of the streaming preview (M4/T10): 20-step SDXL run with and without previews, and the contact sheet.

uv run python scripts/bench_preview.py [--runs 4] [--every 4] [--sheet data/bench/preview_sheet.png]
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nvs.infill.backends import make_backend
from nvs.infill.backends.base import InfillParams
from nvs.infill.preview import latent_to_rgb  # noqa: F401  (documented dependency of the sheet)


def scene(seed: int, s: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    img = np.stack([xx / s * 180 + 40, yy / s * 160 + 50, (xx + yy) / (2 * s) * 200 + 20], -1)
    for _ in range(8):
        x0, y0 = int(rng.integers(0, s - 300)), int(rng.integers(0, s - 300))
        img[y0 : y0 + int(rng.integers(80, 300)), x0 : x0 + int(rng.integers(80, 300))] = rng.integers(
            20, 235, 3
        )
    mask = np.zeros((s, s), np.uint8)
    mask[300:640, 250:600] = 255
    return np.clip(img, 0, 255).astype(np.uint8), mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--sheet", type=Path, default=Path("data/bench/preview_sheet.png"))
    a = ap.parse_args()
    b = make_backend("sdxl")
    b.load()
    img, mask = scene(5)
    times = {0: [], a.every: []}
    vram = {}
    frames = []
    for rep in range(a.runs + 1):  # the first pair is a warm-up
        for every in (0, a.every):
            torch.cuda.reset_peak_memory_stats()
            got = []
            t0 = time.perf_counter()
            b.run(
                img,
                mask,
                InfillParams(seed=2, steps=20, preview_every=every),
                on_step=lambda s, n, p, g=got: g.append((s, p)),
            )
            dt = time.perf_counter() - t0
            if rep:
                times[every].append(dt)
                vram[every] = torch.cuda.max_memory_allocated() / 2**20
            if every and rep == a.runs:
                frames = [(s, p.rgb) for s, p in got if p is not None]
    base, prev = statistics.median(times[0]), statistics.median(times[a.every])
    fmt = lambda xs: [f"{t:.2f}" for t in xs]  # noqa: E731
    print(f"no preview {base:.2f}s {fmt(times[0])}; every {a.every}: {prev:.2f}s {fmt(times[a.every])}")
    print(f"slowdown {100 * (prev / base - 1):+.1f} %; peak VRAM {vram[0]:.0f} vs {vram[a.every]:.0f} MiB")
    out = b.run(img, mask, InfillParams(seed=2, steps=20, preview_every=0))
    tiles = [np.asarray(Image.fromarray(r).resize((256, 256), Image.Resampling.BILINEAR)) for _, r in frames]
    tiles.append(np.asarray(Image.fromarray(out).resize((256, 256), Image.Resampling.BILINEAR)))
    a.sheet.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(tiles, 1)).save(a.sheet)
    print("steps shown:", [s for s, _ in frames], "+ final; sheet:", a.sheet)


if __name__ == "__main__":
    main()
