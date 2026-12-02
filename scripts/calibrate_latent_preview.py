"""Calibrate the SDXL latent -> RGB preview matrix (M4/T10, option A) and measure the options.

    uv run python scripts/calibrate_latent_preview.py [--samples 10] [--out data/bench/latent_preview.json]

Generates content with the inpainting pipeline on synthetic inputs (a large masked region, so most of the latent is
model-made), decodes the final latents with the real VAE (fp32), and fits ``rgb = latent @ A + b`` by least squares on
the latents at 1/8 resolution against the decoded image averaged to the same grid. The fit is evaluated on held-out
samples (leave-one-out over images). It also times option A (matrix), and option C (the main VAE decode) at 1024.
Prints the matrix as Python source for ``nvs/infill/preview.py``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def synthetic(seed: int, s: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    hue = rng.random(3)
    img = np.stack(
        [xx / s * 200 * hue[0] + 30, yy / s * 180 * hue[1] + 40, (xx + yy) / (2 * s) * 220 * hue[2] + 20], -1
    )
    for _ in range(10):
        x0, y0 = int(rng.integers(0, s - 300)), int(rng.integers(0, s - 300))
        img[y0 : y0 + int(rng.integers(80, 300)), x0 : x0 + int(rng.integers(80, 300))] = rng.integers(
            20, 235, 3
        )
    mask = np.zeros((s, s), np.uint8)
    x0, y0 = int(rng.integers(50, 300)), int(rng.integers(50, 300))
    mask[y0 : y0 + int(rng.integers(500, 700)), x0 : x0 + int(rng.integers(500, 700))] = 255
    return np.clip(img, 0, 255).astype(np.uint8), mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("data/bench/latent_preview.json"))
    a = ap.parse_args()

    from nvs.infill.backends.sdxl import SdxlBackend

    b = SdxlBackend()
    b.load()
    pipe = b._pipe
    import copy

    vae = (
        copy.deepcopy(pipe.vae).float().to("cuda")
    )  # an fp32 copy to decode with; the pipeline keeps its own
    xs, ys = [], []
    t_vae = []
    for i in range(a.samples):
        img, mask = synthetic(100 + i)
        gen = torch.Generator("cpu").manual_seed(i)
        lat = pipe(
            prompt="photo, consistent with the surrounding scene",
            image=Image.fromarray(img),
            mask_image=Image.fromarray(mask),
            height=1024,
            width=1024,
            num_inference_steps=20,
            strength=0.9999,
            generator=gen,
            padding_mask_crop=None,
            output_type="latent",
        ).images  # [1, 4, 128, 128], scaled latents
        with torch.no_grad():
            t0 = time.perf_counter()
            dec = vae.decode(lat.to("cuda", torch.float32) / vae.config.scaling_factor).sample
            torch.cuda.synchronize()
            t_vae.append(time.perf_counter() - t0)
        rgb = (dec.clamp(-1, 1) + 1) * 127.5  # [1, 3, 1024, 1024] in 0..255
        small = F.avg_pool2d(rgb, 8)[0]  # [3, 128, 128]
        xs.append(lat[0].float().cpu().permute(1, 2, 0).reshape(-1, 4).numpy())
        ys.append(small.cpu().permute(1, 2, 0).reshape(-1, 3).numpy())
        print(f"sample {i}: latent range {lat.min():.2f}..{lat.max():.2f}", flush=True)
    X = np.concatenate([np.concatenate([x, np.ones((len(x), 1), np.float32)], 1) for x in xs])
    Y = np.concatenate(ys)
    A, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = X @ A - Y
    rmse = float(np.sqrt((resid**2).mean()))
    # leave-one-image-out
    loo = []
    n = len(xs)
    for k in range(n):
        tr = [j for j in range(n) if j != k]
        Xt = np.concatenate([np.concatenate([xs[j], np.ones((len(xs[j]), 1), np.float32)], 1) for j in tr])
        Yt = np.concatenate([ys[j] for j in tr])
        At, *_ = np.linalg.lstsq(Xt, Yt, rcond=None)
        Xk = np.concatenate([xs[k], np.ones((len(xs[k]), 1), np.float32)], 1)
        loo.append(float(np.sqrt(((Xk @ At - ys[k]) ** 2).mean())))
    # option A timing: the matrix on the GPU at 128x128, upsample to 384, JPEG q70
    lat = torch.from_numpy(xs[0]).to("cuda").reshape(128, 128, 4)
    M = torch.from_numpy(A.astype(np.float32)).to("cuda")
    import io

    ta = []
    for _ in range(20):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rgb = (lat @ M[:4] + M[4]).clamp(0, 255).permute(2, 0, 1)[None]
        up = (
            F.interpolate(rgb, size=(384, 384), mode="bilinear", align_corners=False)[0]
            .round()
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        buf = io.BytesIO()
        Image.fromarray(up).save(buf, "JPEG", quality=70)
        ta.append(time.perf_counter() - t0)
    result = {
        "matrix": A.tolist(),
        "rmse_all": rmse,
        "rmse_leave_one_out": loo,
        "rmse_loo_mean": float(np.mean(loo)),
        "vae_decode_ms_fp32_1024": [round(t * 1e3, 1) for t in t_vae],
        "option_a_ms_incl_jpeg": round(1e3 * float(np.median(ta)), 2),
        "jpeg_bytes_384": len(buf.getvalue()),
        "samples": a.samples,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "matrix"}, indent=1))
    print("MATRIX =", np.round(A, 5).tolist())


if __name__ == "__main__":
    main()
