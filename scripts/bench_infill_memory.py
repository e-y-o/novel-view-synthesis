"""Crop-size limits of SDXL inpaint in ``enable_model_cpu_offload`` mode with the depth model resident (M4/T13).

    uv run python scripts/bench_infill_memory.py [--sizes 1024 1280 1536 1792] [--steps 20] [--no-depth]

A helper process loads Depth Pro 2 and holds it (the production state: depth stays resident). For every crop size and
VAE tiling off/on it records: seconds, peak allocated and reserved (this process), peak device memory (``nvidia-smi``
sampled every 50 ms) and the headroom to 15.25 GiB. It stops before sizes that would not fit: Windows may spill into
shared memory instead of failing, which can freeze the machine, so a size is skipped when the previous peak was above
``STOP_ABOVE_GIB``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

LIMIT_GIB = 15.25  # 92 % of 16 GiB plus the other process' context
STOP_ABOVE_GIB = 14.0
ROOT = Path(__file__).resolve().parents[1]

HOLD = """
import sys, torch
from nvs.depth.depthpro2 import DepthPro2Backend
b = DepthPro2Backend(model="depthpro2-h", precision="bf16", max_mp=4.0, vram_fraction=0.92); b.load()
rgb = torch.rand(3, 1536, 2048, device="cuda")
b.infer(rgb, 1500.0)   # allocates the working memory once, as in a real server
del rgb; torch.cuda.empty_cache()
print("ready %.2f" % (torch.cuda.memory_reserved() / 2**30), flush=True)
sys.stdin.read()
"""


def device_used_gib() -> float:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return float(out.split("\n")[0]) / 1024


class Sampler:
    def __init__(self):
        self.peak = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, device_used_gib())
            time.sleep(0.05)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *e):
        self._stop.set()
        self._t.join()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1024, 1280, 1536, 1792])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--tiling", choices=["both", "on", "off"], default="both")
    ap.add_argument("--warmup", action="store_true", help="one 1024 run first (not recorded)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "bench" / "infill-memory.json")
    a = ap.parse_args()

    import torch

    from nvs.infill.backends import make_backend
    from nvs.infill.backends.base import InfillParams

    rows = []
    before = device_used_gib()
    holder = None
    depth_reserved = 0.0
    if not a.no_depth:
        holder = subprocess.Popen(
            [sys.executable, "-c", HOLD], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT
        )
        line = holder.stdout.readline()
        depth_reserved = float(line.split()[1])
        print(
            f"depth process resident: {line.strip()} (device used {device_used_gib():.2f} GiB, was {before:.2f})",
            flush=True,
        )
    try:
        b = make_backend("sdxl")
        b.load()
        stop = False
        if a.warmup:
            z = np.zeros((1024, 1024, 3), np.uint8)
            mk = np.full((1024, 1024), 255, np.uint8)
            b.run(z, mk, InfillParams(seed=1, steps=4, preview_every=0))
        for size in a.sizes:
            if stop:
                rows.append({"size": size, "skipped": f"previous peak above {STOP_ABOVE_GIB} GiB"})
                continue
            rng = np.random.default_rng(size)
            img = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
            mask = np.zeros((size, size), np.uint8)
            mask[size // 4 : size // 2, size // 4 : 3 * size // 4] = 255
            for tiling in {"both": (False, True), "on": (True,), "off": (False,)}[a.tiling]:
                b._pipe.vae.enable_tiling() if tiling else b._pipe.vae.disable_tiling()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                with Sampler() as s:
                    t0 = time.perf_counter()
                    try:
                        b.run(img, mask, InfillParams(seed=1, steps=a.steps, crop_size=size, preview_every=0))
                        err = None
                    except Exception as e:
                        err = type(e).__name__
                    dt = time.perf_counter() - t0
                row = {
                    "size": size,
                    "vae_tiling": tiling,
                    "seconds": round(dt, 2),
                    "alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    "reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                    "device_peak_gib": round(s.peak, 2),
                    "headroom_gib": round(LIMIT_GIB - s.peak, 2),
                    "error": err,
                }
                rows.append(row)
                print(row, flush=True)
                if err or s.peak > STOP_ABOVE_GIB:
                    stop = True
        b.unload()
    finally:
        if holder is not None:
            holder.stdin.close()
            holder.wait(30)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps({"depth_reserved_gib": depth_reserved, "idle_gib": before, "rows": rows}, indent=1),
        encoding="utf-8",
    )
    print("wrote", a.out)


if __name__ == "__main__":
    main()
