"""Run the OOM ladder on the real GPU (M4/T13).

    uv run python scripts/ladder_real_check.py [--fraction 0.34]

Out-of-memory is forced with ``set_per_process_memory_fraction`` (a lower cap in this process), which raises a real
CUDA OOM without the Windows shared-memory spill a ballast process could cause. A 1536 crop then walks the rungs;
the script prints them, the size that succeeded (if any) and the VRAM afterwards.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, default=0.34)
    ap.add_argument("--steps", type=int, default=4)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    import torch

    from nvs.infill.backends import make_backend
    from nvs.infill.backends.base import InfillOOM, InfillParams
    from nvs.infill.ladder import Ladder
    from nvs.infill.tiling import Crop

    b = make_backend("sdxl")
    b.load()
    torch.cuda.set_per_process_memory_fraction(a.fraction)
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"cap {a.fraction:.2f} = {a.fraction * total:.1f} GiB of {total:.1f}")
    crop = Crop(box=(0, 0, 1536, 1536), size=1536, scale=1.0, hole_frac=0.1, pad=(0, 0, 0, 0))
    ladder = Ladder(b.reclaim, b.set_low_memory)
    sizes = []

    def attempt(c: Crop):
        sizes.append(c.size)
        img = np.full((c.size, c.size, 3), 128, np.uint8)
        mask = np.zeros((c.size, c.size), np.uint8)
        mask[c.size // 4 : c.size // 2, c.size // 4 : c.size // 2] = 255
        return b.run(img, mask, InfillParams(seed=1, steps=a.steps, crop_size=c.size, preview_every=0))

    try:
        out, used = ladder.run(attempt, crop)
        print(f"succeeded at {used.size} px; output {out.shape}")
    except InfillOOM as e:
        print(f"failed: {e}")
    finally:
        ladder.close()
    print("attempted sizes:", sizes)
    print("rungs:", ladder.rungs)
    print(
        f"allocated after: {torch.cuda.memory_allocated() / 2**30:.2f} GiB, reserved {torch.cuda.memory_reserved() / 2**30:.2f}"
    )


if __name__ == "__main__":
    main()
