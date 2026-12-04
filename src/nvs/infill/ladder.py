"""The out-of-memory ladder and the pre-flight check of the infill worker (M4/T13). Torch-free.

Measured with the depth model resident, SDXL fp16 in ``enable_model_cpu_offload`` mode with VAE tiling, RTX 5070 Ti
16 GiB (``scripts/bench_infill_memory.py``): device peak 11.1 / 11.5 / 11.8 / 12.3 GiB at 1024 / 1280 / 1536 / 1792,
7.2 / 10.4 / 14.4 / 21.0 s per 20-step crop. Without tiling 1536 reaches 15.0 GiB (0.2 GiB headroom), so tiling is
always on. The 92 % VRAM cap is never raised; ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` is set by the
worker before CUDA starts.

Ladder per crop, each rung logged and announced: (1) clean up and retry; (2) low-memory mode (attention slicing) and
retry; (3) one crop size down at a time (1536 -> 1280 -> 1024; the composite handles the scale); (4) is the
scheduler's: it unloads the depth model and runs the job again; (5) ``gpu_oom`` naming the sizes tried.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from nvs.infill.backends.base import InfillOOM
from nvs.infill.tiling import Crop

log = logging.getLogger("nvs.infill.ladder")

CROP_STEPS = (1536, 1280, 1024)  # downscale order
# seconds per 20-step crop, and the free device memory the infill process needs to run one (peak increase + margin)
SECONDS_PER_CROP = {1024: 7.2, 1280: 10.4, 1536: 14.4}
NEED_GIB = {1024: 6.5, 1280: 6.8, 1536: 7.2}
RETRY_NOTE = "retrying with lower memory use"
FREEING_NOTE = "freeing GPU memory"


def seconds_for(size: int, base_1024: float = SECONDS_PER_CROP[1024]) -> float:
    """Estimated seconds for a crop of ``size``, scaled from the measured 1024 time."""
    known = SECONDS_PER_CROP.get(_nearest(size), SECONDS_PER_CROP[1024])
    return base_1024 * known / SECONDS_PER_CROP[1024]


def _nearest(size: int) -> int:
    return min(NEED_GIB, key=lambda s: (s < size, abs(s - size)))


def need_gib(size: int) -> float:
    return NEED_GIB[_nearest(size)]


def preflight(size: int, free_gib: Callable[[], float], reclaim: Callable[[], None]) -> tuple[bool, float]:
    """``(short, free)``: if free memory is below the need for ``size``, reclaim once and look again."""
    free = free_gib()
    if free >= need_gib(size):
        return False, free
    reclaim()
    free = free_gib()
    return free < need_gib(size), free


def downscaled(crop: Crop, size: int) -> Crop:
    """The same crop box run at a smaller model size (``scale`` shrinks; the composite resizes back)."""
    side = (crop.box[2] - crop.box[0]) + crop.pad[0] + crop.pad[2]
    return replace(crop, size=size, scale=size / side)


class Ladder:
    """State shared by the crops of one job: once low-memory mode is on it stays on until the job ends."""

    def __init__(
        self,
        reclaim: Callable[[], None] = lambda: None,
        set_low_memory: Callable[[bool], None] = lambda on: None,
        notify: Callable[[str], None] = lambda note: None,
    ):
        self.reclaim = reclaim
        self.set_low_memory = set_low_memory
        self.notify = notify
        self.low_memory = False
        self.rungs: list[str] = []  # what was done, in order (logs and tests)

    def run(self, attempt: Callable[[Crop], Any], crop: Crop) -> tuple[Any, Crop]:
        """``attempt(crop)``, retried down the rungs on ``InfillOOM``. Returns the result and the crop used."""
        tried = [crop.size]
        ok, value = self._try(attempt, crop)
        if ok:
            return value, crop
        steps: list[tuple[str, Crop]] = [("cleanup", crop), ("low_memory", crop)]
        steps += [(f"size_{s}", downscaled(crop, s)) for s in CROP_STEPS if s < crop.size]
        for name, candidate in steps:
            # everything here runs outside any ``except`` block, so no traceback keeps tensors alive
            self.reclaim()
            if name == "low_memory" and not self.low_memory:
                self.set_low_memory(True)
                self.low_memory = True
            self.rungs.append(name)
            log.warning("out of memory: %s (crop %d px)", name, candidate.size)
            self.notify(RETRY_NOTE)
            if candidate.size not in tried:
                tried.append(candidate.size)
            ok, value = self._try(attempt, candidate)
            if ok:
                return value, candidate
        self.reclaim()
        self.rungs.append("failed")
        sizes = ", ".join(f"{s} px" for s in tried)
        raise InfillOOM(
            f"out of GPU memory even after cleanup, low-memory mode and smaller crops (tried {sizes})"
        )

    @staticmethod
    def _try(attempt: Callable[[Crop], Any], crop: Crop) -> tuple[bool, Any]:
        try:
            return True, attempt(crop)
        except InfillOOM:
            return False, None

    def close(self) -> None:
        if self.low_memory:
            self.set_low_memory(False)
            self.low_memory = False
