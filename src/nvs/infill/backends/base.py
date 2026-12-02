"""Infill backend interface (M4/T03): one square crop in, one raw crop out. Torch-free."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

GENERIC_PROMPT = "photo, consistent with the surrounding scene"


class InfillError(RuntimeError):
    """The backend failed; ``code`` is the API code (``infill_failed``)."""

    code = "infill_failed"


class InfillCancelled(Exception):
    """Raised from ``run`` when ``cancel()`` returned True between steps."""


class InfillOOM(InfillError):
    """Out of GPU memory, raised after the backend cleaned up (the retry ladder lives in T13)."""

    code = "gpu_oom"


@dataclass(frozen=True)
class InfillParams:
    prompt: str = ""  # empty = the generic prompt; user prompts are passed verbatim
    seed: int | None = None
    steps: int = 20
    strength: float = 0.9999
    guidance: float = 7.5
    crop_size: int = 1024  # square, multiple of 64
    preview_every: int = 4  # a LatentPreview every N steps and at the last one; 0 = none

    def validate(self) -> None:
        if not 1 <= self.steps <= 100:
            raise ValueError(f"steps must be in [1, 100], got {self.steps}")
        if not 0.0 < self.strength <= 1.0:
            raise ValueError(f"strength must be in (0, 1], got {self.strength}")
        if not 1.0 <= self.guidance <= 20.0:
            raise ValueError(f"guidance must be in [1, 20], got {self.guidance}")
        if self.crop_size < 64 or self.crop_size % 64:
            raise ValueError(f"crop_size must be a positive multiple of 64, got {self.crop_size}")
        if self.seed is not None and not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        if not 0 <= self.preview_every <= 50:
            raise ValueError(f"preview_every must be in [0, 50], got {self.preview_every}")
        if len(self.prompt) > 200:
            raise ValueError("prompt is limited to 200 characters")

    @property
    def effective_prompt(self) -> str:
        return self.prompt.strip() or GENERIC_PROMPT


@dataclass(frozen=True)
class LatentPreview:
    """Decoded preview of the crop in progress (filled by T10); ``rgb`` uint8 [h, w, 3]."""

    rgb: np.ndarray


StepCallback = Callable[[int, int, "LatentPreview | None"], None]


def check_inputs(crop_rgb: np.ndarray, crop_mask: np.ndarray, params: InfillParams) -> None:
    params.validate()
    s = params.crop_size
    if crop_rgb.shape != (s, s, 3) or crop_rgb.dtype != np.uint8:
        raise ValueError(f"crop_rgb must be uint8 [{s}, {s}, 3], got {crop_rgb.dtype} {crop_rgb.shape}")
    if crop_mask.shape != (s, s) or crop_mask.dtype != np.uint8:
        raise ValueError(f"crop_mask must be uint8 [{s}, {s}], got {crop_mask.dtype} {crop_mask.shape}")


class InfillBackend(Protocol):
    name: str
    revision: str

    def load(self, progress: Callable[[str, float], None] | None = None) -> None: ...

    def unload(self) -> None: ...

    def is_loaded(self) -> bool: ...

    def run(
        self,
        crop_rgb: np.ndarray,
        crop_mask: np.ndarray,
        params: InfillParams,
        on_step: StepCallback | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        """Raw model output, uint8 [S, S, 3]. Pixels outside the mask are NOT guaranteed to equal the input:
        the caller composites (``nvs.infill.composite``)."""
        ...
