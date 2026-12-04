"""Deterministic stub backend (M4/T03): no GPU, no weights. Used by ``nvs serve --stub`` and the e2e tests."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from nvs.infill.backends.base import (
    InfillCancelled,
    InfillError,
    InfillOOM,
    InfillParams,
    LatentPreview,
    StepCallback,
    check_inputs,
)


class StubBackend:
    """Fills the masked region with a low-frequency noise field (seeded) plus a diagonal stripe pattern, so
    generated pixels are visible and reproducible. Also nudges the unmasked pixels by +-3 levels like the real
    model does (M0: SDXL changes pixels outside the mask), so a missing composite shows up in tests."""

    name = "stub"
    revision = "stub-1"

    def __init__(
        self,
        step_delay_s: float = 0.0,
        fail_at: int | None = None,
        oom_at: int | None = None,
        oom_runs: int = 0,
    ):
        self.step_delay_s = step_delay_s
        self.fail_at = fail_at  # step index (0-based) at which run() raises InfillError
        self.oom_at = oom_at  # step index at which run() raises InfillOOM
        self.oom_runs = oom_runs  # the first N run() calls raise InfillOOM (ladder tests)
        self.calls: list[tuple] = []  # (what, value): runs, reclaim and low-memory calls
        self._runs = 0
        self._loaded = False

    def load(self, progress: Callable[[str, float], None] | None = None) -> None:
        if progress:
            progress("load_model", 1.0)
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def reclaim(self) -> None:
        self.calls.append(("reclaim", None))

    def set_low_memory(self, on: bool) -> None:
        self.calls.append(("low_memory", on))

    def is_loaded(self) -> bool:
        return self._loaded

    @staticmethod
    def _fill(params: InfillParams):
        """The deterministic fill field [S, S, 3] in 0..1 and the rng positioned for the jitter."""
        s = params.crop_size
        rng = np.random.default_rng(params.seed if params.seed is not None else 0)
        g = max(2, s // 128)
        low = rng.random((g, g, 3), dtype=np.float32)
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) / s * (g - 1)
        y0, x0 = yy.astype(int), xx.astype(int)
        y1, x1 = np.minimum(y0 + 1, g - 1), np.minimum(x0 + 1, g - 1)
        fy, fx = (yy - y0)[..., None], (xx - x0)[..., None]
        noise_f = (
            low[y0, x0] * (1 - fy) * (1 - fx)
            + low[y0, x1] * (1 - fy) * fx
            + low[y1, x0] * fy * (1 - fx)
            + low[y1, x1] * fy * fx
        )
        stripes = (((np.arange(s)[:, None] + np.arange(s)[None, :]) // 8) % 2)[..., None] * 0.15
        fill = np.clip(0.25 + 0.5 * noise_f + stripes, 0, 1)
        return fill, rng

    def run(
        self,
        crop_rgb: np.ndarray,
        crop_mask: np.ndarray,
        params: InfillParams,
        on_step: StepCallback | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        check_inputs(crop_rgb, crop_mask, params)
        if not self._loaded:
            self.load()
        self._runs += 1
        self.calls.append(("run", params.crop_size))
        if self._runs <= self.oom_runs:
            raise InfillOOM("stub out of memory")
        final, rng = self._fill(params)
        noise = np.random.default_rng(1234).random(final.shape, dtype=np.float32)
        every = params.preview_every
        for step in range(params.steps):
            if cancel is not None and cancel():
                raise InfillCancelled()
            if self.fail_at == step:
                raise InfillError(f"stub failure at step {step}")
            if self.oom_at == step:
                raise InfillOOM("stub out of memory")
            if self.step_delay_s:
                time.sleep(self.step_delay_s)
            if on_step:
                preview = None
                if every and ((step + 1) % every == 0 or step + 1 == params.steps):
                    t = (step + 1) / params.steps  # noise at the start, the final pattern at the end
                    small = ((1 - t) * noise + t * final)[::8, ::8]
                    preview = LatentPreview(np.rint(np.clip(small, 0, 1) * 255).astype(np.uint8))
                on_step(step + 1, params.steps, preview)
        fill = final
        out = crop_rgb.astype(np.float32)
        jitter = rng.integers(-3, 4, out.shape).astype(np.float32)
        out = np.clip(out + jitter, 0, 255)  # drift outside the mask, as the real model does
        m = crop_mask > 0
        out[m] = (fill * 255)[m]
        return np.rint(out).astype(np.uint8)
