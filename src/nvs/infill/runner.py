"""Run a crop plan with a backend and composite every crop (M4/T09): shared by the infill worker and ``nvs generate``.

Pure NumPy plus the backend; no torch import here. ``run_plan`` mutates ``image`` and ``mask`` in place: after a crop
its box is cleared in ``mask`` (later, overlapping crops see the filled pixels as context).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from nvs.infill.backends.base import InfillBackend, InfillCancelled, InfillParams
from nvs.infill.composite import CompositeOptions, paste_crop
from nvs.infill.tiling import Crop


def cut_crop(image: np.ndarray, mask: np.ndarray, crop: Crop) -> tuple[np.ndarray, np.ndarray]:
    """The crop the model sees: box + reflect padding, resized to ``crop.size`` (T04 semantics)."""
    x0, y0, x1, y1 = crop.box
    pl, pt, pr, pb = crop.pad
    img = image[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1]
    if any((pl, pt, pr, pb)):
        img = np.pad(img, ((pt, pb), (pl, pr), (0, 0)), mode="reflect")
        m = np.pad(m, ((pt, pb), (pl, pr)), mode="constant")  # padding is never filled
    if img.shape[0] != crop.size or img.shape[1] != crop.size:
        img = np.asarray(Image.fromarray(img).resize((crop.size, crop.size), Image.Resampling.LANCZOS))
        # any covered pixel of a block stays masked, so thin bands survive the downscale
        m = np.asarray(Image.fromarray(m).resize((crop.size, crop.size), Image.Resampling.BOX))
        m = np.where(m > 0, 255, 0).astype(np.uint8)
    return np.ascontiguousarray(img), np.ascontiguousarray(m)


@dataclass
class PlanRun:
    fill_alpha: np.ndarray
    seconds_per_crop: list[float] = field(default_factory=list)


def run_plan(
    image: np.ndarray,
    mask: np.ndarray,
    crops: list[Crop],
    backend: InfillBackend,
    base_params: dict[str, Any],
    options: CompositeOptions,
    seconds_per_crop: float = 7.0,
    *,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    on_crop_done: Callable[[np.ndarray], None] | None = None,
) -> PlanRun:
    """Generate and paste every crop in order. ``on_progress`` gets
    ``{pct, crop, crops, step, steps, eta_s}``; raises ``InfillCancelled`` between crops and steps."""
    run = PlanRun(np.zeros(mask.shape, np.float32))
    n = len(crops)
    for k, crop in enumerate(crops):
        if cancel is not None and cancel():
            raise InfillCancelled
        x0, y0, x1, y1 = crop.box
        if not (mask[y0:y1, x0:x1] > 0).any():
            continue  # an earlier, overlapping crop already filled everything here
        c_rgb, c_mask = cut_crop(image, mask, crop)
        params = InfillParams(**{**base_params, "crop_size": crop.size})
        t0 = time.perf_counter()

        def on_step(step: int, total: int, preview: Any, k: int = k, t0: float = t0) -> None:
            if on_progress is None:
                return
            done = run.seconds_per_crop
            avg = sum(done) / len(done) if done else seconds_per_crop
            this = max(avg - (time.perf_counter() - t0), 0.0) if step < total else 0.0
            on_progress(
                {
                    "pct": 100.0 * (k + step / total) / n,
                    "crop": k + 1,
                    "crops": n,
                    "step": step,
                    "steps": total,
                    "eta_s": round(this + avg * (n - k - 1), 1),
                }
            )

        out = backend.run(c_rgb, c_mask, params, on_step=on_step, cancel=cancel)
        paste_crop(image, mask, crop, out, options, fill_alpha=run.fill_alpha, inplace=True)
        mask[y0:y1, x0:x1] = 0
        run.seconds_per_crop.append(time.perf_counter() - t0)
        if on_crop_done is not None:
            on_crop_done(image)
    return run
