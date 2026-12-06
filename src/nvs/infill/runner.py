"""Run a crop plan with a backend and composite every crop (M4/T09): shared by the infill worker and ``nvs generate``.

Pure NumPy plus the backend; no torch import here. ``run_plan`` mutates ``image`` and ``mask`` in place: after a crop
its holes are cleared in ``mask`` (later crops see the filled pixels as context), except the edge zone a later crop
covers better (``settle``).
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
from nvs.infill.ladder import Ladder
from nvs.infill.preview import LatestSender, RateLimiter, encode_preview, preview_region
from nvs.infill.tiling import CONTEXT_FRAC, Crop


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


def core_box(crop: Crop, width: int, height: int) -> tuple[int, int, int, int]:
    """The part of a crop that had context on every side: the box shrunk by ``CONTEXT_FRAC`` of the padded side on
    each edge that is inside the image."""
    x0, y0, x1, y1 = crop.box
    margin = round(CONTEXT_FRAC * ((x1 - x0) + crop.pad[0] + crop.pad[2]))
    return (
        x0 + (margin if x0 > 0 else 0),
        y0 + (margin if y0 > 0 else 0),
        x1 - (margin if x1 < width else 0),
        y1 - (margin if y1 < height else 0),
    )


def settle(mask: np.ndarray, crop: Crop, later: list[Crop]) -> None:
    """Mark the holes of ``crop`` as filled, except those in its edge zone that a later crop's core covers: they stay
    masked, so that crop regenerates them with this one's centre as context (no hard line where two tiles meet)."""
    H, W = mask.shape
    x0, y0, x1, y1 = crop.box
    cx0, cy0, cx1, cy1 = core_box(crop, W, H)
    redo = np.zeros((y1 - y0, x1 - x0), bool)
    for other in later:
        ox0, oy0, ox1, oy1 = core_box(other, W, H)
        ax0, ay0, ax1, ay1 = max(x0, ox0), max(y0, oy0), min(x1, ox1), min(y1, oy1)
        if ax0 < ax1 and ay0 < ay1:
            redo[ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0] = True
    if cx0 < cx1 and cy0 < cy1:
        redo[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] = False
    mask[y0:y1, x0:x1] = np.where(redo, mask[y0:y1, x0:x1], 0)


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
    on_preview: Callable[[dict[str, Any]], None] | None = None,
    limiter: RateLimiter | None = None,
    ladder: Ladder | None = None,
) -> PlanRun:
    """Generate and paste every crop in order. ``on_progress`` gets
    ``{pct, crop, crops, step, steps, eta_s}``; raises ``InfillCancelled`` between crops and steps.

    ``on_preview`` gets the same fields plus ``preview: {box, jpeg_b64}`` for the backend's latent previews, placed at
    the crop's box (scaled crops and padding handled), at most 5 per second. It is called from a sender thread through a
    one-slot mailbox: a slow consumer drops previews and never delays a denoising step. Previews are not composited."""
    run = PlanRun(np.zeros(mask.shape, np.float32))
    n = len(crops)
    limiter = limiter or RateLimiter()
    sender = LatestSender(on_preview) if on_preview is not None else None
    ladder = ladder or Ladder(
        getattr(backend, "reclaim", lambda: None), getattr(backend, "set_low_memory", lambda on: None)
    )
    ok = False
    try:
        for k, crop in enumerate(crops):
            if cancel is not None and cancel():
                raise InfillCancelled
            x0, y0, x1, y1 = crop.box
            if not (mask[y0:y1, x0:x1] > 0).any():
                continue  # an earlier, overlapping crop already filled everything here
            t0 = time.perf_counter()

            def on_step(
                step: int, total: int, preview: Any, k: int = k, t0: float = t0, crop: Crop = crop
            ) -> None:
                if on_progress is None and sender is None:
                    return
                done = run.seconds_per_crop
                avg = sum(done) / len(done) if done else seconds_per_crop
                this = max(avg - (time.perf_counter() - t0), 0.0) if step < total else 0.0
                info = {
                    "pct": 100.0 * (k + step / total) / n,
                    "crop": k + 1,
                    "crops": n,
                    "step": step,
                    "steps": total,
                    "eta_s": round(this + avg * (n - k - 1), 1),
                }
                if on_progress is not None:
                    on_progress(dict(info))  # the callback may modify its copy
                if sender is not None and preview is not None and limiter.allow(force=step == total):
                    region, box = preview_region(preview.rgb, crop)
                    if region.size:
                        sender.put({**info, "preview": encode_preview(region, box)})

            def attempt(c: Crop, on_step=on_step) -> np.ndarray:
                c_rgb, c_mask = cut_crop(image, mask, c)
                params = InfillParams(**{**base_params, "crop_size": c.size})
                return backend.run(c_rgb, c_mask, params, on_step=on_step, cancel=cancel)

            out, used = ladder.run(attempt, crop)
            paste_crop(image, mask, used, out, options, fill_alpha=run.fill_alpha, inplace=True)
            settle(mask, crop, crops[k + 1 :])
            run.seconds_per_crop.append(time.perf_counter() - t0)
            if on_crop_done is not None:
                on_crop_done(image)
        ok = True
    finally:
        ladder.close()
        if sender is not None:
            sender.close(flush=ok)
    return run
