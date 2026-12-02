"""Streaming preview (M4/T10): a cheap look at the crop while it is being generated.

Choice (measured in ``scripts/calibrate_latent_preview.py``, table in the PR): **option A**, the 4-channel SDXL latent
mapped to RGB by a fixed 4x3 matrix plus bias, fitted by least squares on 10 samples of model-made content decoded
with the real VAE (leave-one-image-out RMSE 17.0 of 255, i.e. layout and tone, blurry). Cost about 1 ms including
the 384 px JPEG (16 KB), against 550 to 800 ms for the main VAE decode in fp32 (option C, too slow for a step of
about 0.3 s) and a ~10 MB extra download for the tiny VAE (option B, not taken).

Previews are never composited and never stored as results; the final pixels come only from ``nvs.infill.composite``.
This module is torch-free (the matrix is applied by the backend); everything here is unit-tested.
"""

from __future__ import annotations

import base64
import io
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from nvs.infill.tiling import Crop

log = logging.getLogger("nvs.infill.preview")

# rgb (0..255) = latent @ MATRIX[:4] + MATRIX[4]; latents are the scaled SDXL latents seen by the step callback
MATRIX = [
    [50.25838, 53.9146, 59.62474],
    [-40.19889, 12.43085, 10.23456],
    [13.65742, 34.62327, -15.98304],
    [-47.08753, -25.68852, -32.54715],
    [149.1696, 128.17179, 139.58321],
]
PREVIEW_MAX_SIDE = 384
JPEG_QUALITY = 70
MAX_EVENT_BYTES = 60_000
MIN_INTERVAL_S = 0.2  # at most 5 previews per second


def latent_to_rgb(latent: np.ndarray) -> np.ndarray:
    """``latent`` [h, w, 4] float to uint8 [h, w, 3]."""
    m = np.asarray(MATRIX, np.float32)
    rgb = latent.astype(np.float32) @ m[:4] + m[4]
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def preview_region(rgb: np.ndarray, crop: Crop) -> tuple[np.ndarray, list[int]]:
    """The part of a model-space preview (the padded square, any resolution) that lies inside the image, and its
    box ``[x, y, w, h]`` in output pixels (the crop's box). Padding is cropped away."""
    ph, pw = rgb.shape[:2]
    x0, y0, x1, y1 = crop.box
    pl, pt, pr, pb = crop.pad
    s = (x1 - x0) + pl + pr  # side of the padded square in output pixels
    left, top = round(pl / s * pw), round(pt / s * ph)
    right, bottom = pw - round(pr / s * pw), ph - round(pb / s * ph)
    return rgb[top:bottom, left:right], [x0, y0, x1 - x0, y1 - y0]


def encode_preview(rgb: np.ndarray, box: list[int]) -> dict[str, Any]:
    """``{"box": [x, y, w, h], "jpeg_b64": ...}`` with the long side at most 384 px, JPEG quality 70."""
    im = Image.fromarray(rgb)
    scale = PREVIEW_MAX_SIDE / max(im.size)
    if scale < 1:
        im = im.resize(
            (max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.BILINEAR
        )
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=JPEG_QUALITY)
    data = buf.getvalue()
    if len(data) > MAX_EVENT_BYTES:  # a pathological image: drop quality rather than flood the socket
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=40)
        data = buf.getvalue()
    return {"box": box, "jpeg_b64": base64.b64encode(data).decode("ascii")}


class RateLimiter:
    """Allows one event per ``min_interval`` seconds (injectable clock)."""

    def __init__(self, min_interval: float = MIN_INTERVAL_S, clock: Callable[[], float] = time.monotonic):
        self.min_interval = min_interval
        self.clock = clock
        self._last: float | None = None

    def allow(self, force: bool = False) -> bool:
        now = self.clock()
        if force or self._last is None or now - self._last >= self.min_interval:
            self._last = now
            return True
        return False


class LatestSender:
    """One-slot mailbox with a daemon thread: ``put`` never blocks, a newer item replaces an unsent one.

    A slow sink therefore costs previews, never denoising steps."""

    def __init__(self, sink: Callable[[Any], None]):
        self._sink = sink
        self._item: Any = None
        self._cv = threading.Condition()
        self._stop = False
        self.dropped = 0
        self.sent = 0
        self._thread = threading.Thread(target=self._loop, daemon=True, name="preview-sender")
        self._thread.start()

    def put(self, item: Any) -> None:
        with self._cv:
            if self._item is not None:
                self.dropped += 1
            self._item = item
            self._cv.notify()

    def _loop(self) -> None:
        while True:
            with self._cv:
                while self._item is None and not self._stop:
                    self._cv.wait()
                if self._item is None:
                    return
                item, self._item = self._item, None
            try:
                self._sink(item)
                self.sent += 1
            except Exception:  # a failing sink must never break generation
                log.warning("preview sink failed", exc_info=True)

    def close(self, flush: bool = False, timeout: float = 1.0) -> None:
        with self._cv:
            if not flush:
                self._item = None
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout)
