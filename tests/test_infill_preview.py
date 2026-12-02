"""Streaming preview (M4/T10): geometry, size cap, rate limit, backpressure, cancel, backend emission."""

import base64
import io
import threading
import time

import numpy as np
import pytest
from PIL import Image

from nvs.infill.backends.base import InfillCancelled, InfillParams
from nvs.infill.backends.stub import StubBackend
from nvs.infill.composite import CompositeOptions
from nvs.infill.preview import (
    MAX_EVENT_BYTES,
    PREVIEW_MAX_SIDE,
    LatestSender,
    RateLimiter,
    encode_preview,
    latent_to_rgb,
    preview_region,
)
from nvs.infill.runner import run_plan
from nvs.infill.tiling import Crop


def decode(p):
    return np.array(Image.open(io.BytesIO(base64.b64decode(p["jpeg_b64"]))).convert("RGB"))


def test_latent_matrix_maps_to_uint8():
    lat = np.random.default_rng(0).normal(0, 1, (16, 16, 4)).astype(np.float32)
    rgb = latent_to_rgb(lat)
    assert rgb.shape == (16, 16, 3) and rgb.dtype == np.uint8
    assert latent_to_rgb(np.zeros((2, 2, 4), np.float32))[0, 0].tolist() == [149, 128, 140]  # the bias


def test_region_box_for_scaled_and_padded_crops():
    # impulse test: a marker at a known place of the padded square lands at the right place of the box
    s = 512
    rgb = np.zeros((128, 128, 3), np.uint8)  # model-space preview of the padded square (side s in the image)
    crop = Crop(
        box=(0, 0, 300, 400), size=1024, scale=2.0, hole_frac=0.1, pad=(106, 56, 106, 56)
    )  # 300+212 = 512 = 400+112
    assert (300 + 212, 400 + 112) == (s, s)
    rgb[56 // 4 + 10, 106 // 4 + 20] = (
        255  # row 24, col 46: inside the image part (pad is 14 px at 128 px scale)
    )
    region, box = preview_region(rgb, crop)
    assert box == [0, 0, 300, 400]
    assert region.shape[0] == 128 - 2 * round(56 / s * 128) and region.shape[1] == 128 - 2 * round(
        106 / s * 128
    )
    ys, xs = np.nonzero(region[..., 0])
    assert (ys[0], xs[0]) == (24 - round(56 / s * 128), 46 - round(106 / s * 128))
    # no padding: the preview is the box
    c2 = Crop(box=(100, 200, 612, 712), size=512, scale=1.0, hole_frac=0.1, pad=(0, 0, 0, 0))
    region2, box2 = preview_region(np.zeros((64, 64, 3), np.uint8), c2)
    assert region2.shape[:2] == (64, 64) and box2 == [100, 200, 512, 512]


def test_event_size_cap_and_dimensions():
    noisy = np.random.default_rng(1).integers(0, 255, (1024, 1024, 3), dtype=np.uint8)  # worst case for JPEG
    p = encode_preview(noisy, [0, 0, 1024, 1024])
    assert len(p["jpeg_b64"]) <= MAX_EVENT_BYTES * 4 // 3 + 8
    assert max(decode(p).shape[:2]) == PREVIEW_MAX_SIDE
    small = encode_preview(np.zeros((40, 30, 3), np.uint8), [5, 6, 7, 8])
    assert decode(small).shape[:2] == (40, 30) and small["box"] == [5, 6, 7, 8]  # never upscaled


def test_rate_limiter_with_a_fake_clock():
    now = [0.0]
    lim = RateLimiter(0.2, lambda: now[0])
    assert lim.allow()
    for t in (0.05, 0.1, 0.19):
        now[0] = t
        assert not lim.allow()
    now[0] = 0.21
    assert lim.allow()
    now[0] = 0.22
    assert not lim.allow() and lim.allow(force=True)  # the last step always goes through


def test_slow_sink_drops_previews_and_never_blocks_the_caller():
    gate = threading.Event()
    got = []

    def slow(item):
        gate.wait(2)
        got.append(item)

    s = LatestSender(slow)
    t0 = time.perf_counter()
    for i in range(50):
        s.put(i)
    assert time.perf_counter() - t0 < 0.1  # put never waits for the sink
    gate.set()
    s.close(flush=True, timeout=2)
    assert got[-1] == 49 and len(got) < 50 and s.dropped > 0  # only the latest survives


def _crops():
    return [Crop(box=(0, 0, 512, 512), size=512, scale=1.0, hole_frac=0.1, pad=(0, 0, 0, 0))]


def _plan_inputs():
    img = np.random.default_rng(0).integers(0, 255, (512, 512, 3), dtype=np.uint8)
    mask = np.zeros((512, 512), np.uint8)
    mask[100:300, 100:300] = 255
    return img, mask


def test_run_plan_emits_previews_in_order_with_box_and_last_step():
    img, mask = _plan_inputs()
    got = []
    run_plan(
        img, mask, _crops(), StubBackend(), {"steps": 12, "seed": 3, "preview_every": 4}, CompositeOptions(),
        on_preview=got.append, limiter=RateLimiter(0.0),
    )  # fmt: skip
    assert [g["step"] for g in got] == [4, 8, 12]  # every 4 steps and the last
    assert all(g["preview"]["box"] == [0, 0, 512, 512] for g in got)
    # a recognisable progression: the first preview is noise, the last equals the final pattern's low-res look
    first, last = decode(got[0]["preview"]).astype(float), decode(got[-1]["preview"]).astype(float)
    assert first.std() > last.std()  # noise has more high-frequency spread than the smooth final pattern


def test_previews_are_not_composited_into_the_image():
    img, mask = _plan_inputs()
    a, b = img.copy(), img.copy()
    run_plan(
        a,
        mask.copy(),
        _crops(),
        StubBackend(),
        {"steps": 8, "seed": 3, "preview_every": 4},
        CompositeOptions(),
        on_preview=lambda d: None,
    )
    run_plan(
        b,
        mask.copy(),
        _crops(),
        StubBackend(),
        {"steps": 8, "seed": 3, "preview_every": 0},
        CompositeOptions(),
    )
    assert np.array_equal(a, b)  # the same final pixels with and without previews


def test_no_previews_when_off_and_rate_limited_by_default():
    img, mask = _plan_inputs()
    got = []
    run_plan(
        img.copy(),
        mask.copy(),
        _crops(),
        StubBackend(),
        {"steps": 8, "seed": 1, "preview_every": 0},
        CompositeOptions(),
        on_preview=got.append,
    )
    assert got == []
    run_plan(
        img.copy(),
        mask.copy(),
        _crops(),
        StubBackend(),
        {"steps": 20, "seed": 1, "preview_every": 1},
        CompositeOptions(),
        on_preview=got.append,
    )
    assert 1 <= len(got) <= 3  # 20 instant steps fall into one 0.2 s window; the last step is forced


def test_slow_sink_does_not_slow_the_step_loop_and_cancel_is_clean():
    img, mask = _plan_inputs()

    def slow(_):
        time.sleep(0.5)

    t0 = time.perf_counter()
    run_plan(
        img.copy(), mask.copy(), _crops(), StubBackend(), {"steps": 20, "seed": 1, "preview_every": 1}, CompositeOptions(),
        on_preview=slow, limiter=RateLimiter(0.0),
    )  # fmt: skip
    assert time.perf_counter() - t0 < 1.5  # 20 previews x 0.5 s would be 10 s if the loop waited for the sink
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 6

    before = threading.active_count()
    with pytest.raises(InfillCancelled):
        run_plan(
            img.copy(), mask.copy(), _crops(), StubBackend(), {"steps": 20, "seed": 1, "preview_every": 1}, CompositeOptions(),
            on_preview=lambda d: None, cancel=cancel, limiter=RateLimiter(0.0),
        )  # fmt: skip
    time.sleep(0.3)
    assert threading.active_count() <= before  # the sender thread ended with the run


def test_params_validate_preview_every():
    with pytest.raises(ValueError):
        InfillParams(preview_every=-1).validate()
    with pytest.raises(ValueError):
        InfillParams(preview_every=99).validate()
    InfillParams(preview_every=0).validate()
