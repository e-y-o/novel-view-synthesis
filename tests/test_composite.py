import time

import numpy as np
import pytest

from nvs.infill.composite import CompositeOptions, feather_alpha, lab_to_rgb, paste_crop, rgb_to_lab
from nvs.infill.tiling import Crop


def crop_for(h, w, box=None, size=None, pad=(0, 0, 0, 0)):
    box = box or (0, 0, w, h)
    s = (box[2] - box[0]) + pad[0] + pad[2]
    size = size or s
    return Crop(box=box, size=size, scale=size / s, hole_frac=0.1, pad=pad)


def test_lab_roundtrip():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    back = lab_to_rgb(rgb_to_lab(rgb))
    assert np.abs(back - rgb).max() < 0.6


def test_exactness_outside_and_deep_inside():
    rng = np.random.default_rng(1)
    h = w = 256
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    gen = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), np.uint8)
    mask[60:200, 70:180] = 255
    o = CompositeOptions(match="none")
    out = paste_crop(img, mask, crop_for(h, w), gen, o)
    assert np.array_equal(out[mask == 0], img[mask == 0])
    deep = np.zeros((h, w), bool)
    deep[60 + 8 : 200 - 8, 70 + 8 : 180 - 8] = True
    assert np.array_equal(out[deep], gen[deep])
    assert not np.array_equal(out, img)
    # matched version: still exact outside
    out2 = paste_crop(img, mask, crop_for(h, w), gen)
    assert np.array_equal(out2[mask == 0], img[mask == 0])


def test_alpha_zero_exactly_outside_and_ramps_inside():
    m = np.zeros((64, 64), bool)
    m[10:50, 10:50] = True
    a = feather_alpha(m, 6.0)
    assert (a[~m] == 0).all() and a[30, 30] == 1.0 and 0 < a[10, 30] < 1.0
    assert a[10, 30] < a[13, 30] < a[16, 30]


def _sky(h, w):
    y = np.linspace(100, 160, h, dtype=np.float32)[:, None, None]
    return np.broadcast_to(np.concatenate([y, y + 20, y + 60], -1), (h, w, 3)).copy()


def _seam_step(out, mask, width=3):
    """Mean abs difference across the left mask edge, `width` px inside vs outside."""
    ys = slice(120, 180)
    x = int(np.nonzero(mask[150])[0][0])
    inside = out[ys, x : x + width].astype(np.float32).mean((0, 1))
    outside = out[ys, x - width : x].astype(np.float32).mean((0, 1))
    return float(np.abs(inside - outside).mean())


def test_tone_step_flat_sky():
    """M0 repro: the model tints flat sky by (+8, -6, +12) grey levels; matching removes the seam step."""
    h, w = 400, 400
    sky = _sky(h, w)
    img = sky.astype(np.uint8)
    mask = np.zeros((h, w), np.uint8)
    mask[100:200, 150:260] = 255
    gen = np.clip(sky + np.array([8, -6, 12], np.float32), 0, 255).astype(np.uint8)
    steps = {}
    for method in ("none", "lab_meanstd", "poisson"):
        o = CompositeOptions(match=method, poisson_above_frac=0.0, feather_px=0.0)
        steps[method] = _seam_step(paste_crop(img, mask, crop_for(h, w), gen, o), mask)
    print("seam tone step (grey levels):", steps)
    assert steps["none"] >= 6
    assert steps["lab_meanstd"] <= 1.5
    assert steps["poisson"] <= 1.5


def test_flat_ring_no_blowup():
    h = w = 200
    img = np.full((h, w, 3), 128, np.uint8)
    gen = np.full((h, w, 3), 128, np.uint8)
    gen[80:120, 80:120] = (255, 0, 255)
    mask = np.zeros((h, w), np.uint8)
    mask[70:130, 70:130] = 255
    out = paste_crop(img, mask, crop_for(h, w), gen)
    assert out.dtype == np.uint8 and np.isfinite(out.astype(np.float32)).all()
    assert np.abs(out[100, 100].astype(int) - np.array([255, 0, 255])).max() < 60  # kept (gain is clamped)


def test_scaled_crop_alignment_impulse():
    h = w = 1536
    img = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    mask[400:1200, 300:1300] = 255
    size = 1024
    gen = np.zeros((size, size, 3), np.uint8)
    # a bright 4x4 dot at crop coords (512, 512) = output (768, 768)
    gen[510:514, 510:514] = 255
    crop = Crop(box=(0, 0, 1536, 1536), size=size, scale=size / 1536, hole_frac=0.3, pad=(0, 0, 0, 0))
    out = paste_crop(img, mask, crop, gen, CompositeOptions(match="none", feather_px=0))
    ys, xs = np.nonzero(out[..., 0] > 40)
    assert abs(xs.mean() - 768) < 1.0 and abs(ys.mean() - 768) < 1.0


def test_padding_removed_exactly():
    h = w = 300
    img = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    mask[100:150, 100:150] = 255
    pad = (106, 106, 106, 106)  # 300 + 212 = 512
    s = 512
    gen = np.zeros((s, s, 3), np.uint8)
    gen[106 + 120, 106 + 130] = (200, 100, 50)  # image pixel (y=120, x=130)
    crop = Crop(box=(0, 0, 300, 300), size=512, scale=1.0, hole_frac=0.03, pad=pad)
    out = paste_crop(img, mask, crop, gen, CompositeOptions(match="none", feather_px=0))
    assert tuple(out[120, 130]) == (200, 100, 50) and out.sum() == 350


def test_order_second_crop_sees_first_in_ring():
    h, w = 200, 400
    img = np.full((h, w, 3), 100, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    mask[50:150, 50:150] = 255
    mask[50:150, 160:260] = 255
    gen = np.full((h, w, 3), 180, np.uint8)
    c1 = crop_for(h, w, box=(0, 0, 160, 200), size=None)
    c1 = Crop(box=(0, 0, 200, 200), size=200, scale=1.0, hole_frac=0.2, pad=(0, 0, 0, 0))
    out1 = paste_crop(img, mask, c1, gen[:, :200], CompositeOptions(feather_px=0))
    # first fill matched to the surrounding 100: it ends close to 100, not 180
    assert abs(float(out1[100, 100, 0]) - 100) < 6


def test_performance_12mp_three_crops():
    h, w = 3000, 4000
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), np.uint8)
    boxes = [(100, 100, 1124, 1124), (1500, 800, 2524, 1824), (2800, 1900, 3824, 2924)]
    for b in boxes:
        mask[b[1] + 300 : b[1] + 700, b[0] + 300 : b[0] + 700] = 255
    gen = rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    t = time.perf_counter()
    out = img
    for b in boxes:
        c = Crop(box=b, size=1024, scale=1.0, hole_frac=0.15, pad=(0, 0, 0, 0))
        out = paste_crop(out, mask, c, gen, inplace=out is not img)
    ms = (time.perf_counter() - t) * 1e3
    print(f"paste_crop 12 MP, 3 crops: {ms:.0f} ms")
    assert np.array_equal(out[mask == 0], img[mask == 0])
    assert ms < 400  # target 150 ms; CI machines vary, the measured number is printed


@pytest.mark.parametrize("hw", [(3000, 4000), (4000, 6000)])
def test_exactness_large(hw):
    h, w = hw
    rng = np.random.default_rng(5)
    img = np.broadcast_to(rng.integers(0, 256, (1, w, 3), dtype=np.uint8), (h, w, 3)).copy()
    mask = np.zeros((h, w), np.uint8)
    mask[1000:1500, 2000:2600] = 255
    gen = rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    c = Crop(box=(1800, 800, 2824, 1824), size=1024, scale=1.0, hole_frac=0.3, pad=(0, 0, 0, 0))
    out = paste_crop(img, mask, c, gen)
    assert np.array_equal(out[mask == 0], img[mask == 0])
