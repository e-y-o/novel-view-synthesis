import time

import numpy as np
import pytest

from nvs.infill.tiling import MIN_SIDE, PlanOptions, plan_crops

H, W = 1536, 2048


def blank(h=H, w=W):
    return np.zeros((h, w), np.uint8)


def covered(mask, plan):
    """Every mask pixel is in at least one crop box."""
    cov = np.zeros(mask.shape, bool)
    for c in plan.crops:
        x0, y0, x1, y1 = c.box
        cov[y0:y1, x0:x1] = True
    return bool(cov[mask > 0].all())


def check_invariants(mask, plan, o=None):
    o = o or PlanOptions()
    h, w = mask.shape
    for c in plan.crops:
        x0, y0, x1, y1 = c.box
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
        assert c.size % o.multiple == 0 and c.size <= o.crop_max
        assert 0 < c.scale <= 1
    assert covered(mask, plan)


def test_empty_and_speck():
    assert plan_crops(blank()).crops == []
    m = blank()
    m[10, 10] = 255  # below min_hole_px
    assert plan_crops(m).crops == []


@pytest.mark.parametrize(
    "sl,crops",
    [
        ((slice(700, 1400), slice(900, 903)), 1),  # sliver
        ((slice(0, H), slice(1900, 1950)), 2),  # band over the full height: two windows
        ((slice(600, 900), slice(800, 1100)), 1),  # blob
        ((slice(0, H), slice(W * 3 // 4, W)), 2),  # right quarter
    ],
)
def test_single_region_shapes_stay_at_full_resolution(sl, crops):
    m = blank()
    m[sl] = 255
    p = plan_crops(m)
    check_invariants(m, p)
    assert len(p.crops) == crops and p.refused is None
    assert all(c.scale == 1.0 for c in p.crops)
    assert p.est_seconds == pytest.approx(7.0 * crops)


def test_small_hole_gets_context():
    m = blank()
    m[700:720, 900:1000] = 255
    c = plan_crops(m).crops[0]
    assert c.size == c.box[2] - c.box[0] >= MIN_SIDE and c.scale == 1.0 and c.pad == (0, 0, 0, 0)


def frame_mask(h, w, strip, contours=True):
    """Like a real disocclusion mask: out-of-frame strips on two borders plus thin contours."""
    m = blank(h, w)
    m[:, w - strip :] = 255
    m[: strip // 3, :] = 255
    if contours:
        for x in range(w // 5, w - strip, w // 5):
            m[h // 4 : h * 3 // 4, x : x + 12] = 255
        m[h // 2 : h // 2 + 12, w // 6 : w * 3 // 4] = 255
    return m


@pytest.mark.parametrize("size,strip", [((1536, 2048), 220), ((3024, 4032), 430), ((5712, 4284), 450)])
def test_frame_shaped_region_is_tiled_not_boxed(size, strip):
    h, w = size
    m = frame_mask(h, w, strip)
    p = plan_crops(m)
    check_invariants(m, p)
    assert p.refused is None and 1 < len(p.crops) <= PlanOptions().max_crops
    # the old planner made one crop of the whole picture (scale 0.5, 0.25, 0.18 here)
    boxed = 1024 / max(h, w)
    assert min(c.scale for c in p.crops) >= min(1.0, 1.9 * boxed)


def test_resolution_is_the_highest_that_fits_the_crop_budget():
    m = frame_mask(1536, 2048, 220)
    assert all(c.scale == 1.0 for c in plan_crops(m).crops)
    tight = plan_crops(m, PlanOptions(max_crops=2))
    check_invariants(m, tight, PlanOptions(max_crops=2))
    assert len(tight.crops) <= 2 and min(c.scale for c in tight.crops) < 1.0
    wide = plan_crops(m, PlanOptions(crop_max=1536))
    assert len(wide.crops) <= len(plan_crops(m).crops)


def test_two_clusters_near_merge_far_split():
    near = blank()
    near[600:640, 800:840] = 255
    near[600:640, 900:940] = 255  # gap 60 px < 96
    assert len(plan_crops(near).crops) == 1
    far = blank()
    far[100:140, 100:140] = 255
    far[1300:1340, 1800:1840] = 255
    p = plan_crops(far)
    assert len(p.crops) == 2 and p.est_seconds == pytest.approx(14.0)
    check_invariants(far, p)


@pytest.mark.parametrize("yx", [(0, 0), (0, W - 40), (H - 40, 0), (H - 40, W - 40), (0, 900), (700, 0)])
def test_borders_and_corners(yx):
    m = blank()
    y, x = yx
    m[y : y + 40, x : x + 40] = 255
    p = plan_crops(m)
    check_invariants(m, p)
    assert p.crops[0].pad == (0, 0, 0, 0)  # the image is larger than the crop: shifted inward, no padding


def test_image_smaller_than_crop_pads():
    m = blank(400, 300)
    m[100:150, 100:150] = 255
    p = plan_crops(m)
    c = p.crops[0]
    assert c.box == (0, 0, 300, 400) and c.size == 512
    assert sum(c.pad[::2]) == 512 - 300 and sum(c.pad[1::2]) == 512 - 400
    check_invariants(m, p)


def test_huge_hole_refused_and_big_hole_tiled():
    m = blank()
    m[:, : int(W * 0.75)] = 255
    assert plan_crops(m).refused == "holes_too_large"
    m = blank()
    m[100:1400, 100:1500] = 255  # about 58 %: planned in several crops, with warnings
    p = plan_crops(m)
    assert p.refused is None and "large_hole" in p.warnings and "large_total" in p.warnings
    check_invariants(m, p)


def test_many_clusters_limited_to_max_crops():
    m = blank(3000, 4000)
    for i in range(4):
        for j in range(5):
            m[200 + i * 700 : 240 + i * 700, 200 + j * 800 : 240 + j * 800] = 255
    p = plan_crops(m)
    assert len(p.crops) <= 6 and covered(m, p)
    assert "many_crops" in p.warnings


def test_order_largest_first_and_deterministic():
    m = blank()
    m[100:120, 100:120] = 255
    m[1000:1300, 1500:1800] = 255
    p = plan_crops(m)
    assert p.crops[0].hole_frac > p.crops[1].hole_frac
    assert plan_crops(m) == p


def test_out_of_frame_warning():
    m = blank()
    m[:, 1900:] = 255
    cls = np.zeros(m.shape, np.uint8)
    cls[:, 1900:] = 3
    assert "out_of_frame" in plan_crops(m, classes=cls).warnings
    assert "out_of_frame" not in plan_crops(m).warnings


def test_est_seconds_monotone():
    est = []
    for n in range(1, 5):
        m = blank(3000, 4000)
        for k in range(n):
            m[100 + k * 700 : 140 + k * 700, 100 + k * 900 : 140 + k * 900] = 255
        est.append(plan_crops(m).est_seconds)
    assert est == sorted(est) and est[0] < est[-1]


def test_fuzz_invariants():
    rng = np.random.default_rng(3)
    for _ in range(200):
        h, w = int(rng.integers(300, 1600)), int(rng.integers(300, 2200))
        m = np.zeros((h, w), np.uint8)
        for _ in range(int(rng.integers(1, 7))):
            y, x = int(rng.integers(0, h)), int(rng.integers(0, w))
            m[y : y + int(rng.integers(5, 80)), x : x + int(rng.integers(5, 80))] = 255
        o = PlanOptions(crop_max=int(rng.choice([1024, 1280, 1536])))
        p = plan_crops(m, o)
        if p.refused:
            continue
        check_invariants(m, p, o)
        assert plan_crops(m, o) == p


def test_performance_24mp():
    m = blank(4000, 6000)
    m[500:540, 500:3000] = 255
    m[2500:3500, 5000:5100] = 255
    t = time.perf_counter()
    p = plan_crops(m)
    ms = (time.perf_counter() - t) * 1e3
    print(f"plan_crops 24 MP: {ms:.1f} ms, {len(p.crops)} crops")
    assert covered(m, p) and ms < 100


def test_settle_leaves_the_overlap_for_the_later_tile_and_clears_everything_in_the_end():
    from nvs.infill.runner import core_box, settle

    m = frame_mask(1536, 2048, 220)
    crops = plan_crops(m).crops
    assert len(crops) > 1
    assert core_box(crops[0], 2048, 1536) != (0, 0, 0, 0)
    work = m.copy()
    left_after_first = None
    for k, c in enumerate(crops):
        settle(work, c, crops[k + 1 :])
        x0, y0, x1, y1 = core_box(c, 2048, 1536)
        assert not work[y0:y1, x0:x1].any()  # a tile's centre is final
        if k == 0:
            left_after_first = int((work[c.box[1] : c.box[3], c.box[0] : c.box[2]] > 0).sum())
    assert not work.any()  # every hole was filled by some tile
    assert left_after_first > 0  # something was handed on to a later tile
    single = work = m.copy()
    settle(single, crops[0], [])  # no later tile: the whole box is final
    x0, y0, x1, y1 = crops[0].box
    assert not single[y0:y1, x0:x1].any()
