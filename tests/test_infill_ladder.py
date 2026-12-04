"""Out-of-memory ladder and pre-flight (M4/T13), all with fakes: no GPU needed."""

import sys

import numpy as np
import pytest

from nvs.infill.backends.base import InfillOOM
from nvs.infill.backends.stub import StubBackend
from nvs.infill.composite import CompositeOptions
from nvs.infill.ladder import (
    NEED_GIB,
    RETRY_NOTE,
    Ladder,
    downscaled,
    need_gib,
    preflight,
    seconds_for,
)
from nvs.infill.runner import run_plan
from nvs.infill.tiling import Crop

CROP = Crop(box=(0, 0, 1536, 1536), size=1536, scale=1.0, hole_frac=0.1, pad=(0, 0, 0, 0))


class Spy:
    def __init__(self):
        self.calls = []
        self.inside_except = []

    def reclaim(self):
        self.calls.append("reclaim")
        self.inside_except.append(sys.exc_info()[0] is not None)  # a traceback would keep tensors alive

    def low(self, on):
        self.calls.append(f"low={on}")

    def note(self, text):
        self.calls.append(f"note:{text}")


def ladder_with(spy):
    return Ladder(spy.reclaim, spy.low, spy.note)


def failing(n):
    state = {"n": 0, "sizes": []}

    def attempt(crop):
        state["sizes"].append(crop.size)
        state["n"] += 1
        if state["n"] <= n:
            raise InfillOOM("boom")
        return f"ok@{crop.size}"

    return attempt, state


def test_success_first_try_touches_nothing():
    spy = Spy()
    attempt, state = failing(0)
    out, used = ladder_with(spy).run(attempt, CROP)
    assert out == "ok@1536" and used is CROP and spy.calls == [] and state["sizes"] == [1536]


@pytest.mark.parametrize(
    "fails,sizes,rungs",
    [
        (1, [1536, 1536], ["cleanup"]),
        (2, [1536, 1536, 1536], ["cleanup", "low_memory"]),
        (3, [1536, 1536, 1536, 1280], ["cleanup", "low_memory", "size_1280"]),
        (4, [1536, 1536, 1536, 1280, 1024], ["cleanup", "low_memory", "size_1280", "size_1024"]),
    ],
)
def test_rungs_in_order_and_stop_at_the_first_success(fails, sizes, rungs):
    spy = Spy()
    ladder = ladder_with(spy)
    attempt, state = failing(fails)
    out, used = ladder.run(attempt, CROP)
    assert state["sizes"] == sizes and ladder.rungs == rungs and out == f"ok@{used.size}"
    assert spy.calls.count("reclaim") == fails  # cleanup before every retry
    assert not any(spy.inside_except)
    assert (f"note:{RETRY_NOTE}") in spy.calls
    assert ("low=True" in spy.calls) == (fails >= 2)


def test_final_failure_names_the_sizes_and_cleans_up():
    spy = Spy()
    ladder = ladder_with(spy)
    attempt, state = failing(99)
    with pytest.raises(InfillOOM) as e:
        ladder.run(attempt, CROP)
    assert "1536 px, 1280 px, 1024 px" in str(e.value) and e.value.code == "gpu_oom"
    assert ladder.rungs[-1] == "failed" and spy.calls[-1] == "reclaim" and not any(spy.inside_except)
    ladder.close()
    assert spy.calls[-1] == "low=False"  # low-memory mode does not leak into the next job


def test_low_memory_stays_on_for_later_crops_and_a_1024_crop_has_no_smaller_size():
    spy = Spy()
    ladder = ladder_with(spy)
    attempt, _ = failing(2)
    ladder.run(attempt, CROP)
    attempt2, state2 = failing(2)
    ladder.run(attempt2, downscaled(CROP, 1024))
    assert spy.calls.count("low=True") == 1  # already on
    attempt3, state3 = failing(99)
    with pytest.raises(InfillOOM):
        ladder.run(attempt3, downscaled(CROP, 1024))
    assert state3["sizes"] == [1024, 1024, 1024]


def test_downscaled_crop_keeps_the_box_and_shrinks_scale():
    c = downscaled(CROP, 1024)
    assert c.box == CROP.box and c.size == 1024 and c.scale == pytest.approx(1024 / 1536)
    padded = Crop(box=(0, 0, 400, 300), size=512, scale=1.0, hole_frac=0.1, pad=(56, 106, 56, 106))
    assert downscaled(padded, 256).scale == pytest.approx(256 / 512)


def test_preflight_uses_free_memory_and_reclaims_once():
    frees = iter([3.0, 9.0])
    spy = Spy()
    assert preflight(1024, lambda: next(frees), spy.reclaim) == (False, 9.0)
    assert spy.calls == ["reclaim"]
    spy = Spy()
    assert preflight(1536, lambda: 20.0, spy.reclaim) == (False, 20.0) and spy.calls == []
    short, free = preflight(1536, lambda: 2.0, Spy().reclaim)
    assert short and free == 2.0
    assert need_gib(1024) == NEED_GIB[1024] and need_gib(1536) == NEED_GIB[1536]
    assert need_gib(1792) >= NEED_GIB[1536] and need_gib(512) == NEED_GIB[1024]


def test_seconds_by_size():
    assert seconds_for(1024) == pytest.approx(7.2)
    assert seconds_for(1536) == pytest.approx(14.4)
    assert seconds_for(1280, base_1024=10.0) == pytest.approx(10.0 * 10.4 / 7.2)


def test_run_plan_recovers_on_the_stub_and_leaves_low_memory_off():
    img = np.random.default_rng(0).integers(0, 255, (1536, 1536, 3), dtype=np.uint8)
    mask = np.zeros((1536, 1536), np.uint8)
    mask[400:900, 400:900] = 255
    b = StubBackend(oom_runs=3)
    work = img.copy()
    run_plan(work, mask.copy(), [CROP], b, {"steps": 2, "seed": 1, "preview_every": 0}, CompositeOptions())
    runs = [v for what, v in b.calls if what == "run"]
    assert runs == [1536, 1536, 1536, 1280]
    assert [v for what, v in b.calls if what == "low_memory"] == [True, False]
    assert np.array_equal(work[mask == 0], img[mask == 0]) and not np.array_equal(work, img)
    with pytest.raises(InfillOOM):
        run_plan(img.copy(), mask.copy(), [CROP], StubBackend(oom_runs=99), {"steps": 2}, CompositeOptions())
