import os
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from nvs.infill.backends import (
    GENERIC_PROMPT,
    InfillCancelled,
    InfillError,
    InfillOOM,
    InfillParams,
    make_backend,
)
from nvs.infill.backends.stub import StubBackend


def crop(s=256):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (s, s, 3), dtype=np.uint8)
    mask = np.zeros((s, s), np.uint8)
    mask[80:160, 90:200] = 255
    return rgb, mask


P = InfillParams(seed=5, steps=6, crop_size=256)


def test_backends_import_is_light():
    code = (
        "import sys, nvs.infill.backends as b; b.make_backend('stub');"
        "print([n for n in ('torch','diffusers','transformers') if n in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_stub_determinism_and_fill():
    rgb, mask = crop()
    a = StubBackend().run(rgb, mask, P)
    b = StubBackend().run(rgb, mask, P)
    c = StubBackend().run(rgb, mask, InfillParams(seed=6, steps=6, crop_size=256))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    m = mask > 0
    assert a.dtype == np.uint8 and a.shape == rgb.shape
    assert np.abs(a[m].astype(int) - rgb[m].astype(int)).mean() > 20  # filled
    # raw output drifts outside the mask (M0 finding): the composite must never be skipped
    drift = np.abs(a[~m].astype(int) - rgb[~m].astype(int)).mean()
    assert 0 < drift <= 3


def test_stub_steps_monotonic_and_cancel():
    rgb, mask = crop()
    seen = []
    StubBackend().run(rgb, mask, P, on_step=lambda i, n, p: seen.append((i, n, p)))
    assert [s[0] for s in seen] == list(range(1, 7)) and {s[1] for s in seen} == {6}
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 3

    got = []
    with pytest.raises(InfillCancelled):
        StubBackend().run(rgb, mask, P, on_step=lambda i, n, p: got.append(i), cancel=cancel)
    assert got == [1, 2, 3]  # cancelled before step 4


def test_stub_error_injection():
    rgb, mask = crop()
    with pytest.raises(InfillError):
        StubBackend(fail_at=2).run(rgb, mask, P)
    with pytest.raises(InfillOOM) as e:
        StubBackend(oom_at=0).run(rgb, mask, P)
    assert e.value.code == "gpu_oom" and isinstance(e.value, InfillError)


def test_stub_delay_and_load_state():
    b = StubBackend(step_delay_s=0.01)
    assert not b.is_loaded()
    rgb, mask = crop()
    t = time.perf_counter()
    b.run(rgb, mask, P)
    assert time.perf_counter() - t >= 0.05 and b.is_loaded()
    b.unload()
    assert not b.is_loaded()


@pytest.mark.parametrize(
    "kw",
    [
        {"steps": 0},
        {"steps": 101},
        {"strength": 0.0},
        {"strength": 1.5},
        {"guidance": 0.5},
        {"crop_size": 1000},
        {"seed": -1},
        {"seed": 2**32},
        {"prompt": "x" * 201},
    ],
)
def test_param_validation(kw):
    with pytest.raises(ValueError):
        InfillParams(**kw).validate()


def test_input_validation_and_prompt():
    rgb, mask = crop()
    with pytest.raises(ValueError):
        StubBackend().run(rgb, mask, InfillParams(crop_size=512))
    with pytest.raises(ValueError):
        StubBackend().run(rgb.astype(np.float32), mask, P)
    assert InfillParams().effective_prompt == GENERIC_PROMPT
    assert InfillParams(prompt="  a calm sea ").effective_prompt == "a calm sea"
    with pytest.raises(ValueError):
        make_backend("nope")


# ---- opt-in: the real model (NVS_RUN_SDXL=1, needs the infill group, the weights and a GPU) -------------------
def _sdxl_ready():
    if os.environ.get("NVS_RUN_SDXL") != "1":
        return False
    from nvs.infill.model import infill_status

    return infill_status().ready


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(
    not _sdxl_ready(), reason="set NVS_RUN_SDXL=1 with the infill group and weights installed"
)
def test_sdxl_real_run():
    import torch

    b = make_backend("sdxl")
    base0 = torch.cuda.memory_allocated()
    t = time.perf_counter()
    b.load()
    load_s = time.perf_counter() - t
    s = 1024
    yy, xx = np.mgrid[0:s, 0:s]
    sky = np.stack([120 + yy * 40 // s, 150 + yy * 40 // s, 200 + yy * 30 // s], -1).astype(np.uint8)
    mask = np.zeros((s, s), np.uint8)
    mask[400:640, 300:420] = 255
    params = InfillParams(seed=3, steps=20)
    times, outs = [], []
    for _ in range(3):
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        outs.append(b.run(sky, mask, params))
        times.append(time.perf_counter() - t)
    peak = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30
    same = int(np.abs(outs[0].astype(int) - outs[1].astype(int)).max())
    drift = float(np.abs(outs[0][mask == 0].astype(int) - sky[mask == 0].astype(int)).mean())
    # cancel after 5 steps leaves no tensors behind
    cnt = {"n": 0}

    def cancel():
        cnt["n"] += 1
        return cnt["n"] > 5

    with pytest.raises(InfillCancelled):
        b.run(sky, mask, params, cancel=cancel)
    after_cancel = torch.cuda.memory_allocated() / 2**30
    b.unload()
    after_unload = torch.cuda.memory_allocated() / 2**30
    print(
        f"SDXL load {load_s:.1f}s; run median {statistics.median(times):.2f}s {[f'{t:.2f}' for t in times]}; "
        f"peak alloc {peak:.2f} GiB reserved {reserved:.2f} GiB; same-seed max diff {same}; "
        f"outside-mask drift {drift:.2f}; after cancel {after_cancel:.2f} GiB; after unload {after_unload:.2f} GiB "
        f"(baseline {base0 / 2**30:.2f})"
    )
    assert drift > 0  # the model changes pixels outside the mask: the composite is mandatory
    assert after_cancel < 1.0  # offload hooks released after a cancelled run
    assert after_unload <= base0 / 2**30 + 0.05
