"""Infill worker (M4/T06) with the stub backend: protocol, cancel, idle exit, crash, path validation."""

import asyncio
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from nvs.infill.tiling import PlanOptions, plan_crops
from nvs.infill.worker import InfillWorkerConfig, cut_crop, infill_worker_main, resolve_work_dir
from nvs.worker.client import WorkerClient
from nvs.worker.main import JobError
from nvs.worker.protocol import EXITED, READY, Request

H, W = 1500, 2000


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 120))


def make_work(tmp_path, name="job1"):
    root = tmp_path / "sessions"
    work = root / "s1" / "work" / name
    work.mkdir(parents=True)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    mask = np.zeros((H, W), np.uint8)
    mask[100:140, 100:160] = 255
    mask[1300:1360, 1800:1900] = 255
    mask[700:730, 1000:1070] = 255
    Image.fromarray(img).save(work / "fill.png")
    Image.fromarray(mask).save(work / "mask.png")
    return root, work, img, mask


def plan_for(mask, **kw):
    p = plan_crops(mask, PlanOptions(crop_max=512, merge_gap_px=16, **kw))
    return [
        {"box": c.box, "size": c.size, "scale": c.scale, "hole_frac": c.hole_frac, "pad": c.pad}
        for c in p.crops
    ]


def client_for(root, **kw):
    cfg = InfillWorkerConfig(sessions_root=str(root), stub=True, **kw)
    return WorkerClient(cfg, target=infill_worker_main, name="nvs-infill-test", auto_restart=False)


def req(rid, kind, **payload):
    return Request(id=rid, kind=kind, payload=payload)


def test_load_run_three_crops_events_and_outputs(tmp_path):
    root, work, img, mask = make_work(tmp_path)
    plan = plan_for(mask)
    assert len(plan) == 3

    async def scenario():
        c = client_for(root, step_delay_s=0.0)
        await c.start()
        assert (await c.wait_ready(20)).state == READY
        r = await c.submit(req("l", "infill.load")).wait(30)
        assert r.type == "result" and r.data["loaded"] and not r.data["already"]
        r = await c.submit(req("l2", "infill.load")).wait(30)
        assert r.data["already"]  # idempotent
        h = c.submit(
            req("run", "infill.run_crops", work_dir=str(work), plan=plan, params={"seed": 1, "steps": 4})
        )
        end = await h.wait(60)
        st = (await c.submit(req("s", "infill.status")).wait(10)).data
        await c.stop()
        return h, end, st

    h, end, st = run(scenario())
    assert end.type == "result", end
    prog = [e.data for e in h.events if e.type == "progress" and e.data.get("stage") == "crop"]
    assert [e.type for e in h.events][0] == "started" and h.events[-1].type == "result"
    assert {p["crops"] for p in prog} == {3} and [p["crop"] for p in prog] == sorted(p["crop"] for p in prog)
    pct = [p["pct"] for p in prog]
    assert pct == sorted(pct) and pct[-1] == pytest.approx(100.0)
    assert prog[-1]["eta_s"] == 0 and len(end.data["ms_per_crop"]) == 3
    out = np.array(Image.open(work / "filled.png"))
    assert out.shape == img.shape and (work / "current.png").exists() and (work / "fill_alpha.png").exists()
    # exact outside the (dilated by nothing) mask: bytes unchanged
    assert np.array_equal(out[mask == 0], img[mask == 0])
    assert np.abs(out[mask > 0].astype(int) - img[mask > 0].astype(int)).mean() > 10
    assert st["loaded"] and st["backend"] == "stub"


def test_previews_travel_with_the_progress_events(tmp_path):
    root, work, img, mask = make_work(tmp_path)
    plan = plan_for(mask)

    async def scenario(every):
        c = client_for(root, step_delay_s=0.02)
        await c.start()
        await c.wait_ready(20)
        h = c.submit(
            req(
                "p",
                "infill.run_crops",
                work_dir=str(work),
                plan=plan,
                params={"steps": 12, "preview_every": every},
            )
        )
        end = await h.wait(60)
        await c.stop()
        return end, h

    end, h = run(scenario(4))
    assert end.type == "result"
    prev = [e.data for e in h.events if e.type == "progress" and "preview" in e.data]
    assert prev and all(p["stage"] == "crop" and len(p["preview"]["box"]) == 4 for p in prev)
    assert prev[-1]["step"] == 12  # the last step of a crop always gets one
    end0, h0 = run(scenario(0))
    assert not [e for e in h0.events if e.type == "progress" and "preview" in e.data]


def test_cancel_mid_crop_and_between_crops_then_next_job_works(tmp_path):
    root, work, img, mask = make_work(tmp_path)
    plan = plan_for(mask)

    async def scenario():
        c = client_for(root, step_delay_s=0.05)
        await c.start()
        await c.wait_ready(20)
        # cancel in the middle of crop 2
        h = c.submit(req("a", "infill.run_crops", work_dir=str(work), plan=plan, params={"steps": 10}))
        async for e in h:
            if e.type == "progress" and e.data.get("crop") == 2 and e.data["step"] >= 2:
                c.cancel("a")
            if e.terminal:
                break
        assert h.events[-1].type == "cancelled"
        partial = np.array(Image.open(work / "current.png"))
        assert not np.array_equal(partial, img)  # crop 1 was kept for debugging
        assert not (work / "filled.png").exists()  # never published
        # the worker (and its model) are still there and the next job runs
        r = await c.submit(
            req("b", "infill.run_crops", work_dir=str(work), plan=plan, params={"steps": 2})
        ).wait(60)
        assert r.type == "result"
        st = (await c.submit(req("s", "infill.status")).wait(10)).data
        # cancel before it starts (queued behind a running job)
        h1 = c.submit(req("c1", "infill.run_crops", work_dir=str(work), plan=plan, params={"steps": 6}))
        h2 = c.submit(req("c2", "ping"))
        c.cancel("c2")
        await h1.wait(60)
        e2 = await h2.wait(10)
        await c.stop()
        return st, e2

    st, e2 = run(scenario())
    assert st["loaded"]
    assert e2.type in ("cancelled", "result")


def test_idle_exit_then_restart_runs_next_job(tmp_path):
    root, work, img, mask = make_work(tmp_path)
    plan = plan_for(mask)

    async def scenario():
        c = client_for(root, idle_seconds=1.0)
        await c.start()
        await c.wait_ready(20)
        r = await c.submit(
            req("a", "infill.run_crops", work_dir=str(work), plan=plan, params={"steps": 2})
        ).wait(60)
        assert r.type == "result"
        pid1 = (await c.submit(req("p", "ping")).wait(10)).data["pid"]
        proc = c.process
        for _ in range(100):
            await asyncio.sleep(0.1)
            if not proc.is_alive():
                break
        assert not proc.is_alive() and proc.exitcode == 0  # left on its own, cleanly
        assert c.status.state == EXITED  # reported as a deliberate exit, not a crash
        gone = await c.submit(req("x", "ping")).wait(5)
        assert gone.type == "error" and gone.data["code"] == "worker_died"
        await c.restart()
        await c.wait_ready(20)
        r2 = await c.submit(
            req("b", "infill.run_crops", work_dir=str(work), plan=plan, params={"steps": 2})
        ).wait(60)
        pid2 = (await c.submit(req("p2", "ping")).wait(10)).data["pid"]
        await c.stop()
        return r2, pid1, pid2

    r2, pid1, pid2 = run(scenario())
    assert r2.type == "result" and pid1 != pid2


def test_crash_is_isolated_and_a_new_worker_works(tmp_path):
    root, work, img, mask = make_work(tmp_path)
    plan = plan_for(mask)

    async def scenario():
        c = client_for(root)
        await c.start()
        await c.wait_ready(20)
        e = await c.submit(req("boom", "infill.crash")).wait(20)
        assert e.type == "error" and e.data["code"] == "worker_died"
        await c.restart()
        await c.wait_ready(20)
        r = await c.submit(
            req("ok", "infill.run_crops", work_dir=str(work), plan=plan, params={"steps": 2})
        ).wait(60)
        await c.stop()
        return r

    assert run(scenario()).type == "result"


def test_errors_and_path_validation(tmp_path):
    root, work, img, mask = make_work(tmp_path)
    plan = plan_for(mask)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    cfg = InfillWorkerConfig(sessions_root=str(root), stub=True)
    with pytest.raises(JobError):
        resolve_work_dir(cfg, str(outside))
    with pytest.raises(JobError):
        resolve_work_dir(cfg, str(root / "s1"))  # not under work/
    with pytest.raises(JobError):
        resolve_work_dir(cfg, str(root / "s1" / "work" / ".." / ".." / ".."))  # traversal
    assert resolve_work_dir(cfg, str(work)) == work.resolve()

    async def scenario():
        c = client_for(root)
        await c.start()
        await c.wait_ready(20)
        bad = await c.submit(req("b", "infill.run_crops", work_dir=str(outside), plan=plan)).wait(20)
        missing = await c.submit(req("m", "infill.run_crops", work_dir=str(work / "nope"), plan=plan)).wait(
            20
        )
        unknown = await c.submit(req("u", "infill.nothing")).wait(20)
        await c.stop()
        return bad, missing, unknown

    bad, missing, unknown = run(scenario())
    assert bad.data["code"] == "bad_path" and unknown.data["code"] == "unknown_job"
    assert missing.type == "error"


def test_cut_crop_semantics():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (300, 400, 3), dtype=np.uint8)
    mask = np.zeros((300, 400), np.uint8)
    mask[100, 100:300] = 255  # a 1-px band must survive a downscale
    from nvs.infill.tiling import Crop

    crop = Crop(box=(0, 0, 400, 300), size=256, scale=256 / 512, hole_frac=0.01, pad=(56, 106, 56, 106))
    c_rgb, c_mask = cut_crop(img, mask, crop)
    assert c_rgb.shape == (256, 256, 3) and c_mask.shape == (256, 256)
    assert (c_mask > 0).any() and set(np.unique(c_mask)) <= {0, 255}


def test_parent_stays_light():
    code = (
        "import sys, nvs.infill.worker, nvs.worker.client;"
        "print([n for n in ('torch','diffusers','transformers') if n in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    # nvs.worker.client imports the depth worker module, which keeps torch out of module import
    assert "diffusers" not in out.stdout and "transformers" not in out.stdout


# ---- opt-in: the real model through the worker (NVS_RUN_SDXL=1) -------------------------------------------------
def _sdxl_ready():
    import os

    if os.environ.get("NVS_RUN_SDXL") != "1":
        return False
    from nvs.infill.model import infill_status

    return infill_status().ready


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(
    not _sdxl_ready(), reason="set NVS_RUN_SDXL=1 with the infill group and weights installed"
)
def test_real_model_through_the_worker_and_idle_exit_frees_vram(tmp_path):
    import time

    import torch

    root, work, img, mask = make_work(tmp_path)
    plan = plan_for(
        mask,
    )[:1]

    def used_gib():
        free, total = torch.cuda.mem_get_info()
        return (total - free) / 2**30

    before = used_gib()

    async def scenario():
        cfg = InfillWorkerConfig(sessions_root=str(root), stub=False, idle_seconds=4.0)
        c = WorkerClient(cfg, target=infill_worker_main, name="nvs-infill-real", auto_restart=False)
        t0 = time.perf_counter()
        await c.start()
        await c.wait_ready(60)
        spawn_s = time.perf_counter() - t0
        t = time.perf_counter()
        r = await c.submit(req("l", "infill.load")).wait(300)
        load_s = time.perf_counter() - t
        t = time.perf_counter()
        r2 = await c.submit(
            req("r", "infill.run_crops", work_dir=str(work), plan=plan, params={"seed": 1})
        ).wait(300)
        run_s = time.perf_counter() - t
        st = (await c.submit(req("s", "infill.status")).wait(30)).data
        during = used_gib()
        proc = c.process
        for _ in range(200):
            await asyncio.sleep(0.2)
            if not proc.is_alive():
                break
        gone = not proc.is_alive()
        await asyncio.sleep(1.0)
        after = used_gib()
        await c.stop()
        return spawn_s, load_s, run_s, r, r2, st, during, gone, after

    spawn_s, load_s, run_s, r, r2, st, during, gone, after = run(scenario())
    print(
        f"INFILL-WORKER spawn {spawn_s:.1f}s load {load_s:.1f}s one crop {run_s:.1f}s; VRAM device used before "
        f"{before:.2f} during {during:.2f} after idle exit {after:.2f} GiB; status {st}"
    )
    assert r.type == "result" and r2.type == "result" and gone
    assert after <= before + 0.1
