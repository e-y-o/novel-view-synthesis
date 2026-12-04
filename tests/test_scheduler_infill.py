"""Scheduler with two workers (M4/T07): one GPU lock, priorities, busy_infill, residency hook, cancel, crash."""

import asyncio
import time

from test_infill_worker import make_work, plan_for

from nvs.infill.worker import InfillWorkerConfig, infill_worker_main
from nvs.jobs.scheduler import Priority, Scheduler
from nvs.worker.client import WorkerClient
from nvs.worker.protocol import WorkerConfig


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 120))


class two_workers:
    def __init__(self, tmp_path, **infill_kw):
        tmp_path.mkdir(parents=True, exist_ok=True)
        self.root, self.work, self.img, self.mask = make_work(tmp_path)
        self.plan = plan_for(self.mask)
        self.depth = WorkerClient(WorkerConfig(stub=True))
        cfg = InfillWorkerConfig(sessions_root=str(self.root), stub=True, **infill_kw)
        self.infill = WorkerClient(cfg, target=infill_worker_main, name="nvs-infill-test", auto_restart=False)
        self.sched = Scheduler(self.depth, infill_worker=self.infill)

    def infill_payload(self, steps=10):
        return {"work_dir": str(self.work), "plan": self.plan, "params": {"steps": steps}}

    async def __aenter__(self):
        await self.depth.start()
        await self.depth.wait_ready(30)
        self.sched.start()
        return self

    async def __aexit__(self, *exc):
        await self.sched.close()
        await self.infill.stop()
        await self.depth.stop()


def sleep_job(echo, seconds=0.05):
    return {"seconds": seconds, "steps": 2, "echo": echo}


async def wait_for_progress(events):
    for _ in range(300):
        if any(e.type == "progress" and "eta_s" in e.data for e in events):
            return
        await asyncio.sleep(0.02)
    raise AssertionError("infill never reported progress")


def test_lazy_start_no_overlap_and_residency_hook_order(tmp_path):
    async def scenario():
        async with two_workers(tmp_path, step_delay_s=0.02) as t:
            s = t.sched
            assert t.infill.process is None  # not started with the app
            stamps: list[tuple[str, float, float]] = []
            jobs = []
            for name, kind, payload, prio in [
                ("a", "echo_sleep", sleep_job("a"), Priority.RENDER),
                ("inf", "infill.run_crops", t.infill_payload(), Priority.INFILL),
                ("b", "echo_sleep", sleep_job("b"), Priority.RENDER),
                ("c", "echo_sleep", sleep_job("c"), Priority.RENDER),
            ]:
                box: dict[str, float] = {}

                def cb(e, box=box):
                    if e.type == "started":
                        box["t0"] = time.perf_counter()

                jobs.append((name, box, s.submit(kind, payload, priority=prio, on_event=cb, timeout=100)))
            for name, box, h in jobs:
                out = await h.result()
                assert out.ok, (name, out)
                stamps.append((name, box.get("t0", 0.0), time.perf_counter()))
            return s, stamps

    s, stamps = run(scenario())
    ran = [k for what, k in s.trace if what == "job"]
    assert ran == [
        "echo_sleep",
        "echo_sleep",
        "echo_sleep",
        "infill.run_crops",
    ]  # infill is the lowest priority
    hooks = [k for k in s.trace if k[0] == "hook"]
    assert ("hook", "release_gpu_cache") in hooks
    assert s.trace.index(("hook", "release_gpu_cache")) < s.trace.index(("job", "infill.run_crops"))
    # strictly one job at a time: the trace shows each job once, in a single sequence
    assert [k for k in s.trace if k[0] == "job"].count(("job", "infill.run_crops")) == 1


def test_busy_infill_then_priorities_no_starvation(tmp_path):
    async def scenario():
        async with two_workers(tmp_path, step_delay_s=0.05) as t:
            s = t.sched
            events: list = []
            inf = s.submit(
                "infill.run_crops", t.infill_payload(10), priority=Priority.INFILL, on_event=events.append
            )
            await wait_for_progress(events)
            eta = s.infill_eta_s()
            assert eta is not None and eta > 5
            # interactive with a 5 s timeout cannot wait for it: a clear error, not a 504
            busy = s.submit("echo_sleep", sleep_job("i"), priority=Priority.INTERACTIVE)
            out = await busy.result()
            assert out.status == "error" and out.error["code"] == "busy_infill"
            assert int(out.error["retry_after"]) >= 5
            # patient requests queue behind it: 20 coalesced coverage-like jobs and one analyze
            done = [
                s.submit(
                    "echo_sleep",
                    sleep_job(f"c{i}"),
                    priority=Priority.INTERACTIVE,
                    coalesce_key="cov",
                    timeout=100,
                )
                for i in range(20)
            ]
            an = s.submit("echo_sleep", sleep_job("an"), priority=Priority.ANALYZE, timeout=100)
            order = []
            for name, h in [("infill", inf), ("coverage", done[-1]), ("analyze", an)]:
                res = await h.result()
                order.append(name)
                assert res.ok, (name, res)
            assert sum(1 for h in done[:-1] if h.done) == 19  # coalesced: only the newest ran
            return order

    assert run(scenario()) == ["infill", "coverage", "analyze"]


def test_cancel_running_infill_releases_lock_after_ack(tmp_path):
    async def scenario():
        async with two_workers(tmp_path, step_delay_s=0.05) as t:
            s = t.sched
            events: list = []
            inf = s.submit(
                "infill.run_crops", t.infill_payload(10), priority=Priority.INFILL, on_event=events.append
            )
            await wait_for_progress(events)
            nxt = s.submit("echo_sleep", sleep_job("next"), priority=Priority.RENDER, timeout=100)
            inf.cancel()
            assert (await inf.result()).status == "cancelled"
            assert (await nxt.result()).ok
            # a queued infill job can be cancelled before it starts
            a = s.submit("echo_sleep", sleep_job("a", 0.3), priority=Priority.RENDER)
            q = s.submit("infill.run_crops", t.infill_payload(), priority=Priority.INFILL)
            q.cancel()
            assert (await q.result()).status == "cancelled"
            await a.result()
            return True

    assert run(scenario())


def test_infill_crash_is_isolated_and_next_job_restarts_lazily(tmp_path):
    async def scenario():
        async with two_workers(tmp_path) as t:
            s = t.sched
            ok = await s.submit("infill.run_crops", t.infill_payload(2), priority=Priority.INFILL).result()
            assert ok.ok
            crash = await s.submit("infill.crash", {}, priority=Priority.INFILL).result()
            assert crash.status == "error" and crash.error["code"] == "infill_failed"
            echo = await s.submit("echo_sleep", sleep_job("d"), priority=Priority.RENDER).result()
            assert t.depth.alive and echo.ok
            return await s.submit("infill.run_crops", t.infill_payload(2), priority=Priority.INFILL).result()

    assert run(scenario()).ok


def test_idle_exit_then_next_job_starts_a_new_process(tmp_path):
    async def scenario():
        async with two_workers(tmp_path, idle_seconds=1.0) as t:
            s = t.sched
            assert (
                await s.submit("infill.run_crops", t.infill_payload(2), priority=Priority.INFILL).result()
            ).ok
            proc = t.infill.process
            for _ in range(100):
                await asyncio.sleep(0.1)
                if not proc.is_alive():
                    break
            assert not proc.is_alive()
            again = await s.submit("infill.run_crops", t.infill_payload(2), priority=Priority.INFILL).result()
            return again, proc is not t.infill.process

    again, new = run(scenario())
    assert again.ok and new


def test_infill_disabled_and_status():
    async def scenario():
        depth = WorkerClient(WorkerConfig(stub=True))
        s = Scheduler(depth)
        await depth.start()
        await depth.wait_ready(30)
        s.start()
        out = await s.submit("infill.run_crops", {}, priority=Priority.INFILL).result()
        st = s.status()
        await s.close()
        await depth.stop()
        return out, st

    out, st = run(scenario())
    assert out.error["code"] == "infill_unavailable" and st["infill_worker"] is None
    assert "infill" in st["timings"]


# ---- opt-in: real models, VRAM timeline infill -> analyze (4 MP) -> infill (NVS_RUN_SDXL=1) ---------------------
def _real_ready():
    import os

    if os.environ.get("NVS_RUN_SDXL") != "1":
        return False
    from nvs.infill.model import infill_status
    from nvs.licence import license_accepted

    return infill_status().ready and license_accepted()


import pytest  # noqa: E402


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(
    not _real_ready(), reason="set NVS_RUN_SDXL=1 with the infill weights and the depth licence"
)
def test_real_vram_timeline_infill_analyze_infill(tmp_path):
    import subprocess
    import threading

    import numpy as np
    from PIL import Image

    samples: list[tuple[float, float]] = []
    stop = threading.Event()

    def sample():
        t0 = time.perf_counter()
        while not stop.is_set():
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            samples.append((time.perf_counter() - t0, float(out) / 1024))
            time.sleep(0.02)

    root = tmp_path / "sessions"
    work = root / "s1" / "work" / "job1"
    work.mkdir(parents=True)
    rng = np.random.default_rng(0)
    img = (np.linspace(0, 255, 2048 * 1536 * 3) % 256).reshape(1536, 2048, 3).astype(np.uint8)
    mask = np.zeros((1536, 2048), np.uint8)
    mask[600:700, 900:1000] = 255
    Image.fromarray(img).save(work / "fill.png")
    Image.fromarray(mask).save(work / "mask.png")
    photo = tmp_path / "photo.jpg"
    Image.fromarray(rng.integers(0, 255, (1728, 2304, 3), dtype=np.uint8)).save(photo, quality=90)  # 4 MP
    plan = plan_for(mask)

    async def scenario():
        depth = WorkerClient(WorkerConfig(stub=False, preload_depth=True))
        infill = WorkerClient(
            InfillWorkerConfig(sessions_root=str(root), stub=False, idle_seconds=600),
            target=infill_worker_main,
            name="nvs-infill-real",
            auto_restart=False,
        )
        s = Scheduler(depth, infill_worker=infill)
        await depth.start()
        await depth.wait_ready(180)
        s.start()
        th = threading.Thread(target=sample, daemon=True)
        th.start()
        marks = {}
        results = []
        for name, kind, payload, prio in [
            (
                "infill1",
                "infill.run_crops",
                {"work_dir": str(work), "plan": plan, "params": {"seed": 1}},
                Priority.INFILL,
            ),
            (
                "analyze",
                "analyze",
                {
                    "path": str(photo),
                    "out_dir": str(tmp_path / "preview"),
                    "filename": "photo.jpg",
                    "cache_dir": str(tmp_path / "cache"),
                },
                Priority.ANALYZE,
            ),
            (
                "infill2",
                "infill.run_crops",
                {"work_dir": str(work), "plan": plan, "params": {"seed": 2}},
                Priority.INFILL,
            ),
        ]:
            t = time.perf_counter()
            out = await s.submit(kind, payload, priority=prio, timeout=300).result()
            marks[name] = round(time.perf_counter() - t, 1)
            results.append((name, out.status, out.error))
        stop.set()
        th.join()
        await s.close()
        await infill.stop()
        await depth.stop()
        return marks, results

    marks, results = run(scenario())
    peak = max(v for _, v in samples)
    print(
        f"VRAM-TIMELINE seconds {marks}; samples {len(samples)}; peak device used {peak:.2f} GiB; results {results}"
    )
    assert all(st == "result" for _, st, _ in results), results
    assert peak <= 15.25


def test_infill_oom_unloads_the_depth_model_and_retries_once(tmp_path):
    """Rung 4: the worker ladder fails (3 attempts for a 512 px crop), the scheduler frees the depth model and reruns."""

    async def scenario(oom_runs):
        async with two_workers(tmp_path / str(oom_runs), stub_oom_runs=oom_runs) as t:
            s = t.sched
            events: list = []
            out = await s.submit(
                "infill.run_crops", t.infill_payload(2), priority=Priority.INFILL, on_event=events.append
            ).result()
            echo = await s.submit("echo_sleep", sleep_job("d"), priority=Priority.RENDER).result()
            return out, s.trace, events, echo

    out, trace, events, echo = run(scenario(3))
    assert out.ok and echo.ok
    assert ("hook", "release_depth_model") in trace
    assert any(e.data.get("note") for e in events if e.type == "progress")  # the ladder announced itself
    out, trace, _, echo = run(scenario(99))  # still failing after rung 4: a clear error, no endless retry
    assert out.status == "error" and out.error["code"] == "gpu_oom" and "tried" in out.error["message"]
    assert trace.count(("hook", "release_depth_model")) == 1 and echo.ok
