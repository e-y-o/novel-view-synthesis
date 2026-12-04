"""Job scheduler: one GPU job at a time, by priority, with coalescing, cancel, timeouts and crash retry.

Workers run a single job at a time, so everything that decides *which* job goes next lives here. Priority classes:
``INTERACTIVE`` (coverage, limit) > ``RENDER`` > ``ANALYZE`` > ``INFILL``; within a class, first come first served.
Everything runs on the asyncio loop of the web process.

Two workers (M4/T07): the depth worker (``nvs.worker``: analyze, coverage, limit, render, ...) and the optional infill
worker (``nvs.infill.worker``: ``infill.*``). The scheduling loop runs ONE job at a time across both, which is the
single GPU lock: depth at 4 MP (10.2 GiB) and SDXL (9 to 12 GiB) cannot overlap on a 16 GB card.

Behaviour table
===============
* a job is running: never pre-empted; the next job waits for its terminal event.
* infill running, new depth job: queued; if the infill's remaining ETA exceeds the job's timeout it fails at once with
  ``busy_infill`` (HTTP 409 + Retry-After) instead of timing out into a 504.
* infill queued behind analyze: order follows priority (infill runs last, it is the longest job).
* before an infill job: the depth worker releases its GPU session caches (``release_gpu_cache``).
* before analyze while the infill worker is alive: if device free VRAM < ``ANALYZE_NEED_GIB`` the infill model is
  unloaded first (it reloads on the next infill job).
* cancel a queued job: removed. Cancel a running one: the worker's flag is set and the lock is released only when the
  worker answers (``cancelled`` or ``result``), so the next job never starts on a half-freed GPU.
* infill job fails with ``gpu_oom`` (after the worker's own ladder): the depth model is unloaded and the job
  runs once more; the depth model reloads lazily on the next depth job.
* infill worker dies: ``infill_failed``, no retry, depth worker untouched; the next infill job restarts it lazily.
* infill worker left after idle: the next infill job starts a new process (not a failure).
* depth worker dies: one retry after the restart (M2).
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import statistics
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from nvs.worker.client import WorkerClient
from nvs.worker.protocol import ERROR, EXITED, READY, RESULT, Event, Request

log = logging.getLogger("nvs.jobs")

WORKER_WAIT_S = 30.0  # how long a job may wait for the worker to become ready
CANCEL_GRACE_S = 2.0  # after a timeout: cooperative cancel first, then restart the worker
MAX_RETRIES = 1  # re-submissions after a worker crash
HISTORY = 100


class Priority(IntEnum):
    INTERACTIVE = 0
    RENDER = 1
    ANALYZE = 2
    INFILL = 3


TIMEOUTS_S = {
    Priority.INTERACTIVE: 5.0,
    Priority.RENDER: 60.0,
    Priority.ANALYZE: 120.0,
    Priority.INFILL: 300.0,
}
ANALYZE_NEED_GIB = 11.0  # free VRAM the analyze job needs (4 MP depth peaks at 10.2 GiB)
INFILL_WORKER_WAIT_S = 60.0


@dataclass(frozen=True)
class JobOutcome:
    """How a job ended: ``result`` | ``error`` | ``cancelled`` | ``superseded`` | ``timeout``."""

    status: str
    data: dict[str, Any] = field(default_factory=dict)
    error: dict[str, str] | None = None  # {"code", "message"} when status == "error" / "timeout"

    @property
    def ok(self) -> bool:
        return self.status == RESULT


class JobHandle:
    def __init__(self, scheduler: Scheduler, kind: str, payload: dict, priority: Priority, **opts: Any):
        self.id = uuid.uuid4().hex
        self.kind = kind
        self.payload = payload
        self.priority = Priority(priority)
        self.session: str | None = opts.get("session")
        self.coalesce_key: str | None = opts.get("coalesce_key")
        self.timeout: float = opts.get("timeout") or TIMEOUTS_S[self.priority]
        self.on_event: Callable[[Event], None] | None = opts.get("on_event")
        self.state = "queued"  # queued | running | done
        self.attempts = 0
        self.cancel_requested = False
        self._scheduler = scheduler
        self._future: asyncio.Future[JobOutcome] = asyncio.get_running_loop().create_future()
        self._seq = 0
        self._enqueued = time.perf_counter()
        self._first_start: float | None = None
        self._request_id = ""
        self._worker: WorkerClient | None = None

    @property
    def done(self) -> bool:
        return self._future.done()

    async def result(self) -> JobOutcome:
        """Wait for the outcome. Cancelling the waiter does not cancel the job (call ``cancel()``)."""
        return await asyncio.shield(self._future)

    def cancel(self) -> None:
        self._scheduler._cancel(self)


class Scheduler:
    def __init__(
        self,
        worker: WorkerClient,
        worker_wait_s: float = WORKER_WAIT_S,
        *,
        infill_worker: WorkerClient | None = None,
    ):
        self.worker = worker
        self.infill_worker = infill_worker
        self.worker_wait_s = worker_wait_s
        self._infill_eta: tuple[float, float] | None = None  # (eta_s, monotonic time it was reported)
        self.trace: list[tuple[str, str]] = []  # (what, kind) of hooks and jobs, for tests and logs
        self._queue: list[JobHandle] = []
        self._seq = itertools.count()
        self._wakeup = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._running: JobHandle | None = None
        self._closed = False
        self._waits: dict[Priority, deque[float]] = {p: deque(maxlen=HISTORY) for p in Priority}
        self._runs: dict[Priority, deque[float]] = {p: deque(maxlen=HISTORY) for p in Priority}

    # ------------------------------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._loop(), name="scheduler")

    async def close(self) -> None:
        """Stop scheduling; queued and running jobs resolve as ``cancelled``."""
        self._closed = True
        running = self._running  # the loop's ``finally`` clears it when the task is cancelled
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        for job in [*self._queue, *([running] if running else [])]:
            if job._request_id and job.state == "running":
                self.worker.cancel(job._request_id)
            self._finish(job, JobOutcome("cancelled"))
        self._queue.clear()
        self._running = None

    # ---------------------------------------------------------------------------------------- submit
    def submit(
        self,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        priority: Priority = Priority.RENDER,
        session: str | None = None,
        coalesce_key: str | None = None,
        timeout: float | None = None,
        on_event: Callable[[Event], None] | None = None,
    ) -> JobHandle:
        job = JobHandle(
            self,
            kind,
            payload or {},
            priority,
            session=session,
            coalesce_key=coalesce_key,
            timeout=timeout,
            on_event=on_event,
        )
        if self._closed:
            self._finish(job, JobOutcome("cancelled"))
            return job
        if self._is_infill(job) and self.infill_worker is None:
            self._finish(
                job,
                JobOutcome("error", error={"code": "infill_unavailable", "message": "infill is not enabled"}),
            )
            return job
        eta = self.infill_eta_s()
        if eta is not None and not self._is_infill(job) and eta > job.timeout:
            self._finish(
                job,
                JobOutcome(
                    "error",
                    error={
                        "code": "busy_infill",
                        "message": f"generating (about {eta:.0f} s left): try again when it is done",
                        "retry_after": str(max(1, int(eta))),
                    },
                ),
            )
            return job
        if coalesce_key is not None:
            for old in [j for j in self._queue if j.coalesce_key == coalesce_key]:
                self._queue.remove(old)  # only queued jobs: a running one is never replaced
                self._finish(old, JobOutcome("superseded"))
        job._seq = next(self._seq)
        self._queue.append(job)
        self._wakeup.set()
        return job

    @staticmethod
    def _is_infill(job: JobHandle) -> bool:
        return job.kind.startswith("infill.")

    def _worker_of(self, job: JobHandle) -> WorkerClient:
        if self._is_infill(job):
            assert self.infill_worker is not None
            return self.infill_worker
        return self.worker

    def infill_eta_s(self) -> float | None:
        """Remaining time of the running infill job (from its last progress report), or ``None``."""
        run = self._running
        if run is None or run.kind != "infill.run_crops" or self._infill_eta is None:
            return None
        eta, at = self._infill_eta
        return max(0.0, eta - (time.monotonic() - at))

    def _cancel(self, job: JobHandle) -> None:
        if job.done:
            return
        job.cancel_requested = True
        if job.state == "queued":
            if job in self._queue:
                self._queue.remove(job)
            self._finish(job, JobOutcome("cancelled"))
        elif job.state == "running":
            (job._worker or self.worker).cancel(
                job._request_id
            )  # the outcome arrives from the worker's `cancelled` event

    def _finish(self, job: JobHandle, outcome: JobOutcome) -> None:
        job.state = "done"
        if not job._future.done():
            job._future.set_result(outcome)

    # ------------------------------------------------------------------------------------ main loop
    async def _loop(self) -> None:
        while True:
            if not self._queue:
                self._wakeup.clear()
                await self._wakeup.wait()
                continue
            job = min(self._queue, key=lambda j: (j.priority, j._seq))
            if self._is_infill(job):
                await self._ensure_infill(job)
                if job.done:
                    continue
            elif self.worker.status.state != READY:
                await self._wait_for_worker()
                continue
            if job not in self._queue:  # cancelled or superseded while we waited
                continue
            self._queue.remove(job)
            self._running = job
            try:
                await self._run(job)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # a scheduler bug must not wedge the queue
                log.exception("job %s (%s) crashed the scheduler", job.id, job.kind)
                self._finish(job, JobOutcome("error", error={"code": "internal", "message": str(e)}))
            finally:
                self._running = None

    async def _ensure_infill(self, job: JobHandle) -> None:
        """Start (or restart after an idle exit or a crash) the infill worker lazily; fail the job if it cannot."""
        w = self.infill_worker
        assert w is not None
        if w.status.state == READY and w.alive:
            return
        try:
            if w.process is None or w.status.state in (EXITED, "error") or not w.alive:
                await w.restart()
            await w.wait_ready(INFILL_WORKER_WAIT_S)
        except (TimeoutError, OSError) as e:
            if job in self._queue:
                self._queue.remove(job)
            self._finish(
                job, JobOutcome("error", error={"code": "infill_failed", "message": f"infill worker: {e}"})
            )

    async def _hook(self, w: WorkerClient, kind: str, payload: dict[str, Any], timeout: float = 20.0) -> Any:
        """A small housekeeping request on a worker, inside the lock. Failures are logged, never fatal."""
        if w.status.state != READY or not w.alive:
            return None
        h = w.submit(Request(id=f"hook-{uuid.uuid4().hex}", kind=kind, payload=payload))
        self.trace.append(("hook", kind))
        try:
            ev = await h.wait(timeout)
        except TimeoutError:
            log.warning("hook %s timed out", kind)
            return None
        return ev.data if ev.type == RESULT else None

    async def _residency(self, job: JobHandle) -> None:
        if job.kind == "infill.run_crops":
            info = await self._hook(self.worker, "release_gpu_cache", {})
            if info:
                log.info("released GPU session caches: %s -> %s", info.get("before"), info.get("after"))
        elif job.priority == Priority.ANALYZE and self.infill_worker is not None and self.infill_worker.alive:
            free = await self._hook(self.worker, "gpu_free", {})
            if free and free.get("total", 0) and free["free"] < ANALYZE_NEED_GIB:
                log.info(
                    "analyze needs %.1f GiB, %.1f free: unloading the infill model",
                    ANALYZE_NEED_GIB,
                    free["free"],
                )
                await self._hook(self.infill_worker, "infill.unload", {}, timeout=30.0)

    async def _wait_for_worker(self) -> None:
        """Block until the worker is ready; fail jobs that have waited ``worker_wait_s`` for it."""
        now = time.perf_counter()
        expired = [j for j in self._queue if now - j._enqueued >= self.worker_wait_s]
        for job in expired:
            self._queue.remove(job)
            self._finish(
                job,
                JobOutcome(
                    "error",
                    error={
                        "code": "worker_unavailable",
                        "message": f"the GPU worker is not ready ({self.worker.status.detail or 'starting'})",
                    },
                ),
            )
        if not self._queue:
            return
        remaining = min(j._enqueued for j in self._queue) + self.worker_wait_s - now
        try:
            await self.worker.wait_ready(max(remaining, 0.01))
        except TimeoutError:
            pass

    async def _run(self, job: JobHandle) -> None:
        job.state = "running"
        job.attempts += 1
        started = time.perf_counter()
        if job._first_start is None:
            job._first_start = started
        job._request_id = f"{job.id}.{job.attempts}"
        w = self._worker_of(job)
        job._worker = w
        await self._residency(job)
        self.trace.append(("job", job.kind))
        request = Request(
            id=job._request_id,
            kind=job.kind,
            payload=job.payload,
            priority=int(job.priority),
            coalesce_key=job.coalesce_key,
        )
        handle = w.submit(request)
        timed_out = False
        try:
            terminal = await asyncio.wait_for(self._consume(job, handle), job.timeout)
        except TimeoutError:
            timed_out = True
            terminal = Event(request.id, "timeout")
            w.cancel(request.id)
            try:
                await asyncio.wait_for(handle.wait(), CANCEL_GRACE_S)
            except TimeoutError:
                log.warning("job %s ignored cancel after timeout; restarting the worker", job.id)
                await w.restart()

        run_s = time.perf_counter() - started
        self._infill_eta = None
        if self._is_infill(job) and terminal.type == ERROR and terminal.data.get("code") == "worker_died":
            terminal = Event(  # no automatic retry: a silent repeat of 30 s of work is worse than the error
                terminal.request_id,
                ERROR,
                {"code": "infill_failed", "message": "the infill process died; try again"},
            )
        if (
            job.kind == "infill.run_crops"
            and terminal.type == ERROR
            and terminal.data.get("code") == "gpu_oom"
            and not job.cancel_requested
            and job.attempts <= MAX_RETRIES
        ):
            log.warning("infill out of memory: unloading the depth model and retrying once")
            await self._hook(self.worker, "release_depth_model", {}, timeout=30.0)
            job.state = "queued"
            job._enqueued = time.perf_counter()
            self._queue.append(job)  # keeps its sequence number: still first in its class
            return
        if (
            not self._is_infill(job)
            and terminal.type == ERROR
            and terminal.data.get("code") == "worker_died"
            and not job.cancel_requested
            and job.attempts <= MAX_RETRIES
        ):
            log.warning("worker died during %s; retrying once after restart", job.kind)
            job.state = "queued"
            job._enqueued = time.perf_counter()
            self._queue.append(job)  # keeps its sequence number: still first in its class
            return
        self._waits[job.priority].append((job._first_start or started) - job._enqueued)
        self._runs[job.priority].append(run_s)
        if timed_out:
            outcome = JobOutcome(
                "timeout",
                error={"code": "timeout", "message": f"{job.kind} took longer than {job.timeout:g} s"},
            )
        elif terminal.type == RESULT:
            outcome = JobOutcome("result", terminal.data)
        elif terminal.type == ERROR:
            outcome = JobOutcome("error", error=dict(terminal.data))
        else:
            outcome = JobOutcome("cancelled")
        self._finish(job, outcome)

    async def _consume(self, job: JobHandle, handle: Any) -> Event:
        async for event in handle:
            if event.terminal:
                return event
            if event.type == "progress" and job.kind == "infill.run_crops" and "eta_s" in event.data:
                self._infill_eta = (float(event.data["eta_s"]), time.monotonic())
            if job.on_event is not None:
                try:
                    job.on_event(event)
                except Exception:
                    log.exception("on_event callback failed")
        raise RuntimeError("event stream ended without a terminal event")

    # ---------------------------------------------------------------------------------------- stats
    @property
    def queue_length(self) -> int:
        return len(self._queue)

    @property
    def running(self) -> JobHandle | None:
        return self._running

    def timings(self) -> dict[str, dict[str, float | int]]:
        """Median and p95 of queue wait and run time (ms) over the last 100 jobs per priority class."""

        def stats(values: deque[float]) -> tuple[float, float]:
            if not values:
                return 0.0, 0.0
            ordered = sorted(values)
            p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
            return statistics.median(ordered) * 1000, p95 * 1000

        out: dict[str, dict[str, float | int]] = {}
        for p in Priority:
            wait_med, wait_p95 = stats(self._waits[p])
            run_med, run_p95 = stats(self._runs[p])
            out[p.name.lower()] = {
                "count": len(self._runs[p]),
                "wait_median_ms": round(wait_med, 2),
                "wait_p95_ms": round(wait_p95, 2),
                "run_median_ms": round(run_med, 2),
                "run_p95_ms": round(run_p95, 2),
            }
        return out

    def infill_state(self) -> str | None:
        """``off`` | ``starting`` | ``loading`` | ``ready`` | ``busy`` (``None`` when infill is not enabled)."""
        iw = self.infill_worker
        if iw is None:
            return None
        run = self._running
        if run is not None and self._is_infill(run):
            return "busy"
        if iw.process is None or not iw.alive or iw.status.state == EXITED:
            return "off"
        return "ready" if iw.status.state == READY else "starting"

    def status(self) -> dict[str, Any]:
        ws = self.worker.status
        running = self._running
        iw = self.infill_worker
        return {
            "worker": {"state": ws.state, "detail": ws.detail},
            "infill": self.infill_state(),
            "infill_worker": None
            if iw is None
            else {"state": "off" if iw.process is None else iw.status.state, "detail": iw.status.detail},
            "queue": {
                "length": len(self._queue),
                "running": None if running is None else {"id": running.id, "kind": running.kind},
            },
            "timings": self.timings(),
        }
