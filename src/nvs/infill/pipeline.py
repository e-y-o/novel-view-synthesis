"""The infill job (M4/T08): compose -> plan -> run crops -> save, orchestrated on the server's event loop.

Every GPU step is a scheduler job at ``INFILL`` priority (so the one GPU lock and the residency hooks apply):

1. ``infill_compose`` (depth worker): the stand-in at source resolution -> ``work/<job>/fill.png``, ``mask.png``;
2. the crop plan (CPU, in a thread, ``nvs.infill.tiling``);
3. ``infill.run_crops`` (infill worker): generate, composite per crop, ``filled.png``;
4. ``infill_save`` (depth worker): ``results/<job>.png`` with the source EXIF, ``<job>.fill.png``, ``<job>.mask.png``.

Torch-free: this module runs in the web process. Events (per session, via the hub): ``infill.queued``,
``infill.progress`` (stage ``compose | plan | load_model | crop | save``), ``infill.done``, ``infill.cancelled``,
``error``. Per-crop compositing happens inside the ``crop`` stage (the worker pastes after each crop).
The ``work/<job>`` directory is removed however the job ends.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import secrets
import shutil
import time
import unicodedata
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from nvs.api.sessions import SessionStore
from nvs.infill.composite import COMPOSITE_VERSION
from nvs.infill.ladder import seconds_for
from nvs.infill.masks import MASK_DILATE_PX
from nvs.infill.model import MODEL_ID, MODEL_REVISION
from nvs.infill.output import generation_info
from nvs.infill.tiling import PLANNER_VERSION, PlanOptions, plan_crops
from nvs.jobs.events import EventHub
from nvs.jobs.scheduler import JobHandle, Priority, Scheduler
from nvs.preview.layout import BACKGROUND_VERSION
from nvs.worker.protocol import Event

log = logging.getLogger("nvs.infill.pipeline")

KEEP_RESULTS = 20  # stored infill results per session; the oldest are evicted
INDEX_NAME = "infill-index.json"  # result key -> job id, in <session>/results/
DEFAULT_SECONDS_PER_CROP = 7.0


@dataclass(frozen=True)
class InfillOptions:
    tier: str = "sdxl"
    prompt: str = ""
    seed: int | None = None
    steps: int = 20
    strength: float = 0.9999
    guidance: float = 7.5
    crop_max: int = 1024
    preview: bool = True  # live latent previews; does not change the result, so it is not in the cache key


def clean_prompt(text: str) -> str:
    """User text for the model: control characters removed, whitespace collapsed, at most 200 characters."""
    kept = "".join(" " if unicodedata.category(c).startswith("C") else c for c in text)
    return " ".join(kept.split())[:200]


def result_key(session_id: str, R: list, t: list, view: dict, o: InfillOptions) -> str:
    def q(x: float) -> float:
        return round(float(x), 4) + 0.0

    payload = [
        session_id,
        [[q(x) for x in row] for row in R],
        [q(x) for x in t],
        {k: q(v) for k, v in sorted((view or {}).items())},
        BACKGROUND_VERSION,
        o.tier,
        MODEL_REVISION,
        o.prompt,
        o.seed,
        o.steps,
        round(o.strength, 4),
        round(o.guidance, 3),
        o.crop_max,
        PLANNER_VERSION,
        COMPOSITE_VERSION,
    ]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("nvs")
    except PackageNotFoundError:
        return "unknown"


class InfillCancelled(Exception):
    pass


class InfillFailed(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class JobRecord:
    id: str
    session: str
    key: str
    state: str = "queued"  # queued | running | done | cancelled | error
    stage: str = "queued"
    progress: float = 0.0
    eta_s: float | None = None
    plan: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: dict[str, str] | None = None
    cached: bool = False
    seed: int | None = None
    created: float = field(default_factory=time.time)
    cancel_requested: bool = False
    _current: JobHandle | None = field(default=None, repr=False)
    _task: asyncio.Task | None = field(default=None, repr=False)

    def public(self) -> dict[str, Any]:
        return {
            "job": self.id,
            "session": self.session,
            "key": self.key,
            "state": self.state,
            "stage": self.stage,
            "progress": self.progress,
            "eta_s": self.eta_s,
            "plan": self.plan,
            "result": self.result,
            "error": self.error,
            "cached": self.cached,
            "seed": self.seed,
            "created": self.created,
        }


class InfillService:
    def __init__(self, store: SessionStore, scheduler: Scheduler, hub: EventHub, cache_dir: Path):
        self.store = store
        self.scheduler = scheduler
        self.hub = hub
        self.cache_dir = cache_dir
        self.jobs: dict[str, JobRecord] = {}
        self._active: dict[str, str] = {}  # key -> running job id (two identical requests share one job)
        self.seconds_per_crop = DEFAULT_SECONDS_PER_CROP

    # ---------------------------------------------------------------------------------------- helpers
    def _emit(self, rec: JobRecord, type_: str, **data: Any) -> None:
        self.hub.publish({"type": type_, "job": rec.id, "session": rec.session, **data}, rec.session)

    def _results(self, session: str) -> Path:
        d = self.store.session_dir(session)
        assert d is not None
        return d / "results"

    def _index(self, session: str) -> dict[str, str]:
        try:
            return json.loads((self._results(session) / INDEX_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _write_index(self, session: str, index: dict[str, str]) -> None:
        d = self._results(session)
        d.mkdir(exist_ok=True)
        tmp = d / f"tmp-{os.getpid()}-{INDEX_NAME}"
        tmp.write_text(json.dumps(index), encoding="utf-8")
        os.replace(tmp, d / INDEX_NAME)

    def _urls(self, session: str, job: str) -> dict[str, str]:
        base = f"/api/sessions/{session}/results/{job}"
        return {"url": f"{base}.png", "fill_url": f"{base}.fill.png", "mask_url": f"{base}.mask.png"}

    def get(self, job_id: str) -> JobRecord | None:
        return self.jobs.get(job_id)

    # ------------------------------------------------------------------------------------------ start
    def start(
        self, session: str, R: list, t: list, view: dict, options: InfillOptions, orbit: dict | None = None
    ) -> JobRecord:
        """Create a job (or return the cached or already running one for the same key)."""
        if options.seed is None:
            options = InfillOptions(**{**asdict(options), "seed": secrets.randbelow(2**32)})
        key = result_key(session, R, t, view, options)
        active = self._active.get(key)
        if active and (rec := self.jobs.get(active)) is not None:
            return rec
        done_id = self._index(session).get(key)
        if done_id and (self._results(session) / f"{done_id}.png").is_file():
            rec = JobRecord(done_id, session, key, state="done", stage="done", progress=100.0, cached=True)
            rec.seed = options.seed
            rec.result = {**self._urls(session, done_id), "ms": {"total": 0}}
            self.jobs[done_id] = rec
            self.hub.publish(
                {"type": "infill.done", "job": done_id, "session": session, **rec.result}, session
            )
            return rec
        rec = JobRecord(uuid.uuid4().hex, session, key, seed=options.seed)
        self.jobs[rec.id] = rec
        self._active[key] = rec.id
        self._emit(rec, "infill.queued")
        rec._task = asyncio.get_running_loop().create_task(self._run(rec, R, t, view, options, orbit))
        return rec

    async def dry_run(
        self, session: str, R: list, t: list, view: dict, options: InfillOptions
    ) -> dict[str, Any]:
        """Compose the mask and plan the crops without running the model (the UI estimate).

        Coalesced per session (a newer request supersedes a queued one) and cheap: one compose at source size."""
        sdir = self.store.session_dir(session)
        if sdir is None:
            raise InfillFailed("not_found", "the session is gone")
        work = sdir / "work" / f"dry-{uuid.uuid4().hex}"
        try:
            handle = self.scheduler.submit(
                "infill_compose",
                {
                    "session": session,
                    "session_dir": str(sdir),
                    "cache_dir": str(self.cache_dir),
                    "original": str(self.store.original_path(session)),
                    "work_dir": str(work),
                    "R": R,
                    "t": t,
                    "view": view,
                    "dilate": MASK_DILATE_PX,
                },
                priority=Priority.RENDER,
                session=session,
                coalesce_key=f"dry:{session}",
                timeout=60.0,
            )
            out = await handle.result()
            if out.status == "superseded":
                raise InfillFailed("superseded", "a newer estimate replaced this one")
            if not out.ok:
                err = out.error or {"code": "infill_failed", "message": "the estimate failed"}
                raise InfillFailed(err.get("code", "infill_failed"), err.get("message", ""))
            plan = await asyncio.to_thread(self._plan, work, options)
            return {
                "plan": {"crops": [asdict(c) for c in plan.crops], "refused": plan.refused},
                "warnings": plan.warnings,
                "est_seconds": plan.est_seconds if plan.crops else 0.0,
                "mask_fraction": out.data.get("mask_fraction"),
            }
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def cancel(self, job_id: str) -> bool:
        rec = self.jobs.get(job_id)
        if rec is None:
            return False
        if rec.state in ("queued", "running"):
            rec.cancel_requested = True
            if rec._current is not None:
                rec._current.cancel()
        return True

    async def close(self) -> None:
        tasks = [r._task for r in self.jobs.values() if r._task is not None and not r._task.done()]
        for r in self.jobs.values():
            self.cancel(r.id)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # ------------------------------------------------------------------------------------------ steps
    async def _submit(self, rec: JobRecord, kind: str, payload: dict, on_event=None, timeout=300.0) -> dict:
        if rec.cancel_requested:
            raise InfillCancelled
        handle = self.scheduler.submit(
            kind, payload, priority=Priority.INFILL, session=rec.session, timeout=timeout, on_event=on_event
        )
        rec._current = handle
        try:
            out = await handle.result()
        except asyncio.CancelledError:
            handle.cancel()
            raise
        finally:
            rec._current = None
        if out.status == "cancelled" or (rec.cancel_requested and not out.ok):
            raise InfillCancelled
        if out.ok:
            return out.data
        err = out.error or {"code": "infill_failed", "message": "the job failed"}
        raise InfillFailed(err.get("code", "infill_failed"), err.get("message", "the job failed"))

    def _progress(self, rec: JobRecord, stage: str, **data: Any) -> None:
        rec.stage = stage
        if "pct" in data:
            rec.progress = data["pct"]
        if "eta_s" in data:
            rec.eta_s = data["eta_s"]
        self._emit(rec, "infill.progress", stage=stage, **{k: v for k, v in data.items() if k != "pct"})

    async def _run(
        self, rec: JobRecord, R: list, t: list, view: dict, o: InfillOptions, orbit: dict | None
    ) -> None:
        t_start = time.perf_counter()
        ms: dict[str, Any] = {}
        sdir = self.store.session_dir(rec.session)
        work = (sdir / "work" / rec.id) if sdir else None
        try:
            if sdir is None or work is None:
                raise InfillFailed("not_found", "the session is gone")
            rec.state = "running"
            common = {
                "session": rec.session,
                "session_dir": str(sdir),
                "cache_dir": str(self.cache_dir),
                "original": str(self.store.original_path(rec.session)),
                "work_dir": str(work),
            }
            # 1. compose ----------------------------------------------------------------------------
            self._progress(rec, "compose", pct=2.0)
            t0 = time.perf_counter()
            comp = await self._submit(
                rec, "infill_compose", {**common, "R": R, "t": t, "view": view, "dilate": MASK_DILATE_PX}
            )
            ms["compose"] = round((time.perf_counter() - t0) * 1000, 1)
            # the stand-in is available to the UI from now on (the save step writes the same file again)
            await asyncio.to_thread(self._publish_standin, rec, work)
            size = [comp.get("width"), comp.get("height")]
            # 2. plan -------------------------------------------------------------------------------
            self._progress(rec, "plan", pct=10.0)
            t0 = time.perf_counter()
            plan = await asyncio.to_thread(self._plan, work, o)
            ms["plan"] = round((time.perf_counter() - t0) * 1000, 1)
            rec.plan = {
                "crops": [asdict(c) for c in plan.crops],
                "warnings": plan.warnings,
                "est_seconds": plan.est_seconds,
                "mask_fraction": comp.get("mask_fraction"),
            }
            self._progress(
                rec,
                "plan",
                pct=12.0,
                crops=len(plan.crops),
                warnings=plan.warnings,
                est_s=plan.est_seconds,
                size=size,
                fill_url=self._urls(rec.session, rec.id)["fill_url"],
            )
            if plan.refused:
                raise InfillFailed(plan.refused, "too much of the picture is missing to invent it; move less")
            # 3. run crops (the infill worker pastes after every crop) ----------------------------------
            if plan.crops:

                def on_event(e: Event) -> None:
                    if e.type == "progress" and e.data.get("stage") in ("crop", "load_model"):
                        d = dict(e.data)
                        stage = d.pop("stage")
                        d["pct"] = 12.0 + 0.78 * float(d.get("pct", 0.0))
                        if stage == "load_model":
                            d = {"pct": rec.progress}
                        self._progress(rec, stage, **d)

                t0 = time.perf_counter()
                run = await self._submit(
                    rec,
                    "infill.run_crops",
                    {
                        "work_dir": str(work),
                        "plan": [asdict(c) for c in plan.crops],
                        "params": {
                            "prompt": o.prompt,
                            "seed": o.seed,
                            "steps": o.steps,
                            "strength": o.strength,
                            "guidance": o.guidance,
                            "preview_every": 4 if o.preview else 0,
                        },
                        "seconds_per_crop": self.seconds_per_crop,
                    },
                    on_event=on_event,
                )
                ms["crops"] = run.get("ms_per_crop", [])
                ms["generate"] = round((time.perf_counter() - t0) * 1000, 1)
                if run.get("ms_per_crop"):
                    done = [
                        m / 1000 / seconds_for(c.size, 1.0)  # normalised to a 1024 px crop
                        for m, c in zip(run["ms_per_crop"], plan.crops, strict=False)
                    ]
                    self.seconds_per_crop = 0.5 * self.seconds_per_crop + 0.5 * (sum(done) / len(done))
                filled = "filled.png"
            else:  # nothing to generate: the stand-in is the result, through the same output path
                filled = "fill.png"
            # 4. save -------------------------------------------------------------------------------
            self._progress(rec, "save", pct=92.0)
            t0 = time.perf_counter()
            comment = "nvs infill (sdxl)"
            if orbit:
                comment += f" yaw={orbit.get('yaw_deg', 0):g} pitch={orbit.get('pitch_deg', 0):g}"
            await self._submit(
                rec,
                "infill_save",
                {
                    **common,
                    "job_id": rec.id,
                    "filled": filled,
                    "comment": comment,
                    "f_scale": float((view or {}).get("f_scale", 1.0)),
                    "info": generation_info(
                        version=_version(),
                        model=MODEL_ID,
                        revision=MODEL_REVISION,
                        seed=o.seed,
                        steps=o.steps,
                        strength=o.strength,
                        guidance=o.guidance,
                        prompt=o.prompt,
                        pose={"R": R, "t": t, "view": view},
                        plan={"crops": len(plan.crops), "warnings": plan.warnings},
                        background_version=BACKGROUND_VERSION,
                        f_scale=float((view or {}).get("f_scale", 1.0)),
                    ),
                },
            )
            ms["save"] = round((time.perf_counter() - t0) * 1000, 1)
            ms["total"] = round((time.perf_counter() - t_start) * 1000, 1)
            index = self._index(rec.session)
            index[rec.key] = rec.id
            self._write_index(rec.session, index)
            self._evict(rec.session, keep=rec.id)
            rec.state, rec.stage, rec.progress, rec.eta_s = "done", "done", 100.0, 0.0
            rec.result = {**self._urls(rec.session, rec.id), "ms": ms, "seed": o.seed}
            self._emit(rec, "infill.done", **rec.result)
        except (InfillCancelled, asyncio.CancelledError) as e:
            rec.state, rec.stage = "cancelled", "cancelled"
            self._emit(rec, "infill.cancelled")
            if isinstance(e, asyncio.CancelledError):
                raise
        except InfillFailed as e:
            rec.state, rec.error = "error", {"code": e.code, "message": e.message}
            log.warning("infill job %s failed: %s", rec.id, e.code)
            self._emit(rec, "error", code=e.code, message=e.message)
        except Exception as e:  # a bug here must still end the job cleanly
            log.exception("infill job %s crashed", rec.id)
            rec.state, rec.error = "error", {"code": "infill_failed", "message": f"{type(e).__name__}"}
            self._emit(rec, "error", code="infill_failed", message=rec.error["message"])
        finally:
            self._active.pop(rec.key, None)
            if work is not None:
                shutil.rmtree(work, ignore_errors=True)

    def _publish_standin(self, rec: JobRecord, work: Path) -> None:
        d = self._results(rec.session)
        d.mkdir(exist_ok=True)
        tmp = d / f"tmp-{os.getpid()}-{rec.id}.fill.png"
        try:
            shutil.copyfile(work / "fill.png", tmp)
            os.replace(tmp, d / f"{rec.id}.fill.png")
        finally:
            tmp.unlink(missing_ok=True)

    def _plan(self, work: Path, o: InfillOptions):
        mask = np.array(Image.open(work / "mask.png").convert("L"))
        classes_path = work / "classes.png"
        classes = np.array(Image.open(classes_path)) if classes_path.is_file() else None
        plan = plan_crops(mask, PlanOptions(crop_max=o.crop_max), self.seconds_per_crop, classes)
        # self.seconds_per_crop tracks 1024 px crops; larger ones take proportionally longer (T13 table)
        plan.est_seconds = sum(seconds_for(c.size, self.seconds_per_crop) for c in plan.crops)
        return plan

    def _evict(self, session: str, keep: str) -> None:
        d = self._results(session)
        index = self._index(session)
        if len(index) <= KEEP_RESULTS:
            return
        by_age = sorted(
            index.items(),
            key=lambda kv: (d / f"{kv[1]}.png").stat().st_mtime if (d / f"{kv[1]}.png").exists() else 0,
        )
        for key, job in by_age[: len(index) - KEEP_RESULTS]:
            if job == keep:
                continue
            for suffix in (".png", ".fill.png", ".mask.png"):
                (d / f"{job}{suffix}").unlink(missing_ok=True)
            index.pop(key, None)
            self.jobs.pop(job, None)
        self._write_index(session, index)
