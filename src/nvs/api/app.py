"""FastAPI application factory. Routes for sessions, jobs and events are added by later tickets."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from nvs.api.analysis import AnalysisService
from nvs.api.cachestats import cache_stats, clear_cache, has_entry
from nvs.api.config import ServerConfig
from nvs.api.errors import ApiError
from nvs.api.routes_events import make_events_router
from nvs.api.routes_infill import make_infill_router
from nvs.api.routes_render import make_render_router
from nvs.api.routes_sessions import make_sessions_router
from nvs.api.security import SecurityMiddleware
from nvs.api.sessions import Session, SessionStore
from nvs.infill.pipeline import InfillService
from nvs.jobs.events import EventHub
from nvs.jobs.scheduler import Scheduler
from nvs.worker.client import WorkerClient
from nvs.worker.protocol import WorkerConfig, WorkerStatus

FALLBACK_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>nvs</title></head>
<body style="font-family: system-ui, sans-serif; max-width: 40rem; margin: 4rem auto">
<h1>nvs server is running</h1>
<p>The frontend is not built. Run <code>npm run build</code> in <code>web/</code> and reload.</p>
<p>API health: <a href="/api/health"><code>/api/health</code></a></p>
</body></html>
"""


def _version() -> str:
    try:
        return version("nvs")
    except PackageNotFoundError:
        return "unknown"


def _default_web_dist() -> Path:
    return Path(__file__).resolve().parents[3] / "web" / "dist"


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def make_infill_worker(config: ServerConfig) -> WorkerClient:
    """The infill worker client. It is NOT started here: the scheduler starts it on the first infill job."""
    from nvs.infill.worker import InfillWorkerConfig, infill_worker_main

    cfg = InfillWorkerConfig(
        sessions_root=str(config.data_dir / "sessions"),
        stub=config.stub,
        idle_seconds=config.infill_idle_minutes * 60,
        model=config.infill_model,
        step_delay_s=config.infill_stub_delay_s,
    )
    return WorkerClient(cfg, target=infill_worker_main, name="nvs-infill", auto_restart=False)


def status_message(status: WorkerStatus, infill: str | None = None) -> dict:
    msg = {"type": "status", "worker": status.state, "detail": status.detail}
    if infill is not None:
        msg["infill"] = infill
    return msg


def create_app(
    config: ServerConfig | None = None,
    on_created: Callable[[Session], None] | None = None,
    worker: WorkerClient | None = None,
) -> FastAPI:
    config = config or ServerConfig()
    store = SessionStore(config.data_dir / "sessions")
    hub = EventHub()
    worker = worker or WorkerClient(WorkerConfig(stub=config.stub, preload_depth=config.preload_depth))
    infill_worker = make_infill_worker(config) if config.infill else None
    scheduler = Scheduler(worker, infill_worker=infill_worker)
    analysis = AnalysisService(
        store, scheduler, hub, config.data_dir / "cache", cache_max_bytes=config.cache_max_bytes
    )
    cache_dir = config.data_dir / "cache"
    infill_service = InfillService(store, scheduler, hub, cache_dir)
    worker.add_status_listener(lambda s: hub.publish(status_message(s, scheduler.infill_state())))
    if infill_worker is not None:
        infill_worker.add_status_listener(
            lambda _s: hub.publish(status_message(worker.status, scheduler.infill_state()))
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if config.start_worker:
            await worker.start()
        scheduler.start()
        try:
            yield
        finally:
            hub.close()  # WebSocket handlers finish and close their sockets
            await analysis.close()
            await infill_service.close()
            await scheduler.close()
            if infill_worker is not None:
                await infill_worker.stop()
            if config.start_worker:
                await worker.stop()

    app = FastAPI(title="nvs", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.config = config
    app.state.sessions = store
    app.state.hub = hub
    app.state.worker = worker
    app.state.scheduler = scheduler
    app.state.analysis = analysis
    app.state.infill = infill_service

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return _error(exc.status_code, f"http_{exc.status_code}", str(exc.detail))

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        resp = _error(exc.status, exc.code, exc.message)
        resp.headers.update(exc.headers)
        return resp

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        message = str(first.get("msg", "invalid request")).removeprefix("Value error, ")
        return _error(422, "invalid_request", f"{where}: {message}" if where else message)

    @app.get("/api/health")
    async def health() -> dict:
        return {"ok": True, "version": _version(), "stub": config.stub}

    app.include_router(
        make_sessions_router(
            store,
            config.max_upload_bytes,
            on_created or analysis.on_created,
            analysis.on_deleted,
            analysis.backfill,
            analysis.reanalyze,
            lambda meta: has_entry(cache_dir, ((meta or {}).get("depth") or {}).get("cache_key")),
        )
    )
    app.include_router(
        make_events_router(hub, store, scheduler, lambda: cache_stats(cache_dir, config.cache_max_bytes))
    )
    app.include_router(make_render_router(store, scheduler, cache_dir, analysis.recover_depth))
    if infill_worker is not None:
        app.include_router(make_infill_router(store, infill_service, config.stub))

    @app.delete("/api/cache", status_code=200)
    async def clear_depth_cache() -> dict:
        """Empty the depth cache (idempotent). Sessions stay; their depth is recomputed when next needed."""
        await run_in_threadpool(clear_cache, cache_dir)
        return cache_stats(cache_dir, config.cache_max_bytes)

    if config.stub and config.dev:
        # Test hooks for the browser tests (T15): only with `nvs serve --stub --dev`, never otherwise.
        @app.post("/api/debug/kill-worker")
        async def debug_kill_worker(restart: bool = True) -> dict:
            """Kill the worker process. With ``restart=false`` it stays dead and jobs fail after 1 s."""
            proc = worker.process
            if proc is None or not proc.is_alive():
                return {"killed": False}
            if not restart:
                worker.auto_restart = False
                scheduler.worker_wait_s = 1.0
            proc.kill()
            return {"killed": True, "restart": restart}

        @app.post("/api/debug/strip-background/{session_id}")
        async def debug_strip_background(session_id: str) -> dict:
            """Turn a session into an M2-era one (no background layer), for the old-session browser test."""
            import json as _json

            d = store.root / session_id / "preview"
            if not d.is_dir():
                raise HTTPException(404, "no such session")
            for name in ("bg_color.jpg", "bg_depth.f16", "bg_mask.u8"):
                (d / name).unlink(missing_ok=True)
            meta = _json.loads((d / "meta.json").read_text(encoding="utf-8"))
            meta.pop("background", None)
            (d / "meta.json").write_text(_json.dumps(meta), encoding="utf-8")
            return {"stripped": True}

        @app.post("/api/debug/restart-worker")
        async def debug_restart_worker() -> dict:
            worker.auto_restart = True
            scheduler.worker_wait_s = 30.0
            await worker.restart()
            return {"restarted": True}

    @app.api_route(
        "/api/{rest:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        include_in_schema=False,
    )
    async def api_not_found(rest: str) -> JSONResponse:
        return _error(404, "not_found", "no such API route")

    dist = config.web_dist or _default_web_dist()
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True), name="web")
    else:

        @app.get("/", include_in_schema=False)
        async def frontend_missing() -> HTMLResponse:
            return HTMLResponse(FALLBACK_PAGE)

    # Added last so it is outermost: every request, including 404s and static files, is checked first.
    app.add_middleware(SecurityMiddleware, config=config)
    return app


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
