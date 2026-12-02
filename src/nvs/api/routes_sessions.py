"""REST routes for sessions. Analysis is started through the injected ``on_created`` hook (T05)."""

from __future__ import annotations

import math
from collections.abc import Callable

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from nvs.api.sessions import ImageTooLarge, Session, SessionStore, UnsupportedImage
from nvs.api.uploads import read_upload_limited
from nvs.preview.layout import background_state

LIST_LIMIT = 50
FOCAL_35MM_RANGE = (8.0, 1200.0)
FOV_RANGE_DEG = (3.0, 170.0)
IMMUTABLE = "private, max-age=31536000, immutable"
CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".json": "application/json",
}


class IntrinsicsBody(BaseModel):
    focal_35mm: float | None = None
    f_px: float | None = None
    reset: bool = False

    def override(self, width: int) -> dict | None:
        given = [self.focal_35mm is not None, self.f_px is not None, self.reset]
        if sum(given) != 1:
            raise RequestValidationError(
                [
                    {
                        "loc": ("body",),
                        "msg": "give exactly one of focal_35mm, f_px or reset",
                        "type": "value_error",
                    }
                ]
            )
        if self.reset:
            return None
        if self.focal_35mm is not None:
            if not (
                math.isfinite(self.focal_35mm)
                and FOCAL_35MM_RANGE[0] <= self.focal_35mm <= FOCAL_35MM_RANGE[1]
            ):
                raise RequestValidationError(
                    [
                        {
                            "loc": ("body", "focal_35mm"),
                            "msg": f"must be in {list(FOCAL_35MM_RANGE)} mm",
                            "type": "value_error",
                        }
                    ]
                )
            return {"focal_35mm": float(self.focal_35mm)}
        f = float(self.f_px)  # type: ignore[arg-type]
        fov = math.degrees(2 * math.atan(max(width, 1) / 2 / f)) if math.isfinite(f) and f > 0 else -1.0
        if not (FOV_RANGE_DEG[0] <= fov <= FOV_RANGE_DEG[1]):
            raise RequestValidationError(
                [
                    {
                        "loc": ("body", "f_px"),
                        "msg": f"the horizontal field of view must be {list(FOV_RANGE_DEG)} degrees",
                        "type": "value_error",
                    }
                ]
            )
        return {"f_px": f}


def _asset_url(session_id: str, name: str) -> str:
    return f"/api/sessions/{session_id}/assets/{name}"


def _summary(s: Session) -> dict:
    out = s.to_json()
    out["thumbnail"] = _asset_url(s.id, "color.jpg") if s.state == "ready" else None
    return out


def make_sessions_router(
    store: SessionStore,
    max_upload_bytes: int,
    on_created: Callable[[Session], None] | None = None,
    on_deleted: Callable[[str], None] | None = None,
    on_background: Callable[[str], str] | None = None,
    on_intrinsics: Callable[[str, dict | None], None] | None = None,
    depth_cached: Callable[[dict | None], bool] | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/sessions")

    def require(session_id: str) -> Session:
        session = store.get(session_id)  # invalid ids simply return None
        if session is None:
            raise HTTPException(404, "no such session")
        return session

    @router.post("", status_code=201)
    async def upload(file: UploadFile) -> dict:
        stored = await read_upload_limited(file, max_upload_bytes, dest_dir=store.tmp_dir)
        try:
            session, existed = await run_in_threadpool(
                store.create, stored.path, file.filename, stored.sha256
            )
        except UnsupportedImage as e:
            raise HTTPException(415, str(e)) from e
        except ImageTooLarge as e:
            raise HTTPException(413, str(e)) from e
        if on_created is not None:
            on_created(session)
            session = store.get(session.id) or session  # the hook may have changed the state
        return {"id": session.id, "state": session.state, "filename": session.filename, "existing": existed}

    @router.get("")
    async def list_sessions() -> dict:
        sessions = await run_in_threadpool(store.list)
        return {"sessions": [_summary(s) for s in sessions[:LIST_LIMIT]]}

    @router.get("/{session_id}")
    async def get_session(session_id: str) -> dict:
        session = require(session_id)
        meta = await run_in_threadpool(store.meta, session_id) if session.state == "ready" else None
        cached = depth_cached(meta) if depth_cached is not None else None
        return {
            **_summary(session),
            "meta": meta,
            "background_state": background_state(meta),
            "depth_cached": cached,
        }

    @router.post("/{session_id}/background", status_code=202)
    async def backfill_background(session_id: str) -> dict:
        """Queue the background layer for a ready session (idempotent; coalesced per session)."""
        session = require(session_id)
        if session.state != "ready":
            raise HTTPException(409, "the session is not ready")
        if on_background is None:
            raise HTTPException(501, "background layer not available")
        return {"state": on_background(session_id)}

    @router.get("/{session_id}/assets/{name}")
    async def get_asset(session_id: str, name: str, request: Request) -> Response:
        require(session_id)
        path = store.asset_path(session_id, name)
        if path is None:
            raise HTTPException(404, "no such asset")
        stat = path.stat()
        # Preview files are replaced (focal length, backfill): always revalidate with the ETag
        # (a 304 costs nothing on loopback) instead of caching them as immutable.
        cache = "no-cache"
        headers = {"Cache-Control": cache, "ETag": f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'}
        if request.headers.get("if-none-match") == headers["ETag"]:
            return Response(status_code=304, headers=headers)
        return FileResponse(
            path,
            media_type=CONTENT_TYPES.get(path.suffix, "application/octet-stream"),
            headers=headers,  # content-addressed, so immutable
        )

    @router.put("/{session_id}/intrinsics", status_code=202)
    async def set_intrinsics(session_id: str, body: IntrinsicsBody) -> dict:
        """Override or reset the focal length and re-analyse: exactly one of focal_35mm, f_px, reset."""
        session = require(session_id)
        if session.state in ("uploaded", "error") and store.original_path(session_id) is None:
            raise HTTPException(409, "the session has no original photo")
        if on_intrinsics is None:
            raise HTTPException(501, "not available")
        override = body.override(session.width)  # raises ValueError -> 422 through the validation handler
        on_intrinsics(session_id, override)
        return {"state": "analyzing", "intrinsics_override": override}

    @router.delete("/{session_id}", status_code=204)
    async def delete_session(session_id: str) -> Response:
        require(session_id)
        if on_deleted is not None:
            on_deleted(session_id)
        await run_in_threadpool(store.delete, session_id)
        return Response(status_code=204)

    return router
