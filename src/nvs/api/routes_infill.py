"""Infill routes (M4/T08): start a job, poll it, cancel it. Results are served by the existing result route
(``<job>.png``, ``<job>.fill.png``, ``<job>.mask.png``; job ids are server-generated 128-bit hex).
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel, Field, field_validator

from nvs.api.errors import ApiError
from nvs.api.routes_render import PoseBody, _view_payload
from nvs.api.sessions import SessionStore
from nvs.infill.pipeline import InfillFailed, InfillOptions, InfillService, clean_prompt
from nvs.preview.layout import background_state


class InfillOptionsBody(BaseModel):
    tier: Literal["sdxl"] = "sdxl"
    prompt: str = Field(default="", max_length=200)
    seed: int | None = Field(default=None, ge=0, lt=2**32)
    steps: int = Field(default=20, ge=10, le=50)
    strength: float = Field(default=0.9999, ge=0.5, le=1.0)
    guidance: float = Field(default=7.5, ge=1.0, le=12.0)
    crop_max: Literal[1024, 1280, 1536] = 1024
    preview: bool = True  # live preview of the crop while it forms

    @field_validator("prompt")
    @classmethod
    def _prompt(cls, v: str) -> str:
        return clean_prompt(v)


class InfillBody(PoseBody):
    options: InfillOptionsBody = InfillOptionsBody()


def make_infill_router(store: SessionStore, service: InfillService, stub: bool) -> APIRouter:
    router = APIRouter()

    def check_available() -> None:
        if stub:
            return
        from nvs.infill import model as m
        from nvs.licence import infill_license_accepted

        try:
            m.require_ready()
        except m.InfillModelError as e:
            raise ApiError(409, "model_missing", str(e)) from e
        if not infill_license_accepted():
            raise ApiError(
                409,
                "licence_not_accepted",
                "the infill model licence has not been accepted: run `nvs fetch-model infill`",
            )

    @router.post("/api/sessions/{session_id}/infill", status_code=202)
    async def start(session_id: str, body: InfillBody, response: Response, dry_run: int = 0) -> dict:
        session = store.get(session_id)
        if session is None:
            raise ApiError(404, "not_found", "no such session")
        if session.state != "ready":
            raise ApiError(409, "not_ready", f"the session is {session.state}, not ready")
        if background_state(store.meta(session_id)) != "ready":
            raise ApiError(
                409,
                "background_missing",
                "this photo has no background layer yet; request it with POST /api/sessions/<id>/background",
            )
        o = body.options
        opts = InfillOptions(o.tier, o.prompt, o.seed, o.steps, o.strength, o.guidance, o.crop_max, o.preview)
        if dry_run:  # the estimate needs no model: it is available even before the weights are downloaded
            response.status_code = 200  # an estimate, not a queued job
            try:
                return await service.dry_run(session_id, body.R, body.t, _view_payload(body.view), opts)
            except InfillFailed as e:
                status = 409 if e.code in ("superseded", "not_ready", "depth_missing") else 500
                raise ApiError(status, e.code, e.message) from e
        check_available()
        rec = service.start(
            session_id,
            body.R,
            body.t,
            _view_payload(body.view),
            opts,
            body.orbit.model_dump() if body.orbit else None,
        )
        return {"job_id": rec.id, "cached": rec.cached, "seed": rec.seed}

    @router.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict:
        rec = service.get(job_id)
        if rec is None:
            raise ApiError(404, "not_found", "no such job")
        return rec.public()

    @router.delete("/api/jobs/{job_id}", status_code=202)
    async def cancel_job(job_id: str) -> dict:
        if not service.cancel(job_id):
            raise ApiError(404, "not_found", "no such job")
        return {"job_id": job_id}

    return router
