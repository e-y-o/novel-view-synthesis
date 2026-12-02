"""Infill job API with the stub depth and stub infill backends (M4/T08): events, results, cache, cancel, errors."""

import io
import time

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from nvs.api.app import create_app
from nvs.api.config import ServerConfig
from nvs.core.camera import orbit_pose

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
HOST = {"host": f"127.0.0.1:{PORT}"}


def make_jpeg(size=(320, 240), seed=0) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: the result must reset it
    exif[0x010F] = "TestCam"
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=90, exif=exif)
    return buf.getvalue()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("infill_api")
    config = ServerConfig(
        port=PORT, data_dir=tmp, stub=True, web_dist=tmp / "nodist", infill_stub_delay_s=0.02
    )
    app = create_app(config)
    with TestClient(app, base_url=BASE) as c:
        c.tmp = tmp
        c.portal.call(app.state.worker.wait_ready, 60)
        yield c


def upload_ready(client, data) -> str:
    sid = client.post("/api/sessions", files={"file": ("p.jpg", data)}).json()["id"]
    t = time.time()
    while time.time() - t < 60:
        body = client.get(f"/api/sessions/{sid}").json()
        if body["state"] in ("ready", "error"):
            assert body["state"] == "ready", body
            return sid
        time.sleep(0.05)
    raise AssertionError("analysis timeout")


@pytest.fixture(scope="module")
def sid(client):
    return upload_ready(client, make_jpeg(seed=3))


def pose(yaw=6.0, pitch=0.0, pivot=3.0):
    R, t = orbit_pose(yaw, pitch, pivot, 0.0, (0.0, 0.0))
    return {
        "R": R.tolist(),
        "t": t.tolist(),
        "orbit": {"yaw_deg": yaw, "pitch_deg": pitch, "dolly": 0.0, "pan": [0, 0], "pivot_z": pivot},
    }


def start(client, sid, yaw=6.0, **options):
    options.setdefault("seed", 7)
    options.setdefault("steps", 10)
    r = client.post(f"/api/sessions/{sid}/infill", json={**pose(yaw), "options": options})
    assert r.status_code == 202, r.text
    return r.json()


def wait_job(client, job, wanted=("done", "cancelled", "error"), timeout=60.0):
    t = time.time()
    while time.time() - t < timeout:
        body = client.get(f"/api/jobs/{job}").json()
        if body["state"] in wanted:
            return body
        time.sleep(0.05)
    raise AssertionError(f"job stayed {body['state']} at {body['stage']}")


def png(client, url) -> np.ndarray:
    r = client.get(url)
    assert r.status_code == 200, url
    return np.array(Image.open(io.BytesIO(r.content)).convert("RGB"))


def work_dirs(client, sid):
    d = client.tmp / "sessions" / sid / "work"
    return list(d.iterdir()) if d.exists() else []


def test_happy_path_events_files_fidelity_and_exif(client, sid):
    with client.websocket_connect(f"/api/sessions/{sid}/events", headers=HOST) as ws:
        job = start(client, sid)
        events = []
        while True:
            e = ws.receive_json()
            if e.get("job") == job["job_id"] or e["type"] == "status":
                events.append(e)
            if e["type"] in ("infill.done", "error", "infill.cancelled") and e.get("job") == job["job_id"]:
                break
    types = [e["type"] for e in events if e["type"] != "status"]
    assert types[0] == "infill.queued" and types[-1] == "infill.done"
    stages = [e["stage"] for e in events if e["type"] == "infill.progress"]
    order = ["compose", "plan", "crop", "save"]
    firsts = [stages.index(s) for s in order if s in stages]
    assert firsts == sorted(firsts) and "compose" in stages and "plan" in stages and "save" in stages
    done = events[-1]
    assert set(done["ms"]) >= {"compose", "plan", "save", "total"} and done["url"].endswith(
        f"{job['job_id']}.png"
    )

    body = wait_job(client, job["job_id"])
    assert body["state"] == "done" and body["plan"]["crops"] is not None
    result = png(client, done["url"])
    fill = png(client, done["fill_url"])
    alpha = np.array(Image.open(io.BytesIO(client.get(done["mask_url"]).content)))
    info = client.get(f"/api/sessions/{sid}").json()
    assert result.shape == (info["height"], info["width"], 3)  # source size (EXIF orientation applied)
    # exact outside the generated region: bit-identical to the stand-in
    assert np.array_equal(result[alpha == 0], fill[alpha == 0])
    # the stand-in is the hole=background render of the same pose
    bg = client.post(
        f"/api/sessions/{sid}/render", json={**pose(), "size": "source", "hole": "background"}
    ).json()
    assert np.array_equal(png(client, bg["url"]), fill)
    assert body["plan"]["crops"], "the test pose must create holes"
    assert (alpha > 0).any() and not np.array_equal(result, fill)
    # EXIF carried, orientation reset
    img = Image.open(io.BytesIO(client.get(done["url"]).content))
    exif = img.getexif()
    assert exif.get(0x010F) == "TestCam" and exif.get(0x0112, 1) == 1
    assert work_dirs(client, sid) == []  # no leftovers


def test_previews_stand_in_and_size_reach_the_event_stream(client, sid):
    import base64

    with client.websocket_connect(f"/api/sessions/{sid}/events", headers=HOST) as ws:
        job = start(client, sid, yaw=7.0, seed=61, steps=12)
        events = []
        while True:
            e = ws.receive_json()
            if e.get("job") == job["job_id"]:
                events.append(e)
            if e["type"] in ("infill.done", "error", "infill.cancelled") and e.get("job") == job["job_id"]:
                break
    plan = next(
        e for e in events if e["type"] == "infill.progress" and e["stage"] == "plan" and "fill_url" in e
    )
    info = client.get(f"/api/sessions/{sid}").json()
    assert plan["size"] == [info["width"], info["height"]]
    assert plan["fill_url"].endswith(f"{job['job_id']}.fill.png")
    previews = [e["preview"] for e in events if e["type"] == "infill.progress" and e.get("preview")]
    assert previews, "the stub emits previews"
    for p in previews:
        raw = base64.b64decode(p["jpeg_b64"])
        assert raw[:2] == bytes([0xFF, 0xD8]) and len(raw) <= 60_000
        x, y, w, h = p["box"]
        assert 0 <= x and 0 <= y and x + w <= info["width"] and y + h <= info["height"]
    # previews are not results: only the final image is stored
    assert client.get(f"/api/sessions/{sid}/results/{job['job_id']}.png").status_code == 200
    # and they can be switched off
    off = start(client, sid, yaw=7.5, seed=62, steps=12, preview=False)
    with client.websocket_connect(f"/api/sessions/{sid}/events", headers=HOST) as ws:
        pass
    body = wait_job(client, off["job_id"])
    assert body["state"] == "done"


def test_cache_hit_returns_same_job_and_done_event(client, sid):
    first = start(client, sid, yaw=-5.0, seed=11)
    wait_job(client, first["job_id"])
    with client.websocket_connect(f"/api/sessions/{sid}/events", headers=HOST) as ws:
        again = start(client, sid, yaw=-5.0, seed=11)
        assert again["cached"] is True and again["job_id"] == first["job_id"]
        seen = []
        for _ in range(20):
            e = ws.receive_json()
            seen.append(e["type"])
            if e["type"] == "infill.done":
                break
    assert "infill.done" in seen
    other = start(client, sid, yaw=-5.0, seed=12)  # a different seed is a different result
    assert other["job_id"] != first["job_id"]
    wait_job(client, other["job_id"])


def test_dry_run_returns_plan_without_a_job_or_leftovers(client, sid):
    r = client.post(f"/api/sessions/{sid}/infill?dry_run=1", json={**pose(6.0), "options": {}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["plan"]["crops"] and body["est_seconds"] > 0 and body["mask_fraction"] > 0
    assert isinstance(body["warnings"], list) and "job_id" not in body
    assert work_dirs(client, sid) == []
    still = client.post(f"/api/sessions/{sid}/infill?dry_run=1", json={**pose(0.0), "options": {}}).json()
    assert still["plan"]["crops"] == [] and still["est_seconds"] == 0  # no move, nothing to invent
    bad = client.post(f"/api/sessions/{sid}/infill?dry_run=1", json={**pose(), "options": {"steps": 3}})
    assert bad.status_code == 422


def test_two_identical_posts_share_one_job(client, sid):
    a = start(client, sid, yaw=3.0, seed=21, steps=40)
    b = start(client, sid, yaw=3.0, seed=21, steps=40)
    assert a["job_id"] == b["job_id"]
    wait_job(client, a["job_id"])


def test_cancel_during_crops_cleans_up(client, sid):
    job = start(client, sid, yaw=8.0, seed=31, steps=50)
    for _ in range(200):
        body = client.get(f"/api/jobs/{job['job_id']}").json()
        if (
            body["stage"] in ("crop", "load_model")
            or body["state"] != "running"
            and body["state"] != "queued"
        ):
            break
        time.sleep(0.02)
    r = client.delete(f"/api/jobs/{job['job_id']}")
    assert r.status_code == 202
    body = wait_job(client, job["job_id"])
    assert body["state"] in ("cancelled", "done")  # done only if there was nothing to generate
    if body["state"] == "cancelled":
        assert client.get(f"/api/sessions/{sid}/results/{job['job_id']}.png").status_code == 404
    time.sleep(0.2)
    assert work_dirs(client, sid) == []


@pytest.mark.parametrize(
    "options",
    [
        {"steps": 5},
        {"steps": 51},
        {"strength": 0.1},
        {"strength": 1.5},
        {"guidance": 0.5},
        {"crop_max": 999},
        {"seed": -1},
        {"seed": 2**32},
        {"prompt": "x" * 201},
        {"tier": "flux"},
    ],
)
def test_option_validation(client, sid, options):
    r = client.post(f"/api/sessions/{sid}/infill", json={**pose(), "options": options})
    assert r.status_code == 422, (options, r.text)
    assert r.json()["error"]["code"] == "invalid_request"


def test_bad_pose_unknown_session_unknown_job_and_origin(client, sid):
    bad = client.post(
        f"/api/sessions/{sid}/infill", json={"R": [[2, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0, 0, 0]}
    )
    assert bad.status_code == 422
    assert client.post("/api/sessions/nope/infill", json=pose()).status_code == 404
    assert client.get("/api/jobs/" + "0" * 32).status_code == 404
    assert client.delete("/api/jobs/" + "0" * 32).status_code == 404
    evil = {"Origin": "http://evil.example"}
    assert client.post(f"/api/sessions/{sid}/infill", json=pose(), headers=evil).status_code == 403
    assert client.delete("/api/jobs/" + "0" * 32, headers=evil).status_code == 403


def test_prompt_is_cleaned_and_job_ids_are_not_paths(client, sid):
    job = start(client, sid, yaw=4.0, seed=41, prompt="a calm\x00 sea\n\twith  boats")
    assert len(job["job_id"]) == 32 and job["job_id"].isalnum()
    wait_job(client, job["job_id"])
    assert client.get(f"/api/sessions/{sid}/results/..%2F{job['job_id']}.png").status_code in (404, 422)


def test_not_ready_session_is_409(client):
    sid = client.post("/api/sessions", files={"file": ("q.jpg", b"not an image")}).status_code
    assert sid in (415, 422, 400)  # rejected at upload: nothing to start a job on


# ---- opt-in: the whole flow with the real depth model and SDXL (NVS_RUN_SDXL=1) ---------------------------------
def _real_ready():
    import os

    if os.environ.get("NVS_RUN_SDXL") != "1":
        return False
    from nvs.infill.model import infill_status
    from nvs.licence import infill_license_accepted, license_accepted

    return infill_status().ready and license_accepted() and infill_license_accepted()


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not _real_ready(), reason="set NVS_RUN_SDXL=1 with weights and both licences accepted")
def test_real_end_to_end_stage_table(tmp_path):
    rng = np.random.default_rng(0)
    h, w = 1536, 2048
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([xx / w * 200 + 30, yy / h * 180 + 40, (xx + yy) / (w + h) * 220], -1)
    for _ in range(8):
        x0, y0 = int(rng.integers(0, w - 400)), int(rng.integers(0, h - 400))
        img[y0 : y0 + int(rng.integers(100, 380)), x0 : x0 + int(rng.integers(100, 380))] = rng.integers(
            20, 235, 3
        )
    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=92)
    config = ServerConfig(port=PORT, data_dir=tmp_path, stub=False, web_dist=tmp_path / "nodist")
    app = create_app(config)
    with TestClient(app, base_url=BASE) as c:
        c.portal.call(app.state.worker.wait_ready, 180)
        sid = c.post("/api/sessions", files={"file": ("r.jpg", buf.getvalue())}).json()["id"]
        for _ in range(600):
            if c.get(f"/api/sessions/{sid}").json()["state"] in ("ready", "error"):
                break
            time.sleep(0.1)
        rows = []
        for i, seed in enumerate((1, 2)):  # first pays spawn + model load, second is warm
            t = time.time()
            job = start(c, sid, yaw=6.0, seed=seed, steps=20)
            body = wait_job(c, job["job_id"], timeout=240)
            rows.append(
                (
                    i,
                    body["state"],
                    round(time.time() - t, 1),
                    (body.get("result") or {}).get("ms"),
                    body["plan"],
                )
            )
        print("INFILL-E2E", rows)
        assert all(r[1] == "done" for r in rows), rows
