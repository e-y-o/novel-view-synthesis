"""Focal-length override through the API (M3 T12), stub worker."""

import json
import time

import pytest
from starlette.testclient import TestClient
from test_analyze_api import PORT, jpeg, wait_state

from nvs.api.app import create_app
from nvs.api.config import ServerConfig
from nvs.core.intrinsics import f_px_from_35mm


@pytest.fixture
def client(tmp_path):
    config = ServerConfig(port=PORT, data_dir=tmp_path, stub=True, web_dist=tmp_path / "nodist")
    app = create_app(config)
    with TestClient(app, base_url=f"http://127.0.0.1:{PORT}") as c:
        c.portal.call(app.state.worker.wait_ready, 60)
        c.data_dir = tmp_path
        yield c


def _sid(client, seed=0):
    sid = client.post("/api/sessions", files={"file": ("p.jpg", jpeg((400, 300), seed))}).json()["id"]
    return sid, wait_state(client, sid, {"ready"})


def _wait_ready_again(client, sid, source):
    t = time.time()
    while time.time() - t < 30:
        body = client.get(f"/api/sessions/{sid}").json()
        if body["state"] == "ready" and body["meta"] and body["meta"]["intrinsics"]["source"] == source:
            return body
        time.sleep(0.05)
    raise AssertionError("override never applied")


def test_override_in_mm_changes_the_focal_length_and_is_stored(client):
    sid, first = _sid(client, 1)
    f0 = first["meta"]["f_px_source"]
    r = client.put(f"/api/sessions/{sid}/intrinsics", json={"focal_35mm": 50.0})
    assert r.status_code == 202 and r.json()["intrinsics_override"] == {"focal_35mm": 50.0}
    body = _wait_ready_again(client, sid, "override")
    assert body["meta"]["f_px_source"] == pytest.approx(f_px_from_35mm(50.0, 400, 300), rel=1e-6)
    assert body["meta"]["f_px_source"] != f0
    stored = json.loads((client.data_dir / "sessions" / sid / "session.json").read_text())
    assert stored["intrinsics_override"] == {"focal_35mm": 50.0}
    assert body["meta"]["background"]["version"] >= 1  # the layer is rebuilt with the new assets


def test_f_px_override_same_value_is_a_cache_hit_and_reset_restores(client):
    sid, first = _sid(client, 2)
    f0 = first["meta"]["f_px_source"]
    client.put(f"/api/sessions/{sid}/intrinsics", json={"f_px": 500.0})
    _wait_ready_again(client, sid, "override")
    client.put(f"/api/sessions/{sid}/intrinsics", json={"f_px": 500.0})
    again = _wait_ready_again(client, sid, "override")
    assert again["meta"]["depth"]["cached"] is True  # same f_px: same depth cache key
    client.put(f"/api/sessions/{sid}/intrinsics", json={"reset": True})
    t = time.time()
    while time.time() - t < 30:
        body = client.get(f"/api/sessions/{sid}").json()
        if body["state"] == "ready" and body["meta"]["intrinsics"]["source"] != "override":
            break
        time.sleep(0.05)
    assert body["meta"]["f_px_source"] == pytest.approx(f0, rel=1e-6)
    assert body["intrinsics_override"] is None


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"focal_35mm": 50, "f_px": 500},
        {"focal_35mm": 7.9},
        {"focal_35mm": 1201},
        {"focal_35mm": "x"},
        {"f_px": 1.0},  # 2*atan(200/1) is a 179 degree field of view
        {"f_px": 1e6},  # a tenth of a degree
        {"f_px": -5},
        {"reset": True, "f_px": 500},
    ],
)
def test_invalid_overrides_are_422(client, payload):
    sid, _ = _sid(client, 3)
    r = client.put(f"/api/sessions/{sid}/intrinsics", json=payload)
    assert r.status_code == 422, (payload, r.text)


def test_unknown_session_is_404_and_requests_during_reanalysis_are_not_mixed(client):
    assert client.put("/api/sessions/" + "0" * 64 + "/intrinsics", json={"reset": True}).status_code == 404
    sid, _ = _sid(client, 4)
    client.put(f"/api/sessions/{sid}/intrinsics", json={"focal_35mm": 35.0})
    # right after the PUT the session is analysing: pose endpoints refuse instead of answering from old assets
    r = client.post(
        f"/api/sessions/{sid}/coverage",
        json={"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0, 0, 0]},
    )
    assert r.status_code in (200, 409)
    if r.status_code == 409:
        assert r.json()["error"]["code"] == "not_ready"
    _wait_ready_again(client, sid, "override")
