"""Depth cache eviction recovery, cache control and gc (M3 T13), stub worker."""

import json
import shutil
import time

import pytest
from starlette.testclient import TestClient
from test_analyze_api import PORT, jpeg, wait_state

from nvs.api.app import create_app
from nvs.api.cachestats import cache_stats
from nvs.api.config import ServerConfig
from nvs.cli.errors import CliError
from nvs.cli.gc import parse_age
from nvs.cli.main import main as cli_main

POSE = {"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0.05, 0, 0]}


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
    wait_state(client, sid, {"ready"})
    return sid


def _evict(client):
    shutil.rmtree(client.data_dir / "cache" / "depth", ignore_errors=True)


def _flush_worker_memory(client, seeds=(101, 102, 103)):
    """The worker keeps the depth of its 3 latest sessions in memory; touching 3 others pushes the first out."""
    for seed in seeds:
        other = _sid(client, seed)
        assert _cov(client, other).status_code == 200


def _cov(client, sid):
    return client.post(f"/api/sessions/{sid}/coverage", json=POSE)


def test_eviction_is_recovered_without_an_upload(client):
    sid = _sid(client, 1)
    assert _cov(client, sid).status_code == 200
    _flush_worker_memory(client)
    _evict(client)
    first = _cov(client, sid)
    assert first.status_code == 409 and first.json()["error"]["code"] == "recomputing"
    assert first.headers["retry-after"] == "2"
    t = time.time()
    while time.time() - t < 30:  # the client retries; the recovery is one job, however many callers retry
        r = _cov(client, sid)
        if r.status_code == 200:
            break
        assert r.json()["error"]["code"] == "recomputing"
        time.sleep(0.2)
    assert r.status_code == 200 and "total" in r.json()["coverage"]
    assert client.get(f"/api/sessions/{sid}").json()["state"] == "ready"  # never left ready


def test_a_second_failure_right_after_recovery_is_the_real_error(client):
    sid = _sid(client, 2)
    assert _cov(client, sid).status_code == 200
    _flush_worker_memory(client)
    _evict(client)
    assert _cov(client, sid).status_code == 409
    t = time.time()
    while time.time() - t < 30 and _cov(client, sid).status_code != 200:
        time.sleep(0.2)
    _flush_worker_memory(client, (201, 202, 203))
    _evict(client)  # gone again immediately
    r = _cov(client, sid)
    assert r.status_code == 409 and r.json()["error"]["code"] == "depth_missing"


def test_concurrent_requests_coalesce_into_one_recovery(client):
    sid = _sid(client, 3)
    _evict(client)
    svc = client.app.state.analysis
    states = [client.portal.call(lambda: svc.recover_depth(sid)) for _ in range(3)]
    assert states[0] == "started" and set(states[1:]) == {"pending"}


def test_status_reports_the_cache_and_delete_clears_it(client):
    _sid(client, 4)
    cache = client.get("/api/status").json()["cache"]
    assert cache["entries"] >= 1 and cache["bytes"] > 0 and cache["max_bytes"] == 5 * 1024**3
    cleared = client.delete("/api/cache")
    assert cleared.status_code == 200 and cleared.json()["entries"] == 0
    assert client.delete("/api/cache").status_code == 200  # idempotent


def test_delete_cache_applies_the_origin_check(client):
    r = client.delete("/api/cache", headers={"Origin": "http://evil.example"})
    assert r.status_code == 403


def test_session_reports_whether_its_depth_is_cached(client):
    sid = _sid(client, 5)
    assert client.get(f"/api/sessions/{sid}").json()["depth_cached"] is True
    _evict(client)
    assert client.get(f"/api/sessions/{sid}").json()["depth_cached"] is False


def test_cache_cap_option(tmp_path):
    assert ServerConfig(data_dir=tmp_path, cache_max_gb=0.5).cache_max_bytes == 512 * 1024**2
    assert cache_stats(tmp_path, 7) == {"bytes": 0, "entries": 0, "max_bytes": 7}


# ------------------------------------------------------------------------------------------------- gc
def _fake_session(root, name, age_days):
    d = root / "sessions" / (name * 64)[:64]
    d.mkdir(parents=True)
    (d / "session.json").write_text(json.dumps({"last_used": time.time() - age_days * 86400}))
    (d / "original.jpg").write_bytes(b"x" * 100)
    return d


def test_gc_dry_run_deletes_nothing_and_a_real_run_only_the_old(tmp_path, capsys):
    old = _fake_session(tmp_path, "a", 40)
    new = _fake_session(tmp_path, "b", 2)
    outside = tmp_path / "cache" / "keep.txt"
    outside.parent.mkdir()
    outside.write_text("keep")
    assert cli_main(["gc", "--older-than", "30d", "--data-dir", str(tmp_path)]) == 0
    assert old.exists() and new.exists() and "would delete" in capsys.readouterr().out
    assert cli_main(["gc", "--older-than", "30d", "--data-dir", str(tmp_path), "--yes", "--dry-run"]) == 0
    assert old.exists()
    assert cli_main(["gc", "--older-than", "30d", "--data-dir", str(tmp_path), "--yes"]) == 0
    assert not old.exists() and new.exists() and outside.exists()


def test_parse_age():
    assert parse_age("30d") == 30 * 86400 and parse_age("12h") == 12 * 3600
    with pytest.raises(CliError):
        parse_age("soon")
