"""Background layer assets: packaging, validation, analyze phase, backfill job and route (M3 T04)."""

import json
import time

import numpy as np
import pytest
import torch
from PIL import Image
from starlette.testclient import TestClient
from test_analyze_api import HOST, PORT, collect_until_end, jpeg, wait_state

from nvs.api.app import create_app
from nvs.api.config import ServerConfig
from nvs.core.types import DepthResult, Intrinsics
from nvs.preview import assets
from nvs.preview.assets import PreviewError, backfill_background, package_preview
from nvs.preview.layout import (
    BACKGROUND_ASSETS,
    BACKGROUND_VERSION,
    background_state,
    pad_sizes,
    validate_dir,
)


def make_inputs(W=480, H=320):
    g = torch.Generator().manual_seed(0)
    rgb = torch.rand(3, H, W, generator=g)
    depth = torch.full((H, W), 6.0)
    depth[100:240, 150:330] = 2.0  # a foreground box: gives the layer something to do
    sky = torch.zeros(H, W, dtype=torch.bool)
    res = DepthResult(depth, 400.0, sky, "stub", (H, W), [])
    return rgb, res, Intrinsics(400.0, "35mm", False, [])


def test_package_writes_and_validates_background_files(tmp_path):
    rgb, res, intr = make_inputs()
    out = tmp_path / "preview"
    info = package_preview(rgb, res, intr, out)
    pw, ph = info["preview_width"], info["preview_height"]
    bg = info["background"]
    px, py = pad_sizes(pw, ph, bg["pad_frac"])
    assert (bg["version"], bg["pad_x"], bg["pad_y"]) == (BACKGROUND_VERSION, px, py)
    assert (bg["width"], bg["height"]) == (pw + 2 * px, ph + 2 * py)
    assert set(bg) >= {"params", "ms"}
    for name in BACKGROUND_ASSETS:
        assert (out / name).exists()
    assert (out / "bg_depth.f16").stat().st_size == bg["width"] * bg["height"] * 2
    assert (out / "bg_mask.u8").stat().st_size == pw * ph
    mask = np.fromfile(out / "bg_mask.u8", dtype=np.uint8)
    assert set(np.unique(mask)) <= {0, 255} and mask.any()
    with Image.open(out / "bg_color.jpg") as im:
        assert im.size == (bg["width"], bg["height"])
    assert validate_dir(out) == info and background_state(info) == "ready"


def test_package_without_background(tmp_path):
    rgb, res, intr = make_inputs()
    info = package_preview(rgb, res, intr, tmp_path / "p", background=False)
    assert "background" not in info and background_state(info) == "missing"
    assert not (tmp_path / "p" / "bg_color.jpg").exists()


def test_layer_failure_is_a_warning_not_an_error(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(assets, "_build_layer", boom)
    rgb, res, intr = make_inputs()
    info = package_preview(rgb, res, intr, tmp_path / "p")
    assert "background" not in info and "background_failed" in info["warnings"]
    assert background_state(info) == "failed" and validate_dir(tmp_path / "p") is not None


def test_state_table():
    assert background_state(None) == "missing"
    assert background_state({"warnings": []}) == "missing"
    assert background_state({"background": {"version": BACKGROUND_VERSION}}) == "ready"
    assert background_state({"background": {"version": 0}}) == "stale"
    assert background_state({"background": {}}) == "stale"


@pytest.mark.parametrize("damage", ["short_depth", "nan_depth", "zero_depth", "short_mask", "bad_jpeg_size"])
def test_corrupt_layer_files_fail_validation(tmp_path, damage):
    rgb, res, intr = make_inputs()
    out = tmp_path / "p"
    package_preview(rgb, res, intr, out)
    d = out / "bg_depth.f16"
    arr = np.fromfile(d, dtype="<f2")
    if damage == "short_depth":
        d.write_bytes(arr[:-1].tobytes())
    elif damage == "nan_depth":
        arr[5] = np.nan
        d.write_bytes(arr.tobytes())
    elif damage == "zero_depth":
        arr[7] = 0
        d.write_bytes(arr.tobytes())
    elif damage == "short_mask":
        (out / "bg_mask.u8").write_bytes(b"\x00" * 10)
    else:
        Image.new("RGB", (10, 10)).save(out / "bg_color.jpg")
    assert validate_dir(out) is None


def test_failed_validation_keeps_the_old_directory(tmp_path, monkeypatch):
    rgb, res, intr = make_inputs()
    out = tmp_path / "p"
    old = package_preview(rgb, res, intr, out, filename="old")
    real_write = assets.write_background_files

    def corrupt(directory, layer, pw, ph):
        real_write(directory, layer, pw, ph)
        (directory / "bg_depth.f16").write_bytes(b"\x00\x00")

    monkeypatch.setattr(assets, "write_background_files", corrupt)
    with pytest.raises(PreviewError):
        package_preview(rgb, res, intr, out, filename="new")
    assert validate_dir(out) == old and not (tmp_path / "p.tmp").exists()


def test_backfill_adds_the_layer_to_an_m2_directory(tmp_path):
    rgb, res, intr = make_inputs()
    out = tmp_path / "p"
    m2 = package_preview(rgb, res, intr, out, background=False)
    assert background_state(m2) == "missing"
    info = backfill_background(out, device="cpu")
    meta = json.loads((out / "meta.json").read_text())
    assert meta["background"] == info and background_state(meta) == "ready"
    assert validate_dir(out) == meta
    assert {k: v for k, v in meta.items() if k != "background"} == m2  # nothing else changed
    assert not (tmp_path / "p.tmp").exists() and not (tmp_path / "p.old").exists()


def test_backfill_of_invalid_directory_raises(tmp_path):
    with pytest.raises(PreviewError):
        backfill_background(tmp_path / "nothing", device="cpu")


def test_backfill_failure_leaves_old_directory(tmp_path, monkeypatch):
    rgb, res, intr = make_inputs()
    out = tmp_path / "p"
    m2 = package_preview(rgb, res, intr, out, background=False)
    monkeypatch.setattr(
        assets, "write_background_files", lambda *a, **k: (_ for _ in ()).throw(OSError("disk"))
    )
    with pytest.raises(OSError):
        backfill_background(out, device="cpu")
    assert validate_dir(out) == m2 and not (tmp_path / "p.tmp").exists()


# ----------------------------------------------------------------------------------------------- API
@pytest.fixture
def client(tmp_path):
    config = ServerConfig(port=PORT, data_dir=tmp_path, stub=True, web_dist=tmp_path / "nodist")
    app = create_app(config)
    with TestClient(app, base_url=f"http://127.0.0.1:{PORT}") as c:
        c.portal.call(app.state.worker.wait_ready, 60)
        c.data_dir = tmp_path
        yield c


def upload(client, seed=0, size=(400, 300)):
    r = client.post("/api/sessions", files={"file": ("p.jpg", jpeg(size, seed))})
    assert r.status_code == 201
    sid = r.json()["id"]
    return sid, wait_state(client, sid, {"ready"})


def strip_layer(client, sid):
    """Turn a session into an M2-era one: no background files and no ``background`` key."""
    d = client.data_dir / "sessions" / sid / "preview"
    for name in BACKGROUND_ASSETS:
        (d / name).unlink(missing_ok=True)
    meta = json.loads((d / "meta.json").read_text())
    meta.pop("background", None)
    (d / "meta.json").write_text(json.dumps(meta))


def test_analyze_emits_background_phase_and_serves_assets(client):
    data = jpeg((400, 300), 3)
    sid = client.post("/api/sessions", files={"file": ("p.jpg", data)}).json()["id"]
    with client.websocket_connect(f"/api/sessions/{sid}/events", headers=HOST) as ws:
        msgs = collect_until_end(ws)
    phases = []
    for m in msgs:
        if m["type"] == "analyze.progress" and (not phases or phases[-1] != m["phase"]):
            phases.append(m["phase"])
    assert "background" in phases and phases.index("depth") < phases.index("background") < phases.index(
        "package"
    )
    body = wait_state(client, sid, {"ready"})
    assert body["background_state"] == "ready"
    bg = body["meta"]["background"]
    pw, ph = body["meta"]["preview_width"], body["meta"]["preview_height"]
    assert (bg["pad_x"], bg["pad_y"]) == pad_sizes(pw, ph, bg["pad_frac"])
    r = client.get(f"/api/sessions/{sid}/assets/bg_depth.f16")
    assert r.status_code == 200 and len(r.content) == bg["width"] * bg["height"] * 2
    assert client.get(f"/api/sessions/{sid}/assets/bg_color.jpg").headers["content-type"] == "image/jpeg"
    assert len(client.get(f"/api/sessions/{sid}/assets/bg_mask.u8").content) == pw * ph


def test_asset_allow_list_is_unchanged_otherwise(client):
    sid, _ = upload(client, 4)
    for name in ("bg_other.jpg", "../meta.json", "bg_color.jpg/..", "original.jpg"):
        assert client.get(f"/api/sessions/{sid}/assets/{name}").status_code in (404, 400)


def wait_bg(client, sid, timeout=30.0):
    t = time.time()
    while time.time() - t < timeout:
        s = client.get(f"/api/sessions/{sid}").json()["background_state"]
        if s == "ready":
            return
        time.sleep(0.05)
    raise AssertionError("background never became ready")


def test_backfill_route_builds_layer_and_emits_event(client):
    sid, _ = upload(client, 5)
    strip_layer(client, sid)
    assert client.get(f"/api/sessions/{sid}").json()["background_state"] == "missing"
    with client.websocket_connect(f"/api/sessions/{sid}/events", headers=HOST) as ws:
        r = client.post(f"/api/sessions/{sid}/background")
        assert r.status_code == 202 and r.json()["state"] in ("queued", "running")
        types = []
        for _ in range(50):
            m = ws.receive_json()
            types.append(m["type"])
            if m["type"] == "background.ready":
                break
    assert types[-1] == "background.ready"
    wait_bg(client, sid)
    # idempotent: nothing left to do
    assert client.post(f"/api/sessions/{sid}/background").json() == {"state": "ready"}


def test_backfill_is_coalesced_and_two_sessions_both_complete(client):
    a, _ = upload(client, 6)
    b, _ = upload(client, 7)
    for sid in (a, b):
        strip_layer(client, sid)
    states = [client.post(f"/api/sessions/{a}/background").json()["state"] for _ in range(3)]
    assert states[0] == "queued" and all(s in ("queued", "running", "ready") for s in states)
    client.post(f"/api/sessions/{b}/background")
    wait_bg(client, a)
    wait_bg(client, b)
    sched = client.app.state.scheduler
    assert not [j for j in getattr(sched, "_queue", []) if j.kind == "background"]


def test_backfill_unknown_or_not_ready_session(client):
    assert client.post("/api/sessions/" + "0" * 64 + "/background").status_code == 404
    assert client.post("/api/sessions/not-an-id/background").status_code == 404


def test_stale_version_is_reported_and_rebuilt(client):
    sid, _ = upload(client, 8)
    d = client.data_dir / "sessions" / sid / "preview"
    meta = json.loads((d / "meta.json").read_text())
    meta["background"]["version"] = 0
    (d / "meta.json").write_text(json.dumps(meta))
    assert client.get(f"/api/sessions/{sid}").json()["background_state"] == "stale"
    client.post(f"/api/sessions/{sid}/background")
    wait_bg(client, sid)
    assert not d.with_name("preview.tmp").exists()


@pytest.mark.gpu
@pytest.mark.slow
def test_background_cost_on_a_12_megapixel_photo(capsys):
    rgb, res, intr = make_inputs(4000, 3000)
    rgb = rgb.cuda()
    res = DepthResult(res.depth.cuda(), res.f_px, res.sky_mask.cuda(), "stub", (3000, 4000), [])
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        package_preview(rgb, res, intr, tmp + "/w")  # warm-up
        ms = package_preview(rgb, res, intr, tmp + "/p")["background"]["ms"]
    with capsys.disabled():
        print("12 MP background stages (ms):", ms)
    assert ms["total"] < 400
