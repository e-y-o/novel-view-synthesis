"""Virtual field of view (M3 T08): splat, holes, coverage/limit consistency, golden vectors, API contract."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from starlette.testclient import TestClient
from synth import render, scene_room, scene_two_layers
from test_analyze_api import PORT, jpeg, wait_state

from nvs.api.app import create_app
from nvs.api.config import ServerConfig
from nvs.core.camera import make_camera, orbit_pose, project, transform_to_target, unproject
from nvs.core.view import ViewParams
from nvs.render.holes import classify_holes
from nvs.render.limits import estimate_coverage, limit_orbit
from nvs.render.splat import SplatOptions, splat

W, H, FPX = 320, 240, 280.0
GOLDEN = Path(__file__).parent / "golden" / "camera_vectors_fov.json"


def _scene_arrays(scene):
    cam = make_camera(torch.eye(3), torch.zeros(3), FPX, W, H)
    colour, depth, _ = render(scene, cam)
    depth = torch.where(torch.isfinite(depth), depth, torch.full_like(depth, 40.0))
    return colour, depth


def _splat(colour, depth, R, t, f_scale):
    cam = make_camera(R, t, FPX * f_scale, W, H)
    res = splat(colour, depth, cam, options=SplatOptions(extra_channels=True), src_f_px=FPX)
    return res, classify_holes(res, depth, cam, f_src=FPX)


def test_f_scale_one_equals_the_default_path():
    colour, depth = _scene_arrays(scene_two_layers())
    R, t = orbit_pose(4.0, 1.0, 2.0)
    default = splat(colour, depth, make_camera(R, t, FPX, W, H), options=SplatOptions(extra_channels=True))
    explicit, hm = _splat(colour, depth, R, t, 1.0)
    assert float((default.image - explicit.image).abs().max()) <= 1.0 / 255
    assert torch.equal(default.hole, explicit.hole)
    assert hm.coverage["total"] == pytest.approx(
        classify_holes(default, depth, make_camera(R, t, FPX, W, H)).coverage["total"]
    )


def test_zoom_two_is_a_magnified_central_crop(capsys):
    colour, depth = _scene_arrays(scene_two_layers())
    res, hm = _splat(colour, depth, torch.eye(3), torch.zeros(3), 2.0)
    # the identity render, central 160x120 crop, upsampled 2x (the target pixel (u, v) shows source (u/2 + W/4, ...))
    crop = colour[:, H // 4 : H // 4 + H // 2, W // 4 : W // 4 + W // 2]
    up = F.interpolate(crop[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    interior = ~res.hole
    interior[:8] = interior[-8:] = False
    interior[:, :8] = interior[:, -8:] = False
    mae = float((res.image - up).abs()[:, interior].mean())
    with capsys.disabled():
        print(f"zoom 2 vs magnified crop: MAE {mae:.4f} over {int(interior.sum())} px")
    assert mae < 0.05
    assert hm.coverage["out_of_frame"] == 0


def test_class_three_grows_when_f_scale_shrinks():
    colour, depth = _scene_arrays(scene_room())
    R, t = orbit_pose(3.0, 0.0, 3.0)
    oof = []
    for s in (1.4, 1.0, 0.7, 0.5):
        _, hm = _splat(colour, depth, R, t, s)
        oof.append(hm.coverage["out_of_frame"])
    assert oof == sorted(oof) and oof[-1] > oof[0] + 0.05, oof


def test_project_unproject_round_trip_with_f_scale():
    f_src, f_scale = 500.0, 1.7
    u, v, z = torch.tensor([10.0, 300.0]), torch.tensor([20.0, 200.0]), torch.tensor([3.0, 9.0])
    X, Y, Z = unproject(u, v, z, f_src, 640, 480)
    ut, vt = project(X, Y, Z, f_src * f_scale, 640, 480)
    cx, cy = (640 - 1) / 2, (480 - 1) / 2
    assert torch.allclose(ut, cx + (u - cx) * f_scale, atol=1e-4)
    assert torch.allclose(vt, cy + (v - cy) * f_scale, atol=1e-4)


# ---------------------------------------------------------------------------------------- consistency
@pytest.mark.parametrize("f_scale", [0.7, 1.0, 1.4])
def test_coverage_estimate_matches_the_full_render(f_scale):
    colour, depth = _scene_arrays(scene_two_layers())
    R, t = orbit_pose(6.0, 2.0, 2.0)
    est = estimate_coverage(depth, FPX, R, t, view=ViewParams(f_scale))["total"]
    _, hm = _splat(colour, depth, R, t, f_scale)
    assert abs(est - hm.coverage["total"]) <= 0.03  # the M1 tolerance


def test_limit_follows_the_view():
    _, depth = _scene_arrays(scene_two_layers())
    wide = limit_orbit(depth, FPX, 14.0, 0.0, 2.0, view=ViewParams(0.6), count_out_of_frame=True)
    tight = limit_orbit(depth, FPX, 14.0, 0.0, 2.0, view=ViewParams(1.6), count_out_of_frame=True)
    assert wide.scale <= tight.scale  # wider view = more out-of-frame area = tighter limit
    assert (
        limit_orbit(depth, FPX, 14.0, 0.0, 2.0).scale
        == limit_orbit(depth, FPX, 14.0, 0.0, 2.0, view=ViewParams(1.0)).scale
    )


def test_view_params_validation():
    for bad in (0.49, 2.01, float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError):
            ViewParams(bad)
    assert (
        ViewParams.from_dict(None).f_scale == 1.0 and ViewParams.from_dict({"f_scale": 1.25}).f_scale == 1.25
    )


# ------------------------------------------------------------------------------------------- goldens
def test_golden_fov_vectors_match_the_python_camera():
    doc = json.loads(GOLDEN.read_text())
    assert len(doc["cases"]) >= 24 and {c["f_scale"] for c in doc["cases"]} - {1.0}
    for case in doc["cases"]:
        Wc, Hc = case["width"], case["height"]
        R = torch.tensor(case["R"], dtype=torch.float64)
        t = torch.tensor(case["t"], dtype=torch.float64)
        assert case["f_target"] == pytest.approx(case["f_src"] * case["f_scale"], rel=1e-12)
        for p in case["pixels"]:
            P = torch.stack(
                [
                    torch.tensor(a, dtype=torch.float64)
                    for a in unproject(p["u"], p["v"], p["z"], case["f_src"], Wc, Hc)
                ]
            )
            Q = transform_to_target(P, R, t)
            ut, vt = project(Q[0], Q[1], Q[2], case["f_target"], Wc, Hc)
            assert float(ut) == pytest.approx(p["u_t"], abs=1e-6) and float(vt) == pytest.approx(
                p["v_t"], abs=1e-6
            )
            assert float(Q[2]) == pytest.approx(p["z_t"], abs=1e-9)
        i = case["identity"]
        cx = (Wc - 1) / 2
        assert i["u_t"] == pytest.approx(cx + (i["u"] - cx) * case["f_scale"], abs=1e-9)


def test_original_golden_file_is_untouched():
    doc = json.loads((GOLDEN.parent / "camera_vectors.json").read_text())
    assert len(doc["cases"]) == 36


# ------------------------------------------------------------------------------------------------- API
@pytest.fixture
def client(tmp_path):
    config = ServerConfig(port=PORT, data_dir=tmp_path, stub=True, web_dist=tmp_path / "nodist")
    app = create_app(config)
    with TestClient(app, base_url=f"http://127.0.0.1:{PORT}") as c:
        c.portal.call(app.state.worker.wait_ready, 60)
        yield c


def _sid(client, seed=0):
    sid = client.post("/api/sessions", files={"file": ("p.jpg", jpeg((400, 300), seed))}).json()["id"]
    wait_state(client, sid, {"ready"})
    return sid


def _pose(**extra):
    R, t = orbit_pose(5.0, 0.0, 3.0)
    return {"R": R.tolist(), "t": t.tolist(), **extra}


@pytest.mark.parametrize("bad", [0.4, 2.5, -1, "wide"])
def test_api_rejects_bad_f_scale(client, bad):
    sid = _sid(client, 1)
    for path, body in (
        ("coverage", _pose(view={"f_scale": bad})),
        ("render", _pose(view={"f_scale": bad}, size="preview")),
        ("limit", {"orbit": {"yaw_deg": 5, "pivot_z": 3.0}, "view": {"f_scale": bad}}),
    ):
        r = client.post(f"/api/sessions/{sid}/{path}", json=body)
        assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request", (path, r.text)


def test_api_accepts_view_everywhere_and_it_changes_the_result(client):
    sid = _sid(client, 2)
    base = client.post(f"/api/sessions/{sid}/coverage", json=_pose()).json()["coverage"]
    same = client.post(f"/api/sessions/{sid}/coverage", json=_pose(view={"f_scale": 1.0})).json()["coverage"]
    wide = client.post(f"/api/sessions/{sid}/coverage", json=_pose(view={"f_scale": 0.6})).json()["coverage"]
    assert same == base and wide["out_of_frame"] > base["out_of_frame"]
    lim = client.post(
        f"/api/sessions/{sid}/limit", json={"orbit": {"yaw_deg": 5, "pivot_z": 3.0}, "view": {"f_scale": 0.8}}
    )
    assert lim.status_code == 200
    r1 = client.post(f"/api/sessions/{sid}/render", json=_pose(size="preview")).json()
    r2 = client.post(f"/api/sessions/{sid}/render", json=_pose(size="preview", view={"f_scale": 1.0})).json()
    r3 = client.post(f"/api/sessions/{sid}/render", json=_pose(size="preview", view={"f_scale": 1.5})).json()
    assert r1["url"] == r2["url"] and r3["url"] != r1["url"]
