"""Depth strength (relief) on the server side (M3 T09): the remap, validation, plumbing and the effects."""

import math

import pytest
import torch
from starlette.testclient import TestClient
from synth import render, scene_two_layers
from test_analyze_api import PORT, jpeg, wait_state

from nvs.api.app import create_app
from nvs.api.config import ServerConfig
from nvs.core.camera import make_camera, orbit_pose
from nvs.core.depthmap import (
    RELIEF_MAX_Z,
    RELIEF_MIN_Z,
    apply_relief,
    check_relief,
    orbit_pivot_for_relief,
)
from nvs.core.view import ViewParams
from nvs.render.holes import classify_holes
from nvs.render.limits import estimate_coverage
from nvs.render.splat import SplatOptions, splat

W, H, FPX = 320, 240, 280.0


# ---------------------------------------------------------------------------------------- the remap
def test_identity_flat_and_values():
    z = torch.tensor([0.3, 1.0, 2.5, 9.0, 80.0])
    p = 2.5
    assert apply_relief(z, p, 1.0) is z
    assert torch.allclose(apply_relief(z, p, 0.0), torch.full_like(z, p))
    # a few exact values: p * (z / p) ** s
    out = apply_relief(torch.tensor([5.0, 1.25]), 2.5, 2.0)
    assert torch.allclose(out, torch.tensor([10.0, 0.625]), atol=1e-5)
    assert float(apply_relief(torch.tensor([p]), p, 1.7)) == pytest.approx(
        p, rel=1e-6
    )  # p is the fixed point


@pytest.mark.parametrize("s", [0.0, 0.3, 0.9, 1.0, 1.5, 2.0])
def test_monotone_positive_finite_on_extremes(s):
    z = torch.logspace(-3, 6, 200)  # includes values far outside the clamp
    out = apply_relief(z, 3.0, s)
    assert torch.isfinite(out).all() and (out > 0).all()
    if s != 1.0:  # s = 1 is the identity and returns its input untouched, clamp and all
        assert out.min() >= RELIEF_MIN_Z and out.max() <= RELIEF_MAX_Z
    assert (out[1:] >= out[:-1]).all()


def test_composition():
    z = torch.logspace(-0.5, 2, 50)
    a, b = 0.7, 1.6
    twice = apply_relief(apply_relief(z, 4.0, a), 4.0, b)
    once = apply_relief(z, 4.0, a * b)
    mid = (z > 0.3) & (z < 60)  # away from the clamp
    assert torch.allclose(twice[mid], once[mid], rtol=1e-4)


def test_sky_clamp_stays_far_and_float16_safe():
    p99 = 8.0
    sky = torch.tensor([4 * p99])
    out = apply_relief(sky, 3.0, 2.0)
    assert float(out) == pytest.approx(3.0 * (4 * p99 / 3.0) ** 2, rel=1e-5) and float(out) < 65000
    assert torch.isfinite(out.half()).all()


def test_validation_and_pivot_mapping():
    for bad in (-0.1, 2.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            check_relief(bad)
        with pytest.raises(ValueError):
            ViewParams(relief=bad)
    with pytest.raises(ValueError):
        apply_relief(torch.ones(2), 0.0, 1.0)
    assert orbit_pivot_for_relief(2.0, 3.0, 1.0) == 2.0
    assert orbit_pivot_for_relief(2.0, 3.0, 0.0) == pytest.approx(3.0)
    assert orbit_pivot_for_relief(3.0, 3.0, 1.7) == pytest.approx(3.0)


def test_the_orbit_centre_stays_on_the_same_scene_point():
    """The pivot point maps to p*(z0/p)^s on the optical axis; orbiting about that keeps it centred."""
    p, s, z0 = 3.0, 1.5, 2.0
    new_pivot = orbit_pivot_for_relief(z0, p, s)
    assert new_pivot == pytest.approx(float(apply_relief(torch.tensor([z0]), p, s)))
    R, t = orbit_pose(12.0, 4.0, new_pivot)
    P = torch.tensor([0.0, 0.0, new_pivot])  # the remapped scene point
    Q = (P - t) @ R  # in the target camera frame
    assert abs(float(Q[0])) < 1e-4 and abs(float(Q[1])) < 1e-4  # still on the principal point


# ------------------------------------------------------------------------------------------ effects
def _scene():
    cam = make_camera(torch.eye(3), torch.zeros(3), FPX, W, H)
    colour, depth, _ = render(scene_two_layers(), cam)
    return colour, torch.where(torch.isfinite(depth), depth, torch.full_like(depth, 40.0))


def _holes(colour, depth, R, t, f=FPX):
    cam = make_camera(R, t, f, W, H)
    res = splat(colour, depth, cam, options=SplatOptions(extra_channels=True))
    return classify_holes(res, depth, cam).coverage["total"]


def test_flat_relief_has_no_disocclusion_holes_at_yaw_10():
    colour, depth = _scene()
    p = 2.5
    flat = apply_relief(depth, p, 0.0)
    R, t = orbit_pose(10.0, 0.0, p)
    assert _holes(colour, depth, R, t) > 0.02
    # a flat card: orbiting about p only rotates it. Only out-of-frame can remain.
    cam = make_camera(R, t, FPX, W, H)
    res = splat(colour, flat, cam, options=SplatOptions(extra_channels=True))
    cov = classify_holes(res, flat, cam).coverage
    assert cov["disocclusion"] + cov["stretch"] < 0.005, cov


def test_holes_grow_with_relief():
    colour, depth = _scene()
    p = 2.5
    R, t = orbit_pose(6.0, 0.0, p)
    fractions = [_holes(colour, apply_relief(depth, p, s), R, t) for s in (0.5, 1.0, 1.5)]
    assert fractions == sorted(fractions) and fractions[-1] > fractions[0], fractions


@pytest.mark.parametrize("s", [0.5, 1.0, 1.5])
def test_coverage_estimate_matches_the_full_render(s):
    colour, depth = _scene()
    p = 2.5
    R, t = orbit_pose(6.0, 2.0, orbit_pivot_for_relief(2.5, p, s))
    est = estimate_coverage(depth, FPX, R, t, view=ViewParams(relief=s), relief_ref=p)["total"]
    full = _holes(colour, apply_relief(depth, p, s), R, t)
    assert abs(est - full) <= 0.03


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


@pytest.mark.parametrize("bad", [-0.1, 2.5, "x"])
def test_api_rejects_bad_relief(client, bad):
    sid = _sid(client, 1)
    for path, body in (
        ("coverage", _pose(view={"relief": bad})),
        ("render", _pose(view={"relief": bad}, size="preview")),
        ("limit", {"orbit": {"yaw_deg": 5, "pivot_z": 3.0}, "view": {"relief": bad}}),
    ):
        r = client.post(f"/api/sessions/{sid}/{path}", json=body)
        assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request", (path, r.text)


def test_api_relief_plumbing(client):
    sid = _sid(client, 2)
    base = client.post(f"/api/sessions/{sid}/coverage", json=_pose()).json()["coverage"]
    same = client.post(f"/api/sessions/{sid}/coverage", json=_pose(view={"relief": 1.0})).json()["coverage"]
    flat = client.post(f"/api/sessions/{sid}/coverage", json=_pose(view={"relief": 0.0})).json()["coverage"]
    assert same == base
    assert flat["total"] <= base["total"]
    lim = client.post(
        f"/api/sessions/{sid}/limit", json={"orbit": {"yaw_deg": 20, "pivot_z": 3.0}, "view": {"relief": 1.5}}
    )
    assert lim.status_code == 200
    a = client.post(f"/api/sessions/{sid}/render", json=_pose(size="preview")).json()
    b = client.post(f"/api/sessions/{sid}/render", json=_pose(size="preview", view={"relief": 1.0})).json()
    c = client.post(f"/api/sessions/{sid}/render", json=_pose(size="preview", view={"relief": 0.0})).json()
    assert a["url"] == b["url"] and c["url"] != a["url"]
    # the cached analysis never holds relief: the preview assets are the true depth
    meta = client.get(f"/api/sessions/{sid}").json()["meta"]
    assert "relief" not in str(meta)
