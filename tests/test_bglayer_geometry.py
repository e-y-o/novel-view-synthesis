import time

import pytest
import torch
from synth import render, scene_sky_tree, scene_two_layers

from nvs.core.camera import make_camera
from nvs.render.bglayer import BgParams, background_geometry

W, H, F = 512, 384, 500.0
SRC = make_camera(torch.eye(3), torch.zeros(3), F, W, H)


def _scene(scene, device="cpu", cam=SRC):
    _, depth, hit = render(scene, cam, device=device)
    sky = ~torch.isfinite(depth)
    depth = torch.where(sky, torch.full_like(depth, 40.0), depth)
    return depth.to(device), sky.to(device), hit.to(device)


def test_card_in_front_of_plane():
    depth, sky, hit = _scene(scene_two_layers())
    g = background_geometry(depth, sky, F, pivot_z=2.0)
    box = hit == 1
    plane = hit == 0
    assert g.m_fg.any()
    assert not (g.m_fg & plane).any(), "the band must never eat the background plane"
    assert (g.m_fg & box).sum() > 0.1 * box.sum() * 0.25
    # the band hugs the card border: its pixels are within r_max of the plane
    ys, xs = torch.nonzero(g.m_fg & box, as_tuple=True)
    assert xs.min() >= 256 - 170 - 1 and xs.max() <= 256 + 170
    # the card centre is untouched
    assert not g.m_fg[H // 2, W // 2]
    inside = g.m_fg
    rel = (g.d_bg[inside] - 4.0).abs() / 4.0
    assert rel.max() < 0.01, "d_bg inside the band is the plane's depth within 1 %"


def test_invariants_and_identity_outside():
    depth, sky, _ = _scene(scene_two_layers())
    g = background_geometry(depth, sky, F, 2.0)
    assert torch.isfinite(g.d_bg).all() and (g.d_bg > 0).all()
    assert torch.equal(g.d_bg[~g.m_fg], depth[~g.m_fg])
    assert (g.d_bg[g.m_fg] >= depth[g.m_fg]).all()


def test_thin_pole_against_sky():
    depth, sky, hit = _scene(scene_sky_tree())
    g = background_geometry(depth, sky, F, 3.0)
    poles = hit >= 1
    assert poles.any()
    assert (g.m_fg & poles).sum() >= 0.95 * poles.sum()
    sky_depth = 40.0
    over_sky = g.m_fg & (depth < sky_depth * 0.5)
    # where the pole overhang sits next to sky the background is the sky depth
    near_sky = g.m_fg & (g.d_bg >= sky_depth * 0.999)
    assert near_sky.sum() > 0
    assert over_sky.sum() > 0
    assert not (g.m_fg & sky).any()


def test_smooth_slanted_floor_has_no_edges():
    ys = torch.arange(H, dtype=torch.float32)[:, None].expand(H, W)
    depth = (
        6.0 * (H / 2) / (ys + 1.0).clamp_min(1.0)
    )  # a ground plane: depth falls smoothly towards the bottom
    depth = depth.clamp(1.0, 30.0)
    g = background_geometry(depth, torch.zeros(H, W, dtype=torch.bool), F, 3.0)
    assert not g.m_fg.any()
    assert torch.equal(g.d_bg, depth)


def test_texture_noise_makes_no_edges():
    gen = torch.Generator().manual_seed(0)
    depth = 3.0 * (1 + (torch.rand(H, W, generator=gen) * 2 - 1) * 0.03)
    g = background_geometry(depth, torch.zeros(H, W, dtype=torch.bool), F, 3.0)
    assert not g.edges.any()
    assert not g.m_fg.any()


def test_radius_monotonic_and_clamped():
    def band_width(z_near, f):
        d = torch.full((64, 400), 4.0)
        d[:, 100:300] = z_near
        g = background_geometry(d, torch.zeros(64, 400, dtype=torch.bool), f, 2.0)
        row = g.m_fg[32, 100:200]  # left half of the card: band starts at its left edge
        return int(row.sum())

    # a bigger depth gap or a longer focal length uncovers a wider strip (until the clamp)
    assert band_width(3.4, 300) <= band_width(2.0, 300) <= band_width(1.0, 300)
    assert band_width(2.0, 150) <= band_width(2.0, 300)
    # clamps: r_min (4 px) and r_max (6 % of the width = 24 px)
    assert 4 <= band_width(3.5, 20) <= 6
    assert band_width(0.5, 1e5) <= 0.06 * 400 + 2


def test_gpu_cpu_agree_on_small_scene():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    depth, sky, _ = _scene(scene_two_layers())
    a = background_geometry(depth, sky, F, 2.0)
    b = background_geometry(depth.cuda(), sky.cuda(), F, 2.0)
    assert torch.equal(a.m_fg, b.m_fg.cpu())
    assert torch.allclose(a.d_bg, b.d_bg.cpu())


@pytest.mark.gpu
@pytest.mark.slow
def test_performance_2048():
    d = torch.full((1536, 2048), 4.0, device="cuda")
    d[300:1200, 400:1500] = 1.5
    d[700:900, 1700:1760] = 2.5
    sky = torch.zeros(1536, 2048, dtype=torch.bool, device="cuda")
    background_geometry(d, sky, 1800.0, 2.0)
    times = []
    for _ in range(5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        background_geometry(d, sky, 1800.0, 2.0)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    med = sorted(times)[2] * 1e3
    print(f"bglayer geometry 2048x1536: {med:.1f} ms")
    assert med < 80


def test_params_are_frozen_defaults():
    p = BgParams()
    assert (p.edge_ratio, p.edge_ratio_weak, p.max_baseline_frac) == (0.08, 0.04, 0.25)
