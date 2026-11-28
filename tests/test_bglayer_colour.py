import time

import pytest
import torch
import torch.nn.functional as F
from synth import Box, Plane, Scene, Texture, psnr, render, scene_room, scene_sky_tree, scene_two_layers

from nvs.core.camera import make_camera
from nvs.render.bglayer import (
    background_colour,
    background_colour_fallback,
    background_geometry,
)

W, H, FPX = 512, 384, 460.0
CAM = make_camera(torch.eye(3), torch.zeros(3), FPX, W, H)


def _clamp_sky(depth):
    sky = ~torch.isfinite(depth)
    return torch.where(sky, torch.full_like(depth, 40.0), depth), sky


def _eval(scene, truth_scene, pivot=2.0, keep=lambda hit: hit >= 1):
    colour, depth, hit = render(scene, CAM)
    truth, _, _ = render(truth_scene, CAM)
    depth, sky = _clamp_sky(depth)
    g = background_geometry(depth, sky, FPX, pivot)
    c_bg = background_colour(colour, g)
    inside = g.m_fg & keep(hit)
    return colour, truth, c_bg, g, inside


def _blur_whole(colour, sigma=8.0):
    k = torch.arange(-24, 25, dtype=torch.float32)
    k = torch.exp(-0.5 * (k / sigma) ** 2)
    k = k / k.sum()
    x = colour[None]
    x = F.conv2d(
        F.pad(x, (24, 24, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3
    )
    x = F.conv2d(
        F.pad(x, (0, 0, 24, 24), mode="replicate"), k.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3
    )
    return x[0]


def _card_scene(with_card=True):
    plane = Plane((0, 0, 4.0), (0, 0, -1.0), Texture((0.2, 0.7, 0.3), (0.15, 0.4, 0.8), cell=0.12, seed=11))
    card = Box(
        (-0.5, -0.5, 1.5), (0.5, 0.5, 1.6), Texture((0.9, 0.05, 0.05), (0.8, 0.1, 0.1), cell=0.3, seed=12)
    )
    return Scene([plane, card] if with_card else [plane])


def test_no_red_leaks_into_the_band():
    colour, truth, c_bg, g, inside = _eval(_card_scene(), _card_scene(False))
    assert inside.sum() > 500
    mean_bg = c_bg[:, inside].mean(dim=1)
    mean_truth = truth[:, inside].mean(dim=1)
    # red card, green/blue plane: the fill must not carry red; channel difference to the truth stays small
    assert (mean_bg - mean_truth).abs().max() < 0.06
    assert mean_bg[0] < mean_truth[0] + 0.05


PSNR_CASES = {}


@pytest.mark.parametrize(
    "name",
    ["card", "pole", "room"],
)
def test_psnr_beats_fallback_and_blurred_whole_image(name):
    if name == "card":
        colour, truth, c_bg, g, inside = _eval(_card_scene(), _card_scene(False))
    elif name == "pole":
        sc = scene_sky_tree()
        truth_sc = Scene([sc.primitives[0]], sky=True)
        colour, truth, c_bg, g, inside = _eval(sc, truth_sc, pivot=3.0)
    else:
        sc = scene_room()
        truth_sc = Scene(sc.primitives[:2])
        colour, truth, c_bg, g, inside = _eval(sc, truth_sc, pivot=3.0, keep=lambda hit: hit == 2)
    assert inside.sum() > 200, name
    p_new = psnr(c_bg, truth, inside)
    p_fb = psnr(background_colour_fallback(colour, g), truth, inside)
    p_blur = psnr(_blur_whole(colour), truth, inside)
    print(f"PSNR {name}: pyramid {p_new:.2f} dB, fallback {p_fb:.2f} dB, blurred whole image {p_blur:.2f} dB")
    assert p_new > p_fb
    assert p_new > p_blur


def test_stripes_continue_behind_a_pole():
    # horizontal stripes on the wall behind a vertical pole: the filled rows must keep the stripe pattern
    ys = torch.arange(H, dtype=torch.float32)[:, None].expand(H, W)
    stripes = (0.5 + 0.4 * torch.sin(ys / 6.0))[None].expand(3, H, W).clone()
    depth = torch.full((H, W), 4.0)
    stripes[:, :, 250:262] = 0.1
    depth[:, 250:262] = 1.5
    g = background_geometry(depth, torch.zeros(H, W, dtype=torch.bool), FPX, 2.0)
    c_bg = background_colour(stripes, g)
    row_true = stripes[0, :, 100]
    row_fill = c_bg[0, :, 256]
    corr = torch.corrcoef(torch.stack([row_true, row_fill]))[0, 1]
    assert g.m_fg[:, 256].all()
    assert corr > 0.9, float(corr)


def test_invariants():
    colour, _, c_bg, g, _ = _eval(_card_scene(), _card_scene(False))
    assert torch.isfinite(c_bg).all()
    assert c_bg.min() >= 0 and c_bg.max() <= 1
    assert torch.equal(c_bg[:, ~g.m_fg], colour[:, ~g.m_fg])


def test_no_band_returns_input():
    colour = torch.rand(3, 32, 32)
    g = background_geometry(torch.full((32, 32), 3.0), torch.zeros(32, 32, dtype=torch.bool), 100.0, 2.0)
    assert torch.equal(background_colour(colour, g), colour)


@pytest.mark.gpu
@pytest.mark.slow
def test_performance_2048():
    d = torch.full((1536, 2048), 4.0, device="cuda")
    d[300:1200, 400:1500] = 1.5
    d[700:900, 1700:1760] = 2.5
    sky = torch.zeros(1536, 2048, dtype=torch.bool, device="cuda")
    col = torch.rand(3, 1536, 2048, device="cuda")
    g = background_geometry(d, sky, 1800.0, 2.0)
    background_colour(col, g)
    ts = []
    for _ in range(5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        background_colour(col, g)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    med = sorted(ts)[2] * 1e3
    print(f"bglayer colour 2048x1536: {med:.1f} ms")
    assert med < 120
