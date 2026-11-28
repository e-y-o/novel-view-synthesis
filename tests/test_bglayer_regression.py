"""Regression floors for the classical background layer (M3 T14): quality against ground truth.

The measured values (M3 T02/T03, RTX 5070 Ti, CPU gives the same numbers) are the expected values; the floors have
a 10 % margin, so a change in ``bglayer.py`` that makes the fill worse fails loudly. Numbers: colour PSNR inside the
band, dB: card on plane 17.4, pole on sky 20.1, room 18.2; ring depth error of the padding, median relative:
floor+wall 0.0 %, floor only 1.5 %.
"""

import pytest
import torch
from synth import Box, Plane, Scene, Texture, psnr, render, scene_room, scene_sky_tree

from nvs.core.camera import make_camera
from nvs.render.bglayer import background_colour, background_geometry

W, H, FPX = 512, 384, 460.0
CAM = make_camera(torch.eye(3), torch.zeros(3), FPX, W, H)
EXPECTED_PSNR = {"card": 17.4, "pole": 20.1, "room": 18.2}
MARGIN = 0.9


def _card(with_card):
    plane = Plane((0, 0, 4.0), (0, 0, -1.0), Texture((0.2, 0.7, 0.3), (0.15, 0.4, 0.8), cell=0.12, seed=11))
    card = Box(
        (-0.5, -0.5, 1.5), (0.5, 0.5, 1.6), Texture((0.9, 0.05, 0.05), (0.8, 0.1, 0.1), cell=0.3, seed=12)
    )
    return Scene([plane, card] if with_card else [plane])


def _case(name):
    if name == "card":
        scene, truth_scene, pivot, keep = _card(True), _card(False), 2.0, lambda h: h >= 1
    elif name == "pole":
        scene = scene_sky_tree()
        truth_scene, pivot, keep = Scene([scene.primitives[0]], sky=True), 3.0, lambda h: h >= 1
    else:
        scene = scene_room()
        truth_scene, pivot, keep = Scene(scene.primitives[:2]), 3.0, lambda h: h == 2
    colour, depth, hit = render(scene, CAM)
    truth, truth_depth, _ = render(truth_scene, CAM)
    sky = ~torch.isfinite(depth)
    depth = torch.where(sky, torch.full_like(depth, 40.0), depth)
    truth_depth = torch.where(torch.isfinite(truth_depth), truth_depth, torch.full_like(truth_depth, 40.0))
    g = background_geometry(depth, sky, FPX, pivot)
    return colour, truth, truth_depth, g, g.m_fg & keep(hit)


@pytest.mark.parametrize("name", ["card", "pole", "room"])
def test_colour_psnr_floor(name):
    colour, truth, _, g, inside = _case(name)
    p = psnr(background_colour(colour, g), truth, inside)
    assert p >= EXPECTED_PSNR[name] * MARGIN, f"{name}: {p:.2f} dB"


@pytest.mark.parametrize("name", ["card", "pole", "room"])
def test_background_depth_error_is_small_inside_the_band(name):
    _, _, truth_depth, g, inside = _case(name)
    rel = ((g.d_bg - truth_depth).abs() / truth_depth)[inside]
    assert float(rel.median()) < 0.05, f"{name}: median {float(rel.median()):.3f}"
    assert float(rel.quantile(0.9)) < 0.25


def test_colour_does_not_leak_the_foreground():
    colour, truth, _, g, inside = _case("card")
    out = background_colour(colour, g)
    mean_out, mean_truth = out[:, inside].mean(1), truth[:, inside].mean(1)
    assert float((mean_out - mean_truth).abs().max()) < 0.06
