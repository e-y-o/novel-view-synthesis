import pytest
import torch
from synth import Plane, Scene, Texture, render, scene_room

from nvs.core.camera import make_camera
from nvs.preview.layout import PAD_MAX, PAD_MIN, pad_frac_for
from nvs.render.bglayer import PadParams, build_background, pad_background, pad_sizes

W, H, FPX = 320, 240, 300.0


def _truth(scene):
    """The frame and the ring around it rendered with one bigger camera (same f, same principal point)."""
    px, py = pad_sizes(W, H, pad_frac_for(FPX, W))
    big = make_camera(torch.eye(3), torch.zeros(3), FPX, W + 2 * px, H + 2 * py)
    colour, depth, _ = render(scene, big)
    sky = ~torch.isfinite(depth)
    depth = torch.where(sky, torch.full_like(depth, 40.0), depth)
    return colour, depth, sky, px, py


def _ring(Hp, Wp, px, py):
    m = torch.ones(Hp, Wp, dtype=torch.bool)
    m[py:-py, px:-px] = False
    return m


def test_sizes_symmetry_and_exact_centre():
    colour, depth, sky, px, py = _truth(scene_room())
    c = colour[:, py:-py, px:-px].contiguous()
    d = depth[py:-py, px:-px].contiguous()
    c_pad, d_pad, ax, ay = pad_background(c, d, FPX)
    assert (ax, ay) == (px, py) == pad_sizes(W, H, pad_frac_for(FPX, W))
    assert c_pad.shape == (3, H + 2 * py, W + 2 * px) and d_pad.shape == (H + 2 * py, W + 2 * px)
    assert torch.equal(c_pad[:, py:-py, px:-px], c)
    assert torch.equal(d_pad[py:-py, px:-px], d)


@pytest.mark.parametrize("mode", ["inv_linear", "reflect", "replicate"])
def test_depth_is_finite_positive_f16_safe(mode):
    colour, depth, sky, px, py = _truth(scene_room())
    _, d_pad, _, _ = pad_background(
        colour[:, py:-py, px:-px], depth[py:-py, px:-px], FPX, PadParams(depth_mode=mode)
    )
    assert torch.isfinite(d_pad).all() and (d_pad > 0).all()
    assert torch.isfinite(d_pad.half().float()).all() and d_pad.max() <= 60000


def test_depth_mode_comparison_table(capsys):
    """The numbers behind the default: relative depth error in the ring, for each scene."""
    room = scene_room()
    scenes = {
        "room (floor+wall)": room,
        "plane": Scene([Plane((0, 0, 4.0), (0, 0, -1.0), Texture((0.5, 0.5, 0.5), (0.4, 0.4, 0.4)))]),
        "floor only": Scene([room.primitives[0]], sky=True),
    }
    rows = {}
    for name, scene in scenes.items():
        colour, depth, sky, px, py = _truth(scene)
        ring = _ring(*depth.shape, px, py) & ~sky
        for mode in ("inv_linear", "reflect", "replicate"):
            _, d_pad, _, _ = pad_background(
                colour[:, py:-py, px:-px], depth[py:-py, px:-px], FPX, PadParams(depth_mode=mode)
            )
            err = ((d_pad - depth).abs() / depth)[ring]
            rows[(name, mode)] = (float(err.median()), float(err.quantile(0.9)))
    with capsys.disabled():
        for (name, mode), (med, p90) in rows.items():
            print(f"pad depth {name:18s} {mode:10s} median {100 * med:6.2f} %  p90 {100 * p90:6.2f} %")
    assert rows[("plane", "inv_linear")][0] <= rows[("plane", "reflect")][0]
    assert rows[("room (floor+wall)", "inv_linear")][0] < 0.05
    assert rows[("floor only", "inv_linear")][1] <= rows[("floor only", "replicate")][1]


def test_floor_does_not_fold_back():
    room = scene_room()
    colour, depth, sky, px, py = _truth(Scene([room.primitives[0]], sky=True))
    _, d_pad, _, _ = pad_background(colour[:, py:-py, px:-px], depth[py:-py, px:-px], FPX)
    col = d_pad[:, d_pad.shape[1] // 2]
    bottom = col[-py + 1 :]  # (skip the join) going down the floor gets nearer: no fold back
    assert (bottom[1:] <= bottom[:-1] + 1e-4).all()


def test_sky_border_continues_as_sky_depth():
    c = torch.rand(3, H, W)
    d = torch.full((H, W), 40.0)
    c_pad, d_pad, px, py = pad_background(c, d, FPX)
    assert torch.allclose(d_pad, torch.full_like(d_pad, 40.0))
    assert torch.isfinite(c_pad).all() and c_pad.min() >= 0 and c_pad.max() <= 1


def test_colour_pad_gets_blurrier_outward():
    c = torch.rand(3, H, W, generator=torch.Generator().manual_seed(3))
    d = torch.full((H, W), 3.0)
    c_pad, _, px, py = pad_background(c, d, FPX)
    near = c_pad[:, py + 10 : py + H - 10, px - 4 : px].std()
    far = c_pad[:, py + 10 : py + H - 10, 0:6].std()
    assert far < near < c.std()


def test_build_background_end_to_end_and_timing():
    colour, depth, sky, px, py = _truth(scene_room())
    c = colour[:, py:-py, px:-px].contiguous()
    d = depth[py:-py, px:-px].contiguous()
    layer = build_background(c, d, sky[py:-py, px:-px], FPX, 3.0)
    assert layer.pad_x == px and layer.pad_y == py
    assert set(layer.ms) >= {"geometry", "colour", "pad", "total"}
    assert layer.color_u8().shape == (H + 2 * py, W + 2 * px, 3)
    assert torch.isfinite(layer.d_pad).all()


@pytest.mark.gpu
@pytest.mark.slow
def test_build_performance_2048(capsys):
    d = torch.full((1536, 2048), 4.0, device="cuda")
    d[300:1200, 400:1500] = 1.5
    d[700:900, 1700:1760] = 2.5
    sky = torch.zeros(1536, 2048, dtype=torch.bool, device="cuda")
    col = torch.rand(3, 1536, 2048, device="cuda")
    build_background(col, d, sky, 1800.0, 2.0)
    runs = sorted((build_background(col, d, sky, 1800.0, 2.0).ms for _ in range(5)), key=lambda r: r["total"])
    with capsys.disabled():
        print("build_background 2048x1536 (ms):", runs[2])
    assert runs[2]["total"] < 400


def test_pad_frac_formula():
    assert pad_frac_for(100, 1000) == PAD_MIN  # wide angle: the minimum
    assert pad_frac_for(5000, 1000) == PAD_MAX  # tele: the cap
    assert pad_frac_for(1.0 * 2048 * 0.86, 2048) == pytest.approx(0.21, abs=0.011)  # ~31 mm eq.
    fr = [pad_frac_for(f, 1000) for f in range(200, 3000, 100)]
    assert fr == sorted(fr)  # monotone in focal length
    px, py = pad_sizes(2048, 1536, 0.22)
    assert (px, py) == (451, 338) and isinstance(px, int)
