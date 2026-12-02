"""Write synthetic preview assets in the exact M2 contract for frontend work (no model, no server needed).

    uv run python scripts/make_fixture_assets.py [--scenes two_layers room sky_tree] [--size 1024 768]
                                                  [--out web/fixtures]    (or: cd web && npm run fixtures)

Each scene of ``tests/synth.py`` is ray-cast at ``--size`` and packaged with ``nvs.preview.assets.package_preview``,
so ``web/fixtures/<scene>/`` holds ``color.jpg``, ``depth.f16``, ``sky.u8`` and ``meta.json`` exactly as the server
would write them. ``sky_tree`` has thin poles against the sky. The output folder is git-ignored; in dev the files
are served by Vite at ``/fixtures/<scene>/...``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENES = ("two_layers", "room", "sky_tree")


FOREGROUND = {"two_layers": (1,), "room": (2,), "sky_tree": (1, 2, 3, 4, 5)}  # primitive indices to remove


def _oracle_layer(synth, scene, scene_name, width, height, f_px, pw, ph):
    """The exact L1: the scene without its foreground primitives, rendered with a bigger camera (the padded
    canvas has the same principal point and focal length), plus the mask of pixels the foreground hides."""
    import torch

    from nvs.core.camera import make_camera
    from nvs.depth.refine import sky_and_clamp
    from nvs.preview.layout import pad_frac_for, pad_sizes
    from nvs.render.bglayer import BackgroundLayer

    frac = pad_frac_for(f_px, pw)
    px, py = pad_sizes(pw, ph, frac)
    bg_scene = synth.Scene(
        [p for i, p in enumerate(scene.primitives) if i not in FOREGROUND[scene_name]], sky=scene.sky
    )
    big = make_camera(torch.eye(3), torch.zeros(3), f_px, pw + 2 * px, ph + 2 * py)
    color, depth, _ = synth.render(bg_scene, big)
    depth, _, _ = sky_and_clamp(depth)
    cam = make_camera(torch.eye(3), torch.zeros(3), f_px, pw, ph)
    _, _, hit = synth.render(scene, cam, pw, ph)
    fg = torch.zeros(ph, pw, dtype=torch.bool)
    for i in FOREGROUND[scene_name]:
        fg |= hit == i
    return BackgroundLayer(
        c_pad=color,
        d_pad=depth.float(),
        m_fg=fg,
        pad_x=px,
        pad_y=py,
        pad_frac=frac,
        params={"oracle": True},
        ms={"total": 0.0},
    )


def make_fixture(
    scene_name: str, out_dir: Path, width: int = 1024, height: int = 768, layer: str = "oracle"
) -> dict:
    """Render one synthetic scene and write its preview assets to ``out_dir``; returns the meta dict.

    ``layer``: ``oracle`` (exact ground-truth background, default), ``algo`` (the classical layer of
    ``nvs.render.bglayer``) or ``none`` (M2-style assets without ``bg_*`` files).
    """
    sys.path.insert(0, str(ROOT / "tests"))
    import synth
    import torch

    from nvs.core.camera import make_camera
    from nvs.core.types import DepthResult, Intrinsics
    from nvs.depth.refine import sky_and_clamp
    from nvs.preview.assets import package_preview

    scene = getattr(synth, f"scene_{scene_name}")()
    f_px = 0.9 * max(width, height)
    cam = make_camera(torch.eye(3), torch.zeros(3), f_px, width, height)
    color, depth, _ = synth.render(scene, cam, width, height)
    depth, sky, notes = sky_and_clamp(depth)  # sky rays are inf: same clamp the real pipeline applies
    result = DepthResult(depth, f_px, sky, "synthetic", (height, width), notes)
    intrinsics = Intrinsics(f_px, "override", False, [])
    info = package_preview(
        color,
        result,
        intrinsics,
        out_dir,
        filename=f"{scene_name}.synthetic",
        warnings=["synthetic scene (tests/synth.py)", *notes],
        background=layer == "algo",
    )
    if layer == "oracle":
        import json

        from nvs.preview.assets import background_info, write_background_files
        from nvs.preview.layout import validate_dir

        pw, ph = info["preview_width"], info["preview_height"]
        oracle = _oracle_layer(synth, scene, scene_name, width, height, info["f_px_preview"], pw, ph)
        write_background_files(out_dir, oracle, pw, ph)
        info["background"] = background_info(oracle)
        (out_dir / "meta.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        assert validate_dir(out_dir) == info
    return info


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    p.add_argument("--size", nargs=2, type=int, metavar=("W", "H"), default=(1024, 768))
    p.add_argument("--out", type=Path, default=ROOT / "web" / "fixtures")
    p.add_argument(
        "--layer",
        choices=("oracle", "algo", "none", "both"),
        default="both",
        help="background layer: exact oracle (<scene>/), the algorithm's (<scene>_algo/), none, or both (default)",
    )
    args = p.parse_args(argv)
    variants = {"oracle": [("", "oracle")], "algo": [("", "algo")], "none": [("", "none")]}.get(
        args.layer, [("", "oracle"), ("_algo", "algo")]
    )
    for name in args.scenes:
        for suffix, layer in variants:
            info = make_fixture(name, args.out / f"{name}{suffix}", *args.size, layer=layer)
            print(
                f"{name}{suffix}: {info['preview_width']}x{info['preview_height']}, f={info['f_px_source']:.0f} px, "
                f"pivot {info['pivot_z']:.2f} m, layer {layer} -> {args.out / (name + suffix)}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
