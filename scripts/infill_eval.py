"""Quality evaluation of the infill defaults on real disocclusion masks (M4/T12).

    uv run python scripts/infill_eval.py prepare                      # depth + stand-in + mask per photo and pose
    uv run python scripts/infill_eval.py run --experiment steps       # SDXL grid on the chosen cases
    uv run python scripts/infill_eval.py sheet --experiment steps     # contact sheet (crops around the holes)

Photos come from ``data/samples/`` (local, never committed); everything is written under ``data/eval/`` (git-ignored).
Experiments: ``baseline steps guidance prompt strength dilate match feather margin seeds``. Metrics (no ground truth
exists, so they are indicators, to be read with the sheets): ``seam`` (mean absolute colour step across the mask
edge, 3 px each side), ``sharp`` (Laplacian variance inside the filled area divided by that of the ring around it; 1 =
same texture, low = soft), seconds per generation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
EVAL = ROOT / "data" / "eval"
PHOTOS = [
    "landscape_02.HEIC",
    "landscape_03.JPEG",
    "architecture_01.HEIC",
    "architecture_02.jpg",
    "indoor_01.JPEG",
    "indoor_03.JPEG",
    "fence_01.JPEG",
    "reflections_01.JPEG",
    "portrait_02.jpg",
]
POSES = {"y4": (4.0, 0.0), "y8": (8.0, 0.0), "y8p6": (8.0, 6.0)}
DILATE = 4  # MASK_DILATE_PX; the dilate experiment also writes 0, 2 and 6


# ------------------------------------------------------------------------------------------------ prepare
def prepare(args) -> None:
    import tempfile

    import torch

    from nvs.cache import DepthCache
    from nvs.core.camera import choose_pivot, make_camera, orbit_pose
    from nvs.core.imageio import _to_uint8
    from nvs.core.view import ViewParams
    from nvs.depth.depthpro2 import DepthPro2Backend
    from nvs.infill.masks import inpaint_mask
    from nvs.infill.tiling import PlanOptions, plan_crops
    from nvs.pipeline import analyze_image
    from nvs.preview.assets import package_preview
    from nvs.worker.render_jobs import CACHE, SessionEntry, compose_background

    backend = DepthPro2Backend(model="depthpro2-h")
    backend.load()
    index = []
    for name in PHOTOS:
        path = SAMPLES / name
        if not path.is_file():
            print("missing", name)
            continue
        a = analyze_image(path, lambda: backend, DepthCache(), model_name="depthpro2-h", device="cuda")
        img, intr, depth_res = a.image, a.intrinsics, a.depth
        rgb, depth, f_px = img.rgb, depth_res.depth, depth_res.f_px
        _, H, W = rgb.shape
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            meta = package_preview(rgb, depth_res, intr, sdir / "preview", filename=name, meta=img.meta)
            pivot = choose_pivot(depth, depth_res.sky_mask)
            for pname, (yaw, pitch) in POSES.items():
                R, t = orbit_pose(yaw, pitch, pivot, 0.0, (0.0, 0.0))
                cam = make_camera(R, t, f_px, W, H)
                entry = SessionEntry((0, 0), meta, depth, float(f_px))
                CACHE.clear()
                comp = compose_background(entry, sdir, "cuda", rgb, depth, cam, True, f_px, ViewParams())
                cid = f"{path.stem}_{pname}"
                d = EVAL / "cases" / cid
                d.mkdir(parents=True, exist_ok=True)
                fill = _to_uint8(comp.image).transpose(1, 2, 0)
                Image.fromarray(fill).save(d / "fill.png", compress_level=1)
                Image.fromarray((comp.mask.cpu().numpy() * 255).astype(np.uint8)).save(d / "maskf.png")
                for k in (0, 2, DILATE, 6):
                    m = inpaint_mask(comp.mask, k).cpu().numpy()
                    Image.fromarray((m * 255).astype(np.uint8)).save(d / f"mask{k}.png")
                classes = comp.holes.classes.cpu().numpy()
                mask = inpaint_mask(comp.mask, DILATE).cpu().numpy()
                plan = plan_crops((mask * 255).astype(np.uint8), PlanOptions(), classes=classes)
                row = {
                    "case": cid,
                    "size": [W, H],
                    "mask_fraction": round(float(mask.mean()), 4),
                    "coverage": comp.holes.coverage,
                    "crops": [
                        {"size": c.size, "scale": round(c.scale, 2), "hole_frac": round(c.hole_frac, 3)}
                        for c in plan.crops
                    ],
                    "warnings": plan.warnings,
                    "refused": plan.refused,
                }
                index.append(row)
                print(
                    cid,
                    f"{W}x{H}",
                    f"mask {100 * row['mask_fraction']:.1f}%",
                    [(c["size"], c["scale"]) for c in row["crops"]],
                    plan.warnings,
                    flush=True,
                )
                del comp, entry
                torch.cuda.empty_cache()
    (EVAL / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ run
def metrics(out: np.ndarray, mask: np.ndarray) -> dict:
    import torch
    import torch.nn.functional as F

    m = torch.from_numpy(mask > 0)[None, None].float()
    inner = (m - (-F.max_pool2d(-m, 7, 1, 3))).bool()[0, 0]  # within 3 px inside the edge
    outer = (F.max_pool2d(m, 7, 1, 3) - m).bool()[0, 0]  # within 3 px outside
    ring = (F.max_pool2d(m, 49, 1, 24) - m).bool()[0, 0]
    t = torch.from_numpy(out.astype(np.float32)).permute(2, 0, 1)[None]
    g = t.mean(1, keepdim=True)
    lap = F.conv2d(
        g, torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)[None, None], padding=1
    )[0, 0]
    # the step across the edge: local means (9 px) on both sides, compared where the edge is
    kmask = F.avg_pool2d(m, 9, 1, 4)
    sum_in = F.avg_pool2d(t * m, 9, 1, 4) / kmask.clamp_min(1e-3)
    sum_out = F.avg_pool2d(t * (1 - m), 9, 1, 4) / (1 - kmask).clamp_min(1e-3)
    edge = inner | outer
    seam = float((sum_in - sum_out).abs().mean(1)[0][edge].mean()) if edge.any() else 0.0
    fill = m[0, 0].bool() & ~inner
    sharp = (
        float(lap[fill].var() / lap[ring].var().clamp_min(1e-3))
        if fill.sum() > 50 and ring.sum() > 50
        else float("nan")
    )
    return {"seam": round(seam, 2), "sharp": round(sharp, 2)}


def grid(experiment: str) -> list[dict]:
    base = {"steps": 20, "guidance": 7.5, "strength": 0.9999, "prompt": "", "seed": 1, "dilate": DILATE,
            "match": "lab_meanstd", "feather": 6.0, "margin": 0.35, "crop_max": 1024}  # fmt: skip
    v = lambda **kw: {**base, **kw}  # noqa: E731
    return {
        "baseline": [v()],
        "steps": [v(steps=s, seed=sd) for s in (12, 20, 30) for sd in (1, 2)],
        "guidance": [v(guidance=g) for g in (3.0, 5.0, 7.5, 10.0)],
        "prompt": [v(), v(prompt="__caption__")],
        "strength": [v(strength=s) for s in (0.9999, 0.9, 0.8, 0.6)],
        "dilate": [v(dilate=k) for k in (0, 2, 4, 6)],
        "margin": [v(margin=mg) for mg in (0.2, 0.35, 0.5)] + [v(crop_max=c) for c in (1280, 1536)],
        "seeds": [v(seed=s) for s in (1, 2, 3, 4, 5)],
    }[experiment]


CAPTIONS = {  # hand-written scene captions for the prompt experiment
    "landscape_02": "a wide natural landscape under a clear sky",
    "landscape_03": "a distant landscape, telephoto photo",
    "architecture_01": "an indoor architectural space with walls and a ceiling",
    "architecture_02": "city buildings against the sky",
    "indoor_01": "a dim room interior",
    "indoor_03": "a room interior with furniture",
    "fence_01": "a fence in front of a background",
    "reflections_01": "glass with reflections",
    "portrait_02": "people on a stage",
}


def load_case(cid: str, dilate: int):
    d = EVAL / "cases" / cid
    return np.array(Image.open(d / "fill.png").convert("RGB")), np.array(Image.open(d / f"mask{dilate}.png"))


def window_crop(mask: np.ndarray, size: int = 1024):
    """A native-resolution crop around the densest holes, bypassing the planner (which would downscale real masks)."""
    from nvs.infill.tiling import Crop

    x0, y0, x1, y1 = hole_window(mask, size)
    x1, y1 = min(x1, mask.shape[1]), min(y1, mask.shape[0])
    x0, y0 = x1 - size, y1 - size
    frac = float((mask[y0:y1, x0:x1] > 0).mean())
    return Crop(box=(x0, y0, x1, y1), size=size, scale=1.0, hole_frac=frac, pad=(0, 0, 0, 0))


def run_one(backend, cid: str, p: dict):
    from nvs.infill.composite import CompositeOptions
    from nvs.infill.runner import run_plan

    fill, mask = load_case(cid, p["dilate"])
    crop = window_crop(load_case(cid, DILATE)[1])  # the same window for every setting
    raws: list = []

    class Recorder:
        def run(self, *a, **kw):
            out = backend.run(*a, **kw)
            raws.append(out)
            return out

    image = fill.copy()
    prompt = CAPTIONS.get(cid.rsplit("_", 1)[0], "") if p["prompt"] == "__caption__" else p["prompt"]
    t0 = time.perf_counter()
    run_plan(
        image,
        mask.copy(),
        [crop],
        Recorder(),
        {
            "steps": p["steps"],
            "guidance": p["guidance"],
            "strength": p["strength"],
            "prompt": prompt,
            "seed": p["seed"],
            "preview_every": 0,
        },
        CompositeOptions(match=p["match"], feather_px=p["feather"]),
    )
    x0, y0, x1, y1 = crop.box
    win = (slice(y0, y1), slice(x0, x1))
    return image[win], fill[win], mask[win], crop, raws, time.perf_counter() - t0


def tag(p: dict, experiment: str) -> str:
    keys = {"steps": ("steps", "seed"), "guidance": ("guidance",), "prompt": ("prompt",), "strength": ("strength",),
            "dilate": ("dilate",), "margin": ("margin", "crop_max"), "seeds": ("seed",), "baseline": ("seed",)}[experiment]  # fmt: skip
    return "_".join(f"{k}{p[k]}".replace("__caption__", "cap") for k in keys)


def run(args) -> None:
    from nvs.infill.backends import make_backend

    cases = args.cases or json.loads((EVAL / "chosen.json").read_text())
    out = EVAL / args.experiment
    out.mkdir(parents=True, exist_ok=True)
    backend = make_backend("sdxl")
    backend.load()
    path = out / "metrics.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    done = {(r["case"], r["tag"]) for r in rows}
    for cid in cases:
        for p in grid(args.experiment):
            name = tag(p, args.experiment)
            if (cid, name) in done:
                continue
            image, fill, mask, crop, raws, dt = run_one(backend, cid, p)
            Image.fromarray(image).save(out / f"{cid}__{name}.png", compress_level=1)
            row = {
                "case": cid,
                "tag": name,
                "seconds": round(dt, 2),
                "hole_frac": round(crop.hole_frac, 3),
                **metrics(image, mask),
            }
            rows.append(row)
            path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
            print(row, flush=True)


# ------------------------------------------------------------------------------------------------ composite-only
def composite_only(args) -> None:
    """Colour match and feather change only the composite: reuse one raw model output per case."""
    from nvs.infill.backends import make_backend
    from nvs.infill.composite import CompositeOptions, paste_crop

    cases = args.cases or json.loads((EVAL / "chosen.json").read_text())
    backend = make_backend("sdxl")
    backend.load()
    out = EVAL / "match"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    from dataclasses import replace

    for cid in cases:
        _, fill_w, mask_w, crop, raws, _ = run_one(backend, cid, grid("baseline")[0])
        local = replace(crop, box=(0, 0, crop.size, crop.size))
        for match, feather in [
            ("none", 6.0),
            ("lab_meanstd", 6.0),
            ("poisson", 6.0),
            ("lab_meanstd", 3.0),
            ("lab_meanstd", 10.0),
        ]:
            image = fill_w.copy()
            paste_crop(
                image,
                mask_w,
                local,
                raws[0],
                CompositeOptions(match=match, feather_px=feather, poisson_above_frac=0.0),
                inplace=True,
            )
            name = f"{match}_f{feather:g}"
            Image.fromarray(image).save(out / f"{cid}__{name}.png", compress_level=1)
            row = {"case": cid, "tag": name, **metrics(image, mask_w)}
            rows.append(row)
            print(row, flush=True)
    (out / "metrics.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ sheets
def hole_window(mask: np.ndarray, size: int = 640) -> tuple[int, int, int, int]:
    """A square window around the densest part of the holes (where there is something to look at)."""
    h, w = mask.shape
    s = min(size, h, w)
    import torch
    import torch.nn.functional as F

    m = torch.from_numpy((mask > 0).astype(np.float32))[None, None]
    step = 32
    pooled = F.avg_pool2d(m, s, step)[0, 0]
    iy, ix = divmod(int(pooled.argmax()), pooled.shape[1])
    return ix * step, iy * step, ix * step + s, iy * step + s


def sheet(args) -> None:
    out = EVAL / args.experiment
    rows = json.loads((out / "metrics.json").read_text())
    cases = list(dict.fromkeys(r["case"] for r in rows))
    tags = list(dict.fromkeys(r["tag"] for r in rows))
    cell = 360
    canvas = Image.new("RGB", (cell * (len(tags) + 1), (cell + 18) * len(cases)), "white")
    d = ImageDraw.Draw(canvas)
    for j, cid in enumerate(cases):
        fill, mask = load_case(cid, DILATE)
        x0, y0, x1, y1 = window_crop(mask).box
        y = j * (cell + 18)
        a = np.array(Image.fromarray(fill[y0:y1, x0:x1]).resize((cell, cell)))
        edge = np.array(Image.fromarray(mask[y0:y1, x0:x1]).resize((cell, cell))) > 0
        a[edge] = (a[edge] * 0.5 + np.array([255, 0, 255]) * 0.5).astype(np.uint8)
        canvas.paste(Image.fromarray(a), (0, y + 18))
        d.text((4, y + 4), f"{cid} (stand-in, holes pink)", fill="black")
        for i, t in enumerate(tags, 1):
            p = out / f"{cid}__{t}.png"
            if p.exists():
                canvas.paste(Image.open(p).resize((cell, cell)), (i * cell, y + 18))
            d.text((i * cell + 4, y + 4), t, fill="black")
    dst = EVAL / f"sheet_{args.experiment}.png"
    canvas.save(dst)
    print("wrote", dst, canvas.size)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("--experiment", required=True)
    r.add_argument("--cases", nargs="*")
    c = sub.add_parser("composite")
    c.add_argument("--cases", nargs="*")
    s = sub.add_parser("sheet")
    s.add_argument("--experiment", required=True)
    args = ap.parse_args()
    {"prepare": prepare, "run": run, "composite": composite_only, "sheet": sheet}[args.cmd](args)


if __name__ == "__main__":
    main()
