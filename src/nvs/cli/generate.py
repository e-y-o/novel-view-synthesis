"""``nvs generate``: photo -> novel view with the holes filled by the infill model (M4/T09), in-process.

Same modules as the server (depth backend, ``compose_background``, planner, infill backend, composite), no server.
Residency policy of this single-process path (not the server's): the depth model is unloaded and the cache emptied
before the infill model loads. ``--no-infill`` writes the stand-in only (what ``nvs render --hole background`` does),
``--dry-run`` prints the plan and time estimate and loads no infill model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from nvs.cli.errors import CliError
from nvs.cli.render import (
    DEPTH_MODELS,
    add_depth_args,
    add_intrinsics_args,
    add_pose_args,
)
from nvs.licence import ensure_infill_license, ensure_license


@dataclass
class GenerateReport:
    output: Path | None
    width: int
    height: int
    plan: dict
    timings: dict[str, float] = field(default_factory=dict)  # seconds per stage
    warnings: list[str] = field(default_factory=list)
    seed: int | None = None
    peak_vram_gib: float | None = None
    dry_run: bool = False
    infill: bool = True


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "generate",
        help="render a novel view and fill the holes with the infill model (SDXL)",
        description="Render a novel view at source resolution, fill the holes with the soft stand-in, then "
        "generate the missing pixels with SDXL inpainting. Runs in this process; the depth model is unloaded "
        "before the infill model loads. Needs `uv sync --group infill` and `nvs fetch-model infill` "
        "(or --stub / --no-infill).",
    )
    p.add_argument("image", type=Path, help="input photo (JPEG, PNG, HEIC, WebP)")
    p.add_argument("--out", type=Path, default=None, help="output .png/.jpg (default: <name>-generated.png)")
    add_pose_args(p)
    add_intrinsics_args(p)
    add_depth_args(p)
    g = p.add_argument_group("view")
    g.add_argument("--zoom", type=float, default=1.0, help="virtual zoom (f_scale), 0.5 to 2")
    g.add_argument("--relief", type=float, default=1.0, help="depth strength, 0.25 to 2")
    g = p.add_argument_group("infill")
    g.add_argument("--prompt", default="", help="optional text (at most 200 characters); empty is fine")
    g.add_argument("--seed", type=int, default=None, help="seed (default: random, printed)")
    g.add_argument("--steps", type=int, default=20, help="denoising steps, 10 to 50")
    g.add_argument("--strength", type=float, default=0.9999, help="0.5 to 1")
    g.add_argument("--guidance", type=float, default=7.5, help="guidance scale, 1 to 12")
    g.add_argument("--crop-max", type=int, choices=[1024, 1280, 1536], default=1024)
    g.add_argument("--no-infill", action="store_true", help="stand-in only, no model")
    g.add_argument("--dry-run", action="store_true", help="print the plan and estimate, generate nothing")
    g.add_argument("--save-fill", type=Path, default=None, help="also write the stand-in before infill")
    g.add_argument("--save-mask", type=Path, default=None, help="write the blend mask (8-bit PNG)")
    g.add_argument("--save-plan", type=Path, default=None, help="write the crop plan as JSON")
    g.add_argument("--accept-infill-license", action="store_true", help="accept the infill model licence")
    g = p.add_argument_group("output")
    g.add_argument("--quality", type=int, default=95, help="JPEG quality")
    g.add_argument("--strip-location", action="store_true", help="drop GPS data from the output EXIF")
    g.add_argument("--no-xmp", action="store_true", help="do not embed the generation record (XMP)")
    g = p.add_argument_group("misc")
    g.add_argument("--timings", action="store_true", help="print a per-stage timing table")
    g.add_argument("--device", default="cuda", help="cuda (default) or cpu (needs --depth-file or --stub)")
    g.add_argument("--stub", action="store_true", help="fake depth and fake infill (no GPU, no weights)")
    g.add_argument("-v", "--verbose", action="store_true", help="debug output and tracebacks")
    p.set_defaults(handler=_generate)


def defaults_from_render(args: argparse.Namespace, **over) -> SimpleNamespace:
    """A ``generate`` namespace built from ``nvs render`` arguments (for ``--hole background``)."""
    base = dict(
        out=None,
        zoom=1.0,
        relief=1.0,
        prompt="",
        seed=None,
        steps=20,
        strength=0.9999,
        guidance=7.5,
        crop_max=1024,
        no_infill=True,
        dry_run=False,
        save_fill=None,
        save_mask=None,
        save_plan=None,
        accept_infill_license=False,
        quality=95,
        strip_location=False,
        no_xmp=True,
        timings=False,
        device="cuda",
        stub=False,
        verbose=False,
    )
    ns = SimpleNamespace(**{**base, **vars(args), **over})
    return ns


class _Bar:
    """A step bar on stderr."""

    def __init__(self, enabled: bool):
        self.enabled = enabled and sys.stderr is not None

    def __call__(self, d: dict) -> None:
        if not self.enabled:
            return
        sys.stderr.write(
            f"\r  crop {d['crop']}/{d['crops']} step {d['step']}/{d['steps']}  eta {d['eta_s']:.0f} s   "
        )
        sys.stderr.flush()
        if d["step"] == d["steps"]:
            sys.stderr.write("\n")


def run_generate(args) -> GenerateReport:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import secrets
    from dataclasses import replace

    import numpy as np
    import torch
    from PIL import Image

    from nvs.cache import DepthCache
    from nvs.core.camera import choose_pivot, make_camera, orbit_pose
    from nvs.core.depthmap import apply_relief
    from nvs.core.imageio import _to_uint8
    from nvs.core.view import ViewParams, check_f_scale, check_relief
    from nvs.depth.base import DepthError
    from nvs.infill import model as infill_model
    from nvs.infill.backends import make_backend
    from nvs.infill.backends.base import InfillCancelled, InfillError, InfillParams
    from nvs.infill.composite import CompositeOptions
    from nvs.infill.masks import inpaint_mask
    from nvs.infill.output import generation_info, write_result
    from nvs.infill.runner import run_plan
    from nvs.infill.tiling import PlanOptions, plan_crops
    from nvs.pipeline import PipelineError, analyze_image
    from nvs.preview.assets import PreviewError, package_preview
    from nvs.preview.layout import BACKGROUND_VERSION
    from nvs.worker.render_jobs import CACHE, SessionEntry, compose_background

    path: Path = args.image
    if not path.is_file():
        raise CliError(f"file not found: {path}")
    out = args.out or Path(f"{path.stem}-generated.png")
    if out.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise CliError(f"unsupported output format {out.suffix!r}: use .png, .jpg or .jpeg")
    try:
        check_f_scale(args.zoom)
        check_relief(args.relief)
        view = ViewParams(f_scale=args.zoom, relief=args.relief)
        InfillParams(
            prompt=args.prompt,
            seed=args.seed,
            steps=args.steps,
            strength=args.strength,
            guidance=args.guidance,
        ).validate()
    except ValueError as e:
        raise CliError(str(e), 2) from e
    if not 10 <= args.steps <= 50:
        raise CliError("--steps must be between 10 and 50", 2)
    if not 0.5 <= args.strength <= 1.0:
        raise CliError("--strength must be between 0.5 and 1", 2)
    if not 1.0 <= args.guidance <= 12.0:
        raise CliError("--guidance must be between 1 and 12", 2)
    stub = bool(args.stub)
    device = "cpu" if stub else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise CliError("no CUDA GPU available: use --stub, or --device cpu with --depth-file")
    if device == "cpu" and not stub and args.depth_file is None:
        raise CliError("--device cpu needs --depth-file: the depth model requires a CUDA GPU")
    run_infill = not args.no_infill and not args.dry_run
    if run_infill and not stub:
        if not infill_model.diffusers_installed():
            raise CliError("infill is not installed: run `uv sync --group infill`")
        ensure_infill_license(accept=getattr(args, "accept_infill_license", False))
        try:
            infill_model.require_ready()
        except infill_model.InfillModelError as e:
            raise CliError(str(e)) from e

    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t: dict[str, float] = {}
    warnings: list[str] = []

    def lap(name: str, t0: float) -> float:
        if cuda:
            torch.cuda.synchronize()
        now = time.perf_counter()
        t[name] = t.get(name, 0.0) + now - t0
        return now

    # ---- depth (shared with the server through nvs.pipeline)
    backend = None

    def get_backend():
        nonlocal backend
        if backend is None:
            if stub:
                from nvs.depth.stub import StubDepthBackend

                backend = StubDepthBackend()
            else:
                from nvs.depth.depthpro2 import DepthPro2Backend

                ensure_license(accept=args.accept_license)
                backend = DepthPro2Backend(model=DEPTH_MODELS[args.depth_model])
            backend.load()
        return backend

    depth_array = None
    if args.depth_file is not None:
        try:
            depth_array = np.load(args.depth_file, allow_pickle=False)
        except (OSError, ValueError) as e:
            raise CliError(f"cannot read depth file {args.depth_file.name}: {e}") from e
    t0 = time.perf_counter()
    try:
        analysis = analyze_image(
            path,
            get_backend,
            DepthCache(max_bytes=0) if (args.no_cache or stub) else DepthCache(),
            model_name="stub" if stub else DEPTH_MODELS[args.depth_model],
            device=device,
            override_f_px=args.f_px,
            override_35mm=args.focal_35mm,
            depth_array=depth_array,
        )
    except (PipelineError, DepthError) as e:
        raise CliError(str(e)) from e
    except torch.OutOfMemoryError as e:
        raise CliError("GPU out of memory: close other GPU applications and retry") from e
    t0 = lap("depth", t0)
    img, intr, depth_res = analysis.image, analysis.intrinsics, analysis.depth
    warnings.extend(intr.warnings)
    rgb, depth, f_px = img.rgb, depth_res.depth, depth_res.f_px
    _, H, W = rgb.shape

    # ---- the stand-in: preview assets with the background layer in a temporary session folder
    with tempfile.TemporaryDirectory(prefix="nvs-generate-") as tmp:
        session_dir = Path(tmp)
        try:
            meta = package_preview(
                rgb,
                depth_res,
                intr,
                session_dir / "preview",
                filename=path.name,
                meta=img.meta,
                exif_bytes=img.exif_bytes,
                cached=analysis.cached,
                cache_key=analysis.cache_key,
            )
        except PreviewError as e:
            raise CliError(f"could not prepare the background layer: {e}") from e
        t0 = lap("layer", t0)
        if backend is not None:  # CLI residency policy: depth is freed before the infill model loads
            backend.unload()
            backend = None
        if cuda:
            torch.cuda.empty_cache()
        pivot = choose_pivot(depth, depth_res.sky_mask) if args.pivot == "auto" else float(args.pivot)
        R, tr = orbit_pose(args.yaw, args.pitch, pivot, args.dolly, (args.pan_x, args.pan_y))
        if view.relief != 1.0:
            depth = apply_relief(depth, float(meta.get("pivot_z") or pivot), view.relief)
        cam = make_camera(R, tr, f_px * view.f_scale, W, H)
        entry = SessionEntry((0, 0), meta, depth_res.depth, float(f_px))
        comp = compose_background(entry, session_dir, device, rgb, depth, cam, True, f_px, view)
        fill_u8 = _to_uint8(comp.image).transpose(1, 2, 0).copy()
        mask_bool = inpaint_mask(comp.mask, 2).cpu().numpy()
        classes = comp.holes.classes.cpu().numpy()
        cov = comp.holes.coverage
        del comp, rgb, depth, entry
        CACHE.clear()
        if cuda:
            torch.cuda.empty_cache()
        t0 = lap("compose", t0)

    mask = (mask_bool * 255).astype(np.uint8)
    plan = plan_crops(mask, PlanOptions(crop_max=args.crop_max), classes=classes)
    t0 = lap("plan", t0)
    warnings.extend(f"plan: {w}" for w in plan.warnings)
    plan_json = {
        "crops": [c.__dict__ for c in plan.crops],
        "warnings": plan.warnings,
        "est_seconds": plan.est_seconds,
        "refused": plan.refused,
        "mask_fraction": float(mask_bool.mean()),
        "coverage": cov,
    }
    if args.save_plan:
        args.save_plan.write_text(json.dumps(plan_json, indent=1, default=list), encoding="utf-8")
    report = GenerateReport(
        None, W, H, plan_json, t, warnings, args.seed, dry_run=args.dry_run, infill=run_infill
    )
    if args.dry_run:
        return report
    if plan.refused:
        raise CliError("too much of the picture is missing to invent it: move less (try a smaller yaw/pitch)")

    # ---- infill
    seed = args.seed if args.seed is not None else secrets.randbelow(2**32)
    report.seed = seed
    image = fill_u8.copy()
    fill_alpha = np.zeros(mask.shape, np.float32)
    if run_infill and plan.crops:
        ib = make_backend("stub" if stub else "sdxl")
        ib.load()
        t0 = lap("load_model", t0)
        try:
            run = run_plan(
                image,
                mask.copy(),
                plan.crops,
                ib,
                {
                    "prompt": args.prompt,
                    "seed": seed,
                    "steps": args.steps,
                    "strength": args.strength,
                    "guidance": args.guidance,
                },
                CompositeOptions(),
                plan.est_seconds / max(1, len(plan.crops)),
                on_progress=_Bar(sys.stderr.isatty() if sys.stderr else False),
            )
            fill_alpha = run.fill_alpha
        except InfillCancelled:
            raise CliError("cancelled", 130) from None
        except InfillError as e:
            raise CliError(f"infill failed ({e.code}): {e}") from e
        finally:
            ib.unload()
            if cuda:
                torch.cuda.empty_cache()
        t0 = lap("generate", t0)

    # ---- write
    info = None
    if not args.no_xmp:
        f35 = None
        info = generation_info(
            version=_version(),
            model="stub" if stub else infill_model.MODEL_ID,
            revision="stub-1" if stub else infill_model.MODEL_REVISION,
            seed=seed if run_infill else None,
            steps=args.steps,
            strength=args.strength,
            guidance=args.guidance,
            prompt=args.prompt,
            pose={
                "yaw": args.yaw,
                "pitch": args.pitch,
                "dolly": args.dolly,
                "pan": [args.pan_x, args.pan_y],
                "pivot": round(float(pivot), 3),
                "view": {"f_scale": view.f_scale, "relief": view.relief},
            },
            plan={"crops": len(plan.crops), "warnings": plan.warnings},
            background_version=BACKGROUND_VERSION,
            f_scale=view.f_scale,
            effective_focal_35mm=f35,
        )
    tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    source = replace(img, rgb=torch.empty(0))
    write_result(
        out,
        tensor,
        source=source,
        comment=f"nvs generate yaw={args.yaw:g} pitch={args.pitch:g} f_px={f_px:.1f} ({intr.source})",
        info=info,
        f_scale=view.f_scale,
        strip_location=args.strip_location,
        quality=args.quality,
    )
    if args.save_fill:
        Image.fromarray(fill_u8).save(args.save_fill)
    if args.save_mask:
        Image.fromarray(np.rint(fill_alpha * 255).astype(np.uint8)).save(args.save_mask)
    lap("save", t0)
    report.output = out
    report.peak_vram_gib = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
    return report


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("nvs")
    except PackageNotFoundError:
        return "unknown"


def print_report(r: GenerateReport, timings: bool, file=None) -> None:
    file = file or sys.stdout
    p = r.plan
    n = len(p["crops"])
    if r.dry_run:
        print(f"dry run: {r.width}x{r.height}, {100 * p['mask_fraction']:.1f} % to invent", file=file)
    else:
        what = "generated" if r.infill else "stand-in only"
        print(f"wrote {r.output} ({r.width}x{r.height}, {what})", file=file)
    print(
        f"  plan: {n} crop(s), about {p['est_seconds']:.0f} s"
        + (f", refused: {p['refused']}" if p["refused"] else ""),
        file=file,
    )
    for i, c in enumerate(p["crops"]):
        print(f"    crop {i + 1}: box {tuple(c['box'])}, {c['size']} px, scale {c['scale']:.2f}", file=file)
    if r.seed is not None and r.infill and not r.dry_run:
        print(f"  seed: {r.seed}", file=file)
    if r.peak_vram_gib is not None:
        print(f"  peak VRAM: {r.peak_vram_gib:.2f} GiB", file=file)
    for w in r.warnings:
        print(f"  warning: {w}", file=file)
    if timings:
        print("  stage timings:", file=file)
        for k, v in r.timings.items():
            print(f"    {k:<12}{v * 1000:9.1f} ms", file=file)
        print(f"    {'total':<12}{sum(r.timings.values()) * 1000:9.1f} ms", file=file)


def _generate(args: argparse.Namespace) -> int:
    report = run_generate(args)
    print_report(report, args.timings)
    return 0
