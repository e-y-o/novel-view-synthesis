"""Depth-worker jobs of the infill flow (M4/T08): ``infill_compose`` and ``infill_save``.

``infill_compose`` renders the view at source resolution with the background layer (the M3 stand-in) and writes the
files the infill worker reads under ``<session>/work/<job>/``: ``fill.png`` (stand-in, uint8), ``mask.png`` (binary
inpaint mask: ``mask > 0.5`` dilated by ``dilate`` px, default 4), ``maskf.png`` (the float mask, 8 bit) and ``classes.png``
(hole classes). ``infill_save`` writes the result PNG (source EXIF carried by ``save_image``) plus the stand-in and
the blend mask next to it. Both run in the depth worker because the image helpers and the session GPU cache live here.
"""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from nvs.core.camera import make_camera
from nvs.core.depthmap import apply_relief
from nvs.core.imageio import _to_uint8, load_image
from nvs.infill.masks import MASK_DILATE_PX, inpaint_mask
from nvs.infill.output import write_result
from nvs.worker.main import JobContext, JobError, handler
from nvs.worker.render_jobs import (
    CACHE,
    _device,
    _entry,
    _pivot_ref,
    _pose,
    _view,
    compose_background,
)


def _work_dir(session_dir: Path, raw: str) -> Path:
    p = Path(raw).resolve()
    root = (session_dir / "work").resolve()
    try:
        p.relative_to(root)
    except ValueError:
        raise JobError("bad_path", "work directory must be inside the session's work/ directory") from None
    return p


def _save_png(arr: np.ndarray, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    Image.fromarray(arr).save(tmp, format="PNG", compress_level=3)
    os.replace(tmp, path)


@handler("infill_compose")
def infill_compose(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    dev = _device(ctx)
    t_start = time.perf_counter()
    entry, session_dir = _entry(ctx, payload)
    work = _work_dir(session_dir, str(payload["work_dir"]))
    work.mkdir(parents=True, exist_ok=True)
    meta = entry.meta
    src_rgb, _ = CACHE.source(entry, Path(payload["original"]))
    rgb = src_rgb.to(dev).float()
    if src_rgb.dtype == torch.uint8:
        rgb = rgb / 255.0
    depth, f_px, W, H = entry.depth, entry.f_px, meta["width"], meta["height"]
    R, t = _pose(payload)
    view = _view(payload)
    if view.relief != 1.0:
        depth = apply_relief(depth, _pivot_ref(entry), view.relief)
    try:
        cam = make_camera(R, t, f_px * view.f_scale, W, H)
    except ValueError as e:
        raise JobError("invalid_request", str(e)) from e
    ctx.check_cancel()
    comp = compose_background(entry, session_dir, dev, rgb, depth, cam, True, f_px, view)
    ctx.check_cancel()
    binary = inpaint_mask(comp.mask, int(payload.get("dilate", MASK_DILATE_PX)))
    _save_png(_to_uint8(comp.image).transpose(1, 2, 0), work / "fill.png")
    _save_png((binary.cpu().numpy() * 255).astype(np.uint8), work / "mask.png")
    _save_png(_to_uint8(comp.mask), work / "maskf.png")
    _save_png(comp.holes.classes.cpu().numpy().astype(np.uint8), work / "classes.png")
    if dev.startswith("cuda") and W * H > 16_000_000:
        torch.cuda.empty_cache()
    return {
        "width": int(W),
        "height": int(H),
        "mask_fraction": round(float(binary.float().mean()), 5),
        "coverage": comp.holes.coverage,
        "ms": round((time.perf_counter() - t_start) * 1000, 1),
    }


@handler("infill_save")
def infill_save(ctx: JobContext, payload: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    session_dir = Path(payload["session_dir"])
    work = _work_dir(session_dir, str(payload["work_dir"]))
    out_dir = (session_dir / "results").resolve()
    out_dir.mkdir(exist_ok=True)
    job = str(payload["job_id"])
    if not job.isalnum():
        raise JobError("invalid_request", "bad job id")
    try:
        filled = np.array(Image.open(work / str(payload.get("filled", "filled.png"))).convert("RGB"))
    except OSError as e:
        raise JobError("bad_input", f"cannot read the filled image: {e}") from e
    img = load_image(Path(payload["original"]), device="cpu")
    source = replace(img, rgb=torch.empty(0))
    tensor = torch.from_numpy(filled).permute(2, 0, 1).float() / 255.0
    final = out_dir / f"{job}.png"
    tmp = out_dir / f"tmp-{os.getpid()}-{job}.png"  # keeps the extension: save_image picks the format from it
    try:
        write_result(
            tmp,
            tensor,
            source=source,
            comment=str(payload.get("comment") or "nvs infill"),
            info=payload.get("info"),
            f_scale=float(payload.get("f_scale", 1.0)),
            strip_location=True,  # the server keeps the M2 behaviour: no GPS in results
        )
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)
    for src, name in [(work / "fill.png", f"{job}.fill.png"), (work / "fill_alpha.png", f"{job}.mask.png")]:
        if not src.is_file():
            src = work / "maskf.png"  # nothing was generated: the planned mask stands in
        tmp2 = out_dir / f"tmp-{os.getpid()}-{name}"
        try:
            shutil.copyfile(src, tmp2)
            os.replace(tmp2, out_dir / name)
        finally:
            tmp2.unlink(missing_ok=True)
    return {"name": final.name, "ms": round((time.perf_counter() - t0) * 1000, 1)}
