"""Where the SDXL inpaint weights live, how they are fetched and how to tell if they are there (M4/T02).

Torch-free and ``diffusers``-free: importing this module (or ``nvs.infill``) never imports the heavy stack, so the
web process and the depth worker stay light. Weights are never part of the repository.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
MODEL_REVISION = "115134f363124c53c7d878647567d04daf26e41e"  # snapshot seen in M0 and re-checked in M4/T02
ENV_MODEL = "NVS_INFILL_MODEL"  # a model id or a local directory
ENV_MODEL_DIR = "NVS_MODEL_DIR"  # where fetched snapshots go (default: the Hugging Face cache)

# fp16 safetensors only: no fp32 duplicates, no .ckpt, no sample images (about 6.5 GB)
ALLOW_PATTERNS = (
    "model_index.json",
    "scheduler/*.json",
    "tokenizer/*",
    "tokenizer_2/*",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "text_encoder_2/config.json",
    "text_encoder_2/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
)
REQUIRED_FILES = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/model.fp16.safetensors",
    "text_encoder_2/model.fp16.safetensors",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/diffusion_pytorch_model.fp16.safetensors",
)


class InfillModelError(RuntimeError):
    """``code`` is the API error code (``model_missing``) or a CLI-level reason."""

    def __init__(self, message: str, code: str = "model_missing"):
        super().__init__(message)
        self.code = code


def diffusers_installed() -> bool:
    """True when the ``infill`` dependency group is installed (checked without importing it)."""
    return all(importlib.util.find_spec(m) is not None for m in ("diffusers", "transformers", "accelerate"))


def model_id() -> str:
    """The configured model: ``NVS_INFILL_MODEL`` (id or path) or the pinned default."""
    return os.environ.get(ENV_MODEL) or MODEL_ID


def model_dir() -> Path | None:
    d = os.environ.get(ENV_MODEL_DIR)
    return Path(d).expanduser().resolve() if d else None


def local_snapshot(root: Path | None = None) -> Path | None:
    """The directory holding the fetched snapshot, or ``None``. Does no network access."""
    configured = model_id()
    if configured != MODEL_ID:
        p = Path(configured).expanduser()
        return p if p.is_dir() and _complete(p) else None
    base = root or model_dir()
    if base is not None:
        p = base / "sdxl-inpainting-0.1" / MODEL_REVISION
        return p if _complete(p) else None
    try:
        from huggingface_hub import snapshot_download

        p = Path(
            snapshot_download(
                MODEL_ID, revision=MODEL_REVISION, allow_patterns=ALLOW_PATTERNS, local_files_only=True
            )
        )
    except Exception:
        return None
    return p if _complete(p) else None


def _complete(p: Path) -> bool:
    return all((p / f).is_file() for f in REQUIRED_FILES)


@dataclass(frozen=True)
class InfillStatus:
    installed: bool  # python packages
    model_ready: bool
    model_id: str
    revision: str
    path: str | None

    @property
    def ready(self) -> bool:
        return self.installed and self.model_ready


def infill_status() -> InfillStatus:
    snap = local_snapshot()
    return InfillStatus(
        installed=diffusers_installed(),
        model_ready=snap is not None,
        model_id=model_id(),
        revision=MODEL_REVISION if model_id() == MODEL_ID else "local",
        path=str(snap) if snap else None,
    )


def require_ready() -> Path:
    """The snapshot path, or ``InfillModelError`` saying what to run."""
    if not diffusers_installed():
        raise InfillModelError("infill is not installed: run `uv sync --group infill`")
    snap = local_snapshot()
    if snap is None:
        raise InfillModelError("the infill model is not downloaded: run `uv run nvs fetch-model infill`")
    return snap


def fetch_model(
    *,
    revision: str = MODEL_REVISION,
    dest: Path | None = None,
    snapshot_download: Callable[..., str] | None = None,
) -> Path:
    """Download the fp16 files into the Hugging Face cache, or into ``dest`` (must lie inside ``NVS_MODEL_DIR``).

    ``HF_HUB_OFFLINE=1`` works once fetched (nothing is requested when the files are there)."""
    if snapshot_download is None:
        from huggingface_hub import (
            snapshot_download as snapshot_download,
        )  # lazy: not needed to import this module
    kwargs: dict = {"repo_id": MODEL_ID, "revision": revision, "allow_patterns": list(ALLOW_PATTERNS)}
    root = model_dir()
    if dest is not None or root is not None:
        target = (
            (dest if dest is not None else root / "sdxl-inpainting-0.1" / revision).expanduser().resolve()
        )
        if root is None or not target.is_relative_to(root):
            raise InfillModelError(
                f"refusing to write outside {ENV_MODEL_DIR}: {target}", code="path_outside_model_dir"
            )
        kwargs["local_dir"] = str(target)
    path = Path(snapshot_download(**kwargs))
    missing = [f for f in REQUIRED_FILES if not (path / f).is_file()]
    if missing:
        raise InfillModelError(
            f"the download is incomplete, missing: {', '.join(missing)}", code="incomplete"
        )
    return path


def size_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
