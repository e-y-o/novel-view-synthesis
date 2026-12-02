"""``nvs fetch-model infill`` and ``nvs infill-status`` (M4/T02)."""

from __future__ import annotations

import argparse

from nvs.cli.errors import CliError


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "fetch-model",
        help="download model weights (never part of the repository)",
        description="Downloads the fp16 SDXL inpainting files (about 6.5 GB) into the Hugging Face cache, "
        "or into NVS_MODEL_DIR when set. HF_HUB_OFFLINE=1 works once they are there.",
    )
    p.add_argument("which", choices=["infill"])
    p.add_argument("--revision", default=None, help="model revision (default: the pinned snapshot)")
    p.add_argument("--accept-license", action="store_true", help="accept the infill model licence")
    p.set_defaults(handler=_fetch)
    q = sub.add_parser("infill-status", help="is infill installed and the model downloaded?")
    q.set_defaults(handler=_status)


def _fetch(args: argparse.Namespace) -> int:
    from nvs.infill import model as m
    from nvs.licence import ensure_infill_license

    if not m.diffusers_installed():
        raise CliError("infill is not installed: run `uv sync --group infill`")
    ensure_infill_license(accept=args.accept_license)
    try:
        path = m.fetch_model(revision=args.revision or m.MODEL_REVISION)
    except m.InfillModelError as e:
        raise CliError(str(e)) from e
    print(f"ready: {path} ({m.size_bytes(path) / 1e9:.1f} GB)")
    return 0


def _status(args: argparse.Namespace) -> int:
    from nvs.infill import model as m

    s = m.infill_status()
    print(f"packages : {'installed' if s.installed else 'missing (uv sync --group infill)'}")
    print(f"model    : {s.model_id} @ {s.revision}")
    print(f"weights  : {s.path if s.model_ready else 'missing (uv run nvs fetch-model infill)'}")
    print(f"status   : {'ready' if s.ready else 'not ready'}")
    return 0 if s.ready else 1
