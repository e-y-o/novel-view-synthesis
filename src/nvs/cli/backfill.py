"""``nvs backfill-background``: build the background layer of sessions made before M3 (housekeeping)."""

from __future__ import annotations

import argparse
from pathlib import Path

from nvs.cli.errors import CliError


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "backfill-background",
        help="build the background layer of existing sessions (no depth model needed)",
        description="Reads each session's preview assets, builds the classical background layer, republishes "
        "the preview directory atomically. Sessions that are already current are skipped.",
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--session", help="session id (64 hex characters)")
    g.add_argument("--all", action="store_true", help="every session in the data directory")
    p.add_argument("--data-dir", type=Path, default=None, help="data directory (default: the usual one)")
    p.add_argument("--force", action="store_true", help="rebuild even if the layer is current")
    p.add_argument("-v", "--verbose", action="store_true", help="tracebacks on errors")
    p.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    from nvs.licence import data_dir
    from nvs.preview.assets import PreviewError, backfill_background
    from nvs.preview.layout import background_state, validate_dir

    root = (args.data_dir or data_dir()) / "sessions"
    if args.session:
        ids = [args.session]
    else:
        ids = (
            sorted(d.name for d in root.iterdir() if d.is_dir() and len(d.name) == 64)
            if root.exists()
            else []
        )
    done = skipped = failed = 0
    for sid in ids:
        preview = root / sid / "preview"
        meta = validate_dir(preview)
        if meta is None:
            if args.session:
                raise CliError(f"no valid preview assets for session {sid}")
            continue
        if background_state(meta) == "ready" and not args.force:
            skipped += 1
            continue
        try:
            info = backfill_background(preview)
            done += 1
            print(f"{sid[:12]}  layer built in {info['ms']['total']:.0f} ms")
        except PreviewError as e:
            failed += 1
            print(f"{sid[:12]}  failed: {e}")
    print(f"{done} built, {skipped} already current, {failed} failed")
    return 1 if failed else 0
