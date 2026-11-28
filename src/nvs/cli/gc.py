"""``nvs gc``: delete sessions not used for a while. Dry run unless ``--yes`` is given."""

from __future__ import annotations

import argparse
import re
import shutil
import time
from pathlib import Path

from nvs.cli.errors import CliError

_AGE = re.compile(r"^(\d+)([dh])$")


def parse_age(text: str) -> float:
    """``30d`` / ``12h`` to seconds."""
    m = _AGE.match(text.strip())
    if not m:
        raise CliError(f"cannot read the age {text!r}: use a number of days or hours, like 30d or 12h")
    n = int(m.group(1))
    return n * (86400 if m.group(2) == "d" else 3600)


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "gc",
        help="delete sessions that were not used for a while (dry run by default)",
        description="Lists the sessions under <data>/sessions last used before --older-than and deletes "
        "them only with --yes. Nothing outside <data>/sessions is touched.",
    )
    p.add_argument("--older-than", required=True, metavar="AGE", help="for example 30d or 12h")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--yes", action="store_true", help="really delete (without it, only list)")
    p.add_argument("--dry-run", action="store_true", help="list only (the default)")
    p.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    import json

    from nvs.licence import data_dir

    root = ((args.data_dir or data_dir()) / "sessions").resolve()
    limit = parse_age(args.older_than)
    now = time.time()
    victims = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if not (d.is_dir() and len(d.name) == 64):
                continue
            try:
                last = float(json.loads((d / "session.json").read_text(encoding="utf-8")).get("last_used", 0))
            except (OSError, ValueError):
                last = d.stat().st_mtime
            if now - last >= limit:
                victims.append((d, now - last))
    real = args.yes and not args.dry_run
    total = 0
    for d, age in victims:
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        total += size
        label = "delete" if real else "would delete"
        print(f"{label} {d.name[:12]}  {age / 86400:.1f} days old  {size / 1e6:.1f} MB")
        if real:
            if root not in d.resolve().parents:  # never leave the sessions directory
                raise CliError(f"refusing to delete {d}: it is outside {root}")
            shutil.rmtree(d)
    verb = "deleted" if real else "would delete"
    print(f"{verb} {len(victims)} sessions, {total / 1e6:.1f} MB" + ("" if real else " (dry run: add --yes)"))
    return 0
