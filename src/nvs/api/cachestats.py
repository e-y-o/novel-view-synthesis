"""Torch-free view of the depth cache directory (the web process must not import torch)."""

from __future__ import annotations

import shutil
from pathlib import Path

TMP_PREFIXES = (".tmp", ".trash-")


def _entries(cache_dir: Path) -> list[Path]:
    depth = Path(cache_dir) / "depth"
    if not depth.is_dir():
        return []
    out = []
    for shard in depth.iterdir():
        if shard.is_dir():
            out.extend(e for e in shard.iterdir() if e.is_dir() and not e.name.startswith(TMP_PREFIXES))
    return out


def _size(path: Path) -> int:
    total = 0
    for f in path.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total


def cache_stats(cache_dir: Path, max_bytes: int) -> dict:
    entries = _entries(cache_dir)
    return {"bytes": sum(_size(e) for e in entries), "entries": len(entries), "max_bytes": int(max_bytes)}


def has_entry(cache_dir: Path, key: str | None) -> bool:
    return bool(key) and (Path(cache_dir) / "depth" / key[:2] / key).is_dir()


def clear_cache(cache_dir: Path) -> None:
    shutil.rmtree(Path(cache_dir) / "depth", ignore_errors=True)
