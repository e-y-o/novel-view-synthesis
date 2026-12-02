"""Infill backends: ``stub`` (no GPU) and ``sdxl``. Importing this package does not import torch or diffusers."""

from nvs.infill.backends.base import (
    GENERIC_PROMPT,
    InfillBackend,
    InfillCancelled,
    InfillError,
    InfillOOM,
    InfillParams,
    LatentPreview,
)

__all__ = [
    "GENERIC_PROMPT",
    "InfillBackend",
    "InfillCancelled",
    "InfillError",
    "InfillOOM",
    "InfillParams",
    "LatentPreview",
    "make_backend",
]


def make_backend(name: str = "stub", **kw) -> InfillBackend:
    if name == "stub":
        from nvs.infill.backends.stub import StubBackend

        return StubBackend(**kw)
    if name == "sdxl":
        from nvs.infill.backends.sdxl import SdxlBackend

        return SdxlBackend(**kw)
    raise ValueError(f"unknown infill backend {name!r}")
