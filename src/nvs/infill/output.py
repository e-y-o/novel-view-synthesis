"""Result metadata (M4/T09): the XMP note of the generation parameters and the final file writer.

EXIF handling (orientation reset, dimensions, thumbnail dropped, effective focal length) lives in
``nvs.core.imageio.save_image``; this module builds the XMP packet, embeds it (PNG ``iTXt`` chunk
``XML:com.adobe.xmp`` or a JPEG APP1 segment) and offers ``write_result`` for the server and the CLI. Torch is only
imported inside ``write_result``'s callers' paths (``save_image``); the XMP helpers are pure Python.
"""

from __future__ import annotations

import struct
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

NS = "https://github.com/e-y-o/novel-view-synthesis/ns/1.0/"
XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"


def build_xmp(info: dict[str, Any]) -> bytes:
    """An XMP packet with an ``nvs:`` record. ``info`` is flat or one level deep; values become text.

    Callers must not put absolute local paths in it (``write_result`` checks)."""
    rows = []
    for key, value in info.items():
        if value is None:
            continue
        text = value if isinstance(value, str) else _json(value)
        rows.append(f"   <nvs:{key}>{escape(text)}</nvs:{key}>")
    body = "\n".join(rows)
    packet = (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        f'  <rdf:Description rdf:about="" xmlns:nvs="{NS}">\n{body}\n  </rdf:Description>\n'
        " </rdf:RDF>\n</x:xmpmeta>\n"
        '<?xpacket end="w"?>'
    )
    return packet.encode("utf-8")


def _json(value: Any) -> str:
    import json

    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def generation_info(
    *,
    version: str,
    model: str,
    revision: str,
    seed: int | None,
    steps: int,
    strength: float,
    guidance: float,
    prompt: str,
    pose: dict[str, Any],
    plan: dict[str, Any] | None,
    background_version: int,
    f_scale: float = 1.0,
    effective_focal_35mm: float | None = None,
) -> dict[str, Any]:
    """The fields of the ``nvs:`` record (no absolute paths, no user names)."""
    return {
        "tool": f"nvs {version}",
        "model": model,
        "revision": revision,
        "seed": seed,
        "steps": steps,
        "strength": strength,
        "guidance": guidance,
        "prompt": prompt,
        "pose": pose,
        "plan": plan,
        "backgroundVersion": background_version,
        "zoom": f_scale,
        "effectiveFocalLength35mm": effective_focal_35mm,
        "created": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def embed_xmp(path: Path, xmp: bytes) -> None:
    """Insert the packet into an existing PNG or JPEG file (atomic rewrite)."""
    path = Path(path)
    raw = path.read_bytes()
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        itxt = (
            b"XML:com.adobe.xmp\x00\x00\x00\x00\x00" + xmp
        )  # keyword, flags, language, translated keyword, text
        pos = 8
        while pos < len(raw):  # before the first IDAT
            length = struct.unpack(">I", raw[pos : pos + 4])[0]
            if raw[pos + 4 : pos + 8] == b"IDAT":
                break
            pos += 12 + length
        out = raw[:pos] + _png_chunk(b"iTXt", itxt) + raw[pos:]
    elif raw[:2] == b"\xff\xd8":
        payload = XMP_HEADER + xmp
        seg = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
        out = raw[:2] + seg + raw[2:]  # right after SOI; a reader finds it among the APP1 segments
    else:
        raise ValueError("not a PNG or JPEG file")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(out)
    tmp.replace(path)


def read_xmp(path: Path) -> bytes | None:
    """The XMP packet of a PNG or JPEG file written by ``embed_xmp``, or ``None``."""
    raw = Path(path).read_bytes()
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        pos = 8
        while pos < len(raw):
            length = struct.unpack(">I", raw[pos : pos + 4])[0]
            kind = raw[pos + 4 : pos + 8]
            if kind == b"iTXt" and raw[pos + 8 : pos + 8 + 17] == b"XML:com.adobe.xmp":
                data = raw[pos + 8 : pos + 8 + length]
                return data[len(b"XML:com.adobe.xmp") + 5 :]
            pos += 12 + length
        return None
    pos = 2
    while pos + 4 <= len(raw) and raw[pos] == 0xFF:
        marker = raw[pos + 1]
        length = struct.unpack(">H", raw[pos + 2 : pos + 4])[0]
        if marker == 0xE1 and raw[pos + 4 : pos + 4 + len(XMP_HEADER)] == XMP_HEADER:
            return raw[pos + 4 + len(XMP_HEADER) : pos + 2 + length]
        pos += 2 + length
    return None


def write_result(
    path: Path,
    rgb,
    *,
    source,
    comment: str,
    info: dict[str, Any] | None,
    f_scale: float = 1.0,
    strip_location: bool = False,
    quality: int = 95,
) -> None:
    """Write the result with the source EXIF (orientation 1, new dimensions, no thumbnail, effective focal
    length ``f35 / f_scale``, GPS kept unless ``strip_location``) and, when ``info`` is given, the XMP record.

    ``rgb`` is a ``[3, H, W]`` float tensor in [0, 1]."""
    from nvs.core.imageio import save_image

    xmp = None
    if info is not None:
        for v in info.values():
            if isinstance(v, str) and (v.startswith(("/", "\\")) or (len(v) > 2 and v[1:3] == ":\\")):
                raise ValueError("the XMP record must not contain absolute paths")
        xmp = build_xmp(info)
    save_image(
        path,
        rgb,
        source=source,
        quality=quality,
        comment=comment,
        keep_gps=not strip_location,
        f35_scale=f_scale,
        xmp=xmp,
    )
