"""``nvs generate`` and the result metadata (M4/T09), all with ``--stub`` (no GPU, no weights)."""

import io
import json
import re

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from nvs.api.app import create_app
from nvs.api.config import ServerConfig
from nvs.cli.main import main
from nvs.infill.output import build_xmp, embed_xmp, read_xmp

EXIF_IFD, GPS_IFD = 0x8769, 0x8825


def make_photo(path, size=(640, 480), orientation=6, gps=True):
    arr = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    exif = Image.Exif()
    exif[0x0112] = orientation
    exif[0x010F] = "TestCam"
    sub = exif.get_ifd(EXIF_IFD)
    sub[0xA405] = 35  # FocalLengthIn35mmFilm
    sub[0x920A] = 7.0
    exif[EXIF_IFD] = sub
    if gps:
        g = exif.get_ifd(GPS_IFD)
        g[1], g[2], g[3], g[4] = "N", (48.0, 51.0, 24.0), "E", (2.0, 21.0, 7.0)
        exif[GPS_IFD] = g
    Image.fromarray(arr).save(path, "JPEG", quality=90, exif=exif)
    return path


@pytest.fixture(scope="module")
def photo(tmp_path_factory):
    return make_photo(tmp_path_factory.mktemp("gen") / "photo.jpg")


def run(*argv):
    return main([str(a) for a in argv])


def test_generate_end_to_end_metadata_and_save_files(photo, tmp_path, capsys):
    out = tmp_path / "out.png"
    code = run(
        "generate", photo, "--stub", "--yaw", 6, "--zoom", 1.25, "--seed", 5, "--out", out,
        "--save-fill", tmp_path / "fill.png", "--save-mask", tmp_path / "mask.png",
        "--save-plan", tmp_path / "plan.json", "--timings",
    )  # fmt: skip
    text = capsys.readouterr().out
    assert code == 0 and "wrote" in text and "stage timings" in text and "seed: 5" in text
    for name in ("fill.png", "mask.png", "plan.json"):
        assert (tmp_path / name).is_file()
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["crops"] and plan["est_seconds"] > 0
    img = Image.open(out)
    exif = img.getexif()
    assert img.size == (480, 640)  # orientation 6: the pixels are upright, so width and height swap
    assert exif.get(0x0112, 1) == 1 and exif.get(0x010F) == "TestCam"
    sub = exif.get_ifd(EXIF_IFD)
    assert (sub[0xA405], sub[0xA002], sub[0xA003]) == (28, 480, 640)  # 35 / 1.25 = 28
    assert float(sub[0x920A]) == pytest.approx(5.6, abs=0.01)
    assert exif.get_ifd(GPS_IFD)  # kept by default, as in the source
    xmp = read_xmp(out)
    assert xmp is not None
    text_xmp = xmp.decode("utf-8")
    for needle in ("<nvs:seed>5</nvs:seed>", "nvs:model", "nvs:steps", "nvs:backgroundVersion", "nvs:zoom"):
        assert needle in text_xmp
    assert str(tmp_path) not in text_xmp and "Users" not in text_xmp and not re.search(r"[A-Z]:\\", text_xmp)
    # the blend mask marks generated pixels; everything else equals the stand-in
    fill = np.array(Image.open(tmp_path / "fill.png").convert("RGB"))
    res = np.array(img.convert("RGB"))
    alpha = np.array(Image.open(tmp_path / "mask.png"))
    assert np.array_equal(res[alpha == 0], fill[alpha == 0])


def test_strip_location_no_xmp_and_jpeg(photo, tmp_path):
    out = tmp_path / "o.jpg"
    assert (
        run(
            "generate", photo, "--stub", "--yaw", 4, "--seed", 1, "--strip-location", "--no-xmp", "--out", out
        )
        == 0
    )
    img = Image.open(out)
    assert not img.getexif().get_ifd(GPS_IFD)
    assert read_xmp(out) is None
    out2 = tmp_path / "o2.jpg"
    assert run("generate", photo, "--stub", "--yaw", 4, "--seed", 1, "--out", out2) == 0
    assert b"nvs:seed" in (read_xmp(out2) or b"")
    assert Image.open(out2).getexif().get(0x0112, 1) == 1


def test_dry_run_prints_plan_and_writes_nothing(photo, tmp_path, capsys):
    out = tmp_path / "never.png"
    assert run("generate", photo, "--stub", "--yaw", 6, "--dry-run", "--out", out) == 0
    text = capsys.readouterr().out
    assert "dry run" in text and "crop 1" in text and not out.exists()
    run("generate", photo, "--stub", "--yaw", 6, "--dry-run", "--out", out)
    assert capsys.readouterr().out == text  # stable output


def test_no_infill_equals_server_hole_background(photo, tmp_path):
    cli = tmp_path / "cli.png"
    assert run("generate", photo, "--stub", "--no-infill", "--yaw", 6, "--pivot", 3, "--out", cli) == 0
    config = ServerConfig(port=8765, data_dir=tmp_path / "srv", stub=True, web_dist=tmp_path / "nodist")
    app = create_app(config)
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        c.portal.call(app.state.worker.wait_ready, 60)
        sid = c.post("/api/sessions", files={"file": ("p.jpg", photo.read_bytes())}).json()["id"]
        import time

        for _ in range(600):
            if c.get(f"/api/sessions/{sid}").json()["state"] == "ready":
                break
            time.sleep(0.05)
        from nvs.core.camera import orbit_pose

        R, t = orbit_pose(6.0, 0.0, 3.0, 0.0, (0.0, 0.0))
        r = c.post(
            f"/api/sessions/{sid}/render", json={"R": R.tolist(), "t": t.tolist(), "hole": "background"}
        ).json()
        server = np.array(Image.open(io.BytesIO(c.get(r["url"]).content)).convert("RGB")).astype(int)
    mine = np.array(Image.open(cli).convert("RGB")).astype(int)
    assert mine.shape == server.shape and np.abs(mine - server).max() <= 1


def test_render_hole_background_dispatches_to_the_same_path(photo, tmp_path, capsys):
    # `nvs render --hole background` has no --stub: check the delegation with the real argument parser
    from nvs.cli import generate

    seen = {}

    def fake(args):
        seen["args"] = args
        return generate.GenerateReport(
            tmp_path / "x.png",
            1,
            1,
            {"crops": [], "est_seconds": 0, "refused": None, "mask_fraction": 0},
            infill=False,
        )

    orig = generate.run_generate
    generate.run_generate = fake
    try:
        assert run("render", photo, "--hole", "background", "--yaw", 3, "--out", tmp_path / "x.png") == 0
    finally:
        generate.run_generate = orig
    a = seen["args"]
    assert a.no_infill is True and a.yaw == 3 and a.hole == "background"
    assert (
        run("render", photo, "--hole", "background", "--clamp") == 1
    )  # unsupported combination: a clear error


@pytest.mark.parametrize(
    "flags,code",
    [
        (["--steps", "5"], 2),
        (["--steps", "60"], 2),
        (["--zoom", "5"], 2),
        (["--relief", "9"], 2),
        (["--strength", "0.1"], 2),
        (["--guidance", "30"], 2),
        (["--prompt", "x" * 201], 2),
        (["--out", "bad.bmp"], 1),
    ],
)
def test_flag_validation_and_exit_codes(photo, flags, code):
    assert run("generate", photo, "--stub", "--dry-run", *flags) == code


def test_missing_file_is_exit_1(tmp_path):
    assert run("generate", tmp_path / "nope.jpg", "--stub") == 1


def test_xmp_helpers_round_trip_png_and_jpeg(tmp_path):
    for name, fmt in (("a.png", "PNG"), ("a.jpg", "JPEG")):
        p = tmp_path / name
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(p, fmt)
        pkt = build_xmp({"seed": 3, "prompt": "a <b> & c", "pose": {"yaw": 1.5}})
        embed_xmp(p, pkt)
        assert Image.open(p).size == (8, 8)  # still a valid image
        assert read_xmp(p) == pkt
        assert b"a &lt;b&gt; &amp; c" in pkt
