import subprocess
import sys
from pathlib import Path

import pytest

from nvs import licence
from nvs.infill import model as m


def test_import_does_not_pull_heavy_stack():
    code = (
        "import sys, nvs.infill, nvs.infill.model;"
        "bad=[n for n in ('diffusers','transformers','torch') if n in sys.modules];"
        "print(bad)"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def _fake_snapshot(calls):
    def fake(**kw):
        calls.append(kw)
        root = Path(kw.get("local_dir") or "cache-snapshot")
        for f in m.REQUIRED_FILES:
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_bytes(b"x")
        return str(root)

    return fake


def test_fetch_chooses_fp16_files_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(m.ENV_MODEL_DIR, raising=False)
    calls = []
    path = m.fetch_model(snapshot_download=_fake_snapshot(calls))
    kw = calls[0]
    assert kw["repo_id"] == m.MODEL_ID and kw["revision"] == m.MODEL_REVISION
    pats = kw["allow_patterns"]
    assert all("fp16" in p or p.endswith((".json", "*", ".json")) or "*" in p for p in pats)
    assert not any(p.endswith("diffusion_pytorch_model.safetensors") for p in pats)
    assert path.name == "cache-snapshot"


def test_fetch_into_model_dir_and_refuse_outside(tmp_path, monkeypatch):
    root = tmp_path / "models"
    monkeypatch.setenv(m.ENV_MODEL_DIR, str(root))
    calls = []
    path = m.fetch_model(snapshot_download=_fake_snapshot(calls))
    assert Path(calls[0]["local_dir"]).is_relative_to(root.resolve()) and path.is_relative_to(root.resolve())
    with pytest.raises(m.InfillModelError) as e:
        m.fetch_model(dest=tmp_path / "elsewhere", snapshot_download=_fake_snapshot([]))
    assert e.value.code == "path_outside_model_dir"
    monkeypatch.delenv(m.ENV_MODEL_DIR)
    with pytest.raises(m.InfillModelError):
        m.fetch_model(dest=tmp_path / "x", snapshot_download=_fake_snapshot([]))


def test_incomplete_download_is_reported(tmp_path, monkeypatch):
    monkeypatch.delenv(m.ENV_MODEL_DIR, raising=False)
    with pytest.raises(m.InfillModelError) as e:
        m.fetch_model(snapshot_download=lambda **kw: str(tmp_path))
    assert e.value.code == "incomplete"


def test_status_and_require_ready(tmp_path, monkeypatch):
    monkeypatch.setenv(m.ENV_MODEL_DIR, str(tmp_path / "models"))
    s = m.infill_status()
    assert not s.model_ready and s.path is None and not s.ready
    with pytest.raises(m.InfillModelError) as e:
        m.require_ready()
    assert e.value.code == "model_missing"
    # a complete local snapshot at the pinned location
    snap = tmp_path / "models" / "sdxl-inpainting-0.1" / m.MODEL_REVISION
    for f in m.REQUIRED_FILES:
        (snap / f).parent.mkdir(parents=True, exist_ok=True)
        (snap / f).write_bytes(b"x")
    assert m.infill_status().model_ready and m.local_snapshot() == snap
    # custom model directory through the env var
    monkeypatch.setenv(m.ENV_MODEL, str(snap))
    assert m.local_snapshot() == snap and m.infill_status().revision == "local"


def test_licence_gate(tmp_path, monkeypatch):
    from nvs.cli.errors import CliError

    monkeypatch.setattr(licence, "data_dir", lambda: tmp_path)
    monkeypatch.delenv(licence.INFILL_ACCEPT_ENV, raising=False)
    monkeypatch.setattr(sys, "stdin", None)
    assert not licence.infill_license_accepted()
    with pytest.raises(CliError, match="licence must be accepted"):
        licence.ensure_infill_license()
    licence.ensure_infill_license(accept=True)
    assert licence.infill_license_accepted()
    licence.ensure_infill_license()  # accepted now: no error
    assert "Open RAIL++-M" in licence.INFILL_NOTICE


def test_cli_status_exit_code(tmp_path, monkeypatch, capsys):
    from nvs.cli.main import main

    monkeypatch.setenv(m.ENV_MODEL_DIR, str(tmp_path))
    assert main(["infill-status"]) == 1
    assert "not ready" in capsys.readouterr().out
