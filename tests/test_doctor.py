"""NVIDIA host readiness check (tools/doctor.py)."""

from __future__ import annotations

import importlib.util
import json

import pytest

import doctor


def _checks(report: dict) -> dict[str, dict]:
    return {c["name"]: c for c in report["checks"]}


def test_passthrough_needs_no_gpu() -> None:
    r = doctor.run(None, "passthrough", None)
    c = _checks(r)
    assert "python" in c and "license gate" in c
    if importlib.util.find_spec("torch") is None:
        assert c["torch"]["ok"] is False and c["torch"]["required"] is False
    assert "model mp-pose-full" in c
    assert not any(k.startswith("model sd15") for k in c)  # no generation weights needed


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is not None, reason="checks the no-torch path"
)
def test_streamdiffusion_without_cuda_is_not_ready_with_fixes() -> None:
    r = doctor.run(None, "streamdiffusion", None)
    c = _checks(r)
    assert r["ready"] is False
    assert c["torch"]["required"] and "CUDA_SETUP" in c["torch"]["fix"]
    assert "4c90d9e437aa28cca7cae1acfab1e52157261939" in c["StreamDiffusion"]["fix"]
    assert c["model nsfw classifier"]["required"]  # real generator -> content safety required


def test_missing_model_gets_fetch_hint(tmp_path) -> None:
    from avb.config import load_config

    cfg = load_config(None, {"models_dir": str(tmp_path)})
    (tmp_path / "manifest.toml").write_text(
        '[[model]]\nid = "mp-pose-full"\nfile = "mediapipe/x.task"\nsource = "s"\n'
        'license = "Apache-2.0"\napproved = true\n\n'
        '[[model]]\nid = "mp-selfie-multiclass"\nfile = "mediapipe/y.tflite"\nsource = "s"\n'
        'license = "Apache-2.0"\napproved = true\n'
    )
    checks = {c.name: c for c in doctor.check_models(cfg, generation=False, safety=False)}
    assert checks["model mp-pose-full"].ok is False
    assert "fetch_models.py" in checks["model mp-pose-full"].fix


def test_streamdiffusion_import_failure_points_to_setup(monkeypatch) -> None:
    monkeypatch.setattr(doctor, "_has", lambda m: m == "streamdiffusion")
    import builtins

    orig = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        blocked = {"streamdiffusion", "streamdiffusion.wrapper", "avb.gen.streamdiffusion_backend"}
        if name in blocked:
            raise ImportError("broken install")
        return orig(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    c = doctor.check_streamdiffusion(True)
    assert c.ok is False and "CUDA_SETUP" in c.fix


def test_cli_json(capsys) -> None:
    rc = doctor.main(["--generator", "passthrough", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == (0 if out["ready"] else 1) and out["generator"] == "passthrough"
