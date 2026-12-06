"""T-02: license gate for packages and model weights."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import check_licenses as cl

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "tools" / "license_policy.toml"


@pytest.fixture(scope="module")
def policy() -> cl.Policy:
    return cl.Policy.load(POLICY)


# ---------------------------------------------------------------- classification


@pytest.mark.parametrize(
    ("expr", "status"),
    [
        ("MIT", "allowed"),
        ("BSD License", "allowed"),
        ("Apache Software License", "allowed"),
        ("GPL-3.0-only", "denied"),
        ("LGPL-2.1-or-later", "denied"),
        ("AGPL-3.0", "denied"),
        ("GNU General Public License v3 (GPLv3)", "denied"),
        ("CC-BY-NC-4.0", "denied"),
        ("CC-BY-NC-SA-4.0", "denied"),
        ("Non-Commercial Research License", "denied"),
        ("Some Custom License", "unknown"),
        ("", "unknown"),
        ("Apache-2.0 OR BSD-2-Clause", "allowed"),
        ("MIT OR GPL-3.0-only", "allowed"),
        ("MIT AND GPL-3.0-only", "denied"),
        ("MIT AND Custom", "unknown"),
        ("(MIT AND (Custom OR BSD-3-Clause))", "allowed"),
        ("Apache-2.0 WITH LLVM-exception", "allowed"),
        ("GPL-2.0-or-later WITH Classpath-exception-2.0", "denied"),
        ("BSD / MIT", "allowed"),
    ],
)
def test_evaluate(policy: cl.Policy, expr: str, status: str) -> None:
    assert cl.evaluate(expr, policy)[0] == status


def test_model_only_allowlist(tmp_path: Path) -> None:
    p = tmp_path / "policy.toml"
    p.write_text('deny_patterns = []\nallow = ["MIT"]\nallow_models = ["OpenRAIL++"]\n')
    pol = cl.Policy.load(p)
    assert cl.evaluate("OpenRAIL++", pol, model=True)[0] == "allowed"
    assert cl.evaluate("OpenRAIL++", pol)[0] == "unknown"  # not for packages


# ---------------------------------------------------------------------- packages


def test_detected_license_precedence() -> None:
    long_text = "Copyright ...\n" + "bundled libgfortran is GPL with runtime exception\n" * 5
    pkg = cl.PackageInfo("numpy", "2.0", None, long_text, ["BSD License"])
    assert pkg.detected_license() == ["BSD License"]
    assert cl.PackageInfo("x", "1", None, long_text, []).detected_license() is None
    assert cl.PackageInfo("x", "1", "MIT", "GPL", ["GPL"]).detected_license() == "MIT"
    assert cl.PackageInfo("x", "1", None, "UNKNOWN", []).detected_license() is None


def test_gpl_package_named(policy: cl.Policy) -> None:
    pkgs = [
        cl.PackageInfo("good", "1.0", "MIT"),
        cl.PackageInfo(
            "dual", "1.0", None, None, ["GNU General Public License v2 (GPLv2)", "MIT License"]
        ),
        cl.PackageInfo("evil-gpl", "2.3", "GPL-3.0-only"),
        cl.PackageInfo("mystery", "0.1"),
        cl.PackageInfo("custom", "0.1", "Proprietary EULA"),
        cl.PackageInfo("trove", "1", None, None, ["GNU General Public License v3 (GPLv3)"]),
    ]
    errors = cl.check_packages(pkgs, policy)
    assert len(errors) == 4
    assert any("trove" in e and "GPLv3" in e for e in errors)
    assert any("evil-gpl 2.3" in e and "not allowed" in e for e in errors)
    assert any("mystery" in e and "unknown" in e for e in errors)
    assert any("custom" in e and "not in allow list" in e for e in errors)


def test_overrides_and_exempt(tmp_path: Path) -> None:
    p = tmp_path / "policy.toml"
    p.write_text(
        POLICY.read_text()
        + '\n[packages.Mystery_Pkg]\nlicense = "BSD-3-Clause"\nreason = "checked LICENSE"\n'
        + '\n[packages.sneaky]\nlicense = "GPL-2.0-only"\nreason = "trying"\n'
    )
    pol = cl.Policy.load(p)
    errors = cl.check_packages(
        [
            cl.PackageInfo("mystery-pkg", "1"),
            cl.PackageInfo("sneaky", "1", "MIT"),
            cl.PackageInfo("avb", "0.1"),
        ],
        pol,
    )
    assert len(errors) == 1 and "sneaky" in errors[0]  # override is still policy-checked


def test_override_requires_reason(tmp_path: Path) -> None:
    p = tmp_path / "policy.toml"
    p.write_text('allow = ["MIT"]\n[packages.x]\nlicense = "MIT"\n')
    with pytest.raises(ValueError, match="reason"):
        cl.Policy.load(p)


# ------------------------------------------------------------------------ models


def test_manifest_fields_and_duplicates(policy: cl.Policy) -> None:
    models = [
        {
            "id": "a",
            "file": "a.task",
            "source": "https://x",
            "license": "Apache-2.0",
            "approved": True,
        },
        {
            "id": "a",
            "file": "b.task",
            "source": "https://x",
            "license": "Apache-2.0",
            "approved": False,
        },
        {"id": "c", "file": "c.task", "approved": "yes"},
    ]
    errors = cl.check_manifest(models, policy)
    assert any("model a: duplicate id" in e for e in errors)
    assert any("model c: missing field(s) source, license" in e for e in errors)
    assert any("model c: 'approved'" in e for e in errors)


def test_references(policy: cl.Policy) -> None:
    models = [
        {"id": "pose", "file": "mediapipe/pose.task", "approved": True},
        {"id": "sd-candidate", "file": "gen/candidate.safetensors", "approved": False},
    ]
    ok = [("themes/a/theme.toml", {"gen": {"base_model": "pose"}})]
    assert cl.check_references(models, ok) == []
    bad = [
        ("themes/a/theme.toml", {"gen": {"base_model": "sd-candidate"}}),
        ("config.example.toml", {"vision": {"seg_model": "models/gen/candidate.safetensors"}}),
        ("AppConfig defaults", {"vision": {"face_model": "unregistered.task"}}),
        ("AppConfig defaults", {"source": "0", "theme": "default"}),
    ]
    errors = cl.check_references(models, bad)
    assert len(errors) == 3
    assert "themes/a/theme.toml: gen.base_model" in errors[0] and "sd-candidate" in errors[0]
    assert "unapproved" in errors[1]
    assert "not registered" in errors[2]


# ------------------------------------------------------------------- acceptance


def test_clean_environment_passes() -> None:
    assert cl.run(ROOT) == []
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_licenses.py")], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout


def test_nc_manifest_entry_fails_and_names_it(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.toml"
    shutil.copy(ROOT / "models" / "manifest.toml", manifest)
    with manifest.open("a") as f:
        f.write(
            '\n[[model]]\nid = "nc-lora"\nfile = "lora/nc.safetensors"\n'
            'source = "https://example.invalid/nc-lora"\nlicense = "CC-BY-NC-4.0"\n'
            "approved = false\n"
        )
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_licenses.py"), "--manifest", str(manifest)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 1
    assert "model nc-lora" in r.stderr and "CC-BY-NC-4.0" in r.stderr


def test_nc_package_fails_and_names_it() -> None:
    fake = [cl.PackageInfo("nc-toolkit", "1.0", "CC-BY-NC-4.0")]
    errors = cl.run(ROOT, packages=fake)
    assert errors == [
        "package nc-toolkit 1.0: license 'CC-BY-NC-4.0' is not allowed (matched 'CC-BY-NC-4.0')"
    ]
