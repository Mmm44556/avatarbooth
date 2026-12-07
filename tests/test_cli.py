from __future__ import annotations

import json
import shutil
import subprocess
import sys

import pytest

from avb import cli, server_cli


@pytest.mark.parametrize("mod", [cli, server_cli])
def test_help(mod, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        mod.main(["--help"])
    assert e.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_avb_flags_reach_config(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(
        [
            "--source",
            "v.mp4",
            "--headless",
            "--sync",
            "--no-mirror",
            "--output",
            "file:o.mp4",
            "--print-config",
        ]
    )
    assert rc == 0
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["source"] == "v.mp4"
    assert cfg["headless"] is True and cfg["sync"] is True and cfg["mirror"] is False
    assert cfg["output"] == "file:o.mp4"


def test_server_flags(capsys: pytest.CaptureFixture[str]) -> None:
    assert server_cli.main(["--bind", "tcp://0.0.0.0:6000", "--trt", "--print-config"]) == 0
    cfg = json.loads(capsys.readouterr().out)
    assert cfg == {
        "generator": "passthrough",
        "bind": "tcp://0.0.0.0:6000",
        "trt": True,
        "startup_s": 900.0,
    }


def test_bad_config_exit_code(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "c.toml"
    p.write_text("bogus = 1\n")
    assert cli.main(["--config", str(p)]) == 2
    assert "unknown config key" in capsys.readouterr().err


@pytest.mark.parametrize("exe", ["avb", "avb-server"])
def test_console_scripts_installed(exe: str) -> None:
    path = shutil.which(exe) or str(__import__("pathlib").Path(sys.executable).parent / exe)
    out = subprocess.run([path, "--help"], capture_output=True, text=True, check=True).stdout
    assert exe in out
