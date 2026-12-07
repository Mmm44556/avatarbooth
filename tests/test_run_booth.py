"""One-PC launcher (tools/run_booth.py): supervised server + booth, server stopped on exit."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.slow
def test_run_booth_with_passthrough_server(tmp_path: Path, synthetic_dir: Path) -> None:
    import run_booth

    port = _free_port()
    log = tmp_path / "log.jsonl"
    rc = run_booth.main(
        [
            "--port",
            str(port),
            "--server-generator",
            "passthrough",
            "--",
            "--source",
            str(synthetic_dir / "crossing.avi"),
            "--headless",
            "--sync",
            "--output",
            "null",
            "--max-frames",
            "20",
            "--log",
            str(log),
        ]
    )
    assert rc == 0
    assert len(log.read_text().splitlines()) == 20
    left = subprocess.run(
        [sys.executable, "-c", f"import socket; s=socket.socket(); s.bind(('127.0.0.1', {port}))"],
        capture_output=True,
    )
    assert left.returncode == 0, "the server still holds the port after the booth exited"


def test_nvidia_example_config_is_valid() -> None:
    from avb.config import load_config

    cfg = load_config(str(ROOT / "config.nvidia.example.toml"))
    assert cfg.gen.transport == "shm" and (cfg.gen.width, cfg.gen.height) == (672, 384)
    # generation and display share an orientation (672x384 vs 16:9 crops under 2 %)
    gen_ar = cfg.gen.width / cfg.gen.height
    assert abs(gen_ar - cfg.display.width / cfg.display.height) < 0.05
    assert json.dumps(cfg.gen.__dict__)  # plain values


def test_requirements_nvidia_excludes_banned_packages() -> None:
    reqs = [
        line.split("#")[0].strip().lower()
        for line in (ROOT / "requirements-nvidia.txt").read_text().splitlines()
    ]
    names = {r.split("@")[0].split("=")[0].split("~")[0].split(";")[0].strip() for r in reqs if r}
    assert not names & {"insightface", "diffusers-ipadapter", "controlnet-aux", "mediapipe"}
    assert "transformers" in names and "diffusers" in names and "peft" in names
    for script in ("setup_nvidia.sh", "setup_nvidia.ps1"):
        text = (ROOT / "scripts" / script).read_text()
        assert "4c90d9e437aa28cca7cae1acfab1e52157261939" in text
        assert "--no-deps" in text and "torch==2.7.0" in text and "--generation" in text
