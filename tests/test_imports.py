"""T-01: importing avb must not pull in CUDA-only libraries."""

from __future__ import annotations

import json
import subprocess
import sys

FORBIDDEN = ("torch", "streamdiffusion", "tensorrt", "diffusers", "transformers")
MODULES = (
    "avb",
    "avb.core",
    "avb.gen",
    "avb.booth",
    "avb.config",
    "avb.cli",
    "avb.server_cli",
    "avb.gen.base",
    "avb.gen.passthrough",
    "avb.gen.factory",
    "avb.gen.streamdiffusion_backend",
    "avb.gen.streamdiffusion_v2",
    "avb.gen.remote",
    "avb.core.vision",
)


def test_import_avb_does_not_import_torch() -> None:
    code = (
        "import json, sys\n"
        f"for m in {MODULES!r}: __import__(m)\n"
        f"print(json.dumps([m for m in {FORBIDDEN!r} if m in sys.modules]))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert json.loads(out) == []
