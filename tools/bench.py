"""Benchmark entry point for ``make bench``; writes ``reports/bench.json``.

Stages so far: ``remote_roundtrip`` (T-21). Later tasks add upscale (T-43),
end-to-end (T-52), generation (T-34) and the full pipeline (T-80).
"""

from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _pct(xs: list[float]) -> dict[str, float]:
    return {
        "p50_ms": round(float(np.percentile(xs, 50)), 3),
        "p95_ms": round(float(np.percentile(xs, 95)), 3),
        "mean_ms": round(float(np.mean(xs)), 3),
    }


def bench_remote_roundtrip(frames: int = 600) -> dict[str, Any]:
    """Client -> avb-server (Passthrough, separate process) -> client, per transport."""
    from avb.core.types import GenRequest
    from avb.gen.passthrough import PassthroughGenerator
    from avb.gen.remote import RemoteGenerator

    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.Popen(
        [sys.executable, "-m", "avb.server_cli", "--bind", "tcp://127.0.0.1:*"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
    )
    endpoint = proc.stdout.readline().split()[1]  # type: ignore[union-attr]
    out: dict[str, Any] = {"frames": frames, "server": "passthrough (separate process)"}
    try:
        for h, w in ((512, 512), (896, 512)):
            img = np.random.default_rng(0).integers(0, 255, (h, w, 3), np.uint8)
            local = PassthroughGenerator()
            gen_ms = [
                local.generate(GenRequest(i, 0, img, {}, "t", 0)).latency_ms for i in range(100)
            ]
            sizes: dict[str, Any] = {"generator_only": _pct(gen_ms)}
            for transport in ("raw", "jpeg", "shm"):
                client = RemoteGenerator(endpoint, transport=transport)
                rtt = []
                for i in range(frames):
                    res = client.generate(GenRequest(i, i, img, {}, "t", 0))
                    if res.frame_id != i:
                        raise RuntimeError("frame lost or reordered")
                    rtt.append(res.latency_ms)
                client.close()
                sizes[transport] = _pct(rtt[20:])  # skip connection warm-up
            out[f"{w}x{h}"] = sizes
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(5)
    return out


def main() -> int:
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "machine": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "stages": {"remote_roundtrip": bench_remote_roundtrip()},
    }
    out = ROOT / "reports" / "bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["stages"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
