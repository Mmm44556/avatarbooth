"""Start the whole booth on one NVIDIA PC (D-31):

    uv run --no-sync python tools/run_booth.py                 # uses config.toml
    uv run --no-sync python tools/run_booth.py -- --hud        # extra args go to `avb`

1. ``avb-server --generator streamdiffusion`` runs as a supervised child process
   (restarted on crash or hang, D-30) on ``tcp://127.0.0.1:<port>``;
2. waits until it is warmed up (the first TensorRT engine build can take many minutes;
   later starts reuse ``models/trt/``);
3. runs ``avb`` with ``--generator remote://127.0.0.1:<port>`` in this process;
4. stops the server when the booth exits (Q).

Generation in its own process is what makes a hung CUDA call recoverable.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1 :]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", help="config.toml (default: config.toml if present)")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument(
        "--server-generator",
        default="streamdiffusion",
        help="passthrough | streamdiffusion | streamdiffusionv2",
    )
    ap.add_argument("--startup-timeout-s", type=float, default=1800.0)
    ap.add_argument("--hang-s", type=float, default=15.0)
    a = ap.parse_args(argv)
    config = a.config or (str(ROOT / "config.toml") if (ROOT / "config.toml").is_file() else None)

    from avb import cli
    from avb.gen.supervisor import Supervisor

    endpoint = f"tcp://127.0.0.1:{a.port}"
    cmd = [sys.executable, "-m", "avb.server_cli", "--generator", a.server_generator]
    cmd += ["--bind", endpoint] + (["--config", config] if config else [])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
    sup = Supervisor(
        cmd,
        endpoint,
        hang_s=a.hang_s,
        startup_s=a.startup_timeout_s,
        env=env,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    print(f"starting generation server ({a.server_generator}) ...", file=sys.stderr, flush=True)
    t0 = time.monotonic()
    sup.start()
    try:
        while not sup.wait_ready(10):
            if sup.restarts >= 3:
                print("generation server keeps failing; see the errors above", file=sys.stderr)
                return 1
            if time.monotonic() - t0 > a.startup_timeout_s:
                print("generation server did not become ready", file=sys.stderr)
                return 1
            print(f"  warming up ({time.monotonic() - t0:.0f} s) ...", file=sys.stderr, flush=True)
        args = ["--generator", f"remote://127.0.0.1:{a.port}"]
        args += (["--config", config] if config else []) + extra
        return cli.main(args)
    finally:
        sup.stop()


if __name__ == "__main__":
    sys.exit(main())
