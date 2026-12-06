"""``avb-server``: generation server entry point (SPEC 2, 4.15)."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from typing import Any

from avb import __version__
from avb.config import ConfigError, config_to_dict, load_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="avb-server",
        description="avatarbooth generation server (runs the Generator in its own process).",
    )
    p.add_argument("--generator", help="passthrough | streamdiffusion (default: passthrough)")
    p.add_argument("--bind", help="ZeroMQ bind address (default: tcp://127.0.0.1:5555)")
    p.add_argument("--trt", action="store_true", default=None, help="use TensorRT acceleration")
    p.add_argument(
        "--delay-ms", type=float, help="passthrough only: simulated generation latency (ms)"
    )
    p.add_argument("--config", help="config.toml path")
    p.add_argument(
        "--print-config", action="store_true", help="print the effective config as JSON and exit"
    )
    p.add_argument("--version", action="version", version=f"avb-server {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides: dict[str, Any] = {
        f"server.{k}": getattr(args, k)
        for k in ("generator", "bind", "trt")
        if getattr(args, k) is not None
    }
    try:
        cfg = load_config(args.config, overrides)
    except ConfigError as e:
        print(f"avb-server: config error: {e}", file=sys.stderr)
        return 2
    if args.print_config:
        print(json.dumps(config_to_dict(cfg)["server"], indent=2))
        return 0
    if args.delay_ms is not None:
        cfg.gen.passthrough_delay_ms = args.delay_ms
    if cfg.server.trt:
        cfg.gen.acceleration = "tensorrt"
    return serve(cfg)


def serve(cfg: Any) -> int:
    from avb.gen.factory import create_generator
    from avb.gen.server import GenServer

    if cfg.server.generator.startswith("remote://"):
        print("avb-server: --generator cannot be remote://", file=sys.stderr)
        return 2
    try:
        gen = create_generator(cfg.server.generator, cfg.gen)
    except (NotImplementedError, ValueError) as e:
        print(f"avb-server: {e}", file=sys.stderr)
        return 2
    gen.warmup()  # before binding: clients never see a cold first frame
    server = GenServer(gen, cfg.server.bind)
    endpoint = server.start()

    def _stop(signum: int, _frame: object) -> None:
        server.stop()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"READY {endpoint} generator={cfg.server.generator}", flush=True)
    try:
        server.serve_forever()
    finally:
        gen.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
