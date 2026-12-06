"""``avb-server``: generation server entry point (SPEC 2, 4.15)."""

from __future__ import annotations

import argparse
import json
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
    print("avb-server: server not implemented yet (see PLAN T-21)", file=sys.stderr)
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
