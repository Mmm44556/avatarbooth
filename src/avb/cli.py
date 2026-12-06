"""``avb``: main booth application entry point (SPEC 4.15)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from avb import __version__
from avb.config import ConfigError, config_to_dict, load_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="avb",
        description="avatarbooth: real-time AI avatar booth.",
        epilog="Keys: <-/-> theme, P photo, H HUD, F fullscreen, Q quit.",
    )
    p.add_argument("--source", help="camera index (e.g. 0) or video file path")
    p.add_argument("--theme", help="theme id (folder name under themes/)")
    p.add_argument(
        "--generator",
        help="passthrough | streamdiffusion | remote://host:port (default: passthrough)",
    )
    p.add_argument("--output", help="window | spout | syphon | ndi | file:out.mp4")
    p.add_argument("--headless", action="store_true", default=None, help="no window / UI")
    p.add_argument(
        "--sync", action="store_true", default=None, help="run every stage synchronously"
    )
    p.add_argument(
        "--no-mirror", dest="mirror", action="store_false", default=None, help="disable mirroring"
    )
    p.add_argument("--hud", action="store_true", default=None, help="show HUD at start")
    p.add_argument("--config", help="config.toml path")
    p.add_argument(
        "--print-config", action="store_true", help="print the effective config as JSON and exit"
    )
    p.add_argument("--version", action="version", version=f"avb {__version__}")
    return p


_OVERRIDE_KEYS = ("source", "theme", "generator", "output", "headless", "sync", "mirror", "hud")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides: dict[str, Any] = {
        k: getattr(args, k) for k in _OVERRIDE_KEYS if getattr(args, k) is not None
    }
    try:
        cfg = load_config(args.config, overrides)
    except ConfigError as e:
        print(f"avb: config error: {e}", file=sys.stderr)
        return 2
    if args.print_config:
        print(json.dumps(config_to_dict(cfg), indent=2, ensure_ascii=False))
        return 0
    print("avb: pipeline not implemented yet (see PLAN T-52)", file=sys.stderr)
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
