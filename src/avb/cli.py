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
        help="passthrough | streamdiffusion | streamdiffusionv2 | remote://host:port",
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
        "--log", help="per-frame JSON lines log (default with --headless: reports/avb_log.jsonl)"
    )
    p.add_argument("--max-frames", type=int, help="stop after this many frames")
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
    if cfg.cpu_threads:
        from avb.core.threads import limit_cpu_threads

        limit_cpu_threads(cfg.cpu_threads)
    return run(cfg, args.log, args.max_frames)


def run(cfg: Any, log: str | None = None, max_frames: int | None = None) -> int:
    from pathlib import Path

    from avb.booth.app import BoothApp
    from avb.booth.output import OutputError
    from avb.booth.theme import ThemeError
    from avb.core.capture import CaptureError
    from avb.core.models import ModelNotAvailable
    from avb.gen.base import GenerationError

    if log is None and cfg.headless:
        log = "reports/avb_log.jsonl"
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
    try:
        app = BoothApp.from_config(cfg, log_path=log)
    except (
        CaptureError,
        ThemeError,
        ModelNotAvailable,
        OutputError,
        GenerationError,
        ValueError,
    ) as e:
        print(f"avb: {e}", file=sys.stderr)
        return 2
    try:
        summary = app.run(max_frames=max_frames)
    except KeyboardInterrupt:
        summary = {"frames": app.frames, "interrupted": True}
    finally:
        app.close()
    if log:
        summary["log"] = log
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
