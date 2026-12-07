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
    p.add_argument(
        "--generator",
        help="passthrough | streamdiffusion | streamdiffusionv2 (default: passthrough)",
    )
    p.add_argument("--bind", help="ZeroMQ bind address (default: tcp://127.0.0.1:5555)")
    p.add_argument("--trt", action="store_true", default=None, help="use TensorRT acceleration")
    p.add_argument(
        "--delay-ms", type=float, help="passthrough only: simulated generation latency (ms)"
    )
    p.add_argument(
        "--supervise",
        action="store_true",
        help="run the server as a child process and restart it on crash or hang (T-81)",
    )
    p.add_argument(
        "--hang-s",
        type=float,
        default=15.0,
        help="with --supervise: restart after this many seconds without a health reply",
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
    if args.supervise:
        return supervise(cfg, argv if argv is not None else sys.argv[1:], args.hang_s)
    if args.delay_ms is not None:
        cfg.gen.passthrough_delay_ms = args.delay_ms
    if cfg.server.trt:
        cfg.gen.acceleration = "tensorrt"
    if cfg.server.cpu_threads:
        from avb.core.threads import limit_cpu_threads

        limit_cpu_threads(cfg.server.cpu_threads)
    return serve(cfg)


def serve(cfg: Any) -> int:
    from avb.gen.factory import create_generator
    from avb.gen.server import GenServer

    if cfg.server.generator.startswith("remote://"):
        print("avb-server: --generator cannot be remote://", file=sys.stderr)
        return 2
    try:
        gen = create_generator(cfg.server.generator, cfg.gen, cfg.models_dir)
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


def supervise(cfg: Any, argv: list[str], hang_s: float) -> int:
    from avb.gen.supervisor import Supervisor

    child = [a for a in argv if a != "--supervise"]
    # drop "--hang-s X" / "--hang-s=X": the child does not need it
    cleaned: list[str] = []
    skip = False
    for a in child:
        if skip:
            skip = False
            continue
        if a == "--hang-s":
            skip = True
            continue
        if a.startswith("--hang-s="):
            continue
        cleaned.append(a)
    try:
        sup = Supervisor(
            [sys.executable, "-m", "avb.server_cli", *cleaned],
            cfg.server.bind.replace("0.0.0.0", "127.0.0.1"),
            hang_s=hang_s,
            startup_s=float(cfg.server.startup_s),
            log=lambda m: print(m, file=sys.stderr, flush=True),
        )
    except ValueError as e:
        print(f"avb-server: {e}", file=sys.stderr)
        return 2

    def _stop(signum: int, _frame: object) -> None:
        sup.request_stop()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    sup.run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
