"""Benchmark entry point for ``make bench``; writes ``reports/bench.json``.

Stages so far: ``remote_roundtrip`` (T-21), ``upscale`` (T-43), ``e2e`` (T-52, whole
pipeline with Passthrough) and ``generation`` (T-34, also written to
``reports/bench_gen.json``). T-80 adds the full pipeline with a real generator.

Generation sweep: resolution x denoising steps x number of ControlNets, each measured
after warmup with the similarity filter off (raw generator throughput). On a CUDA host
it runs the StreamDiffusion backend (``--gen-model`` etc. or ``AVB_BENCH_*`` env vars;
no defaults before D-06 approval); elsewhere it runs Passthrough as a dry run so the
report format is exercised, and marks the result ``dry_run``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import signal
import subprocess
import sys
import time
from collections.abc import Callable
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


def bench_upscale(frames: int = 200) -> dict[str, Any]:
    """Default upscaler (T-43): generation 512x896 -> output 1080x1920 (+ other methods)."""
    from avb.booth.upscale import Upscaler

    src, _ = bench_frame(512, 896)
    out: dict[str, Any] = {"input": "512x896", "output": "1080x1920", "frames": frames}
    for name, up in (
        ("default (cubic + sharpen@source)", Upscaler()),
        ("lanczos + sharpen@source", Upscaler("lanczos")),
        ("cubic, no sharpen", Upscaler(sharpen=0.0)),
    ):
        up(src, 1080, 1920)
        ms = []
        for _ in range(frames):
            t0 = time.perf_counter()
            up(src, 1080, 1920)
            ms.append((time.perf_counter() - t0) * 1000.0)
        out[name] = _pct(ms)
    out["meets_5ms"] = out["default (cubic + sharpen@source)"]["p50_ms"] < 5.0
    return out


def bench_e2e(video: Path | None = None, out_dir: Path | None = None) -> dict[str, Any]:
    """Whole booth pipeline on a video, headless + sync, Passthrough generator, real
    MediaPipe vision, generation path forced on every frame (synthetic people are not
    detected by MediaPipe, so without forcing the booth would stay idle)."""
    from avb.booth.app import BoothApp
    from avb.config import load_config

    video = video or ROOT / "fixtures" / "synthetic" / "crossing.avi"
    out_dir = out_dir or ROOT / "reports"
    cfg = load_config(
        None,
        {
            "source": str(video),
            "output": f"file:{out_dir / 'bench_e2e.mp4'}",
            "headless": True,
            "sync": True,
            "themes_dir": str(ROOT / "themes"),
            "models_dir": str(ROOT / "models"),
        },
    )
    app = BoothApp.from_config(cfg, log_path=None, force_live=True)
    try:
        summary = app.run()
    finally:
        app.close()
    return {
        "video": video.name,
        "generator": "passthrough",
        "output": f"{cfg.display.width}x{cfg.display.height}",
        "generation": f"{cfg.gen.width}x{cfg.gen.height}",
        "frames": summary["frames"],
        "fps": summary["fps"],
        "mean_stage_ms": summary["mean_stage_ms"],
        "meets_30fps": summary["fps"] >= 30,
    }


TARGET_FPS = 20.0
DEFAULT_SIZES = ((512, 512), (512, 896), (384, 672))  # (w, h); 9:16 for portrait walls
DEFAULT_STEPS = (1, 2, 3, 4)
DEFAULT_CONTROLNETS = (0, 1, 2)  # pose, pose + canny


def bench_frame(w: int, h: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Synthetic person-like input plus pose / canny maps (no real person)."""
    import cv2

    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([x * 255 // w, y * 255 // h, np.full_like(x, 90)], -1).astype(np.uint8)
    cx = w // 2
    cv2.rectangle(img, (cx - w // 10, h // 4), (cx + w // 10, h * 9 // 10), (200, 40, 40), -1)
    cv2.circle(img, (cx, h // 6), w // 14, (230, 190, 160), -1)
    pose = np.zeros_like(img)
    cv2.line(pose, (cx, h // 5), (cx, h // 2), (255, 0, 0), 4)
    cv2.line(pose, (cx - w // 8, h // 4), (cx + w // 8, h // 4), (0, 255, 0), 4)
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 100, 200)
    return img, {"pose": pose, "canny": np.repeat(edges[..., None], 3, -1)}


def bench_generation(
    make_generator: Callable[[int, int, int, int], Any],
    sizes: tuple[tuple[int, int], ...] = DEFAULT_SIZES,
    steps: tuple[int, ...] = DEFAULT_STEPS,
    controlnets: tuple[int, ...] = DEFAULT_CONTROLNETS,
    frames: int = 100,
    warmup: int = 10,
    target_fps: float = TARGET_FPS,
) -> dict[str, Any]:
    """Sweep; ``make_generator(w, h, steps, n_controlnets)`` builds a fresh generator.
    A configuration that fails (e.g. out of VRAM) is recorded with its error and the
    sweep goes on."""
    from avb.core.types import GenRequest

    rows: list[dict[str, Any]] = []
    for (w, h), k, n_cn in itertools.product(sizes, steps, controlnets):
        row: dict[str, Any] = {"width": w, "height": h, "steps": k, "controlnets": n_cn}
        gen = None
        try:
            gen = make_generator(w, h, k, n_cn)
            img, control = bench_frame(w, h)
            for i in range(warmup):
                gen.generate(GenRequest(-1 - i, 0, img, control, "bench", 0))
            ms = []
            for i in range(frames):
                t0 = time.perf_counter()
                gen.generate(GenRequest(i, i * 33, img, control, "bench", 0))
                ms.append((time.perf_counter() - t0) * 1000.0)
            row.update(_pct(ms))
            row["fps"] = round(1000.0 / float(np.mean(ms)), 2)
            health = gen.health()
            row["vram_peak_mb"] = health.get("vram_peak_mb")
        except Exception as e:  # noqa: BLE001 - one bad config must not stop the sweep
            row["error"] = f"{type(e).__name__}: {e}"
        finally:
            if gen is not None:
                gen.close()
        rows.append(row)
    ok = [r for r in rows if "fps" in r]
    best = max(ok, key=lambda r: r["fps"]) if ok else None
    return {
        "frames": frames,
        "target_fps": target_fps,
        "rows": rows,
        "best": best,
        "meets_target": bool(best and best["fps"] >= target_fps),
        "meeting_target": [r for r in ok if r["fps"] >= target_fps],
    }


def markdown_table(result: dict[str, Any]) -> str:
    """The sweep as a Markdown table, for PROGRESS.md."""
    lines = [
        "| 解析度 | 步數 | ControlNet | fps | p50 ms | p95 ms | 顯存峰值 MB |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        size = f"{r['width']}×{r['height']}"
        if "error" in r:
            lines.append(f"| {size} | {r['steps']} | {r['controlnets']} | 失敗：{r['error']} ||||")
            continue
        vram = "-" if r.get("vram_peak_mb") is None else r["vram_peak_mb"]
        lines.append(
            f"| {size} | {r['steps']} | {r['controlnets']} | {r['fps']} | {r['p50_ms']} "
            f"| {r['p95_ms']} | {vram} |"
        )
    return "\n".join(lines)


def streamdiffusion_maker(
    model: str,
    controlnet_models: tuple[str, ...],
    acceleration: str,
    lcm_lora: str,
    vae: str,
) -> Callable[[int, int, int, int], Any]:
    from avb.gen.base import ControlNetSpec, ThemeParams
    from avb.gen.streamdiffusion_backend import SDBackendConfig, StreamDiffusionGenerator

    kinds = ("pose", "canny", "depth")

    def make(w: int, h: int, steps: int, n_cn: int) -> Any:
        if n_cn > len(controlnet_models):
            raise ValueError(f"{n_cn} ControlNets requested, {len(controlnet_models)} given")
        cfg = SDBackendConfig(
            model_id=model,
            width=w,
            height=h,
            acceleration=acceleration,
            lcm_lora=lcm_lora or None,
            vae_id=vae or None,
            engine_dir=f"models/trt/bench_{w}x{h}",
            controlnet_models=tuple(zip(kinds, controlnet_models, strict=False)),
        )
        theme = ThemeParams(
            prompt="a football player in a team jersey, stadium",
            strength=0.5,
            steps=steps,
            controlnets=tuple(ControlNetSpec(k, 0.8) for k in kinds[:n_cn]),
        )
        return StreamDiffusionGenerator(cfg, theme)

    return make


def passthrough_maker(w: int, h: int, steps: int, n_cn: int) -> Any:
    from avb.gen.passthrough import PassthroughGenerator

    return PassthroughGenerator()


def run_generation_stage(args: argparse.Namespace) -> dict[str, Any]:
    from avb.gen.streamdiffusion_backend import cuda_available

    if cuda_available() and args.gen_model:
        cns = tuple(c for c in args.gen_controlnets.split(",") if c)
        maker = streamdiffusion_maker(
            args.gen_model, cns, args.gen_acceleration, args.gen_lcm_lora, args.gen_vae
        )
        result = bench_generation(maker, frames=args.gen_frames)
        result["backend"] = f"streamdiffusion ({args.gen_model}, {args.gen_acceleration})"
        result["dry_run"] = False
    else:
        result = bench_generation(
            passthrough_maker,
            sizes=((512, 512), (512, 896)),
            steps=(1, 2),
            controlnets=(0, 1),
            frames=min(args.gen_frames, 30),
            warmup=2,
        )
        reason = "no CUDA" if not cuda_available() else "no --gen-model given"
        result["backend"] = f"passthrough (dry run: {reason})"
        result["dry_run"] = True
    if cuda_available():
        import torch

        result["gpu"] = torch.cuda.get_device_name(0)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    env = os.environ.get
    ap = argparse.ArgumentParser(description="avatarbooth benchmarks")
    ap.add_argument("--stages", default="remote_roundtrip,upscale,e2e,generation")
    ap.add_argument("--gen-model", default=env("AVB_BENCH_MODEL", ""))
    ap.add_argument(
        "--gen-controlnets",
        default=env("AVB_BENCH_CONTROLNETS", ""),
        help="comma-separated ControlNet ids in order pose,canny",
    )
    ap.add_argument("--gen-lcm-lora", default=env("AVB_BENCH_LCM_LORA", ""))
    ap.add_argument("--gen-vae", default=env("AVB_BENCH_VAE", ""))
    ap.add_argument("--gen-acceleration", default=env("AVB_BENCH_ACCEL", "tensorrt"))
    ap.add_argument("--gen-frames", type=int, default=100)
    ap.add_argument("--out-dir", default=str(ROOT / "reports"))
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stages = set(args.stages.split(","))
    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "machine": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "stages": {},
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if "remote_roundtrip" in stages:
        report["stages"]["remote_roundtrip"] = bench_remote_roundtrip()
    if "upscale" in stages:
        report["stages"]["upscale"] = bench_upscale()
        print(json.dumps(report["stages"]["upscale"], indent=2))
    if "e2e" in stages:
        report["stages"]["e2e"] = bench_e2e(out_dir=out_dir)
        print(json.dumps(report["stages"]["e2e"], indent=2))
    if "generation" in stages:
        gen = run_generation_stage(args)
        report["stages"]["generation"] = gen
        (out_dir / "bench_gen.json").write_text(
            json.dumps({k: report[k] for k in ("timestamp", "machine")} | gen, indent=2)
        )
        print(markdown_table(gen))
        print(f"best: {gen['best']}  meets {gen['target_fps']} fps: {gen['meets_target']}")
    out = out_dir / "bench.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
