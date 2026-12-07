"""StreamDiffusionV2 benchmark (T-99): ``uv run python tools/bench_v2.py``.

``make bench`` cannot measure V2: its ``generate()`` never blocks (a GPU thread runs the
chunks), so per-call latency says nothing. This tool feeds a video at camera rate with
real PTS, the way the booth does, and measures what a visitor sees:

- ``ttff_s``: start of feeding -> first generated frame (after the server's warm-up);
- ``new_fps``: distinct generated frames per second (a decode shown on several calls
  counts once), ``interval_ms`` p50/p95 between them and ``max_freeze_ms``;
- ``content_age_ms``: when a new generated frame appears, how old its source camera frame
  is (capture -> visible, without camera / display hardware);
- from the generator's health: ``chunk_ms`` p50/p95, sink refreshes, stall resets, chunk
  errors, OOM errors;
- with ``nvidia-smi``: GPU utilization and memory, sampled every 200 ms.

Each run is repeated ``--runs`` times (default 3); the report keeps every run and the
median of each number, with the GPU, resolution, steps, mode and duration it came from.

Local V2 (``--generator streamdiffusionv2``, settings from ``--config``), a running
server (``--generator remote://127.0.0.1:5555``), or ``--fake`` (no GPU: a stand-in
pipeline with ``--fake-chunk-ms`` per chunk, to exercise the tool and the report).
Writes ``reports/bench_v2.json``. Numbers from ``--fake`` are marked ``dry_run``.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _pct(xs: list[float], digits: int = 1) -> dict[str, float | None]:
    if not xs:
        return {"p50": None, "p95": None, "max": None}
    a = np.asarray(xs, np.float64)
    return {
        "p50": round(float(np.percentile(a, 50)), digits),
        "p95": round(float(np.percentile(a, 95)), digits),
        "max": round(float(a.max()), digits),
    }


class _GpuSampler:
    """``nvidia-smi`` utilization / memory every 200 ms in a background process."""

    def __init__(self) -> None:
        self.util: list[float] = []
        self.mem_mb: list[float] = []
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        if shutil.which("nvidia-smi") is None:
            return
        self._proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                "200",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    self.util.append(float(parts[0]))
                    self.mem_mb.append(float(parts[1]))
                except ValueError:
                    continue

    def stop(self) -> dict[str, Any] | None:
        if self._proc is None:
            return None
        self._proc.terminate()
        self._proc.wait(5)
        return {
            "util_pct": _pct(self.util),
            "mem_used_mb": _pct(self.mem_mb, 0),
            "samples": len(self.util),
        }


def gpu_name() -> str | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return ", ".join(x.strip() for x in out.stdout.splitlines() if x.strip()) or None
    except (OSError, subprocess.SubprocessError):
        return None


def load_frames(video: Path, w: int, h: int, max_frames: int) -> tuple[list[np.ndarray], float]:
    """The video's frames at generation size (what the booth sends), and its fps."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"bench_v2: cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:
        raise SystemExit(f"bench_v2: no frames in {video}")
    return frames, float(fps)


def _key(img: np.ndarray, frame_id: int) -> tuple[int, int]:
    s = img[:: max(img.shape[0] // 24, 1), :: max(img.shape[1] // 24, 1)]
    return frame_id, hash(np.ascontiguousarray(s).tobytes())


def run_once(gen: Any, frames: list[np.ndarray], fps: float, seconds: float) -> dict[str, Any]:
    """Feed ``frames`` (looped) at ``fps`` for ``seconds``; measure new generated frames."""
    from avb.core.types import GenRequest

    reset = getattr(gen, "reset_stream", None)
    if callable(reset):
        reset()  # every run starts like a new visitor
    gpu = _GpuSampler()
    sent_t: dict[int, float] = {}
    new_t: list[float] = []
    ages: list[float] = []
    chunk_ms: list[float] = []
    errors: list[str] = []
    last_key: tuple[int, int] | None = None
    t0 = time.perf_counter()
    next_health = t0
    ttff: float | None = None
    fid = 0
    while True:
        due = t0 + fid / fps
        now = time.perf_counter()
        if now - t0 >= seconds:
            break
        if due > now:
            time.sleep(due - now)
        img = frames[fid % len(frames)]
        req = GenRequest(fid, int(round(fid * 1000.0 / fps)), img, {}, "bench", 0)
        sent_t[fid] = time.perf_counter()
        try:
            res = gen.generate(req)
        except Exception as e:  # noqa: BLE001 - counted, the run goes on
            errors.append(f"{type(e).__name__}: {e}")
            fid += 1
            continue
        t = time.perf_counter()
        if not res.pending:
            key = _key(res.image, res.frame_id)
            if key != last_key:
                last_key = key
                new_t.append(t)
                if ttff is None:
                    ttff = t - t0
                if res.frame_id in sent_t:
                    ages.append((t - sent_t[res.frame_id]) * 1000.0)
        if t >= next_health:
            next_health = t + 0.5
            ms = gen.health().get("last_chunk_ms")
            if ms:
                chunk_ms.append(float(ms))
        fid += 1
    wall = time.perf_counter() - t0
    health = gen.health()
    steady = [b - a for a, b in zip(new_t, new_t[1:], strict=False)]
    return {
        "frames_sent": fid,
        "wall_s": round(wall, 3),
        "ttff_s": None if ttff is None else round(ttff, 3),
        "new_frames": len(new_t),
        "new_fps": round(len(new_t) / wall, 2) if wall > 0 else 0.0,
        "interval_ms": _pct([d * 1000.0 for d in steady]),
        "max_freeze_ms": round(max(steady) * 1000.0, 1) if steady else None,
        "content_age_ms": _pct(ages),
        "chunk_ms": _pct(chunk_ms),
        "errors": len(errors),
        "first_error": errors[0] if errors else None,
        "health": {
            k: health.get(k)
            for k in (
                "sink_refreshes",
                "stall_resets",
                "chunk_errors",
                "oom_errors",
                "dropped_in",
                "gpu_fps",
                "last_chunk_in",
                "last_chunk_out",
            )
        },
        "gpu": gpu.stop(),
    }


def _median(runs: list[dict[str, Any]], path: tuple[str, ...]) -> float | None:
    vals = []
    for r in runs:
        v: Any = r
        for p in path:
            v = v.get(p) if isinstance(v, dict) else None
        if isinstance(v, (int, float)):
            vals.append(float(v))
    return round(float(np.median(vals)), 3) if vals else None


SUMMARY = {
    "ttff_s": ("ttff_s",),
    "new_fps": ("new_fps",),
    "interval_p50_ms": ("interval_ms", "p50"),
    "interval_p95_ms": ("interval_ms", "p95"),
    "max_freeze_ms": ("max_freeze_ms",),
    "content_age_p50_ms": ("content_age_ms", "p50"),
    "content_age_p95_ms": ("content_age_ms", "p95"),
    "chunk_p50_ms": ("chunk_ms", "p50"),
    "chunk_p95_ms": ("chunk_ms", "p95"),
    "gpu_util_p50_pct": ("gpu", "util_pct", "p50"),
    "gpu_mem_max_mb": ("gpu", "mem_used_mb", "max"),
}


class _FakePipe:
    """Stand-in V2 pipeline: ``chunk_ms`` per chunk, inverted frames (no GPU)."""

    def __init__(self, cfg: Any, chunk_ms: float) -> None:
        self.chunk_size, self.width, self.height = 4, cfg.width, cfg.height
        self.chunk_ms = chunk_ms

    def prepare(self, prompt: str) -> None:
        time.sleep(self.chunk_ms / 1000.0)

    def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
        time.sleep(self.chunk_ms / 1000.0)
        return 255 - frames[-4:]

    def close(self) -> None:
        pass


def make_generator(args: argparse.Namespace, cfg: Any) -> tuple[Any, bool]:
    """(generator, dry_run)."""
    from avb.gen.base import ThemeParams

    theme = ThemeParams(theme_id="bench", prompt=args.prompt, strength=args.strength)
    if args.fake:
        from avb.gen.streamdiffusion_v2 import StreamDiffusionV2Generator, V2BackendConfig

        v2 = V2BackendConfig(
            checkpoint_folder="fake",
            width=cfg.gen.width,
            height=cfg.gen.height,
            fps=cfg.gen.v2_fps,
            pace=cfg.gen.v2_pace,
        )
        gen = StreamDiffusionV2Generator(
            v2,
            theme=theme,
            pipeline_factory=lambda c: _FakePipe(c, args.fake_chunk_ms),
            require_cuda=False,
        )
        gen.warmup()
        return gen, True
    from avb.gen.factory import create_generator

    gen = create_generator(args.generator, cfg.gen, cfg.models_dir)
    gen.load_theme(theme)
    if not args.generator.startswith("remote://"):
        gen.warmup()
    return gen, False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="StreamDiffusionV2 benchmark (T-99)")
    ap.add_argument("--config", help="config.toml (gen.* settings, as on the booth)")
    ap.add_argument(
        "--generator",
        default="streamdiffusionv2",
        help="streamdiffusionv2 (local) or remote://host:port (a running avb-server)",
    )
    ap.add_argument("--fake", action="store_true", help="no GPU: stand-in pipeline (dry run)")
    ap.add_argument("--fake-chunk-ms", type=float, default=270.0)
    ap.add_argument("--video", default=str(ROOT / "fixtures" / "synthetic" / "crossing.avi"))
    ap.add_argument("--fps", type=float, default=0.0, help="camera rate (0 = the video's)")
    ap.add_argument("--seconds", type=float, default=60.0, help="measured time per run")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--prompt", default="the same person, wearing a plain navy football jersey")
    ap.add_argument("--strength", type=float, default=0.7)
    ap.add_argument("--out", default=str(ROOT / "reports" / "bench_v2.json"))
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from avb.config import load_config

    cfg = load_config(args.config)
    frames, video_fps = load_frames(Path(args.video), cfg.gen.width, cfg.gen.height, 900)
    fps = args.fps or video_fps
    gen, dry = make_generator(args, cfg)
    try:
        runs = [run_once(gen, frames, fps, args.seconds) for _ in range(max(args.runs, 1))]
    finally:
        gen.close()
    report = {
        "tool": "bench_v2",
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dry_run": dry,
        "setup": {
            "generator": "fake" if dry else args.generator,
            "gpu": None if dry else gpu_name(),
            "platform": platform.platform(),
            "gen_size": [cfg.gen.width, cfg.gen.height],
            "v2_steps": cfg.gen.v2_steps,
            "v2_mode": cfg.gen.v2_mode,
            "v2_fps": cfg.gen.v2_fps,
            "v2_use_taehv": cfg.gen.v2_use_taehv,
            "v2_pace": cfg.gen.v2_pace,
            "v2_refresh_changed": cfg.gen.v2_refresh_changed,
            "camera_fps": fps,
            "video": str(args.video),
            "seconds_per_run": args.seconds,
            "runs": len(runs),
            "fake_chunk_ms": args.fake_chunk_ms if dry else None,
        },
        "median": {k: _median(runs, p) for k, p in SUMMARY.items()},
        "runs": runs,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["median"], indent=2))
    print(f"bench_v2: wrote {out}{' (dry run)' if dry else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
