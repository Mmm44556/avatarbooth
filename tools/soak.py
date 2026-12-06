"""Soak test (T-81): run the booth headless in live mode for a long time and watch memory.

    uv run python tools/soak.py --minutes 30            # acceptance: RSS growth < 5 %

The source is a synthetic clip looped at camera rate (1920x1080@30), vision is real
MediaPipe, the generation path runs on every frame (Passthrough unless --generator), and
the theme changes every ``--theme-every-s`` seconds (rebuild/reload paths leak most
often). Memory is sampled every 30 frames by the app. Growth is measured from the end of
the warm-up (allocator pools, MediaPipe graphs and caches fill up during the first
minute) to the end: mean of the last 10 samples vs mean of the first 10 after warm-up.

The judged metric is ``mem_mb`` (macOS phys_footprint, Windows private bytes, Linux RSS;
see ``avb.booth.app.mem_mb``). RSS is reported too: on macOS it keeps rising for many
minutes because freed malloc pages stay "resident but reusable" (MADV_FREE) until the
system needs them; a 30-minute Mac run showed RSS +27 % with a flat footprint (D-30).

Writes ``reports/soak.json`` (numbers only).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))


class ThemeCyclingSource:
    """Wraps a source; asks the app to switch theme every ``every_s`` seconds of video.
    The switch runs on the app's main thread (through ``pending_theme``), never here."""

    def __init__(self, inner: Any, app_ref: list[Any], every_s: float, fps: float) -> None:
        self.inner, self.app_ref = inner, app_ref
        self.every = max(1, int(every_s * fps))

    def __iter__(self):
        for fid, ts, rgb in self.inner:
            if fid and fid % self.every == 0 and self.app_ref:
                self.app_ref[0].request_theme_step(1)
            yield fid, ts, rgb

    def close(self) -> None:
        self.inner.close()


def growth(samples: list[float], warmup: int) -> dict[str, Any]:
    after = samples[warmup:]
    if len(after) < 20:
        return {"samples": len(samples), "growth_pct": None, "note": "too short"}
    base = sum(after[:10]) / 10
    end = sum(after[-10:]) / 10
    return {
        "samples": len(samples),
        "baseline_mb": round(base, 1),
        "end_mb": round(end, 1),
        "peak_mb": max(samples),
        "growth_pct": round((end - base) / base * 100, 2),
    }


def soak(
    minutes: float,
    generator: str = "passthrough",
    warmup_s: float = 60.0,
    theme_every_s: float = 20.0,
    camera: tuple[int, int] = (1920, 1080),
    out_dir: Path | None = None,
) -> dict[str, Any]:
    from avb.booth.app import RSS_EVERY, BoothApp
    from avb.config import load_config
    from bench import LoopSource

    fps = 30.0
    out_dir = out_dir or ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    video = ROOT / "fixtures" / "synthetic" / "crossing.avi"
    if not video.is_file():
        import make_synthetic_fixtures as msf

        msf.main(["--out", str(video.parent)])
    cfg = load_config(
        None,
        {
            "source": str(video),
            "generator": generator,
            "output": "null",
            "headless": True,
            "sync": False,
            "themes_dir": str(ROOT / "themes"),
            "models_dir": str(ROOT / "models"),
        },
    )
    frames = int(minutes * 60 * fps)
    app_ref: list[Any] = []
    source = ThemeCyclingSource(LoopSource(video, frames, fps, camera), app_ref, theme_every_s, fps)
    app = BoothApp.from_config(cfg, log_path=None, force_live=True, source=source)
    app_ref.append(app)
    t0 = time.monotonic()
    try:
        summary = app.run()
    finally:
        app.close()
    warm = int(warmup_s * fps / RSS_EVERY)
    result = {
        "minutes": minutes,
        "generator": generator,
        "frames": summary["frames"],
        "fps": summary["fps"],
        "wall_s": round(time.monotonic() - t0, 1),
        "theme_switches": app.theme_switches,
        "mem": growth(app.mem_mb, warm),
        "rss": growth(app.rss_mb, warm),
        "mem_samples_mb": app.mem_mb,
        "rss_samples_mb": app.rss_mb,
    }
    g = result["mem"]["growth_pct"]
    result["meets_5pct"] = g is not None and g < 5.0
    (out_dir / "soak.json").write_text(json.dumps(result, indent=2))
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--generator", default="passthrough")
    ap.add_argument("--warmup-s", type=float, default=60.0)
    ap.add_argument("--theme-every-s", type=float, default=20.0)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    a = ap.parse_args(argv)
    r = soak(a.minutes, a.generator, a.warmup_s, a.theme_every_s, out_dir=a.out_dir)
    print(json.dumps({k: v for k, v in r.items() if not k.endswith("_samples_mb")}, indent=2))
    return 0 if r["meets_5pct"] else 1


if __name__ == "__main__":
    sys.exit(main())
