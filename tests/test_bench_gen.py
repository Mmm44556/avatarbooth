"""T-34: generation benchmark sweep (format on any machine; real numbers on CUDA)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import bench


class Slow:
    def __init__(self, ms: float) -> None:
        from avb.gen.passthrough import PassthroughGenerator

        self.inner = PassthroughGenerator(delay_ms=ms)

    def generate(self, req):
        return self.inner.generate(req)

    def health(self):
        return {"vram_peak_mb": 1234.5}

    def close(self):
        pass


def test_sweep_rows_fps_and_errors() -> None:
    def make(w, h, steps, n_cn):
        if n_cn == 2:
            raise RuntimeError("CUDA out of memory")
        return Slow(5.0 * steps)

    r = bench.bench_generation(
        make,
        sizes=((64, 64), (64, 112)),
        steps=(1, 2),
        controlnets=(0, 2),
        frames=8,
        warmup=1,
        target_fps=100,
    )
    assert len(r["rows"]) == 8
    failed = [row for row in r["rows"] if "error" in row]
    assert len(failed) == 4 and all("out of memory" in row["error"] for row in failed)
    ok = [row for row in r["rows"] if "fps" in row]
    one = next(row for row in ok if row["steps"] == 1)
    two = next(row for row in ok if row["steps"] == 2)
    assert 100 < one["fps"] < 220 and two["fps"] < one["fps"]
    assert one["vram_peak_mb"] == 1234.5 and one["p95_ms"] >= one["p50_ms"]
    assert r["best"]["steps"] == 1 and r["meets_target"]
    assert all(row["fps"] >= 100 for row in r["meeting_target"])
    table = bench.markdown_table(r)
    assert table.count("\n") == 9 and "失敗" in table and "64×112" in table


def test_bench_frame_has_controls() -> None:
    img, ctrl = bench.bench_frame(96, 160)
    assert img.shape == (160, 96, 3) and set(ctrl) == {"pose", "canny"}
    assert ctrl["pose"].max() > 0 and ctrl["canny"].max() > 0


def test_main_generation_stage_writes_reports(tmp_path: Path) -> None:
    assert (
        bench.main(["--stages", "generation", "--gen-frames", "5", "--out-dir", str(tmp_path)]) == 0
    )
    data = json.loads((tmp_path / "bench_gen.json").read_text())
    assert data["rows"] and "backend" in data and "timestamp" in data
    full = json.loads((tmp_path / "bench.json").read_text())
    assert "generation" in full["stages"] and "remote_roundtrip" not in full["stages"]


def test_upscale_stage(tmp_path: Path) -> None:
    assert bench.main(["--stages", "upscale", "--out-dir", str(tmp_path)]) == 0
    up = json.loads((tmp_path / "bench.json").read_text())["stages"]["upscale"]
    assert up["output"] == "1080x1920" and up["meets_5ms"] is True


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("AVB_BENCH_MODEL"), reason="set AVB_BENCH_MODEL")
def test_cuda_some_config_reaches_20fps(tmp_path: Path) -> None:
    """[CUDA] on an RTX 4090-class GPU at least one configuration reaches >= 20 fps."""
    assert bench.main(["--stages", "generation", "--out-dir", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "bench_gen.json").read_text())
    assert not data["dry_run"] and data["meets_target"], data["best"]
