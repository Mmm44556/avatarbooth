"""T-80: full-pipeline benchmark (report format on any machine; targets on CUDA)."""

from __future__ import annotations

import json
from pathlib import Path

import bench


def _rec(fid: int, gen_frame: int, gen_ms: float, lat: float, **stages: float) -> dict:
    return {
        "frame_id": fid,
        "gen_frame": gen_frame,
        "gen_latency_ms": gen_ms,
        "latency_ms": lat,
        "stages_ms": {"vision": 10.0, "total": 20.0, **stages},
    }


def test_stats_count_each_generation_once() -> None:
    recs = [_rec(i, i // 2, 30.0, 100.0 + i) for i in range(10)]  # each result shown twice
    s = bench.pipeline_stats(recs, wall_s=1.0, frames_in=12)
    assert s["output_fps"] == 10 and s["gen_fps"] == 5
    assert s["input_dropped"] == 2 and s["frames_processed"] == 10
    assert s["stages"]["vision"]["p50_ms"] == 10.0 and "safety" not in s["stages"]
    assert s["latency"]["p50_ms"] == 104.5 and s["latency"]["p95_ms"] > 108
    assert s["generator_ms"]["p50_ms"] == 30.0


def test_assess_targets_and_bottlenecks() -> None:
    recs = [_rec(i, i, 60.0, 180.0, temporal=12.0) for i in range(30)]
    s = bench.pipeline_stats(recs, wall_s=2.0, frames_in=30)  # 15 fps
    a = bench.assess(s, dry_run=False)
    assert a["targets"] == {
        "gen_fps>=20": False,
        "latency_p50<=150ms": False,
        "output_fps>=30": False,
    }
    assert not a["meets_all"]
    names = [b["stage"] for b in a["bottlenecks"]]
    assert names[0] == "generator (worker thread)" and "temporal" in names
    assert a["bottlenecks"][0]["share_of_frame_budget"] == 1.8

    fast = bench.pipeline_stats([_rec(i, i, 5.0, 60.0) for i in range(60)], 2.0, 60)
    ok = bench.assess(fast, dry_run=False)
    assert ok["meets_all"] and ok["bottlenecks"] == []
    dry = bench.assess(fast, dry_run=True)
    assert list(dry["targets"]) == ["output_fps>=30"]


def test_pipeline_stage_writes_report(tmp_path: Path, synthetic_dir: Path) -> None:
    r = bench.bench_pipeline(
        "passthrough",
        frames=50,
        camera=(640, 360),
        video=synthetic_dir / "crossing.avi",
        out_dir=tmp_path,
        warmup_frames=10,
    )
    assert r["dry_run"] and r["frames_in"] == 40 and r["frames_processed"] <= 40
    for k in ("vision", "conditioning", "generate", "temporal", "composite", "output", "total"):
        assert r["stages"][k]["p95_ms"] >= r["stages"][k]["p50_ms"] >= 0
    assert r["latency"]["p50_ms"] > 0 and r["generator_ms"] is not None
    assert r["vram_peak_mb"] is None  # no CUDA here
    assert "output_fps>=30" in r["targets"]
    md = bench.pipeline_markdown(r)
    assert "端到端延遲" in md and "目標" in md
    # the per-frame log holds numbers only
    for line in (tmp_path / "bench_pipeline.jsonl").read_text().splitlines():
        assert len(line) < 2000
    json.dumps(r)  # serializable


def test_loop_source_continues_ids_and_resizes(synthetic_dir: Path) -> None:
    src = bench.LoopSource(synthetic_dir / "crossing.avi", frames=130, fps=1000, size=(320, 180))
    items = list(src)
    assert [i for i, _, _ in items] == list(range(130))
    assert items[129][1] == 129 and items[0][2].shape == (180, 320, 3)
    assert (items[125][2] == items[5][2]).all()  # looped (120-frame clip)
