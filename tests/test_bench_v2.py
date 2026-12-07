"""T-99: V2 benchmark tool (dry run with the stand-in pipeline; real numbers are [CUDA])."""

from __future__ import annotations

import json
from pathlib import Path

import bench_v2


def test_dry_run_writes_report(tmp_path: Path, synthetic_dir: Path) -> None:
    out = tmp_path / "bench_v2.json"
    rc = bench_v2.main(
        [
            "--fake",
            "--fake-chunk-ms",
            "40",
            "--seconds",
            "1.0",
            "--runs",
            "2",
            "--video",
            str(synthetic_dir / "enter_exit.avi"),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    r = json.loads(out.read_text())
    assert r["dry_run"] is True and r["setup"]["runs"] == 2 and len(r["runs"]) == 2
    m = r["median"]
    assert m["new_fps"] and m["new_fps"] > 0 and m["ttff_s"] is not None
    assert m["chunk_p50_ms"] and m["chunk_p50_ms"] >= 40
    run = r["runs"][0]
    # a decode shown on several calls counts once: fewer new frames than frames sent
    assert 0 < run["new_frames"] < run["frames_sent"]
    assert run["content_age_ms"]["p50"] is not None
