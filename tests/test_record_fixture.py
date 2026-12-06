"""T-14 tool: record_fixture (no camera; a synthetic video stands in as the source)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

import make_synthetic_fixtures as msf
import record_fixture as rf
from avb.core.capture import VideoSource

ROOT = Path(__file__).resolve().parents[1]
NOW = lambda: datetime(2026, 12, 6, 15, 30, 0)  # noqa: E731


def test_scenarios_match_spec() -> None:
    assert set(rf.SCENARIOS) == {
        "single_slow",
        "single_fast_close",
        "two_people",
        "multi_enter_exit",
    }
    assert all(20 <= s.seconds <= 30 for s in rf.SCENARIOS.values())


def test_records_with_metadata_and_log(tmp_path: Path, synthetic_dir: Path) -> None:
    src = synthetic_dir / "crossing.avi"  # 4 s at 30 fps
    rc = rf.main(
        [
            "--scenario",
            "two_people",
            "--source",
            str(src),
            "--seconds",
            "2",
            "--out",
            str(tmp_path),
            "--consent-ref",
            "CF-TEST-1,CF-TEST-2",
            "--confirm-consent",
            "--notes",
            "synthetic",
        ],
        now=NOW,
    )
    assert rc == 0
    video = tmp_path / "two_people_20261206-153000.mp4"
    meta = json.loads(video.with_suffix(".json").read_text())
    assert meta["frames"] == 60 and meta["measured_fps"] == pytest.approx(30, abs=0.1)
    assert meta["consent_ref"] == "CF-TEST-1,CF-TEST-2" and meta["scenario"] == "two_people"
    assert (meta["width"], meta["height"]) == (msf.WIDTH, msf.HEIGHT)
    with VideoSource(video) as v:
        frames = list(v)
    assert len(frames) == 60 and frames[-1][1] == round(59 * 1000 / 30)
    log = (tmp_path / "README.md").read_text()
    assert "| two_people_20261206-153000.mp4 | two_people |" in log and "CF-TEST-1" in log
    # a second recording appends, header written once
    rf.main(
        [
            "--scenario",
            "single_slow",
            "--source",
            str(src),
            "--seconds",
            "1",
            "--out",
            str(tmp_path),
            "--consent-ref",
            "CF-TEST-3",
            "--confirm-consent",
        ],
        now=NOW,
    )
    log = (tmp_path / "README.md").read_text()
    assert log.count("| file |") == 1 and "single_slow_20261206-153000.mp4" in log


@pytest.mark.parametrize(
    ("args", "msg"),
    [
        (["--confirm-consent"], "--consent-ref is required"),
        (["--consent-ref", "  "], "--consent-ref is required"),
        (["--consent-ref", "CF-1"], "--confirm-consent is required"),
    ],
)
def test_refuses_without_consent(
    tmp_path: Path, synthetic_dir: Path, capsys: pytest.CaptureFixture[str], args, msg
) -> None:
    rc = rf.main(
        [
            "--scenario",
            "single_slow",
            "--source",
            str(synthetic_dir / "crossing.avi"),
            "--out",
            str(tmp_path),
            *args,
        ]
    )
    assert rc == 1 and msg in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []  # nothing written


def test_refuses_unignored_path_in_repo(capsys: pytest.CaptureFixture[str]) -> None:
    bad = ROOT / "tests"  # tracked folder, not ignored
    with pytest.raises(rf.RecordError, match="NOT git-ignored"):
        rf.check_not_committable(bad / "x.mp4")
    rf.check_not_committable(ROOT / "fixtures" / "real" / "x.mp4")  # ignored: ok


def test_outside_repo_allowed(tmp_path: Path) -> None:
    rf.check_not_committable(tmp_path / "x.mp4")


def test_missing_camera_reports_error(tmp_path: Path, capsys, monkeypatch) -> None:
    from avb.core import capture

    class Closed:
        def isOpened(self):  # noqa: N802
            return False

    monkeypatch.setattr(capture.cv2, "VideoCapture", lambda i: Closed())
    rc = rf.main(
        [
            "--scenario",
            "single_slow",
            "--source",
            "5",
            "--out",
            str(tmp_path),
            "--consent-ref",
            "CF-1",
            "--confirm-consent",
        ]
    )
    assert rc == 1 and "cannot open camera 5" in capsys.readouterr().err
