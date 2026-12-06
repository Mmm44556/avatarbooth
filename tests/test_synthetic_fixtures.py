"""T-11: synthetic fixtures load, and ground truth matches the video pixels exactly."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.core.capture import VideoSource

NAMES = sorted(msf.SCENARIOS)


@pytest.fixture(scope="module", params=NAMES)
def fx_frames(request: pytest.FixtureRequest, synthetic_dir: Path):
    fx = msf.load_fixture(request.param, synthetic_dir)
    with VideoSource(fx.video) as src:
        frames = list(src)
    return fx, frames


def test_loadable_and_consistent_lengths(fx_frames) -> None:
    fx, frames = fx_frames
    n = fx.meta["frame_count"]
    assert len(frames) == n == len(fx.frames) == fx.labels.shape[0]
    assert fx.labels.shape[1:] == (fx.meta["height"], fx.meta["width"])
    assert [f[1] for f in frames] == [g["timestamp_ms"] for g in fx.frames]
    assert [g["frame_id"] for g in fx.frames] == list(range(n))


def test_ground_truth_matches_pixels(fx_frames) -> None:
    fx, frames = fx_frames
    bg = fx.background()
    colors = fx.meta["person_colors"]
    for (fid, _, rgb), gt in zip(frames, fx.frames, strict=True):
        union = fx.person_mask(fid)
        # outside the masks the frame is exactly the background; inside it never is
        assert np.array_equal(rgb[~union], bg[~union]), fid
        assert np.all(np.any(rgb[union] != bg[union], axis=-1)), fid
        ids_in_labels = set(np.unique(fx.labels[fid]).tolist()) - {0}
        assert ids_in_labels == {p["id"] + 1 for p in gt["persons"] if p["visible_area"] > 0}
        for p in gt["persons"]:
            m = fx.person_mask(fid, p["id"])
            assert int(m.sum()) == p["visible_area"]
            # every visible pixel has this person's head or body color
            px = rgb[m]
            head = np.all(px == colors[p["id"]]["head"], axis=-1)
            body = np.all(px == colors[p["id"]]["body"], axis=-1)
            assert np.all(head | body), (fid, p["id"])
            # visible pixels lie inside the bbox; unoccluded -> bbox is exactly tight
            x0, y0, x1, y1 = p["bbox"]
            ys, xs = np.nonzero(m)
            if xs.size:
                assert x0 <= xs.min() and xs.max() < x1 and y0 <= ys.min() and ys.max() < y1
            if not p["occluded"]:
                assert [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] == p["bbox"]
                assert p["visible_area"] == p["area"]


def _present(fx: msf.Fixture, pid: int) -> list[bool]:
    return [any(p["id"] == pid for p in g["persons"]) for g in fx.frames]


def test_scenarios_cover_required_situations(synthetic_dir: Path) -> None:
    ee = msf.load_fixture("enter_exit", synthetic_dir)
    pres = _present(ee, 0)
    assert not pres[0] and any(pres) and not pres[-1]  # enters, then leaves
    first, last = pres.index(True), len(pres) - 1 - pres[::-1].index(True)
    assert all(pres[first : last + 1])

    cr = msf.load_fixture("crossing", synthetic_dir)
    both = [g for g in cr.frames if len(g["persons"]) == 2]
    assert any(p["occluded"] for g in both for p in g["persons"])
    # order of the two people along x swaps (they actually cross)
    order = [g["persons"][0]["bbox"][0] < g["persons"][1]["bbox"][0] for g in both]
    assert order[0] != order[-1]

    ap = msf.load_fixture("approach", synthetic_dir)
    areas = [g["persons"][0]["area"] for g in ap.frames]
    assert max(areas) > 4 * areas[0]
    assert any(g["persons"][0]["truncated"] for g in ap.frames)
    assert not ap.frames[0]["persons"][0]["truncated"]

    tp = msf.load_fixture("three_people", synthetic_dir)
    counts = [len(g["persons"]) for g in tp.frames]
    assert max(counts) == 3 and counts[0] == 0 and counts[-1] == 2


def test_deterministic(tmp_path: Path, synthetic_dir: Path) -> None:
    msf.write_fixture("crossing", tmp_path)
    a = msf.load_fixture("crossing", tmp_path)
    b = msf.load_fixture("crossing", synthetic_dir)
    assert a.meta == b.meta
    assert np.array_equal(a.labels, b.labels)
    assert a.video.read_bytes() == b.video.read_bytes()


def test_cli_writes_files(tmp_path: Path) -> None:
    assert msf.main(["--out", str(tmp_path), "--only", "approach"]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {
        "approach.avi",
        "approach.json",
        "approach_labels.npz",
    }
