"""T-12: person tracking (ids, hysteresis) on synthetic bbox sequences."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.core.tracking import Detection, PersonTracker, _assign, iou


def _det(x: float, y: float = 100, w: float = 60, h: float = 160) -> Detection:
    return Detection(np.array([x, y, x + w, y + h], float))


def test_iou() -> None:
    a = np.array([0, 0, 10, 10.0])
    assert iou(a, a) == 1.0
    assert iou(a, np.array([20, 20, 30, 30.0])) == 0.0
    assert iou(a, np.array([5, 0, 15, 10.0])) == pytest.approx(50 / 150)


def test_enter_hysteresis_exact_frame() -> None:
    tr = PersonTracker(enter_frames=5, exit_frames=30)
    outs = [tr.update([_det(100 + i)]) for i in range(6)]
    assert [len(o) for o in outs] == [0, 0, 0, 0, 1, 1]  # reported on the 5th frame
    assert outs[4][0].track_id == 1


def test_enter_requires_consecutive_frames() -> None:
    tr = PersonTracker(enter_frames=5, exit_frames=30)
    seq = [[_det(100)]] * 3 + [[]] + [[_det(100)]] * 5
    outs = [tr.update(d) for d in seq]
    assert [len(o) for o in outs] == [0, 0, 0, 0, 0, 0, 0, 0, 1]  # counter restarted


def test_exit_hysteresis_exact_frame() -> None:
    tr = PersonTracker(enter_frames=5, exit_frames=30)
    for i in range(10):
        tr.update([_det(100 + i)])
    seen = [[t.misses for t in tr.update([])] for _ in range(31)]  # snapshot per frame
    assert seen[:29] == [[m] for m in range(1, 30)]  # coasting for 29 missed frames
    assert seen[29] == []  # removed on the 30th consecutive miss


def test_brief_dropout_keeps_id() -> None:
    tr = PersonTracker(enter_frames=5, exit_frames=30)
    for i in range(10):
        tr.update([_det(100 + 3 * i)])
    for _ in range(10):
        tr.update([])
    out = tr.update([_det(100 + 3 * 20)])  # reappears where velocity predicts
    assert [t.track_id for t in out] == [1] and out[0].misses == 0


def test_optimal_assignment_beats_greedy() -> None:
    # greedy would take (0,0)=0.1 then leave track 1 unmatched; optimal matches both
    cost = np.array([[0.1, 0.2], [0.15, 9.0]])
    valid = np.array([[True, True], [True, False]])
    assert sorted(_assign(cost, valid)) == [(0, 1), (1, 0)]


def _gt_sequences(fx: msf.Fixture, rng: np.random.Generator, min_visible: float = 0.3):
    """Detections a pose model would plausibly give: skip mostly-occluded people, add jitter."""
    seqs = []
    for g in fx.frames:
        dets = []
        for p in g["persons"]:
            if p["visible_area"] < min_visible * p["area"]:
                continue
            box = np.array(p["bbox"], float) + rng.normal(0, 2.0, 4)
            dets.append(Detection(box, p["id"]))
        seqs.append(dets)
    return seqs


@pytest.mark.parametrize("name", ["crossing", "three_people"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_id_swap_on_synthetic_fixtures(synthetic_dir: Path, name: str, seed: int) -> None:
    fx = msf.load_fixture(name, synthetic_dir)
    rng = np.random.default_rng(seed)
    tr = PersonTracker(enter_frames=5, exit_frames=30)
    mapping: dict[int, int] = {}  # gt id -> track id
    for dets in _gt_sequences(fx, rng):
        for t in tr.update(dets):
            if t.misses:
                continue
            gt_id = t.data  # Detection.data carried the ground-truth id
            assert mapping.setdefault(gt_id, t.track_id) == t.track_id, "id swapped"
    # one track id per actor: no new id after occlusion or crossing
    assert len(set(mapping.values())) == len(mapping) == fx.meta["num_actors"]


def test_crossing_has_occlusion_gap(synthetic_dir: Path) -> None:
    """Guard: the crossing scenario really makes a person disappear for some frames."""
    fx = msf.load_fixture("crossing", synthetic_dir)
    seqs = _gt_sequences(fx, np.random.default_rng(0))
    counts = [len(d) for d in seqs]
    both = [i for i, c in enumerate(counts) if c == 2]
    assert any(counts[i] == 1 for i in range(both[0], both[-1]))


def _same_depth_crossing(rng: np.random.Generator, speed: float, gap: int, noise: float):
    """Two same-size people at the same depth walk through each other; while they overlap
    only the front one is detected (the hard, ambiguous case)."""
    n, seqs = 80, []
    for i in range(n):
        xa, xb = 100 + speed * i, 100 + speed * (n - 1) - speed * i
        a = Detection(np.array([xa, 100, xa + 60, 260.0]) + rng.normal(0, noise, 4), "a")
        b = Detection(np.array([xb, 100, xb + 60, 260.0]) + rng.normal(0, noise, 4), "b")
        dets = [a] if abs(xa - xb) < speed * gap else [a, b]
        rng.shuffle(dets)
        seqs.append(dets)
    return seqs


@pytest.mark.parametrize(
    ("speed", "gap", "noise"), [(6, 12, 2), (3, 12, 2), (10, 8, 2), (2, 20, 2), (4, 15, 4)]
)
def test_no_id_swap_same_depth_crossing(speed: float, gap: int, noise: float) -> None:
    for seed in range(20):
        tr = PersonTracker(enter_frames=5, exit_frames=30)
        mapping: dict[str, int] = {}
        for dets in _same_depth_crossing(np.random.default_rng(seed), speed, gap, noise):
            for t in tr.update(dets):
                if not t.misses:
                    assert mapping.setdefault(t.data, t.track_id) == t.track_id, (seed, "swap")
        assert len(set(mapping.values())) == 2, seed
