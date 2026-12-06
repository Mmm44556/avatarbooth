"""Multi-person tracking with stable ids and enter/exit hysteresis (SPEC 4.2).

Association cost = (1 - IoU) + ``dist_weight`` * center distance / predicted-box diagonal,
using a constant-velocity prediction so people who cross (and briefly occlude each other)
keep their ids. Coasting (currently undetected) tracks pay ``coast_penalty``, so while two
people overlap the single visible detection stays with the track that was seen last frame
instead of jumping to the hidden person's (drifting) prediction. Assignment is exhaustive
(optimal) for the small numbers of people a booth sees, greedy beyond ``MAX_EXHAUSTIVE``.

Hysteresis:
- a new detection must be matched in ``enter_frames`` consecutive frames before it gets
  an id and is reported (a single miss while tentative discards it);
- a confirmed track is kept (reported, coasting) until it has been missed in
  ``exit_frames`` consecutive frames, then removed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

MAX_EXHAUSTIVE = 7


@dataclass
class Detection:
    bbox: np.ndarray  # (4,) float x0, y0, x1, y1
    data: Any = None


@dataclass
class Track:
    bbox: np.ndarray
    data: Any = None
    track_id: int | None = None  # assigned when confirmed
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    hits: int = 1  # consecutive matched frames
    misses: int = 0  # consecutive missed frames

    @property
    def confirmed(self) -> bool:
        return self.track_id is not None


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _assign(cost: np.ndarray, valid: np.ndarray) -> list[tuple[int, int]]:
    """Max number of valid pairs, then min total cost."""
    n_t, n_d = cost.shape
    if n_t == 0 or n_d == 0:
        return []
    if n_t > MAX_EXHAUSTIVE:
        pairs, used_t, used_d = [], set(), set()
        for flat in np.argsort(cost, axis=None):
            t, d = divmod(int(flat), n_d)
            if valid[t, d] and t not in used_t and d not in used_d:
                pairs.append((t, d))
                used_t.add(t)
                used_d.add(d)
        return pairs

    best: tuple[int, float, list[tuple[int, int]]] = (0, 0.0, [])

    def rec(t: int, used: frozenset[int], pairs: list[tuple[int, int]], total: float) -> None:
        nonlocal best
        if t == n_t:
            if len(pairs) > best[0] or (len(pairs) == best[0] and total < best[1]):
                best = (len(pairs), total, list(pairs))
            return
        rec(t + 1, used, pairs, total)  # leave track t unmatched
        for d in range(n_d):
            if d not in used and valid[t, d]:
                pairs.append((t, d))
                rec(t + 1, used | {d}, pairs, total + float(cost[t, d]))
                pairs.pop()

    rec(0, frozenset(), [], 0.0)
    return best[2]


class PersonTracker:
    def __init__(
        self,
        enter_frames: int = 5,
        exit_frames: int = 30,
        dist_weight: float = 1.0,
        gate: float = 1.0,
        velocity_smoothing: float = 0.5,
        coast_decay: float = 1.0,
        coast_penalty: float = 0.3,
    ) -> None:
        if enter_frames < 1 or exit_frames < 1:
            raise ValueError("enter_frames and exit_frames must be >= 1")
        self.enter_frames, self.exit_frames = enter_frames, exit_frames
        self.dist_weight, self.gate = dist_weight, gate
        self.velocity_smoothing, self.coast_decay = velocity_smoothing, coast_decay
        self.coast_penalty = coast_penalty
        self.tracks: list[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def _predicted(self, tr: Track) -> np.ndarray:
        return tr.bbox + tr.velocity

    def _cost(self, preds: list[np.ndarray], dets: list[Detection]) -> tuple[Any, Any]:
        cost = np.zeros((len(preds), len(dets)))
        valid = np.zeros((len(preds), len(dets)), bool)
        for i, p in enumerate(preds):
            # coasting predictions are less reliable than tracks matched last frame
            penalty = self.coast_penalty if self.tracks[i].misses else 0.0
            diag = float(np.hypot(p[2] - p[0], p[3] - p[1])) or 1.0
            pc = np.array([(p[0] + p[2]) / 2, (p[1] + p[3]) / 2])
            for j, det in enumerate(dets):
                b = det.bbox
                dist = float(np.hypot((b[0] + b[2]) / 2 - pc[0], (b[1] + b[3]) / 2 - pc[1]))
                ov = iou(p, b)
                cost[i, j] = (1.0 - ov) + self.dist_weight * dist / diag + penalty
                valid[i, j] = ov > 0.0 or dist < self.gate * diag
        return cost, valid

    def update(self, detections: list[Detection]) -> list[Track]:
        """Advance one frame. Returns confirmed tracks (including coasting ones), by id."""
        dets = [Detection(np.asarray(d.bbox, float), d.data) for d in detections]
        preds = [self._predicted(t) for t in self.tracks]
        cost, valid = self._cost(preds, dets)
        pairs = _assign(cost, valid)
        matched_t = {t for t, _ in pairs}
        matched_d = {d for _, d in pairs}

        a = self.velocity_smoothing
        for t, d in pairs:
            tr, det = self.tracks[t], dets[d]
            step = (det.bbox - tr.bbox) / (tr.misses + 1)
            tr.velocity = a * tr.velocity + (1 - a) * step
            tr.bbox, tr.data = det.bbox, det.data
            tr.hits += 1
            tr.misses = 0
            if not tr.confirmed and tr.hits >= self.enter_frames:
                tr.track_id = self._next_id
                self._next_id += 1

        survivors: list[Track] = []
        for i, tr in enumerate(self.tracks):
            if i not in matched_t:
                if not tr.confirmed:
                    continue  # tentative tracks need consecutive hits
                tr.misses += 1
                tr.hits = 0
                if tr.misses >= self.exit_frames:
                    continue
                tr.bbox = tr.bbox + tr.velocity  # coast
                tr.velocity = tr.velocity * self.coast_decay
            survivors.append(tr)
        for j, det in enumerate(dets):
            if j not in matched_d:
                tr = Track(bbox=det.bbox, data=det.data)
                if self.enter_frames <= 1:
                    tr.track_id = self._next_id
                    self._next_id += 1
                survivors.append(tr)
        self.tracks = survivors
        return sorted((t for t in self.tracks if t.confirmed), key=lambda t: t.track_id or 0)
