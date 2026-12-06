"""Ground-truth Vision for synthetic fixtures (tests / benchmarks).

MediaPipe does not detect the flat geometric people in synthetic fixtures, so pipeline
tests that need people use this instead: persons come from the fixture's per-frame
bounding boxes (with a stick-figure pose laid out inside the box), the mask from the
pixel-exact label maps. Gestures can be scripted per frame.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from avb.core.types import GestureEvent, Person, VisionResult
from make_synthetic_fixtures import Fixture

# (x, y) of the 33 MediaPipe landmarks in a unit box (x 0..1 left->right of the image,
# y 0..1 top->bottom); the person faces the camera, so their left is image right.
_UNIT = np.array(
    [[0.5, 0.08]]  # 0 nose
    + [[0.53, 0.06], [0.55, 0.06], [0.57, 0.06], [0.47, 0.06], [0.45, 0.06], [0.43, 0.06]]
    + [[0.6, 0.07], [0.4, 0.07], [0.53, 0.1], [0.47, 0.1]]  # 7-10 ears, mouth
    + [[0.75, 0.22], [0.25, 0.22], [0.85, 0.38], [0.15, 0.38], [0.9, 0.52], [0.1, 0.52]]
    + [[0.92, 0.55], [0.08, 0.55], [0.9, 0.56], [0.1, 0.56], [0.88, 0.55], [0.12, 0.55]]
    + [[0.62, 0.55], [0.38, 0.55], [0.62, 0.77], [0.38, 0.77], [0.62, 0.97], [0.38, 0.97]]
    + [[0.62, 0.99], [0.38, 0.99], [0.66, 1.0], [0.34, 1.0]],
    np.float32,
)


class GroundTruthVision:
    def __init__(
        self,
        fixture: Fixture,
        gestures: Callable[[int, list[Person]], list[GestureEvent]] | None = None,
    ) -> None:
        self.fx = fixture
        self.gestures = gestures

    def process(self, frame_id: int, timestamp_ms: int, rgb: np.ndarray) -> VisionResult:
        meta = self.fx.meta["frames"][frame_id]
        persons = []
        for p in meta["persons"]:
            x0, y0, x1, y1 = p["bbox"]
            xy = _UNIT * [x1 - x0, y1 - y0] + [x0, y0]
            persons.append(Person(p["id"] + 1, (x0, y0, x1, y1), xy, np.ones(33, np.float32)))
        mask = self.fx.person_mask(frame_id).astype(np.float32)
        events = self.gestures(frame_id, persons) if self.gestures else []
        return VisionResult(frame_id, timestamp_ms, persons, mask, gestures=events)

    def close(self) -> None:
        pass
