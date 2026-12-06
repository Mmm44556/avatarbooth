"""Synthetic test fixtures (T-11): moving geometric "people" with exact ground truth.

Each scenario produces, in the output folder:

- ``<name>.avi``          lossless FFV1 video (RGB content, exactly reproducible)
- ``<name>.json``         metadata + per-frame ground truth (bboxes, areas, flags)
- ``<name>_labels.npz``   ``labels``: (N, H, W) uint8; 0 = background, k = person index k-1
                          (visible pixels after occlusion; nearer people drawn on top)

A person is an ellipse head on a rectangular body; head and body have distinct flat
colors per person. Bboxes are ``[x0, y0, x1, y1]`` with exclusive x1/y1, the tight box of
the person's *full* silhouette clipped to the frame (occlusion does not shrink it).
Ground truth comes from the same rasterization as the video, so it is pixel-exact.

Usage: ``uv run python tools/make_synthetic_fixtures.py [--out fixtures/synthetic]``
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "fixtures" / "synthetic"
WIDTH, HEIGHT, FPS = 640, 360, 30.0
FOURCC = "FFV1"

# (head RGB, body RGB) per person index. Background stays within R,B <= 70, so these
# saturated colors can never coincide with a background pixel.
PERSON_COLORS: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = [
    ((235, 190, 160), (220, 40, 40)),
    ((200, 150, 120), (40, 70, 230)),
    ((250, 215, 185), (240, 200, 30)),
]


@dataclass
class Keyframe:
    t: float  # seconds
    cx: float  # horizontal center, px
    feet_y: float  # bottom of the body, px
    scale: float  # 1.0 = 60% of frame height


@dataclass
class Actor:
    keyframes: list[Keyframe]

    def state(self, t: float) -> Keyframe | None:
        """Linear interpolation; ``None`` outside the keyframe time range."""
        ks = self.keyframes
        if t < ks[0].t or t > ks[-1].t:
            return None
        for a, b in zip(ks, ks[1:], strict=False):
            if a.t <= t <= b.t:
                u = 0.0 if b.t == a.t else (t - a.t) / (b.t - a.t)
                return Keyframe(
                    t,
                    a.cx + u * (b.cx - a.cx),
                    a.feet_y + u * (b.feet_y - a.feet_y),
                    a.scale + u * (b.scale - a.scale),
                )
        return ks[-1]


@dataclass
class Scenario:
    name: str
    duration_s: float
    actors: list[Actor]
    description: str = ""
    tags: list[str] = field(default_factory=list)


def _k(t: float, cx: float, feet_y: float, scale: float) -> Keyframe:
    return Keyframe(t, cx, feet_y, scale)


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in [
        Scenario(
            "enter_exit",
            4.0,
            [
                Actor(
                    [
                        _k(0.0, -80, 330, 0.8),
                        _k(1.2, 320, 330, 0.8),
                        _k(2.4, 320, 330, 0.8),
                        _k(3.6, 720, 330, 0.8),
                    ]
                )
            ],
            "one person walks in from the left, stands, walks out to the right",
            ["enter", "exit"],
        ),
        Scenario(
            "crossing",
            4.0,
            [
                Actor([_k(0.0, -60, 335, 0.85), _k(4.0, 700, 335, 0.85)]),
                Actor([_k(0.0, 700, 300, 0.65), _k(4.0, -60, 300, 0.65)]),
            ],
            "two people cross paths; the nearer one occludes the farther one",
            ["enter", "exit", "crossing", "occlusion"],
        ),
        Scenario(
            "approach",
            4.0,
            [
                Actor(
                    [
                        _k(0.0, 320, 300, 0.5),
                        _k(1.6, 330, 470, 1.6),
                        _k(2.4, 330, 470, 1.6),
                        _k(4.0, 320, 300, 0.5),
                    ]
                )
            ],
            "one person walks toward the camera until truncated by the frame, then back",
            ["approach", "truncated"],
        ),
        Scenario(
            "three_people",
            5.0,
            [
                Actor(
                    [
                        _k(0.0, -60, 340, 0.8),
                        _k(1.5, 220, 340, 0.8),
                        _k(3.5, 470, 340, 0.8),
                        _k(5.0, 470, 340, 0.8),
                    ]
                ),
                Actor(
                    [
                        _k(0.7, 700, 305, 0.6),
                        _k(2.0, 420, 305, 0.6),
                        _k(3.0, 420, 305, 0.6),
                        _k(4.3, 720, 305, 0.6),
                    ]
                ),
                Actor([_k(1.4, -60, 320, 0.7), _k(3.0, 160, 320, 0.7), _k(5.0, 160, 320, 0.7)]),
            ],
            "three people enter at different times, cross, and one leaves",
            ["enter", "exit", "crossing", "occlusion", "multi"],
        ),
    ]
}


def background(width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """Static pitch-like background (RGB): vertical gradient, mowing stripes, field lines."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.arange(width, dtype=np.float32)[None, :]
    stripes = ((x // 40) % 2) * 12.0
    g = 90.0 + 60.0 * y + stripes
    img = np.zeros((height, width, 3), np.float32)
    img[..., 0] = 25.0 + 20.0 * y
    img[..., 1] = g
    img[..., 2] = 30.0 + 15.0 * (1.0 - y)
    out = np.clip(img, 0, 255).astype(np.uint8)
    line = (60, 210, 70)  # R,B <= 70
    cv2.line(out, (width // 2, 0), (width // 2, height - 1), line, 2)
    cv2.circle(out, (width // 2, height // 2), height // 5, line, 2)
    cv2.line(out, (0, int(height * 0.35)), (width - 1, int(height * 0.35)), line, 2)
    return out


def _parts(k: Keyframe, height: int) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Integer geometry: (ellipse center, axes) and (rect pt1, pt2)."""
    h = k.scale * height * 0.6
    head_c = (int(round(k.cx)), int(round(k.feet_y - h + 0.09 * h)))
    head_axes = (max(1, int(round(0.075 * h))), max(1, int(round(0.09 * h))))
    p1 = (int(round(k.cx - 0.12 * h)), int(round(k.feet_y - h + 0.17 * h)))
    p2 = (int(round(k.cx + 0.12 * h)), int(round(k.feet_y)))
    return (head_c, head_axes), (p1, p2)


def _draw(canvas: np.ndarray, k: Keyframe, head_val: Any, body_val: Any) -> None:
    (hc, ha), (p1, p2) = _parts(k, canvas.shape[0])
    cv2.rectangle(canvas, p1, p2, body_val, thickness=-1, lineType=cv2.LINE_8)
    cv2.ellipse(canvas, hc, ha, 0, 0, 360, head_val, thickness=-1, lineType=cv2.LINE_8)


def _tight_bbox(mask: np.ndarray) -> list[int] | None:
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return None
    return [int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1]


def render(
    scn: Scenario, width: int = WIDTH, height: int = HEIGHT, fps: float = FPS
) -> Iterator[tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
    """Yield (rgb, labels, frame_gt) for every frame of ``scn``."""
    bg = background(width, height)
    n = int(round(scn.duration_s * fps))
    for fid in range(n):
        t = fid / fps
        states = [(pid, a.state(t)) for pid, a in enumerate(scn.actors)]
        present = [(pid, k) for pid, k in states if k is not None]
        present.sort(key=lambda pk: pk[1].scale)  # far (small) first, near drawn on top
        frame = bg.copy()
        labels = np.zeros((height, width), np.uint8)
        persons = []
        for pid, k in present:
            solo = np.zeros((height, width), np.uint8)
            _draw(solo, k, 1, 1)
            bbox = _tight_bbox(solo)
            if bbox is None:
                continue  # entirely off-screen
            head, body = PERSON_COLORS[pid]
            _draw(frame, k, head, body)
            _draw(labels, k, pid + 1, pid + 1)
            x0, y0, x1, y1 = bbox
            persons.append(
                {
                    "id": pid,
                    "bbox": bbox,
                    "area": int(solo.sum()),
                    "truncated": bool(x0 == 0 or y0 == 0 or x1 == width or y1 == height),
                    "scale": round(k.scale, 4),
                }
            )
        for p in persons:
            p["visible_area"] = int(np.count_nonzero(labels == p["id"] + 1))
            p["occluded"] = p["visible_area"] < p["area"]
        persons.sort(key=lambda p: p["id"])
        gt = {"frame_id": fid, "timestamp_ms": int(round(t * 1000)), "persons": persons}
        yield frame, labels, gt


def write_fixture(
    name: str, out_dir: Path, width: int = WIDTH, height: int = HEIGHT, fps: float = FPS
) -> Path:
    scn = SCENARIOS[name]
    out_dir.mkdir(parents=True, exist_ok=True)
    video = out_dir / f"{name}.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*FOURCC), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {FOURCC} video {video}")
    frames_gt, label_stack = [], []
    try:
        for rgb, labels, gt in render(scn, width, height, fps):
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            label_stack.append(labels)
            frames_gt.append(gt)
    finally:
        writer.release()
    np.savez_compressed(out_dir / f"{name}_labels.npz", labels=np.stack(label_stack))
    meta = {
        "name": name,
        "description": scn.description,
        "tags": scn.tags,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": len(frames_gt),
        "num_actors": len(scn.actors),
        "person_colors": [{"head": list(h), "body": list(b)} for h, b in PERSON_COLORS],
        "bbox_format": "x0,y0,x1,y1 (x1,y1 exclusive), full silhouette clipped to frame",
        "video": video.name,
        "labels": f"{name}_labels.npz",
        "frames": frames_gt,
    }
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
    return video


@dataclass
class Fixture:
    name: str
    video: Path
    meta: dict[str, Any]
    labels: np.ndarray  # (N, H, W) uint8

    @property
    def frames(self) -> list[dict[str, Any]]:
        return self.meta["frames"]

    def person_mask(self, frame_id: int, person_id: int | None = None) -> np.ndarray:
        """Bool mask of visible pixels: one person, or all people when ``person_id`` is None."""
        lab = self.labels[frame_id]
        return lab > 0 if person_id is None else lab == person_id + 1

    def background(self) -> np.ndarray:
        return background(self.meta["width"], self.meta["height"])


def load_fixture(name: str, directory: Path = DEFAULT_OUT) -> Fixture:
    meta = json.loads((directory / f"{name}.json").read_text())
    with np.load(directory / meta["labels"]) as z:
        labels = z["labels"]
    return Fixture(name, directory / meta["video"], meta, labels)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic fixtures with ground truth.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--only", nargs="+", choices=sorted(SCENARIOS))
    args = ap.parse_args(argv)
    for name in args.only or SCENARIOS:
        video = write_fixture(name, args.out)
        print(f"wrote {video} (+ .json, _labels.npz)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
