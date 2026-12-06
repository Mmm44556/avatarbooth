"""Quality metrics for evaluation (not on the hot path).

``pose_error``: how well a generated frame kept the input pose (T-33 ControlNet check).
Run the same pose detector on the input and on the generated image, pair people by
nearest torso center, and average the distance between corresponding keypoints that
are visible in both, normalized by the input torso size (so the number does not depend
on resolution or how far away people stand). People the detector loses in the output
count as ``missing``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

# MediaPipe indices: shoulders 11/12, hips 23/24; the body keypoints we compare
TORSO = (11, 12, 23, 24)
BODY = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)


@dataclass
class PoseErrorResult:
    error: float  # mean normalized keypoint distance over matched people (nan if none)
    matched: int
    missing: int


def _torso(lm: np.ndarray) -> tuple[np.ndarray, float]:
    t = lm[list(TORSO)]
    center = t.mean(axis=0)
    size = float(np.linalg.norm((t[0] + t[1]) / 2 - (t[2] + t[3]) / 2)) or 1e-6
    return center, size


def pose_error(
    ref: Iterable[tuple[np.ndarray, np.ndarray]],
    out: Iterable[tuple[np.ndarray, np.ndarray]],
    min_visibility: float = 0.5,
) -> PoseErrorResult:
    """``ref`` / ``out``: (landmarks (33, 2), visibility (33,)) per person, same coords."""
    ref, out = list(ref), list(out)
    used: set[int] = set()
    errors: list[float] = []
    missing = 0
    for lm_r, vis_r in ref:
        c_r, size = _torso(lm_r)
        cand = [
            (float(np.linalg.norm(_torso(lm_o)[0] - c_r)), j)
            for j, (lm_o, _) in enumerate(out)
            if j not in used
        ]
        if not cand or min(cand)[0] > size:  # nobody where this person stood
            missing += 1
            continue
        j = min(cand)[1]
        used.add(j)
        lm_o, vis_o = out[j]
        idx = [k for k in BODY if vis_r[k] >= min_visibility and vis_o[k] >= min_visibility]
        if not idx:
            missing += 1
            continue
        errors.append(float(np.linalg.norm(lm_r[idx] - lm_o[idx], axis=1).mean() / size))
    return PoseErrorResult(float(np.mean(errors)) if errors else float("nan"), len(errors), missing)


def pose_error_images(
    detect_ref: Callable[[np.ndarray], list],
    detect_out: Callable[[np.ndarray], list],
    ref_img: np.ndarray,
    out_img: np.ndarray,
) -> PoseErrorResult:
    """Convenience wrapper: detectors return objects with ``landmarks`` / ``visibility``.
    Use separate detector instances for ref and out (MediaPipe VIDEO mode keeps state)."""
    return pose_error(
        [(p.landmarks, p.visibility) for p in detect_ref(ref_img)],
        [(p.landmarks, p.visibility) for p in detect_out(out_img)],
    )
