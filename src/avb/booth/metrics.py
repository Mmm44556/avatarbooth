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


# ------------------------------------------------------------- temporal (SPEC 4.8)


def _flow(cur_cam: np.ndarray, prev_cam: np.ndarray) -> np.ndarray:
    from avb.booth.temporal import FlowEstimator

    return FlowEstimator(scale=1.0).backward(cur_cam, prev_cam)


def flicker(
    prev_out: np.ndarray,
    out: np.ndarray,
    prev_cam: np.ndarray,
    cam: np.ndarray,
    static_px: float = 0.5,
) -> float:
    """Mean abs difference of consecutive outputs over camera-static pixels (flow < 0.5 px),
    in 0..255 levels (averaged over channels). nan if nothing is static."""
    flow = _flow(cam, prev_cam)
    static = np.hypot(flow[..., 0], flow[..., 1]) < static_px
    if not static.any():
        return float("nan")
    d = np.abs(out.astype(np.float32) - prev_out.astype(np.float32)).mean(axis=-1)
    return float(d[static].mean())


def warp_error(
    prev_out: np.ndarray,
    out: np.ndarray,
    prev_cam: np.ndarray,
    cam: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Mean abs error between ``out`` and ``prev_out`` warped by the camera flow, inside
    ``mask`` (person mask, >= 0.5) or the whole frame."""
    from avb.booth.temporal import warp

    flow = _flow(cam, prev_cam)
    warped = warp(prev_out, flow)
    d = np.abs(out.astype(np.float32) - warped.astype(np.float32)).mean(axis=-1)
    sel = mask >= 0.5 if mask is not None else np.ones(d.shape, bool)
    return float(d[sel].mean()) if sel.any() else float("nan")


def ghost_extent(
    out: np.ndarray,
    clean: np.ndarray,
    gt_mask: np.ndarray,
    prev_masks: list[np.ndarray] | None = None,
    thresh: float = 30.0,
) -> float:
    """Length (px) of the ghost trail behind a moving object.

    A trail pixel is one the object covered in a recent frame (``prev_masks``) but not
    now (``gt_mask``), where the output still differs from the clean frame by more than
    ``thresh`` levels. Returns the largest distance from such a pixel to the object's
    current ground-truth position (0 if none). Without ``prev_masks`` every pixel outside
    ``gt_mask`` counts, which also includes generator flicker unrelated to motion.
    """
    import cv2

    diff = np.abs(out.astype(np.float32) - clean.astype(np.float32)).mean(axis=-1) > thresh
    outside = ~gt_mask.astype(bool)
    region = outside
    if prev_masks:
        region = outside & np.logical_or.reduce([m.astype(bool) for m in prev_masks])
    dist = cv2.distanceTransform(outside.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sel = diff & region
    return float(dist[sel].max()) if sel.any() else 0.0


# --------------------------------------------------------- identity proxy (SPEC 4.7)

# MediaPipe Face Landmarker (478-point mesh) indices
FACE_IDX = {
    "eye_l": 33,
    "eye_r": 263,
    "nose_bridge": 168,
    "nose_tip": 1,
    "forehead": 10,
    "chin": 152,
    "cheek_l": 234,
    "cheek_r": 454,
    "mouth_l": 61,
    "mouth_r": 291,
    "lip_top": 13,
    "lip_bottom": 14,
}
FACE_FEATURES = ("eye_distance", "nose_length", "mouth_width", "eye_to_mouth", "face_aspect")


def face_geometry(lm: np.ndarray) -> np.ndarray:
    """Scale/rotation/translation invariant face proportions from (478, 2) landmarks:
    eye distance and mouth width over face width; nose length and eyes-to-mouth over
    face height; face width over height."""
    p = {k: np.asarray(lm[i], np.float64) for k, i in FACE_IDX.items()}

    def d(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    width = d(p["cheek_l"], p["cheek_r"]) or 1e-9
    height = d(p["forehead"], p["chin"]) or 1e-9
    eyes_mid = (p["eye_l"] + p["eye_r"]) / 2
    mouth_mid = (p["mouth_l"] + p["mouth_r"]) / 2
    return np.array(
        [
            d(p["eye_l"], p["eye_r"]) / width,
            d(p["nose_bridge"], p["nose_tip"]) / height,
            d(p["mouth_l"], p["mouth_r"]) / width,
            d(eyes_mid, mouth_mid) / height,
            width / height,
        ]
    )


def identity_proxy(ref_face: np.ndarray, out_face: np.ndarray) -> float:
    """Mean relative difference of face proportions between the input and the generated
    face (0 = same proportions). A geometry proxy for "still looks like this person",
    not face recognition: no identity embedding, no InsightFace."""
    a, b = face_geometry(ref_face), face_geometry(out_face)
    return float(np.mean(np.abs(b - a) / np.maximum(np.abs(a), 1e-9)))
