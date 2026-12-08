"""Pixel-space controls for the V2 wrapper. The 1.3B weights stay as they are.

The motion formula is the upstream ``compute_noise_scale_and_step``: a still chunk keeps
the theme noise, motion lowers it (the face stays closer to the camera). Exposure shift
and the overflow bridge are ours: auto exposure was reaching the VAE as scene motion, and
deleting frames when the GPU fell behind opened a hole in the attention window.
"""

from __future__ import annotations

import numpy as np

STILL_MOTION = 0.08  # below this, reuse the previous noise tensor (jersey texture holds)


def frame_motion(frames: np.ndarray) -> float:
    """0..1, max root-mean-square change between consecutive frames.

    Upstream divides by 0.2 in [-1, 1] units. uint8 uses the same threshold, 0.2 * 255.
    """
    if len(frames) < 2:
        return 0.0
    a = frames[1:].astype(np.float32)
    b = frames[:-1].astype(np.float32)
    rms = np.sqrt(((a - b) ** 2).mean(axis=(1, 2, 3)))
    return float(np.clip(rms.max() / (0.2 * 255.0), 0.0, 1.0))


def adaptive_noise(motion: float, init: float, prev: float) -> float:
    """Upstream schedule: motion lowers the scale, then a short EMA."""
    new = (init - 0.1 * float(motion)) * 0.9 + float(prev) * 0.1
    return float(np.clip(new, 0.05, 0.95))


def level_exposure(
    frames: np.ndarray, ref: float | None, limit: float = 24.0
) -> tuple[np.ndarray, float]:
    """Pull each frame's mean toward ``ref`` by at most ``limit`` gray levels.

    A person walking in still changes the mean; the cap leaves that. Auto exposure,
    which shifts the whole picture, is what this removes.
    """
    means = frames.reshape(len(frames), -1).astype(np.float32).mean(axis=1)
    running = float(means[0] if ref is None else ref)
    src = frames.astype(np.float32)
    out = np.empty_like(frames)
    for i in range(len(frames)):
        shift = float(np.clip(running - float(means[i]), -limit, limit))
        out[i] = np.clip(src[i] + shift, 0, 255).astype(frames.dtype)
        running = 0.8 * running + 0.2 * float(out[i].mean())
    return out, running


def bridge_overflow(frames: list, ids: list, keeps: list, cap: int) -> tuple[list, list, list, int]:
    """Shrink ``frames`` to ``cap``. The first kept slot repeats the last dropped frame
    so the model holds across the cut instead of jumping a hole."""
    extra = len(frames) - cap
    if extra <= 0:
        return frames, ids, keeps, 0
    boundary = frames[extra - 1]
    frames = frames[extra:]
    ids = ids[extra:]
    keeps = keeps[extra:]
    frames[0] = boundary
    return frames, ids, keeps, extra
