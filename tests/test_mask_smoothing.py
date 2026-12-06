"""T-12: mask smoothing reduces frame-to-frame variation of noisy masks by >= 60%."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.core.filters import MaskSmoother


def _variation(seq: np.ndarray) -> float:
    return float(np.mean(np.abs(np.diff(seq, axis=0))))


@pytest.mark.parametrize("name", ["crossing", "approach"])
def test_smoothing_reduces_variation(synthetic_dir: Path, name: str) -> None:
    fx = msf.load_fixture(name, synthetic_dir)
    gt = (fx.labels > 0).astype(np.float32)
    rng = np.random.default_rng(0)
    noisy = np.clip(gt + rng.normal(0, 0.2, gt.shape).astype(np.float32), 0, 1)
    flip = rng.random(gt.shape) < 0.05
    noisy[flip] = 1.0 - noisy[flip]

    sm = MaskSmoother()  # defaults = config defaults (alpha 0.6)
    out = np.stack([sm(m) for m in noisy])
    assert out.dtype == np.float32 and out.min() >= 0 and out.max() <= 1
    reduction = 1 - _variation(out) / _variation(noisy)
    assert reduction >= 0.60, reduction
    # and it does not get further from the truth (no excessive lag on moving people)
    assert np.abs(out - gt).mean() < np.abs(noisy - gt).mean()


def test_smoother_resets_on_shape_change() -> None:
    sm = MaskSmoother(alpha=0.5)
    sm(np.ones((10, 10), np.float32))
    out = sm(np.zeros((20, 20), np.float32))
    assert out.shape == (20, 20) and out.max() == 0
