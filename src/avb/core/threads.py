"""Cap BLAS / OpenCV / torch thread pools (Windows V2: two Pythons otherwise fill all cores)."""

from __future__ import annotations

import os


def limit_cpu_threads(n: int = 2) -> None:
    """Bound intra-op thread pools. Safe to call more than once; does not lower an
    already-set ``OMP_NUM_THREADS`` (the user may have pinned tighter). Call it before
    numpy / cv2 are imported (the CLIs do): BLAS reads the variables at import."""
    n = max(1, int(n))
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(key, str(n))
    try:
        import cv2

        cv2.setNumThreads(n)
    except Exception:  # noqa: BLE001 - optional / already imported with a different cap
        pass
    try:
        import torch

        torch.set_num_threads(n)
        torch.set_num_interop_threads(1)
    except Exception:  # noqa: BLE001 - booth venv may not have torch
        pass
