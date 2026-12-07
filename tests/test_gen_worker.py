"""GenWorker must survive any generator exception (a dead worker froze the last frame)."""

from __future__ import annotations

import time

import numpy as np

from avb.booth.app import GenWorker
from avb.core.types import GenRequest, GenResult


class Flaky:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, req: GenRequest) -> GenResult:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("not a GenerationError")
        return GenResult(req.frame_id, req.image, 1.0, False)


def _wait(cond, timeout: float = 2.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return
        time.sleep(0.005)
    raise AssertionError("timed out")


def test_worker_reports_unexpected_error_and_keeps_running() -> None:
    gen = Flaky()
    w = GenWorker(gen)  # type: ignore[arg-type]
    img = np.zeros((4, 4, 3), np.uint8)
    try:
        w.submit(GenRequest(1, 0, img, {}, "t", 0), None)
        _wait(lambda: gen.calls == 1 and w.stalled_s() == 0.0)
        err = w.take_error()
        assert err is not None and "RuntimeError" in err
        w.submit(GenRequest(2, 33, img, {}, "t", 0), None)
        _wait(lambda: w.latest() is not None)
        latest = w.latest()
        assert latest is not None and latest[0].frame_id == 2
    finally:
        w.close()
