from __future__ import annotations

import os

from avb.core.threads import limit_cpu_threads


def test_limit_cpu_threads_sets_env(monkeypatch) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    limit_cpu_threads(2)
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert os.environ["MKL_NUM_THREADS"] == "2"
    limit_cpu_threads(8)  # setdefault: does not raise an existing pin
    assert os.environ["OMP_NUM_THREADS"] == "2"
