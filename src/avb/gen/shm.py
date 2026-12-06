"""Shared-memory image buffers for same-machine transport (SPEC 2).

The client owns the segments (creates and unlinks them); the server only attaches.
On Python < 3.13 an attaching process registers the segment with its resource tracker,
which would unlink it when that process exits, so the server unregisters it.
"""

from __future__ import annotations

import contextlib
import sys
from multiprocessing import resource_tracker, shared_memory

import numpy as np


def create(size: int) -> shared_memory.SharedMemory:
    return shared_memory.SharedMemory(create=True, size=max(1, size))


def attach(name: str) -> shared_memory.SharedMemory:
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    shm = shared_memory.SharedMemory(name=name)
    with contextlib.suppress(Exception):  # tracker internals differ per platform
        resource_tracker.unregister(shm._name, "shared_memory")  # type: ignore[attr-defined]
    return shm


def view(shm: shared_memory.SharedMemory, shape: tuple[int, ...]) -> np.ndarray:
    n = int(np.prod(shape))
    if n > shm.size:
        raise ValueError(f"image of {n} bytes does not fit in shm segment of {shm.size}")
    return np.ndarray(shape, np.uint8, buffer=shm.buf[:n])
