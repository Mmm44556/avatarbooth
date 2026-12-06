"""Out-of-memory degradation (T-81).

When the GPU runs out of memory, the generator steps down one quality level, rebuilds
with the low-memory path (the old pipeline is freed before the new one is built), and
retries the same request. Levels (cumulative):

1. drop every ControlNet except pose (pose matters most for following the person)
2. one denoising step
3. no ControlNet at all

Only when level 3 still runs out of memory does the error reach the booth (maintenance
screen). The level stays until the generator is restarted; ``health()`` reports it.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from avb.core.types import GenRequest, GenResult
from avb.gen.base import GenerationError, Generator, ThemeParams, is_oom

MAX_LEVEL = 3


def degrade(theme: ThemeParams, level: int) -> ThemeParams:
    if level <= 0:
        return theme
    cns = tuple(c for c in theme.controlnets if c.kind == "pose")
    steps = theme.steps
    if level >= 2:
        steps = 1
    if level >= 3:
        cns = ()
    return dataclasses.replace(theme, controlnets=cns, steps=steps)


class DegradingGenerator:
    def __init__(self, inner: Generator, max_level: int = MAX_LEVEL) -> None:
        self.inner = inner
        self.max_level = max_level
        self.level = 0
        self.ooms = 0
        self.last_oom: str | None = None
        self._theme: ThemeParams | None = None

    def _reload(self) -> None:
        if self._theme is None:
            return
        load = getattr(self.inner, "load_theme_low_memory", self.inner.load_theme)
        load(degrade(self._theme, self.level))

    def load_theme(self, theme: ThemeParams) -> None:
        self._theme = theme
        self.inner.load_theme(degrade(theme, self.level))

    def generate(self, req: GenRequest) -> GenResult:
        while True:
            try:
                return self.inner.generate(req)
            except GenerationError as e:
                if not is_oom(e):
                    raise
                self.ooms += 1
                self.last_oom = str(e)[:200]
                if self.level >= self.max_level or self._theme is None:
                    raise GenerationError(
                        f"out of GPU memory at the lowest quality level ({self.level}): {e}"
                    ) from e
                self.level += 1
                try:
                    self._reload()
                except Exception as e2:  # noqa: BLE001 - a failed rebuild is a generator error
                    if is_oom(e2) and self.level < self.max_level:
                        continue  # the next level is tried on the next pass
                    raise GenerationError(f"rebuild after OOM failed: {e2}") from e2

    def warmup(self) -> None:
        self.inner.warmup()

    def health(self) -> dict[str, Any]:
        h = dict(self.inner.health())
        h["degrade"] = {"level": self.level, "ooms": self.ooms, "last_oom": self.last_oom}
        return h

    def close(self) -> None:
        self.inner.close()

    def __getattr__(self, name: str) -> Any:  # wait_ready, rebuilding, ... of the backend
        return getattr(self.inner, name)
