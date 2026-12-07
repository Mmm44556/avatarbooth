"""Generator interface (SPEC 4.5) and the theme parameters every backend receives.

``ThemeParams`` lives here (not in ``booth``) because ``gen`` must not import ``booth``;
the theme system (T-40) builds it from ``themes/<id>/theme.toml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from avb.core.types import GenRequest, GenResult


class GenerationError(RuntimeError):
    """The generator failed; the booth switches to the maintenance screen (SPEC 4.13)."""


class GenerationOOM(GenerationError):
    """The GPU ran out of memory (T-81: the generator steps down in quality)."""


def is_oom(err: BaseException) -> bool:
    """CUDA out-of-memory, also when it arrives as text (e.g. from the remote server)."""
    if isinstance(err, GenerationOOM) or type(err).__name__ == "OutOfMemoryError":
        return True
    return "out of memory" in str(err).lower()


@dataclass(frozen=True)
class LoraSpec:
    path: str
    weight: float = 1.0


@dataclass(frozen=True)
class ControlNetSpec:
    kind: str  # "pose" | "canny" | "depth"
    weight: float = 1.0
    model: str = ""  # manifest id (T-33)


@dataclass(frozen=True)
class ThemeParams:
    theme_id: str = "default"
    prompt: str = ""
    negative_prompt: str = "logo, text, watermark, brand, signature"
    strength: float = 0.5  # img2img strength: 0 = input unchanged, 1 = fully re-imagined
    guidance_scale: float = 1.0
    seed: int = 42
    steps: int = 2
    lora: tuple[LoraSpec, ...] = ()
    controlnets: tuple[ControlNetSpec, ...] = ()
    tint: tuple[int, int, int] | None = None  # RGB grade toward this color
    tint_strength: float = 0.0
    params_version: int = 0
    extra: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError(f"strength must be in [0, 1], got {self.strength}")
        if not 0.0 <= self.tint_strength <= 1.0:
            raise ValueError(f"tint_strength must be in [0, 1], got {self.tint_strength}")
        if self.steps < 1:
            raise ValueError("steps must be >= 1")


class Generator(Protocol):
    def load_theme(self, theme: ThemeParams) -> None:
        """Switch theme without interrupting output (hot swap)."""
        ...

    def generate(self, req: GenRequest) -> GenResult: ...

    def warmup(self) -> None: ...

    def health(self) -> dict[str, Any]: ...

    def close(self) -> None: ...

    # Optional (looked up with getattr): ``reset_stream()`` drops all temporal state of a
    # video generator (V2) for a new visitor. Frame-by-frame generators do not need it.
