"""Create a generator from the ``--generator`` spec (SPEC 4.15)."""

from __future__ import annotations

from typing import Any

from avb.gen.base import Generator


def create_generator(spec: str, gen_cfg: Any = None) -> Generator:
    """``passthrough`` | ``streamdiffusion`` | ``remote://host:port``.

    Backends other than passthrough are imported lazily (CUDA libs never at import time).
    """
    if spec == "passthrough":
        from avb.gen.passthrough import PassthroughGenerator

        delay = float(getattr(gen_cfg, "passthrough_delay_ms", 0.0)) if gen_cfg else 0.0
        return PassthroughGenerator(delay_ms=delay)
    if spec == "streamdiffusion":
        raise NotImplementedError("streamdiffusion backend arrives in T-31 (needs CUDA)")
    if spec.startswith("remote://"):
        from avb.gen.remote import RemoteGenerator

        address = "tcp://" + spec[len("remote://") :]
        if gen_cfg is None:
            return RemoteGenerator(address)
        return RemoteGenerator(
            address,
            timeout_ms=gen_cfg.timeout_ms,
            transport=gen_cfg.transport,
            jpeg_quality=gen_cfg.jpeg_quality,
        )
    raise ValueError(f"unknown generator {spec!r} (passthrough | streamdiffusion | remote://...)")
