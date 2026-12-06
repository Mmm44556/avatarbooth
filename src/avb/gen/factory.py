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
        from avb.gen.streamdiffusion_backend import SDBackendConfig, StreamDiffusionGenerator

        if gen_cfg is None:
            raise ValueError("streamdiffusion needs a GenConfig (gen.base_model etc.)")
        return StreamDiffusionGenerator(
            SDBackendConfig(
                model_id=gen_cfg.base_model,
                width=gen_cfg.width,
                height=gen_cfg.height,
                lcm_lora=gen_cfg.lcm_lora or None,
                vae_id=gen_cfg.vae_model or None,
            )
        )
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
