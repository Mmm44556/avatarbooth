"""Create a generator from the ``--generator`` spec (SPEC 4.15)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from avb.gen.base import Generator


def create_generator(spec: str, gen_cfg: Any = None, models_dir: str = "models") -> Generator:
    """Backend for ``spec``, wrapped in the similarity filter when ``gen.similarity_filter``
    (and, for streamdiffusion, in the out-of-memory degradation of T-81).

    The filter runs where the generator runs (inside avb-server for remote setups), so the
    booth never wraps a ``remote://`` generator a second time.
    """
    gen = _create_backend(spec, gen_cfg, models_dir)
    if spec == "streamdiffusion":
        from avb.gen.degrade import DegradingGenerator

        gen = DegradingGenerator(gen)  # out of VRAM: step down quality instead of failing
    # V2 is a temporal stream: skipping frames would desync the KV cache (D-34)
    wrap = (
        gen_cfg is not None
        and gen_cfg.similarity_filter
        and not spec.startswith("remote://")
        and spec != "streamdiffusionv2"
    )
    if wrap:
        from avb.gen.similarity import SimilarityFilteredGenerator

        return SimilarityFilteredGenerator(
            gen, gen_cfg.similarity_threshold, gen_cfg.similarity_max_skip
        )
    return gen


def _create_backend(spec: str, gen_cfg: Any = None, models_dir: str = "models") -> Generator:
    """``passthrough`` | ``streamdiffusion`` | ``streamdiffusionv2`` | ``remote://host:port``.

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
                acceleration=gen_cfg.acceleration,
                engine_dir=engine_dir(gen_cfg),
                controlnet_models=tuple(
                    (kind, model)
                    for kind in ("pose", "canny", "depth")
                    if (model := getattr(gen_cfg, f"controlnet_{kind}"))
                ),
                swap_mode=gen_cfg.swap_mode,
                models_dir=str(models_dir),
            )
        )
    if spec == "streamdiffusionv2":
        from avb.gen.streamdiffusion_v2 import StreamDiffusionV2Generator, V2BackendConfig

        if gen_cfg is None:
            raise ValueError("streamdiffusionv2 needs a GenConfig (gen.v2_checkpoint etc.)")
        ckpt = gen_cfg.v2_checkpoint
        if not Path(ckpt).is_absolute():
            ckpt = str(Path(models_dir) / ckpt)
        return StreamDiffusionV2Generator(
            V2BackendConfig(
                checkpoint_folder=ckpt,
                width=gen_cfg.width,
                height=gen_cfg.height,
                mode=gen_cfg.v2_mode,
                steps=gen_cfg.v2_steps,
                use_taehv=gen_cfg.v2_use_taehv,
                fps=int(gen_cfg.v2_fps),
                stall_s=float(gen_cfg.v2_stall_s),
                refresh_changed=float(gen_cfg.v2_refresh_changed),
                refresh_min_s=float(gen_cfg.v2_refresh_min_s),
                oom_retry_s=float(gen_cfg.v2_oom_retry_s),
                pace=bool(gen_cfg.v2_pace),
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
    raise ValueError(
        f"unknown generator {spec!r} "
        "(passthrough | streamdiffusion | streamdiffusionv2 | remote://...)"
    )


def engine_dir(gen_cfg: Any, root: str = "models/trt") -> str:
    """TensorRT engines are cached per model and resolution, so restarts never rebuild."""
    import re

    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", gen_cfg.base_model).strip("_") or "model"
    return f"{root}/{tag}_{gen_cfg.width}x{gen_cfg.height}"
