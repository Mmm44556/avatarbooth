"""StreamDiffusion img2img backend (SPEC 4.6). CUDA hosts only.

Targets the maintained Daydream fork (``daydreamlive/StreamDiffusion``, Apache-2.0; see
docs/CUDA_SETUP.md for the pinned commit). Its API was read from that source:
``StreamDiffusionWrapper(model_id_or_path, t_index_list, ...)``, ``prepare(prompt, ...)``,
``update_stream_params(...)``, ``img2img(image)``.

``torch`` and ``streamdiffusion`` are imported lazily when the generator is built, so this
module imports fine on a Mac without CUDA. Never pass IP-Adapter / FaceID configuration:
FaceID depends on InsightFace weights (non-commercial, D-04).

Strength mapping: StreamDiffusion expresses img2img strength as the denoising start index
in ``t_index_list`` out of ``num_inference_steps`` (N). ``strength_to_t_index`` starts at
round((1 - strength) * N) and spreads ``steps`` indices up to ~0.9 N, matching the
upstream examples (``[32, 45]`` with N = 50 ~= strength 0.36, 2 steps).
"""

from __future__ import annotations

import importlib.util
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from avb.core.types import GenRequest, GenResult
from avb.gen.base import GenerationError, ThemeParams


def strength_to_t_index(strength: float, steps: int, num_inference_steps: int = 50) -> list[int]:
    """Increasing, unique denoising indices in [0, N) for img2img ``strength`` in (0, 1]."""
    n = num_inference_steps
    if not 0.0 < strength <= 1.0:
        raise ValueError("strength must be in (0, 1] for diffusion img2img")
    if steps < 1 or steps > n:
        raise ValueError(f"steps must be in [1, {n}]")
    # very low strength + many steps: start just early enough to fit ``steps`` indices
    start = min(int(np.clip(round((1.0 - strength) * n), 0, n - 1)), n - steps)
    end = max(start + steps - 1, min(n - 1, int(round(0.9 * n))))
    idx = sorted({int(round(v)) for v in np.linspace(start, end, steps)})
    while len(idx) < steps:  # rounding collisions: fill the first free slot upward
        idx = sorted(set(idx) | {next(i for i in range(start, n) if i not in idx)})
    return idx


@dataclass(frozen=True)
class SDBackendConfig:
    model_id: str  # HF repo id or local path (approved per D-06 before becoming a default)
    width: int = 512
    height: int = 512
    num_inference_steps: int = 50
    lcm_lora: str | None = "latent-consistency/lcm-lora-sdv1-5"
    use_tiny_vae: bool = True
    vae_id: str | None = None  # e.g. madebyollin/taesd (MIT)
    acceleration: str = "xformers"  # "tensorrt" in T-32
    engine_dir: str = "models/trt"
    scheduler: str = "lcm"  # "lcm" | "tcd"
    cfg_type: str = "self"
    delta: float = 1.0
    warmup_frames: int = 10
    device: str = "cuda"


def cuda_available() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return bool(torch.cuda.is_available())


def _fp16() -> Any:
    """torch.float16 on CUDA hosts; a placeholder elsewhere (only fakes see it)."""
    if importlib.util.find_spec("torch") is None:
        return "float16"
    import torch

    return torch.float16


def _default_wrapper_factory(**kwargs: Any) -> Any:
    try:
        from streamdiffusion.wrapper import StreamDiffusionWrapper
    except ImportError as e:  # not installed (Mac / CPU) or broken install
        raise GenerationError(
            "streamdiffusion is not installed; see docs/CUDA_SETUP.md (CUDA hosts only)"
        ) from e
    return StreamDiffusionWrapper(**kwargs)


class StreamDiffusionGenerator:
    """Generator backed by ``StreamDiffusionWrapper`` (img2img, fixed seed)."""

    def __init__(
        self,
        cfg: SDBackendConfig,
        theme: ThemeParams | None = None,
        wrapper_factory: Callable[..., Any] | None = None,
        require_cuda: bool = True,
    ) -> None:
        if not cfg.model_id:
            raise GenerationError(
                "no base model configured (gen.base_model); pick an approved model (D-06)"
            )
        if require_cuda and not cuda_available():
            raise GenerationError("StreamDiffusion backend needs an NVIDIA GPU with CUDA")
        self.cfg = cfg
        self.theme = theme or ThemeParams()
        self._factory = wrapper_factory or _default_wrapper_factory
        self._wrapper: Any = None
        self._t_index: list[int] = []
        self._frames = 0
        self._last_latency_ms = 0.0
        self._error: str | None = None
        self._build(self.theme)

    # ----------------------------------------------------------------- lifecycle

    def _build(self, theme: ThemeParams) -> None:
        cfg = self.cfg
        self._t_index = strength_to_t_index(theme.strength, theme.steps, cfg.num_inference_steps)
        lora = {cfg.lcm_lora: 1.0} if cfg.lcm_lora else {}
        for spec in theme.lora:
            lora[spec.path] = spec.weight
        self._wrapper = self._factory(
            model_id_or_path=cfg.model_id,
            t_index_list=self._t_index,
            lora_dict=lora or None,
            mode="img2img",
            output_type="np",
            vae_id=cfg.vae_id,
            device=cfg.device,
            dtype=_fp16(),
            frame_buffer_size=1,
            width=cfg.width,
            height=cfg.height,
            warmup=cfg.warmup_frames,
            acceleration=cfg.acceleration,
            use_lcm_lora=False,  # LCM-LoRA is passed explicitly in lora_dict
            use_tiny_vae=cfg.use_tiny_vae,
            enable_similar_image_filter=False,  # T-32
            cfg_type=cfg.cfg_type,
            seed=theme.seed,
            engine_dir=cfg.engine_dir,
            scheduler=cfg.scheduler,
            use_controlnet=False,  # T-33
            use_ipadapter=False,  # never: FaceID needs InsightFace (D-04)
            use_safety_checker=False,  # content safety is booth/safety.py (T-70)
        )
        self._wrapper.prepare(
            prompt=theme.prompt,
            negative_prompt=theme.negative_prompt,
            num_inference_steps=cfg.num_inference_steps,
            guidance_scale=theme.guidance_scale,
            delta=cfg.delta,
        )
        self.theme = theme

    def load_theme(self, theme: ThemeParams) -> None:
        """Hot-update prompt / strength / steps / seed / guidance. LoRA changes need a
        rebuild (done synchronously here; background rebuild + swap is T-33)."""
        if self._wrapper is None or theme.lora != self.theme.lora:
            self._build(theme)
            return
        t_index = strength_to_t_index(theme.strength, theme.steps, self.cfg.num_inference_steps)
        self._wrapper.update_stream_params(
            guidance_scale=theme.guidance_scale,
            t_index_list=t_index,
            seed=theme.seed,
            prompt_list=[(theme.prompt, 1.0)],
            negative_prompt=theme.negative_prompt,
        )
        self._t_index = t_index
        self.theme = theme

    def generate(self, req: GenRequest) -> GenResult:
        from PIL import Image  # pillow comes with the CUDA stack (and with matplotlib)

        t0 = time.perf_counter()
        img = req.image
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise GenerationError(f"expected (h, w, 3) uint8 image, got {img.shape} {img.dtype}")
        h, w = self.cfg.height, self.cfg.width
        pil = Image.fromarray(img)
        if img.shape[:2] != (h, w):
            pil = pil.resize((w, h), Image.BILINEAR)
        try:
            out = self._wrapper.img2img(pil)
        except Exception as e:
            self._error = f"{type(e).__name__}: {e}"
            raise GenerationError(f"StreamDiffusion failed: {self._error}") from e
        self._error = None
        arr = np.asarray(out)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        latency = (time.perf_counter() - t0) * 1000.0
        self._frames += 1
        self._last_latency_ms = latency
        return GenResult(req.frame_id, arr, latency, skipped=False)

    def warmup(self) -> None:
        dummy = np.zeros((self.cfg.height, self.cfg.width, 3), np.uint8)
        for i in range(max(1, len(self._t_index))):
            self.generate(GenRequest(-1 - i, 0, dummy, {}, self.theme.theme_id, 0))
        self._frames = 0

    def health(self) -> dict[str, Any]:
        h: dict[str, Any] = {
            "ok": self._error is None,
            "backend": "streamdiffusion",
            "model": self.cfg.model_id,
            "theme_id": self.theme.theme_id,
            "params_version": self.theme.params_version,
            "t_index_list": list(self._t_index),
            "frames": self._frames,
            "last_latency_ms": round(self._last_latency_ms, 3),
        }
        if self._error:
            h["error"] = self._error
        if cuda_available():
            import torch

            h["vram_allocated_mb"] = round(torch.cuda.memory_allocated() / 2**20, 1)
            h["vram_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        return h

    def close(self) -> None:
        self._wrapper = None
