"""StreamDiffusion img2img backend (SPEC 4.6). CUDA hosts only.

Targets the maintained Daydream fork (``daydreamlive/StreamDiffusion``, Apache-2.0; see
docs/CUDA_SETUP.md for the pinned commit). Its API was read from that source:
``StreamDiffusionWrapper(model_id_or_path, t_index_list, ...)``, ``prepare(prompt, ...)``,
``update_stream_params(...)``, ``img2img(image)``.

``torch`` and ``streamdiffusion`` are imported lazily when the generator is built, so this
module imports fine on a Mac without CUDA. Never pass IP-Adapter / FaceID configuration:
FaceID depends on InsightFace weights (non-commercial, D-04).

ControlNet (T-33): the booth draws its own control maps (``booth/conditioning.py``), so
every ControlNet uses the fork's ``passthrough`` preprocessor and gets ``req.control[kind]``
via ``update_control_image`` each frame. Model ids come from config (``gen.controlnet_*``)
or the theme's ``ControlNetSpec.model``; there are no defaults until D-06 is approved.

Theme switching: prompt / strength / seed / guidance / ControlNet weights are hot updates.
A different LoRA set or ControlNet set needs a new pipeline: it is built in a background
thread while frames keep coming from the old one, then swapped in (``swap_mode =
"background"``; "blocking" builds inline). A newer ``load_theme`` supersedes a pending
build. Two pipelines are resident during the swap, so VRAM must hold both.

Strength mapping: StreamDiffusion expresses img2img strength as the denoising start index
in ``t_index_list`` out of ``num_inference_steps`` (N). ``strength_to_t_index`` starts at
round((1 - strength) * N) and spreads ``steps`` indices up to ~0.9 N, matching the
upstream examples (``[32, 45]`` with N = 50 ~= strength 0.36, 2 steps).
"""

from __future__ import annotations

import contextlib
import importlib.util
import sys
import threading
import time
import types
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from avb.core.types import GenRequest, GenResult
from avb.gen.base import ControlNetSpec, GenerationError, GenerationOOM, ThemeParams, is_oom

CONTROL_KINDS = ("pose", "canny", "depth")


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
    # (kind, model id) pairs, e.g. (("pose", "<openpose ControlNet>"),); empty until D-06
    controlnet_models: tuple[tuple[str, str], ...] = ()
    swap_mode: str = "background"  # "background" | "blocking"
    # manifest ids (sd15-base, cn-openpose-sd15, ...) resolve to folders under here
    models_dir: str = "models"


def approved_config(**overrides: Any) -> SDBackendConfig:
    """The D-06 set approved on 2026-12-06 (local snapshots from ``fetch_models.py
    --generation``), for CUDA tests and tools. ``AVB_CUDA_TEST_MODEL`` still overrides the
    base model for internal evaluation of candidates."""
    import os

    base: dict[str, Any] = {
        "model_id": os.environ.get("AVB_CUDA_TEST_MODEL", "sd15-base"),
        "lcm_lora": "lcm-lora-sd15",
        "vae_id": "taesd",
    }
    base.update(overrides)
    return SDBackendConfig(**base)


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


def install_controlnet_aux_stub() -> None:
    """Shadow ``controlnet_aux`` so StreamDiffusion's package ``__init__`` can import.

    Daydream StreamDiffusion eagerly imports Lineart / OpenPose preprocessors that
    do ``from controlnet_aux import ...``. The real package then loads
    ``mediapipe.solutions``, which MediaPipe 1.3 (Tasks API, D-12) no longer has.
    We draw ControlNet maps ourselves (passthrough, D-15) and never call those
    detectors, so a dummy module is enough.
    """
    existing = sys.modules.get("controlnet_aux")
    if getattr(existing, "_avb_stub", False):
        return

    class _UnusedDetector:
        @classmethod
        def from_pretrained(cls, *_a: Any, **_k: Any) -> Any:
            raise GenerationError(
                "StreamDiffusion asked for a controlnet_aux detector; "
                "avatarbooth uses passthrough control maps (D-15 / D-32)"
            )

    stub = types.ModuleType("controlnet_aux")
    stub._avb_stub = True  # type: ignore[attr-defined]
    for name in (
        "LineartDetector",
        "LineartAnimeDetector",
        "OpenposeDetector",
        "HEDdetector",
        "MLSDdetector",
        "MidasDetector",
        "CannyDetector",
        "ContentShuffleDetector",
        "PidiNetDetector",
        "NormalBaeDetector",
        "MediapipeFaceDetector",
        "ZoeDetector",
        "LeresDetector",
    ):
        setattr(stub, name, _UnusedDetector)
    sys.modules["controlnet_aux"] = stub


def install_diffusers_ipadapter_stub() -> None:
    """TensorRT export wrappers import IP-Adapter even when it is disabled (D-04)."""
    if getattr(sys.modules.get("diffusers_ipadapter"), "_avb_stub", False):
        return

    class _Unused:
        pass

    pkg = types.ModuleType("diffusers_ipadapter")
    pkg._avb_stub = True  # type: ignore[attr-defined]
    ip = types.ModuleType("diffusers_ipadapter.ip_adapter")
    attn = types.ModuleType("diffusers_ipadapter.ip_adapter.attention_processor")
    attn.TRTIPAttnProcessor = _Unused
    attn.TRTIPAttnProcessor2_0 = _Unused
    sys.modules["diffusers_ipadapter"] = pkg
    sys.modules["diffusers_ipadapter.ip_adapter"] = ip
    sys.modules["diffusers_ipadapter.ip_adapter.attention_processor"] = attn


def prepare_streamdiffusion_imports() -> None:
    """Make Daydream StreamDiffusion importable without banned / incompatible extras."""
    install_controlnet_aux_stub()
    install_diffusers_ipadapter_stub()


def _default_wrapper_factory(**kwargs: Any) -> Any:
    prepare_streamdiffusion_imports()
    try:
        from streamdiffusion.wrapper import StreamDiffusionWrapper
    except Exception as e:  # ImportError, or AttributeError from mediapipe.solutions
        msg = str(e).strip() or repr(e)
        raise GenerationError(
            f"streamdiffusion failed to import ({msg}); see docs/CUDA_SETUP.md (CUDA hosts only)"
        ) from e
    return StreamDiffusionWrapper(**kwargs)


@dataclass
class _Pipeline:
    wrapper: Any
    theme: ThemeParams
    t_index: list[int]
    controls: list[tuple[str, str]]  # (kind, model id) in ControlNet index order

    @property
    def structure(self) -> tuple[Any, ...]:
        return _structure(self.theme.lora, self.controls)


def _structure(lora: Any, controls: list[tuple[str, str]]) -> tuple[Any, ...]:
    """What a pipeline is built from; anything else is a hot update."""
    return (tuple((spec.path, spec.weight) for spec in lora), tuple(controls))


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
        if cfg.swap_mode not in ("background", "blocking"):
            raise ValueError(f"swap_mode must be background|blocking, got {cfg.swap_mode!r}")
        if require_cuda and not cuda_available():
            raise GenerationError("StreamDiffusion backend needs an NVIDIA GPU with CUDA")
        self.cfg = cfg
        self._factory = wrapper_factory or _default_wrapper_factory
        self._lock = threading.Lock()
        # held while a wrapper runs a frame, is hot-updated or released: a theme switch on
        # the main thread must not change stream params under img2img (T-96)
        self._run_lock = threading.RLock()
        self._token = 0  # bumped by every load_theme; stale background builds are dropped
        self._builder: threading.Thread | None = None
        self._frames = 0
        self._last_latency_ms = 0.0
        self._error: str | None = None
        self._pipe: _Pipeline | None = self._make_pipeline(theme or ThemeParams())

    @property
    def theme(self) -> ThemeParams:
        return self._pipe.theme if self._pipe else ThemeParams()

    @property
    def _wrapper(self) -> Any:
        return self._pipe.wrapper if self._pipe else None

    # ----------------------------------------------------------------- lifecycle

    def _controls(self, theme: ThemeParams) -> list[tuple[str, str]]:
        configured = dict(self.cfg.controlnet_models)
        out = []
        for spec in theme.controlnets:
            if spec.kind not in CONTROL_KINDS:
                raise GenerationError(f"unknown ControlNet kind {spec.kind!r} {CONTROL_KINDS}")
            model = spec.model or configured.get(spec.kind, "")
            if not model:
                raise GenerationError(
                    f"no ControlNet model configured for {spec.kind!r} "
                    f"(gen.controlnet_{spec.kind}); pick an approved model (D-06)"
                )
            out.append((spec.kind, model))
        return out

    @staticmethod
    def _cn_config(controls: list[tuple[str, str]], specs: tuple[ControlNetSpec, ...]) -> list:
        return [
            {
                "model_id": model,
                "preprocessor": "passthrough",  # control maps come from booth/conditioning
                "conditioning_scale": spec.weight,
                "enabled": True,
            }
            for (_, model), spec in zip(controls, specs, strict=True)
        ]

    def _ref(self, ref: str | None) -> str | None:
        """Manifest id -> downloaded local folder; other values unchanged."""
        from avb.core.models import ModelNotAvailable, resolve_model_ref

        if not ref:
            return ref
        try:
            return resolve_model_ref(ref, self.cfg.models_dir)
        except ModelNotAvailable as e:
            raise GenerationError(str(e)) from e

    def _make_pipeline(self, theme: ThemeParams) -> _Pipeline:
        cfg = self.cfg
        t_index = strength_to_t_index(theme.strength, theme.steps, cfg.num_inference_steps)
        controls = self._controls(theme)
        lora = {self._ref(cfg.lcm_lora): 1.0} if cfg.lcm_lora else {}
        for spec in theme.lora:
            lora[self._ref(spec.path)] = spec.weight
        local_controls = [(kind, self._ref(model)) for kind, model in controls]
        wrapper = self._factory(
            model_id_or_path=self._ref(cfg.model_id),
            t_index_list=t_index,
            lora_dict=lora or None,
            mode="img2img",
            output_type="np",
            vae_id=self._ref(cfg.vae_id),
            device=cfg.device,
            dtype=_fp16(),
            frame_buffer_size=1,
            width=cfg.width,
            height=cfg.height,
            warmup=cfg.warmup_frames,
            acceleration=cfg.acceleration,
            use_lcm_lora=False,  # LCM-LoRA is passed explicitly in lora_dict
            use_tiny_vae=cfg.use_tiny_vae,
            enable_similar_image_filter=False,  # deterministic filter in gen/similarity.py
            cfg_type=cfg.cfg_type,
            seed=theme.seed,
            engine_dir=cfg.engine_dir,
            scheduler=cfg.scheduler,
            use_controlnet=bool(controls),
            controlnet_config=self._cn_config(local_controls, theme.controlnets) or None,
            use_ipadapter=False,  # never: FaceID needs InsightFace (D-04)
            use_safety_checker=False,  # content safety is booth/safety.py (T-70)
        )
        wrapper.prepare(
            prompt=theme.prompt,
            negative_prompt=theme.negative_prompt,
            num_inference_steps=cfg.num_inference_steps,
            guidance_scale=theme.guidance_scale,
            delta=cfg.delta,
        )
        return _Pipeline(wrapper, theme, t_index, controls)

    def load_theme(self, theme: ThemeParams) -> None:
        """Hot-update what the running pipeline supports; otherwise rebuild and swap
        (in the background by default, so output never stops)."""
        controls = self._controls(theme)  # validate before touching anything
        with self._lock:
            self._token += 1
            token = self._token
            pipe = self._pipe
        if pipe is not None and pipe.structure == _structure(theme.lora, controls):
            t_index = strength_to_t_index(theme.strength, theme.steps, self.cfg.num_inference_steps)
            params: dict[str, Any] = dict(
                guidance_scale=theme.guidance_scale,
                t_index_list=t_index,
                seed=theme.seed,
                prompt_list=[(theme.prompt, 1.0)],
                negative_prompt=theme.negative_prompt,
            )
            if controls:
                params["controlnet_config"] = self._cn_config(controls, theme.controlnets)
            with self._run_lock, self._lock:
                pipe.wrapper.update_stream_params(**params)
                self._pipe = _Pipeline(pipe.wrapper, theme, t_index, controls)
            return
        if self.cfg.swap_mode == "blocking" or pipe is None:
            self._install(self._make_pipeline(theme), token)
            return
        self._builder = threading.Thread(
            target=self._build_in_background, args=(theme, token), daemon=True
        )
        self._builder.start()

    def load_theme_low_memory(self, theme: ThemeParams) -> None:
        """Like :meth:`load_theme`, but a rebuild first frees the running pipeline and
        builds in the foreground (no second pipeline in VRAM). Used after an OOM (T-81)."""
        controls = self._controls(theme)
        with self._lock:
            pipe = self._pipe
        if pipe is not None and pipe.structure == _structure(theme.lora, controls):
            self.load_theme(theme)  # hot update, no extra memory
            return
        with self._lock:
            self._token += 1
            token = self._token
            old, self._pipe = self._pipe, None
        if old is not None:
            with self._run_lock:
                _release(old.wrapper)
        self._install(self._make_pipeline(theme), token)

    def _build_in_background(self, theme: ThemeParams, token: int) -> None:
        try:
            new = self._make_pipeline(theme)
        except Exception as e:  # keep serving the old theme; report via health()
            with self._lock:
                if token == self._token:
                    self._error = f"theme rebuild failed: {type(e).__name__}: {e}"
            return
        self._install(new, token)

    def _install(self, new: _Pipeline, token: int) -> None:
        with self._lock:
            if token != self._token:
                return  # superseded by a newer load_theme
            old, self._pipe = self._pipe, new
            self._error = None
        if old is not None and old.wrapper is not new.wrapper:
            with self._run_lock:  # not while a frame still runs on it
                _release(old.wrapper)

    def wait_ready(self, timeout: float | None = None) -> bool:
        """Block until a pending background rebuild finished. True if none is pending."""
        b = self._builder
        if b is not None:
            b.join(timeout)
        return b is None or not b.is_alive()

    @property
    def rebuilding(self) -> bool:
        return self._builder is not None and self._builder.is_alive()

    def generate(self, req: GenRequest) -> GenResult:
        t0 = time.perf_counter()
        img = req.image
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise GenerationError(f"expected (h, w, 3) uint8 image, got {img.shape} {img.dtype}")
        h, w = self.cfg.height, self.cfg.width
        pil = _to_pil(img, w, h)
        with self._lock:
            pipe = self._pipe
        if pipe is None:
            raise GenerationError("generator is closed")
        try:
            with self._run_lock:
                for i, (kind, _) in enumerate(pipe.controls):
                    ctrl = req.control.get(kind)
                    if ctrl is None:  # nobody in frame / map not computed: no guidance
                        ctrl = np.zeros((h, w, 3), np.uint8)
                    pipe.wrapper.update_control_image(i, _to_pil(ctrl, w, h))
                out = pipe.wrapper.img2img(pil)
        except Exception as e:
            self._error = f"{type(e).__name__}: {e}"
            if is_oom(e):
                _empty_cache()
                raise GenerationOOM(f"StreamDiffusion out of memory: {self._error}") from e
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
        for i in range(max(1, len(self._pipe.t_index) if self._pipe else 1)):
            self.generate(GenRequest(-1 - i, 0, dummy, {}, self.theme.theme_id, 0))
        self._frames = 0

    def health(self) -> dict[str, Any]:
        h: dict[str, Any] = {
            "ok": self._error is None,
            "backend": "streamdiffusion",
            "model": self.cfg.model_id,
            "theme_id": self.theme.theme_id,
            "params_version": self.theme.params_version,
            "t_index_list": list(self._pipe.t_index) if self._pipe else [],
            "controlnets": [k for k, _ in self._pipe.controls] if self._pipe else [],
            "rebuilding": self.rebuilding,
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
        with self._lock:
            self._token += 1  # drop any pending build
            pipe, self._pipe = self._pipe, None
        if pipe is not None:
            with self._run_lock:
                _release(pipe.wrapper)


def _to_pil(img: np.ndarray, w: int, h: int) -> Any:
    from PIL import Image

    pil = Image.fromarray(img)
    return pil if img.shape[:2] == (h, w) else pil.resize((w, h), Image.BILINEAR)


def _release(wrapper: Any) -> None:
    """Free a replaced pipeline's GPU memory (best effort)."""
    cleanup = getattr(wrapper, "cleanup_controlnets", None)
    if callable(cleanup) and getattr(wrapper, "use_controlnet", False):
        with contextlib.suppress(Exception):  # cleanup must never break the swap
            cleanup()
    _empty_cache()


def _empty_cache() -> None:
    if cuda_available():
        import torch

        torch.cuda.empty_cache()
