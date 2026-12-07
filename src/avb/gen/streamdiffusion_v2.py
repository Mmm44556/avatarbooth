"""StreamDiffusionV2 live video-to-video backend (T-35.b). CUDA / Linux host.

The booth talks to every generator one frame at a time. V2 works in chunks
(``4 * num_frame_per_block`` frames). This adapter buffers camera frames, runs a
chunk when it is full, and holds the last decoded frame in between so the LED
never goes black.

``torch`` / ``streamdiffusionv2`` are imported only when the generator is built.
Do not put StreamDiffusionV2 in ``uv.lock``: it pins numpy/diffusers versions that
conflict with the SD1.5 StreamDiffusion extra (D-22). Install it in the generation
process as documented in ``docs/CUDA_SETUP.md``.

Prototype only (D-34): CausVid-derived weights are not approved for commercial use.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from avb.core.types import GenRequest, GenResult
from avb.gen.base import GenerationError, ThemeParams


class V2Pipeline(Protocol):
    """Minimal live surface. ``process_chunk`` is (T, H, W, 3) uint8 in and out."""

    chunk_size: int
    height: int
    width: int

    def prepare(self, prompt: str) -> None: ...

    def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
        """Return decoded uint8 RGB ``(T, H, W, 3)``, or None while the stream warms."""
        ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class V2BackendConfig:
    checkpoint_folder: str
    width: int = 512
    height: int = 896
    mode: str = "single"  # "single" | "single-wo"
    steps: int = 2
    seed: int = 42
    use_taehv: bool = True
    fps: int = 16


def cuda_available() -> bool:
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return bool(torch.cuda.is_available())


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    if img.shape[1] == w and img.shape[0] == h:
        return img
    interp = cv2.INTER_AREA if (w < img.shape[1] or h < img.shape[0]) else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def _to_uint8_video(arr: np.ndarray) -> np.ndarray:
    """``(T, H, W, C)`` float 0..1 or uint8 -> uint8."""
    if arr.dtype == np.uint8:
        return arr
    return (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


class StreamDiffusionV2Generator:
    """Frame-in / frame-out wrapper around a chunked V2 pipeline."""

    def __init__(
        self,
        cfg: V2BackendConfig,
        theme: ThemeParams | None = None,
        pipeline_factory: Callable[[V2BackendConfig], V2Pipeline] | None = None,
        require_cuda: bool = True,
    ) -> None:
        if cfg.mode not in ("single", "single-wo"):
            raise ValueError(f"v2 mode must be single|single-wo, got {cfg.mode!r}")
        if require_cuda and not cuda_available():
            raise GenerationError("StreamDiffusionV2 needs an NVIDIA GPU with CUDA")
        if not cfg.checkpoint_folder:
            raise GenerationError(
                "no V2 checkpoint folder (gen.v2_checkpoint); see docs/CUDA_SETUP.md"
            )
        self.cfg = cfg
        self.theme = theme or ThemeParams()
        factory = pipeline_factory or _default_pipeline_factory
        self._pipe = factory(cfg)
        self._buf: list[np.ndarray] = []
        self._out: deque[np.ndarray] = deque()
        self._last: np.ndarray | None = None
        self._warm = False  # first chunk uses 1 + chunk_size frames
        self._frames = 0
        self._last_latency_ms = 0.0
        self._error: str | None = None
        self._apply_theme(self.theme)

    def _apply_theme(self, theme: ThemeParams) -> None:
        set_noise = getattr(self._pipe, "set_noise_scale", None)
        if callable(set_noise):
            set_noise(theme.strength)
        self._pipe.prepare(theme.prompt)

    def load_theme(self, theme: ThemeParams) -> None:
        self.theme = theme
        self._apply_theme(theme)
        self._buf.clear()
        self._out.clear()
        self._last = None
        self._warm = False

    def generate(self, req: GenRequest) -> GenResult:
        t0 = time.perf_counter()
        img = req.image
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise GenerationError(f"expected (h, w, 3) uint8 image, got {img.shape} {img.dtype}")
        w, h = self._pipe.width, self._pipe.height
        self._buf.append(_resize(img, w, h))
        need = self._pipe.chunk_size + (0 if self._warm else 1)
        if len(self._buf) >= need:
            chunk = np.stack(self._buf[:need], axis=0)
            del self._buf[:need]
            try:
                decoded = self._pipe.process_chunk(chunk)
            except Exception as e:  # keep serving the last frame; report via health
                self._error = f"{type(e).__name__}: {e}"
                decoded = None
            else:
                self._error = None
                if decoded is not None:
                    video = _to_uint8_video(np.asarray(decoded))
                    if video.ndim == 3:
                        video = video[None]
                    self._out.extend(video)
                    self._warm = True
        if self._out:
            self._last = self._out.popleft()
        out_h, out_w = img.shape[:2]
        if self._last is None:
            frame = _resize(img, out_w, out_h)
        else:
            frame = _resize(self._last, out_w, out_h)
        latency = (time.perf_counter() - t0) * 1000.0
        self._frames += 1
        self._last_latency_ms = latency
        return GenResult(req.frame_id, frame, latency, skipped=False)

    def warmup(self) -> None:
        dummy = np.zeros((self.cfg.height, self.cfg.width, 3), np.uint8)
        # first chunk needs 1 + chunk_size frames; keep feeding until something decodes
        limit = max(self._pipe.chunk_size * 4, 16)
        for i in range(limit):
            self.generate(GenRequest(-1 - i, 0, dummy, {}, self.theme.theme_id, 0))
            if self._last is not None:
                break
        self._frames = 0

    def health(self) -> dict[str, Any]:
        h: dict[str, Any] = {
            "ok": self._error is None,
            "backend": "streamdiffusionv2",
            "theme_id": self.theme.theme_id,
            "params_version": self.theme.params_version,
            "frames": self._frames,
            "last_latency_ms": round(self._last_latency_ms, 3),
            "chunk_size": self._pipe.chunk_size,
            "buffered": len(self._buf),
            "queued": len(self._out),
            "checkpoint": self.cfg.checkpoint_folder,
        }
        if self._error:
            h["error"] = self._error
        return h

    def close(self) -> None:
        close = getattr(self._pipe, "close", None)
        if callable(close):
            close()


def _default_pipeline_factory(cfg: V2BackendConfig) -> V2Pipeline:
    ckpt = Path(cfg.checkpoint_folder)
    if not ckpt.is_dir():
        raise GenerationError(
            f"V2 checkpoint folder not found: {ckpt} "
            "(see docs/CUDA_SETUP.md, StreamDiffusionV2 section)"
        )
    try:
        from streamdiffusionv2 import StreamDiffusionV2Pipeline, VideoChunk
    except Exception as e:
        msg = str(e).strip() or repr(e)
        raise GenerationError(
            f"streamdiffusionv2 failed to import ({msg}); see docs/CUDA_SETUP.md"
        ) from e

    inner = StreamDiffusionV2Pipeline(
        checkpoint_folder=str(ckpt),
        mode=cfg.mode,  # type: ignore[arg-type]
        height=cfg.height,
        width=cfg.width,
        fps=cfg.fps,
        step=cfg.steps,
        seed=cfg.seed,
        use_taehv=cfg.use_taehv,
    )
    return _LiveV2(inner, VideoChunk)


class _LiveV2:
    """Turn the staged V2 API into one ``process_chunk`` call per buffer fill."""

    def __init__(self, inner: Any, video_chunk_cls: Any) -> None:
        self.inner = inner
        self._chunk_cls = video_chunk_cls
        self.chunk_size = int(inner.chunk_size)
        self.height = int(inner.height)
        self.width = int(inner.width)
        self._first = True
        self._noise = float(inner.noise_scale)
        self._init_noise = self._noise
        self._current_end = 0

    def set_noise_scale(self, strength: float) -> None:
        self.inner.noise_scale = float(np.clip(strength, 0.05, 0.95))

    def prepare(self, prompt: str) -> None:
        self.inner.prepare(prompt)
        self._first = True
        self._noise = float(self.inner.noise_scale)
        self._init_noise = self._noise
        self._current_end = 0

    def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
        import torch

        t = frames.shape[0]
        # Wan-style [-1, 1], NCHW batch
        x = torch.from_numpy(frames).to(dtype=torch.float32).div_(127.5).sub_(1.0)
        x = x.permute(3, 0, 1, 2).unsqueeze(0).to(device=self.inner.device, dtype=torch.bfloat16)
        if self._first:
            current_start = 0
            frame_seq = int(self.inner.pipeline_manager.pipeline.frame_seq_length)
            current_end = frame_seq * (1 + self.chunk_size // 4)
        else:
            current_start = self._current_end
            current_end = self._current_end  # denoise_chunk advances internally after the first
        # start_idx stays 0 so encode_chunk does not look up a full-video noise schedule
        chunk = self._chunk_cls(
            frames=x,
            start_idx=0,
            end_idx=t,
            current_start=current_start,
            current_end=current_end,
        )
        encoded = self.inner.encode_chunk(
            x,
            chunk,
            previous_noise_scale=self._noise,
            initial_noise_scale=self._init_noise,
        )
        self._noise = encoded.noise_scale
        denoised = self.inner.denoise_chunk(encoded)
        self._first = False
        self._current_end = current_end
        if denoised is None:
            return None
        out = self.inner.decode_chunk(denoised)
        arr = np.asarray(out)
        if arr.ndim == 3:
            arr = arr[None]
        return _to_uint8_video(arr)

    def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if callable(close):
            close()
