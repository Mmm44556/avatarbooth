"""StreamDiffusionV2 live video-to-video backend (T-35.b). CUDA / Linux host.

The booth talks to every generator one frame at a time. V2 works in chunks
(``4 * num_frame_per_block`` frames). This adapter buffers camera frames, runs a
chunk when it is full, and holds the last decoded frame in between so the LED
never goes black.

With ``delay_s > 0`` (default via ``gen.v2_delay_s``) a GPU thread consumes chunks
while ``generate()`` only enqueues the camera frame and pops a delayed decode.
That is the Lucy-style trade: a few seconds of lag so the GPU stays busy and the
ZeroMQ timeout does not fire on a long DiT step.

``torch`` / ``streamdiffusionv2`` are imported only when the generator is built.
Do not put StreamDiffusionV2 in ``uv.lock``: it pins numpy/diffusers versions that
conflict with the SD1.5 StreamDiffusion extra (D-22). Install it in the generation
process as documented in ``docs/CUDA_SETUP.md``.

Prototype only (D-34): CausVid-derived weights are not approved for commercial use.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import nullcontext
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
    delay_s: float = 0.0  # 0 = process inside generate(); >0 = GPU thread + playback lag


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
        if cfg.delay_s < 0:
            raise ValueError(f"v2 delay_s must be >= 0, got {cfg.delay_s}")
        if require_cuda and not cuda_available():
            raise GenerationError("StreamDiffusionV2 needs an NVIDIA GPU with CUDA")
        if not cfg.checkpoint_folder:
            raise GenerationError(
                "no V2 checkpoint folder (gen.v2_checkpoint); see docs/CUDA_SETUP.md"
            )
        self.cfg = cfg
        self.theme = theme or ThemeParams()
        self._factory = pipeline_factory or _default_pipeline_factory
        self._pipe: V2Pipeline | None = None
        self._buf: list[np.ndarray] = []
        self._out: deque[np.ndarray] = deque()
        self._last: np.ndarray | None = None
        self._playing = False  # after the delay buffer has started, keep draining on underrun
        self._warm = False  # first chunk uses 1 + chunk_size frames
        self._frames = 0
        self._last_latency_ms = 0.0
        self._error: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._pending_theme: ThemeParams | None = None
        self._epoch = 0
        self._next_play = 0.0
        self._worker: threading.Thread | None = None
        self._pipe_ready = threading.Event()
        self._pipe_error: str | None = None
        if cfg.delay_s > 0:
            self._worker = threading.Thread(
                target=self._run_delayed, name="avb-v2-gpu", daemon=True
            )
            self._worker.start()
            if not self._pipe_ready.wait(timeout=600.0):
                self._stop.set()
                raise GenerationError("V2 GPU thread did not start (model load timed out)")
            if self._pipe_error:
                raise GenerationError(self._pipe_error)
        else:
            self._pipe = self._factory(cfg)
            self._apply_theme(self.theme)

    def _hold_frames(self) -> int:
        if self.cfg.delay_s <= 0:
            return 0
        return max(1, int(round(self.cfg.delay_s * max(self.cfg.fps, 1))))

    def _apply_theme(self, theme: ThemeParams) -> None:
        assert self._pipe is not None
        set_noise = getattr(self._pipe, "set_noise_scale", None)
        if callable(set_noise):
            set_noise(theme.strength)
        self._pipe.prepare(theme.prompt)

    def load_theme(self, theme: ThemeParams) -> None:
        self.theme = theme
        if self._worker is None:
            self._apply_theme(theme)
            self._buf.clear()
            self._out.clear()
            self._last = None
            self._playing = False
            self._warm = False
            return
        with self._lock:
            self._pending_theme = theme
            self._epoch += 1
            self._buf.clear()
            self._out.clear()
            self._last = None
            self._playing = False
            self._warm = False
            self._next_play = 0.0

    def generate(self, req: GenRequest) -> GenResult:
        t0 = time.perf_counter()
        img = req.image
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise GenerationError(f"expected (h, w, 3) uint8 image, got {img.shape} {img.dtype}")
        frame_in = _resize(img, self.cfg.width, self.cfg.height)
        if self._worker is None:
            self._buf.append(frame_in)
            self._consume_ready_chunk(epoch=self._epoch)
        else:
            with self._lock:
                self._buf.append(frame_in)
                self._trim_input_locked()
        frame = self._playback(img.shape[0], img.shape[1], img)
        latency = (time.perf_counter() - t0) * 1000.0
        self._frames += 1
        self._last_latency_ms = latency
        return GenResult(req.frame_id, frame, latency, skipped=False)

    def _trim_input_locked(self) -> None:
        cs = self._pipe.chunk_size if self._pipe is not None else 8
        max_in = self._hold_frames() + 4 * max(cs, 1)
        extra = len(self._buf) - max_in
        if extra > 0:
            del self._buf[:extra]

    def _consume_ready_chunk(self, epoch: int) -> None:
        """Inline path (delay_s == 0): run at most one chunk on this thread."""
        assert self._pipe is not None
        need = self._pipe.chunk_size + (0 if self._warm else 1)
        if len(self._buf) < need:
            return
        chunk = np.stack(self._buf[:need], axis=0)
        del self._buf[:need]
        self._decode_chunk(chunk, epoch)

    def _decode_chunk(self, chunk: np.ndarray, epoch: int) -> None:
        assert self._pipe is not None
        try:
            decoded = self._pipe.process_chunk(chunk)
        except Exception as e:  # keep serving the last frame; report via health
            self._error = f"{type(e).__name__}: {e}"
            return
        self._error = None
        if decoded is None:
            return
        video = _to_uint8_video(np.asarray(decoded))
        if video.ndim == 3:
            video = video[None]
        if self._worker is None:
            self._out.extend(video)
            self._warm = True
            return
        with self._lock:
            if epoch != self._epoch:
                return
            self._out.extend(video)
            self._warm = True

    def _playback(self, out_h: int, out_w: int, camera: np.ndarray) -> np.ndarray:
        hold = self._hold_frames()
        now = time.monotonic()
        ctx = self._lock if self._worker is not None else nullcontext()
        with ctx:
            if hold > 0:
                # Start only after the delay buffer is full. After that, keep playing
                # even if GPU underruns below ``hold`` — otherwise the character freezes.
                ready = len(self._out) > hold or (self._playing and self._out)
                if now >= self._next_play and ready:
                    self._last = self._out.popleft()
                    self._playing = True
                    self._next_play = now + 1.0 / max(int(self.cfg.fps), 1)
            elif self._out:
                self._last = self._out.popleft()
                self._playing = True
            last = self._last
        if last is None:
            return _resize(camera, out_w, out_h)
        return _resize(last, out_w, out_h)

    def _run_delayed(self) -> None:
        try:
            self._pipe = self._factory(self.cfg)
            self._apply_theme(self.theme)
        except Exception as e:
            self._pipe_error = f"{type(e).__name__}: {e}"
            self._error = self._pipe_error
            self._pipe_ready.set()
            return
        self._pipe_ready.set()
        assert self._pipe is not None
        while not self._stop.is_set():
            pending: ThemeParams | None = None
            chunk: np.ndarray | None = None
            epoch = 0
            with self._lock:
                pending = self._pending_theme
                self._pending_theme = None
                hold = self._hold_frames()
                cs = max(self._pipe.chunk_size, 1)
                backed = len(self._out) >= hold + 2 * cs
                need = self._pipe.chunk_size + (0 if self._warm else 1)
                if pending is None and not backed and len(self._buf) >= need:
                    chunk = np.stack(self._buf[:need], axis=0)
                    del self._buf[:need]
                    epoch = self._epoch
            if pending is not None:
                self._apply_theme(pending)
                continue
            if chunk is None:
                self._stop.wait(0.005)
                continue
            self._decode_chunk(chunk, epoch)

    def warmup(self) -> None:
        dummy = np.zeros((self.cfg.height, self.cfg.width, 3), np.uint8)
        hold = self._hold_frames()
        cs = self._pipe.chunk_size if self._pipe is not None else 4
        deadline = time.monotonic() + (120.0 if self._worker is not None else 1.0)
        i = 0
        limit = max(hold + cs * 8, 16)
        while i < limit and time.monotonic() < deadline:
            with self._lock if self._worker is not None else nullcontext():
                queued = len(self._out)
                pending = len(self._buf)
            if self._worker is None:
                self.generate(GenRequest(-1 - i, 0, dummy, {}, self.theme.theme_id, 0))
                i += 1
                if self._last is not None:
                    break
                continue
            if queued > hold:
                break
            if pending < 2 * cs:
                self.generate(GenRequest(-1 - i, 0, dummy, {}, self.theme.theme_id, 0))
                i += 1
            else:
                time.sleep(0.02)
        self._frames = 0

    def health(self) -> dict[str, Any]:
        ctx = self._lock if self._worker is not None else nullcontext()
        with ctx:
            buffered, queued = len(self._buf), len(self._out)
        h: dict[str, Any] = {
            "ok": self._error is None,
            "backend": "streamdiffusionv2",
            "theme_id": self.theme.theme_id,
            "params_version": self.theme.params_version,
            "frames": self._frames,
            "last_latency_ms": round(self._last_latency_ms, 3),
            "chunk_size": 0 if self._pipe is None else self._pipe.chunk_size,
            "buffered": buffered,
            "queued": queued,
            "delay_s": self.cfg.delay_s,
            "hold": self._hold_frames(),
            "worker": bool(self._worker is not None and self._worker.is_alive()),
            "checkpoint": self.cfg.checkpoint_folder,
        }
        if self._error:
            h["error"] = self._error
        return h

    def close(self) -> None:
        if self._worker is not None:
            self._stop.set()
            self._worker.join(timeout=5.0)
            self._worker = None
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
