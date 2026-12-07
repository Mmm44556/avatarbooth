"""StreamDiffusionV2 live video-to-video backend (T-35.b). CUDA / Linux host.

The booth talks to every generator one frame at a time. V2 works in chunks
(``4 * num_frame_per_block`` frames). This adapter buffers camera frames, runs a
chunk when it is full, and holds the last decoded frame in between so the LED
never goes black.

With ``delay_s > 0`` (default via ``gen.v2_delay_s``) a GPU thread consumes chunks
while ``generate()`` only enqueues the camera frame and pops a delayed decode, so the
ZeroMQ timeout does not fire on a long DiT step. Keep the delay short: live feel comes
from low lag, and the delay is only a jitter buffer.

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
    stall_s: float = 3.0  # chunks fed but no output this long -> GenerationError + reset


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
    """Frame-in / frame-out wrapper around a chunked V2 pipeline.

    Never freezes silently: a dead GPU thread, a chunk that keeps failing, or a stream
    that keeps returning None (no output for ``stall_s`` although chunks were fed) raises
    ``GenerationError`` from ``generate()`` and re-prepares the stream, so the booth sees
    an unhealthy generator instead of the last decoded frame forever.

    Latency (delay mode): camera frames are subsampled to ``fps`` by PTS, the GPU thread
    always takes the newest frames (stale input is dropped, not queued), and playback is
    paced at the measured GPU rate so a slow GPU plays smoothly instead of burst-then-hold.
    """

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
        if cfg.stall_s <= 0:
            raise ValueError(f"v2 stall_s must be > 0, got {cfg.stall_s}")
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
        self._next_in_ts: float | None = None  # PTS (ms) of the next camera frame to keep
        self._last_in_ts: int | None = None
        # GPU frames/s measured on process_chunk; playback is paced at min(fps, this)
        self._rate_fps = float(max(cfg.fps, 1))
        # stall watch: chunks fed since the last decoded output, and when that was
        self._fed_since_out = 0
        self._last_out_t = time.monotonic()
        self.stats = {
            "chunks_in": 0,
            "chunks_out": 0,
            "none_chunks": 0,
            "chunk_errors": 0,
            "dropped_in": 0,
            "stall_resets": 0,
        }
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

    def _chunk_size(self) -> int:
        return max(self._pipe.chunk_size if self._pipe is not None else 4, 1)

    def _ctx(self) -> Any:
        return self._lock if self._worker is not None else nullcontext()

    def _apply_theme(self, theme: ThemeParams) -> None:
        assert self._pipe is not None
        set_noise = getattr(self._pipe, "set_noise_scale", None)
        if callable(set_noise):
            set_noise(theme.strength)
        self._pipe.prepare(theme.prompt)

    def _reset_stream_locked(self) -> None:
        """Drop every buffered frame and restart playback (caller holds the lock in
        delay mode). ``prepare()`` itself is the caller's job."""
        self._epoch += 1
        self._buf.clear()
        self._out.clear()
        self._last = None
        self._playing = False
        self._warm = False
        self._next_play = 0.0
        self._fed_since_out = 0
        self._last_out_t = time.monotonic()

    def load_theme(self, theme: ThemeParams) -> None:
        self.theme = theme
        if self._worker is None:
            self._apply_theme(theme)
            self._reset_stream_locked()
            return
        with self._lock:
            self._pending_theme = theme
            self._reset_stream_locked()

    # ------------------------------------------------------------------ per frame

    def generate(self, req: GenRequest) -> GenResult:
        t0 = time.perf_counter()
        img = req.image
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise GenerationError(f"expected (h, w, 3) uint8 image, got {img.shape} {img.dtype}")
        self._check_alive()
        if self._worker is None:
            self._buf.append(_resize(img, self.cfg.width, self.cfg.height))
            self._consume_ready_chunk(epoch=self._epoch)
        elif self._keep_input(int(req.timestamp_ms)):
            frame_in = _resize(img, self.cfg.width, self.cfg.height)
            with self._lock:
                self._buf.append(frame_in)
                self._trim_input_locked()
        frame = self._playback(img.shape[0], img.shape[1], img)
        latency = (time.perf_counter() - t0) * 1000.0
        self._frames += 1
        self._last_latency_ms = latency
        return GenResult(req.frame_id, frame, latency, skipped=False)

    def _check_alive(self) -> None:
        """Raise instead of serving a frozen frame (dead GPU thread or stalled stream)."""
        w = self._worker
        if w is not None and not w.is_alive() and not self._stop.is_set():
            raise GenerationError(f"V2 GPU thread stopped: {self._error or 'unknown error'}")
        with self._ctx():
            # the very first output may include CUDA warm-up / compile: give it longer
            limit = self.cfg.stall_s if self.stats["chunks_out"] else max(self.cfg.stall_s, 30.0)
            idle = time.monotonic() - self._last_out_t
            if self._fed_since_out == 0 or idle <= limit:
                return
            fed = self._fed_since_out
            self.stats["stall_resets"] += 1
            if w is not None:
                self._pending_theme = self.theme  # re-prepare on the GPU thread
            self._reset_stream_locked()
        if w is None:
            self._apply_theme(self.theme)
        why = f"; last error: {self._error}" if self._error else ""
        raise GenerationError(
            f"V2 produced no frame for {idle:.1f} s after {fed} chunks; stream reset{why}"
        )

    def _keep_input(self, ts_ms: int) -> bool:
        """Subsample the camera to the model rate by PTS (30 fps camera -> ~16 fps in).

        V2 is trained at ``fps``; feeding every camera frame doubles GPU work and makes
        motion look slow. A timestamp that goes backwards (new source) restarts the clock.
        """
        interval = 1000.0 / max(self.cfg.fps, 1)
        if self._last_in_ts is not None and ts_ms < self._last_in_ts:
            self._next_in_ts = None
        self._last_in_ts = ts_ms
        nxt = self._next_in_ts
        if nxt is not None and ts_ms < nxt:
            return False
        # stay on the fps grid; after a long gap restart it at this frame
        self._next_in_ts = (
            nxt + interval if nxt is not None and ts_ms - nxt < interval else ts_ms + interval
        )
        return True

    def _need(self) -> int:
        return self._chunk_size() + (0 if self._warm else 1)

    def _trim_input_locked(self) -> None:
        # only the newest chunk's worth matters: older frames would only add lag
        extra = len(self._buf) - 2 * (self._chunk_size() + 1)
        if extra > 0:
            del self._buf[:extra]
            self.stats["dropped_in"] += extra

    def _consume_ready_chunk(self, epoch: int) -> None:
        """Inline path (delay_s == 0): run at most one chunk on this thread."""
        assert self._pipe is not None
        need = self._need()
        if len(self._buf) < need:
            return
        chunk = np.stack(self._buf[:need], axis=0)
        del self._buf[:need]
        self.stats["chunks_in"] += 1
        self._fed_since_out += 1
        self._decode_chunk(chunk, epoch)

    def _decode_chunk(self, chunk: np.ndarray, epoch: int) -> None:
        assert self._pipe is not None
        t0 = time.perf_counter()
        try:
            decoded = self._pipe.process_chunk(chunk)
            video = None if decoded is None else _to_uint8_video(np.asarray(decoded))
        except Exception as e:  # keep serving; the stall watch escalates if it persists
            self._error = f"{type(e).__name__}: {e}"
            self.stats["chunk_errors"] += 1
            return
        dt = time.perf_counter() - t0
        self._error = None
        if video is None:
            self.stats["none_chunks"] += 1
            return
        if video.ndim == 3:
            video = video[None]
        with self._ctx():
            if epoch != self._epoch:
                return
            self._out.extend(video)
            self._warm = True
            self.stats["chunks_out"] += 1
            self._fed_since_out = 0
            self._last_out_t = time.monotonic()
            if dt > 0:
                self._rate_fps = 0.7 * self._rate_fps + 0.3 * (len(video) / dt)

    def _play_interval(self, queued: int) -> float:
        fps = float(max(int(self.cfg.fps), 1))
        interval = 1.0 / min(fps, max(self._rate_fps, 4.0))
        if queued > self._hold_frames() + self._chunk_size():
            interval *= 0.75  # behind: catch up so lag does not grow past the hold
        return interval

    def _playback(self, out_h: int, out_w: int, camera: np.ndarray) -> np.ndarray:
        hold = self._hold_frames()
        now = time.monotonic()
        with self._ctx():
            if hold > 0:
                # Start only after the delay buffer is full. After that, keep playing
                # even if GPU underruns below ``hold`` — otherwise the character freezes.
                ready = len(self._out) > hold or (self._playing and self._out)
                if now >= self._next_play and ready:
                    self._last = self._out.popleft()
                    self._playing = True
                    # pace from the previous slot so call jitter averages out
                    base = self._next_play if now - self._next_play < 0.1 else now
                    self._next_play = base + self._play_interval(len(self._out))
            elif self._out:
                self._last = self._out.popleft()
                self._playing = True
            last = self._last
        if last is None:
            return _resize(camera, out_w, out_h)
        return _resize(last, out_w, out_h)

    # ------------------------------------------------------------------ GPU thread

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
        while not self._stop.is_set():
            try:
                self._delayed_step()
            except Exception as e:  # never let the thread die: that froze the LED
                self._error = f"{type(e).__name__}: {e}"
                self.stats["chunk_errors"] += 1
                self._stop.wait(0.1)

    def _delayed_step(self) -> None:
        chunk: np.ndarray | None = None
        epoch = 0
        with self._lock:
            pending = self._pending_theme
            self._pending_theme = None
            backed = len(self._out) >= self._hold_frames() + 2 * self._chunk_size()
            need = self._need()
            if pending is None and not backed and len(self._buf) >= need:
                # newest frames only: when the GPU is behind, skip ahead instead of lagging
                self.stats["dropped_in"] += len(self._buf) - need
                chunk = np.stack(self._buf[-need:], axis=0)
                self._buf.clear()
                epoch = self._epoch
                self.stats["chunks_in"] += 1
                self._fed_since_out += 1
        if pending is not None:
            try:
                self._apply_theme(pending)
            except Exception:
                with self._lock:  # retry unless a newer theme arrived meanwhile
                    if self._pending_theme is None:
                        self._pending_theme = pending
                raise
            with self._lock:
                self._last_out_t = time.monotonic()  # prepare time is not a stall
            return
        if chunk is None:
            self._stop.wait(0.005)
            return
        self._decode_chunk(chunk, epoch)

    def warmup(self) -> None:
        dummy = np.zeros((self.cfg.height, self.cfg.width, 3), np.uint8)
        hold = self._hold_frames()
        cs = self._chunk_size()
        deadline = time.monotonic() + (120.0 if self._worker is not None else 1.0)
        i = 0
        limit = max(hold + cs * 8, 16)
        while i < limit and time.monotonic() < deadline:
            if self._worker is None:
                self.generate(GenRequest(-1 - i, 0, dummy, {}, self.theme.theme_id, 0))
                i += 1
                if self._last is not None:
                    break
                continue
            with self._lock:
                queued, pending = len(self._out), len(self._buf)
                if queued <= hold and pending < 2 * cs:
                    self._buf.append(dummy)  # bypass PTS subsampling
                    i += 1
            if queued > hold:
                break
            if pending >= 2 * cs:
                time.sleep(0.02)
        with self._ctx():
            warm = self.stats["chunks_in"] > 0
            self._reset_stream_locked()  # never play warm-up frames to the guest
            self._warm = warm  # the pipeline stream itself was not re-prepared
        self._frames = 0

    def health(self) -> dict[str, Any]:
        with self._ctx():
            buffered, queued = len(self._buf), len(self._out)
            out_age = time.monotonic() - self._last_out_t
            stats = dict(self.stats)
        alive = self._worker is None or self._worker.is_alive()
        h: dict[str, Any] = {
            "ok": self._error is None and alive,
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
            "fps": self.cfg.fps,
            "gpu_fps": round(self._rate_fps, 2),
            "last_output_age_s": round(out_age, 3),
            "worker": bool(self._worker is not None and self._worker.is_alive()),
            "checkpoint": self.cfg.checkpoint_folder,
            **stats,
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
