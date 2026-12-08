"""StreamDiffusionV2 live video-to-video backend (T-35.b). CUDA / Linux host.

The booth talks to every generator one frame at a time. V2 works in chunks
(``4 * num_frame_per_block`` frames). A GPU thread runs the chunks; ``generate()``
only adds the camera frame (kept on an even time grid) and returns the newest decode,
with no playback delay.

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from avb.core.types import GenRequest, GenResult
from avb.gen.base import GenerationError, GenerationOOM, ThemeParams, is_oom
from avb.gen.v2_schedule import (
    STILL_MOTION,
    adaptive_noise,
    bridge_overflow,
    frame_motion,
    level_exposure,
)

REPORT_S = 5.0  # console stats line from the GPU thread
WARMUP_CHUNKS = 3  # first chunk (1 + chunk_size frames) and the steady-state shape
WARMUP_S = 120.0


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
    stall_s: float = 3.0  # chunks fed but no output this long -> GenerationError + reset
    # V2 keeps the first frames after prepare() as permanent attention sinks: once the
    # scene differs from them (fraction of changed pixels) for 3 chunks, re-prepare so
    # old content stops bleeding in as ghosts. 0 disables.
    refresh_changed: float = 0.25
    refresh_min_s: float = 4.0  # at most one sink refresh per this many seconds
    # out of GPU memory: report GenerationOOM and pause this long before re-preparing,
    # instead of a stall reset every stall_s (T-87)
    oom_retry_s: float = 30.0
    # spread a chunk's frames over the time until the next chunk instead of showing them
    # on consecutive calls (smoother, at most one chunk later). Off = show at once (T-94)
    pace: bool = False


def _thumb(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)


EXPOSURE_COMP = 40.0  # gray levels of global brightness shift ignored (auto exposure)


def _changed(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of thumbnail pixels that differ by more than 24 gray levels, after taking
    out a global brightness shift of up to EXPOSURE_COMP (T-93: the camera's auto exposure
    or a person darkening the frame is not a new scene; a really different one still is)."""
    shift = float(np.clip(a.mean() - b.mean(), -EXPOSURE_COMP, EXPOSURE_COMP))
    return float((np.abs(a - b - shift) > 24.0).mean())


def cuda_available() -> bool:
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return bool(torch.cuda.is_available())


def _free_cuda_cache() -> None:
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best effort after an OOM
        pass


def _keep_of(req: Any, w: int, h: int) -> np.ndarray | None:
    """Face/hair mask from ``control['keep']``, resized to the generation frame."""
    control = getattr(req, "control", None) or {}
    img = control.get("keep")
    if img is None:
        return None
    ch = img[..., 0].astype(np.float32) * (1.0 / 255.0)
    if ch.shape[:2] != (h, w):
        ch = cv2.resize(ch, (w, h), interpolation=cv2.INTER_LINEAR)
    return ch


def _stack_keep(items: list[np.ndarray | None], h: int, w: int) -> np.ndarray | None:
    if not items or all(k is None for k in items):
        return None
    out = np.zeros((len(items), h, w), np.float32)
    for i, k in enumerate(items):
        if k is None:
            continue
        if k.shape[:2] != (h, w):
            k = cv2.resize(k, (w, h), interpolation=cv2.INTER_LINEAR)
        out[i] = k
    return out


def _protect_keep(torch: Any, noisy: Any, latents: Any, keep: np.ndarray) -> Any:
    """Where ``keep`` is 1, the latent is the camera (noise scale 0)."""
    if keep.ndim != 3 or keep.shape[0] != latents.shape[1]:
        return noisy
    k = torch.from_numpy(np.ascontiguousarray(keep)).to(device=latents.device, dtype=latents.dtype)
    k = torch.nn.functional.interpolate(
        k.unsqueeze(1), size=latents.shape[-2:], mode="bilinear", align_corners=False
    )
    k = k.unsqueeze(0)  # (1, T, 1, h, w), broadcasts over channels
    return noisy * (1.0 - k) + latents * k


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

    A GPU thread runs the chunks, so ``generate()`` never blocks on one: it only adds the
    camera frame and returns the newest decoded frame. There is no playback delay; a new
    decode replaces frames left from the previous chunk.

    Temporal continuity: V2 attends to the frames before each chunk, so gaps in its input
    show up as ghosting. Camera frames are therefore kept on an even PTS grid at the rate
    the GPU actually sustains (``fps`` at most), instead of bursts with jumps in between.

    Never freezes silently: chunks fed but nothing decoded for ``stall_s`` (exceptions, a
    stream that keeps returning None, a dead thread) raises ``GenerationError`` and
    re-prepares the stream instead of serving the last frame forever.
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
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()  # new input / theme: the GPU thread looks at once
        # camera frames waiting for a chunk, with their request frame ids
        self._buf: list[np.ndarray] = []
        self._buf_ids: list[int] = []
        self._buf_keep: list[np.ndarray | None] = []  # face/hair mask per buffered frame
        self._exposure_ref: float | None = None
        # frame ids of chunks fed but not decoded yet ("single" mode lags a few chunks)
        self._pending_ids: deque[list[int]] = deque()
        self._out: deque[tuple[int, np.ndarray]] = deque()  # (source frame id, decode)
        self._last: np.ndarray | None = None
        self._last_id: int | None = None
        self._sink: np.ndarray | None = None  # thumbnail of the first chunk after prepare()
        self._diverged = 0
        self._prepared_t = time.monotonic()
        self._warm = False  # first chunk uses 1 + chunk_size frames
        self._epoch = 0
        self._pending_theme: ThemeParams | None = None
        self._next_in_ts: float | None = None  # PTS (ms) of the next camera frame to keep
        self._last_in_ts: int | None = None
        self._gpu_fps = float(max(cfg.fps, 1))  # sustained frames/s, measured per chunk
        self._frames = 0
        self._last_latency_ms = 0.0
        self._error: str | None = None
        self._fed_since_out = 0
        self._last_out_t = time.monotonic()
        self._oom_until = 0.0  # GPU out of memory: no work until then (T-87)
        self._oom_msg: str | None = None
        self._last_refresh_t: float | None = None
        self._publish_t: float | None = None  # when the last chunk was decoded
        self._frame_interval = 1.0 / max(cfg.fps, 1)  # pace: time per decoded frame
        self._next_pop = 0.0
        self.stats = {"chunks_in": 0, "chunks_out": 0, "none_chunks": 0, "chunk_errors": 0}
        self.stats.update(dropped_in=0, stall_resets=0, shown=0, unshown=0, sink_refreshes=0)
        self.stats.update(oom_errors=0)
        self.stats.update(last_chunk_in=0, last_chunk_out=0, last_chunk_ms=0)
        self._ready = threading.Event()
        self._load_error: str | None = None
        self._worker: threading.Thread | None = threading.Thread(
            target=self._run, name="avb-v2-gpu", daemon=True
        )
        self._worker.start()
        if not self._ready.wait(timeout=600.0):
            self._stop.set()
            raise GenerationError("V2 GPU thread did not start (model load timed out)")
        if self._load_error:
            raise GenerationError(self._load_error)

    def _chunk_size(self) -> int:
        return max(self._pipe.chunk_size if self._pipe is not None else 4, 1)

    def _need(self) -> int:
        return self._chunk_size() + (0 if self._warm else 1)

    def _warn_ignored(self, theme: ThemeParams) -> None:
        """Once: theme fields V2 does not use, so nobody tunes them in vain (T-98)."""
        if getattr(self, "_warned", False) or not theme.negative_prompt:
            return
        self._warned = True
        print(
            "avb-v2: theme negative_prompt, seed, steps and guidance_scale are not used by "
            "StreamDiffusionV2 (gen.v2_steps sets the steps). Brand safety on this path "
            "relies on the prompt wording, the blocklist and review (D-23).",
            flush=True,
        )

    def _apply_theme(self, theme: ThemeParams) -> None:
        assert self._pipe is not None
        self._warn_ignored(theme)
        set_noise = getattr(self._pipe, "set_noise_scale", None)
        if callable(set_noise):
            set_noise(theme.strength)
        self._pipe.prepare(theme.prompt)

    def _reset_locked(self, keep_last: bool = False) -> None:
        """Drop buffered frames (caller holds the lock); the GPU thread re-prepares.
        ``keep_last``: hold the last decode on screen until the new stream decodes."""
        self._epoch += 1
        self._buf.clear()
        self._buf_ids.clear()
        self._buf_keep.clear()
        self._exposure_ref = None
        self._pending_ids.clear()
        self._out.clear()
        if not keep_last:
            self._last, self._last_id = None, None
        self._sink, self._diverged = None, 0
        self._warm = False
        self._next_in_ts = None
        self._fed_since_out = 0
        self._last_out_t = time.monotonic()

    def load_theme(self, theme: ThemeParams) -> None:
        with self._lock:
            if theme == self.theme and self._oom_msg is None:
                return  # same theme (e.g. a client re-sending it): keep the stream (T-88)
        self.theme = theme
        with self._lock:
            self._pending_theme = theme
            self._oom_until = 0.0  # an explicit theme change retries at once after an OOM
            # hold the last decode until the new theme decodes: never flash the camera (D-21)
            self._reset_locked(keep_last=True)
        self._wake.set()

    def reset_stream(self) -> None:
        """New visitor (booth went IDLE): forget everything, including the last decode, so
        the next person never sees the previous one; re-prepare while nobody watches."""
        with self._lock:
            self._pending_theme = self.theme
            self._oom_until = 0.0
            self._reset_locked(keep_last=False)
        self._wake.set()

    # ------------------------------------------------------------------ per frame

    def generate(self, req: GenRequest) -> GenResult:
        t0 = time.perf_counter()
        img = req.image
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise GenerationError(f"expected (h, w, 3) uint8 image, got {img.shape} {img.dtype}")
        self._check_alive()
        with self._lock:
            oom = self._oom_msg if time.monotonic() < self._oom_until else None
        if oom:
            raise GenerationOOM(oom)
        frame_in = None
        with self._lock:
            keep = self._keep_input_locked(int(req.timestamp_ms))
        if keep:
            frame_in = _resize(img, self.cfg.width, self.cfg.height)
        with self._lock:
            if frame_in is not None:
                self._buf.append(frame_in)
                self._buf_ids.append(req.frame_id)
                self._buf_keep.append(_keep_of(req, self.cfg.width, self.cfg.height))
                cap = 2 * (self._chunk_size() + 1)
                self._buf, self._buf_ids, self._buf_keep, extra = bridge_overflow(
                    self._buf, self._buf_ids, self._buf_keep, cap
                )
                if extra:
                    self.stats["dropped_in"] += extra
                if len(self._buf) >= self._need():
                    self._wake.set()
            now = time.monotonic()
            due = not self.cfg.pace or self._last is None or now >= self._next_pop
            if self._out and due:
                self._last_id, self._last = self._out.popleft()
                self.stats["shown"] += 1
                self._next_pop = now + self._frame_interval
            last, last_id = self._last, self._last_id
        latency = (time.perf_counter() - t0) * 1000.0
        self._frames += 1
        self._last_latency_ms = latency
        if last is None:  # nothing decoded yet: the booth keeps its previous output
            return GenResult(req.frame_id, img, latency, pending=True)
        frame = _resize(last, img.shape[1], img.shape[0])
        # frame_id = the camera frame this decode came from (the booth matches its mask)
        src = req.frame_id if last_id is None else last_id
        return GenResult(src, frame, latency, skipped=False)

    def _keep_input_locked(self, ts_ms: int) -> bool:
        """Keep camera frames on an even PTS grid at min(fps, sustained GPU rate)."""
        rate = min(float(max(self.cfg.fps, 1)), max(self._gpu_fps, 2.0))
        interval = 1000.0 / rate
        if self._last_in_ts is not None and ts_ms < self._last_in_ts:
            self._next_in_ts = None  # PTS went backwards: new source
        self._last_in_ts = ts_ms
        nxt = self._next_in_ts
        if nxt is not None and ts_ms < nxt:
            return False
        # stay on the grid; after a long gap restart it at this frame
        on_grid = nxt is not None and ts_ms - nxt < interval
        self._next_in_ts = (nxt + interval) if on_grid else ts_ms + interval
        return True

    def _check_alive(self) -> None:
        w = self._worker
        if w is not None and not w.is_alive() and not self._stop.is_set():
            raise GenerationError(f"V2 GPU thread stopped: {self._error or 'unknown error'}")
        with self._lock:
            if self._oom_msg is not None:
                return  # OOM pause: reported by generate(), retried by the GPU thread
            # the very first output may include CUDA warm-up / compile: give it longer
            limit = self.cfg.stall_s if self.stats["chunks_out"] else max(self.cfg.stall_s, 30.0)
            idle = time.monotonic() - self._last_out_t
            if self._fed_since_out == 0 or idle <= limit:
                return
            fed = self._fed_since_out
            self.stats["stall_resets"] += 1
            self._pending_theme = self.theme  # re-prepare on the GPU thread
            self._reset_locked()
        why = f"; last error: {self._error}" if self._error else ""
        raise GenerationError(
            f"V2 produced no frame for {idle:.1f} s after {fed} chunks; stream reset{why}"
        )

    # ------------------------------------------------------------------ GPU thread

    def _run(self) -> None:
        try:
            self._pipe = self._factory(self.cfg)
            self._apply_theme(self.theme)
            self._prepared_t = time.monotonic()
        except Exception as e:
            self._load_error = self._error = f"{type(e).__name__}: {e}"
            self._ready.set()
            return
        self._ready.set()
        next_report = time.monotonic() + REPORT_S
        while not self._stop.is_set():
            if time.monotonic() >= next_report:
                next_report += REPORT_S
                print(self._report(), flush=True)
            try:
                self._step()
            except Exception as e:  # never let the thread die: that froze the LED
                self._error = f"{type(e).__name__}: {e}"
                self.stats["chunk_errors"] += 1
                self._stop.wait(0.1)

    def _on_oom_locked(self, err: BaseException) -> None:
        """Out of GPU memory: stop, free the cache, re-prepare after ``oom_retry_s``."""
        self.stats["oom_errors"] += 1
        self._oom_until = time.monotonic() + self.cfg.oom_retry_s
        self._oom_msg = (
            f"V2 out of GPU memory ({type(err).__name__}: {err}); retry in "
            f"{self.cfg.oom_retry_s:.0f} s. Lower gen.width/height or gen.v2_steps."
        )
        self._error = self._oom_msg
        self._pending_theme = self.theme
        self._reset_locked(keep_last=True)

    def _step(self) -> None:
        chunk: np.ndarray | None = None
        keep: np.ndarray | None = None
        epoch = self._epoch
        if time.monotonic() < self._oom_until:
            self._stop.wait(0.05)
            return
        self._wake.clear()  # before looking: a frame added after this wakes the wait below
        with self._lock:
            pending, self._pending_theme = self._pending_theme, None
            need = self._need()
            if pending is None and len(self._buf) >= need:
                chunk = np.stack(self._buf[:need], axis=0)  # contiguous, oldest first
                keep = _stack_keep(self._buf_keep[:need], chunk.shape[1], chunk.shape[2])
                del self._buf[:need]
                self._pending_ids.append(self._buf_ids[:need])
                del self._buf_ids[:need]
                del self._buf_keep[:need]
                epoch = self._epoch
                self.stats["chunks_in"] += 1
                self._fed_since_out += 1
        if pending is not None:
            try:
                self._apply_theme(pending)
            except Exception as e:
                with self._lock:  # retry unless a newer theme arrived meanwhile
                    if is_oom(e):
                        self.stats["chunk_errors"] += 1
                        self._on_oom_locked(e)
                    elif self._pending_theme is None:
                        self._pending_theme = pending
                if is_oom(e):
                    _free_cuda_cache()
                    return
                raise
            with self._lock:
                self._last_out_t = time.monotonic()  # prepare time is not a stall
                self._prepared_t = time.monotonic()
                if self._oom_msg is not None:  # recovered: prepare fit in memory again
                    self._oom_msg = None
                    self._error = None
            return
        if chunk is None:
            self._wake.wait(0.05)  # woken by generate() / load_theme(); was a 3 ms poll
            return
        self._decode(chunk, epoch, keep)

    def _decode(self, chunk: np.ndarray, epoch: int, keep: np.ndarray | None = None) -> None:
        assert self._pipe is not None
        t0 = time.perf_counter()
        chunk, self._exposure_ref = level_exposure(chunk, self._exposure_ref)
        try:
            setter = getattr(self._pipe, "set_keep", None)
            if callable(setter):
                setter(keep)
            decoded = self._pipe.process_chunk(chunk)
            video = None if decoded is None else _to_uint8_video(np.asarray(decoded))
        except Exception as e:  # keep serving; the stall watch escalates if it persists
            self._error = f"{type(e).__name__}: {e}"
            self.stats["chunk_errors"] += 1
            with self._lock:
                # this chunk produced nothing and never will: drop its ids, or every later
                # decode would be matched to an older camera frame (mask / background off).
                # (a None decode keeps its ids: that is pipeline lag, the frames come later)
                if epoch == self._epoch and self._pending_ids:
                    self._pending_ids.pop()
                if is_oom(e):
                    self._on_oom_locked(e)
            if is_oom(e):
                _free_cuda_cache()
            return
        dt = time.perf_counter() - t0
        self._error = None
        thumb = _thumb(chunk[-1])
        with self._lock:
            self.stats["last_chunk_in"] = len(chunk)
            self.stats["last_chunk_ms"] = int(dt * 1000)
            if epoch != self._epoch:
                return
            self._warm = True
            if dt > 0:  # sustained input rate: frames consumed per second of GPU time
                self._gpu_fps = 0.7 * self._gpu_fps + 0.3 * (len(chunk) / dt)
            refresh = self._watch_sink_locked(thumb)
            if video is None:
                self.stats["none_chunks"] += 1
            else:
                self._publish_locked(video)
            if refresh:
                # re-prepare, but this decode is good: it stays queued for display (T-93)
                out = list(self._out)
                self.stats["sink_refreshes"] += 1
                self._last_refresh_t = time.monotonic()
                self._pending_theme = self.theme
                self._reset_locked(keep_last=True)
                self._out.extend(out)

    def _publish_locked(self, video: np.ndarray) -> None:
        if video.ndim == 3:
            video = video[None]
        ids = self._pending_ids.popleft() if self._pending_ids else []
        self.stats["last_chunk_out"] = len(video)
        self.stats["unshown"] += len(self._out)
        self._out.clear()  # newest decode wins: no queue of stale frames
        for j, frame in enumerate(video):
            fid = ids[round(j * (len(ids) - 1) / max(len(video) - 1, 1))] if ids else -1
            self._out.append((fid, frame))
        self.stats["chunks_out"] += 1
        self._fed_since_out = 0
        now = self._last_out_t = time.monotonic()
        if self._publish_t is not None:  # chunk cadence / frames: the pace interval
            gap = min(max((now - self._publish_t) / len(video), 0.005), 0.25)
            self._frame_interval = 0.7 * self._frame_interval + 0.3 * gap
        self._publish_t = now

    def _watch_sink_locked(self, thumb: np.ndarray) -> bool:
        """True when the scene has left the sink frames: the caller re-prepares."""
        if self._sink is None:
            self._sink, self._diverged = thumb, 0
            return False
        thr = self.cfg.refresh_changed
        if thr <= 0:
            return False
        self._diverged = self._diverged + 1 if _changed(thumb, self._sink) > thr else 0
        settled = time.monotonic() - self._prepared_t >= self.cfg.refresh_min_s
        return self._diverged >= 3 and settled

    def _report(self) -> str:
        """One console line for the operator: where the frame rate goes."""
        with self._lock:
            s = dict(self.stats)
            prev, self._prev_report = getattr(self, "_prev_report", {}), dict(self.stats)
        d = {k: s[k] - prev.get(k, 0) for k in ("chunks_in", "chunks_out", "shown", "unshown")}
        per = REPORT_S
        return (
            f"avb-v2: chunk {s['last_chunk_in']} in -> {s['last_chunk_out']} out frames, "
            f"{s['last_chunk_ms']} ms/chunk, input {self._gpu_fps:.1f} fps | "
            f"last {per:.0f}s: chunks {d['chunks_in']} in / {d['chunks_out']} out, "
            f"shown {d['shown'] / per:.1f} fps, unshown {d['unshown']} | "
            f"none {s['none_chunks']} err {s['chunk_errors']} resets {s['stall_resets']} "
            f"sink refreshes {s['sink_refreshes']}"
        )

    def warmup(self, timeout_s: float = WARMUP_S) -> None:
        """Run WARMUP_CHUNKS chunks (both chunk shapes compile / allocate before a visitor
        arrives). Raises GenerationError if nothing decodes in ``timeout_s``."""
        dummy = np.zeros((self.cfg.height, self.cfg.width, 3), np.uint8)
        with self._lock:
            in0, out0 = self.stats["chunks_in"], self.stats["chunks_out"]
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                done = self.stats["chunks_in"] - in0 >= WARMUP_CHUNKS
                if done and self.stats["chunks_out"] > out0:
                    break
                if not done and len(self._buf) < self._need():
                    self._buf.append(dummy)  # bypasses the PTS grid
                    self._buf_ids.append(-1)
                    self._buf_keep.append(None)
                    self._wake.set()
            time.sleep(0.01)
        with self._lock:
            decoded = self.stats["chunks_out"] > out0
            # never show warm-up frames, and re-prepare: the black warm-up chunk would
            # otherwise stay in the KV cache as the permanent sink (ghosting)
            self._pending_theme = self.theme
            self._reset_locked()
        self._frames = 0
        if not decoded:
            why = f": {self._error}" if self._error else ""
            raise GenerationError(f"V2 warm-up decoded nothing in {timeout_s:.0f} s{why}")

    def health(self) -> dict[str, Any]:
        with self._lock:
            buffered, queued = len(self._buf), len(self._out)
            out_age = time.monotonic() - self._last_out_t
            stats = dict(self.stats)
        alive = self._worker is not None and self._worker.is_alive()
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
            "fps": self.cfg.fps,
            "gpu_fps": round(self._gpu_fps, 2),
            "last_output_age_s": round(out_age, 3),
            "worker": alive,
            "checkpoint": self.cfg.checkpoint_folder,
            **stats,
        }
        if self._error:
            h["error"] = self._error
        if self._last_refresh_t is not None:
            h["last_sink_refresh_s_ago"] = round(time.monotonic() - self._last_refresh_t, 1)
        if self._oom_msg is not None:
            h["oom_retry_in_s"] = round(max(self._oom_until - time.monotonic(), 0.0), 1)
        return h

    def close(self) -> None:
        if self._worker is not None:
            self._stop.set()
            self._wake.set()
            self._worker.join(timeout=30.0)
            if self._worker.is_alive():
                # still inside a chunk: freeing the pipeline under it could crash the
                # process; the daemon thread ends with it (T-96)
                print("avb-v2: GPU thread still busy at close; pipeline left open", flush=True)
                return
            self._worker = None
        close = getattr(self._pipe, "close", None)
        if callable(close):
            close()


def _check_v2_size(width: int, height: int) -> None:
    """Wan VAE (8x) + DiT patch (2x): width and height must be multiples of 16
    (inferred from the upstream architecture; confirm on the GPU host)."""
    if width % 16 or height % 16:
        w, h = max(16, round(width / 16) * 16), max(16, round(height / 16) * 16)
        raise GenerationError(
            f"StreamDiffusionV2 needs gen.width/height in multiples of 16, got "
            f"{width}x{height}; try {w}x{h}"
        )


def _default_pipeline_factory(cfg: V2BackendConfig) -> V2Pipeline:
    _check_v2_size(cfg.width, cfg.height)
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
        self._held_noise = None
        self._keep: np.ndarray | None = None

    def set_noise_scale(self, strength: float) -> None:
        self.inner.noise_scale = float(np.clip(strength, 0.05, 0.95))

    def set_keep(self, keep: np.ndarray | None) -> None:
        """(T, H, W) float 0..1, 1 = face and hair stay the camera latent."""
        self._keep = keep

    def prepare(self, prompt: str) -> None:
        import torch

        with torch.no_grad():
            self.inner.prepare(prompt)
        self._first = True
        self._noise = float(self.inner.noise_scale)
        self._init_noise = self._noise
        self._current_end = 0
        self._held_noise = None

    def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
        import torch

        # no_grad, not inference_mode: the KV cache allocated during a chunk is updated in
        # place by a later prepare(), which inference tensors forbid outside the mode
        with torch.no_grad():
            return self._process_chunk(torch, frames)

    def _upload(self, torch: Any, frames: np.ndarray) -> Any:
        """uint8 (T, H, W, 3) -> bf16 (1, 3, T, H, W) in [-1, 1] on the GPU. The upload is
        uint8 (a quarter of float32) from pinned memory; the conversion runs on the GPU."""
        x = torch.from_numpy(np.ascontiguousarray(frames))
        device = torch.device(self.inner.device)
        if device.type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
        x = x.to(device).permute(3, 0, 1, 2).unsqueeze(0)
        return x.float().div_(127.5).sub_(1.0).to(torch.bfloat16)

    def _process_chunk(self, torch: Any, frames: np.ndarray) -> np.ndarray | None:
        t = frames.shape[0]
        x = self._upload(torch, frames)  # Wan-style [-1, 1], (B, C, T, H, W)
        if self._first:
            current_start = 0
            frame_seq = int(self.inner.pipeline_manager.pipeline.frame_seq_length)
            current_end = frame_seq * (1 + self.chunk_size // 4)
        else:
            current_start = self._current_end
            current_end = self._current_end  # denoise_chunk advances internally after the first
        # start_idx stays 0: the full-video lookup needs the whole clip. Motion scale,
        # noise reuse and the face mask are applied in ``_encode_guarded`` instead.
        chunk = self._chunk_cls(
            frames=x,
            start_idx=0,
            end_idx=t,
            current_start=current_start,
            current_end=current_end,
        )
        try:
            encoded = self._encode_guarded(torch, x, frames, current_start, current_end)
        except Exception:  # noqa: BLE001 - unknown upstream layout: the stock encode still runs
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

    def _encode_guarded(
        self, torch: Any, x: Any, frames: np.ndarray, current_start: int, current_end: int
    ) -> Any:
        """Motion-scaled noise, reused while the person is still, and no noise on the face.

        Falls back to ``encode_chunk`` if this upstream layout is not what we expect.
        """
        from streamdiffusionv2.pipeline import EncodedChunk

        motion = frame_motion(frames)
        scale = (
            self._init_noise
            if self._first
            else adaptive_noise(motion, self._init_noise, self._noise)
        )
        latents = self.inner.pipeline_manager._timed_stream_encode(x)
        latents = latents.transpose(2, 1).contiguous().to(dtype=torch.bfloat16)
        reuse = (
            not self._first
            and motion < STILL_MOTION
            and self._held_noise is not None
            and tuple(self._held_noise.shape) == tuple(latents.shape)
        )
        noise = self._held_noise if reuse else torch.randn_like(latents)
        self._held_noise = noise
        level = torch.as_tensor(scale, device=latents.device, dtype=latents.dtype)
        noisy = noise * level + latents * (1.0 - level)
        if self._keep is not None:
            noisy = _protect_keep(torch, noisy, latents, self._keep)
        step = None if self._first else int(1000.0 * scale) - 100
        return EncodedChunk(
            noisy_latents=noisy,
            current_start=current_start,
            current_end=current_end,
            noise_scale=float(scale),
            current_step=step,
        )

    def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if callable(close):
            close()
