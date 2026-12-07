"""Content safety for generated frames (SPEC 4.14, T-70).

Every generated image goes through an NSFW classifier before it reaches the screen. When
the score reaches ``threshold`` the frame is replaced by the *camera* image (the same crop
the generator saw; the compositor grades it with the theme tint as usual) and the event is
logged as numbers only. No image is ever written anywhere by this module.

After an unsafe verdict the gate keeps blocking for ``hold_frames`` frames, even if later
checks pass: a borderline generation tends to flicker around the threshold, and a single
false negative must not flash it on a public screen.

Modes:
- inline (``background=False``, headless/sync): every ``every_n``-th frame is classified
  before it is shown; deterministic, used by tests and evaluation.
- background (live): a worker thread classifies the newest frame (latest wins) and the
  verdict applies as soon as it is known. The classifier (ViT-base int8, ~73 ms on the M4
  CPU) is slower than a frame, so a live check cannot be inline without halving the
  frame rate; the window an unchecked frame can be visible is one check's latency.
  Whenever a block starts, the caller also resets the temporal stabilizer so an unsafe
  frame cannot linger in its history.

Classifier: AdamCodd/vit-base-nsfw-detector (Apache-2.0, D-27), int8 ONNX, run with
onnxruntime (MIT). Labels: 0 = sfw, 1 = nsfw.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np


class SafetyChecker(Protocol):
    def score(self, image: np.ndarray) -> float:
        """Probability (0..1) that the RGB uint8 ``image`` is unsafe."""
        ...


class FunctionChecker:
    """Wraps a scoring function (tests, synthetic stand-ins, or a custom classifier)."""

    def __init__(self, fn: Callable[[np.ndarray], float]) -> None:
        self.fn = fn
        self.calls = 0

    def score(self, image: np.ndarray) -> float:
        self.calls += 1
        return float(self.fn(image))


def preprocess_vit(image: np.ndarray, size: int = 384) -> np.ndarray:
    """ViTImageProcessor equivalent: resize (no aspect keep), mean = std = 0.5, NCHW."""
    small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    x = small.astype(np.float32) * (2.0 / 255.0) - 1.0
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class OnnxNsfwChecker:
    def __init__(
        self,
        model_path: str | Path,
        size: int = 384,
        unsafe_index: int = 1,
        providers: list[str] | None = None,
        session: Any = None,  # injected in tests
    ) -> None:
        if session is None:
            if not Path(model_path).is_file():
                raise FileNotFoundError(
                    f"NSFW classifier not found: {model_path} "
                    "(run `uv run python tools/fetch_models.py`)"
                )
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            # ORT ignores OMP_NUM_THREADS: by default it uses every core and its threads
            # spin between runs, which pegs the CPU on a booth that also runs vision.
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            avail = ort.get_available_providers()
            # CUDA when onnxruntime-gpu is installed; CoreML is slower than CPU for this
            # graph on the M4 (measured 292 vs 73 ms), so it is not preferred.
            prefs = providers or [
                p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail
            ]
            session = ort.InferenceSession(str(model_path), opts, providers=prefs)
            # CUDA EP falls back to CPU silently (e.g. cuDNN missing on Windows): say which
            used = session.get_providers()[0] if session.get_providers() else "?"
            print(f"avb: safety classifier on {used}", flush=True)
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.size = size
        self.unsafe_index = unsafe_index

    def score(self, image: np.ndarray) -> float:
        logits = np.asarray(
            self.session.run(None, {self.input_name: preprocess_vit(image, self.size)})[0],
            np.float64,
        ).reshape(-1)
        e = np.exp(logits - logits.max())
        return float(e[self.unsafe_index] / e.sum())


@dataclass
class Verdict:
    blocked: bool
    score: float | None  # None: no check finished for this frame (background / every_n)
    new_block: bool  # this frame started a block (caller resets temporal history)


class _Worker:
    """Latest-wins background classification."""

    def __init__(self, checker: SafetyChecker) -> None:
        self.checker = checker
        self._cv = threading.Condition()
        self._pending: tuple[int, np.ndarray] | None = None
        self._results: list[tuple[int, float]] = []
        self._busy = False
        self._stop = False
        self.error: str | None = None
        self._thread = threading.Thread(target=self._run, name="avb-safety", daemon=True)
        self._thread.start()

    def submit(self, seq: int, image: np.ndarray) -> None:
        with self._cv:
            self._pending = (seq, image)
            self._cv.notify_all()

    def take(self) -> list[tuple[int, float]]:
        with self._cv:
            out, self._results = self._results, []
            return out

    def wait_idle(self, timeout: float = 5.0) -> bool:
        with self._cv:
            return self._cv.wait_for(
                lambda: self._pending is None and not self._busy, timeout=timeout
            )

    def _run(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._pending is not None or self._stop)
                if self._stop:
                    return
                seq, img = self._pending  # type: ignore[misc]
                self._pending = None
                self._busy = True
            err = None
            try:
                s = self.checker.score(img)
            except Exception as e:  # noqa: BLE001 - fail closed: an error counts as unsafe
                s, err = 1.0, f"{type(e).__name__}: {e}"
            with self._cv:
                self._results.append((seq, s))
                self.error = err
                self._busy = False
                self._cv.notify_all()

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._thread.join(2)


class SafetyGate:
    def __init__(
        self,
        checker: SafetyChecker,
        threshold: float = 0.6,
        hold_frames: int = 15,
        every_n: int = 1,
        background: bool = False,
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("safety.threshold must be within (0, 1]")
        if every_n < 1 or hold_frames < 0:
            raise ValueError("safety.every_n must be >= 1 and safety.hold_frames >= 0")
        self.checker = checker
        self.threshold = threshold
        self.hold_frames = hold_frames
        self.every_n = every_n
        self._worker = _Worker(checker) if background else None
        self._seq = 0
        self._hold = 0  # frames still blocked
        self.blocked_frames = 0
        self.events = 0  # number of blocks started

    @property
    def background(self) -> bool:
        return self._worker is not None

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Background mode: wait until pending checks have finished (tests)."""
        return True if self._worker is None else self._worker.wait_idle(timeout)

    def _check_inline(self, image: np.ndarray) -> float:
        try:
            return self.checker.score(image)
        except Exception:  # noqa: BLE001 - fail closed
            return 1.0

    def check(self, image: np.ndarray) -> Verdict:
        """Classify (or schedule) the generated ``image``; say whether to show it."""
        seq = self._seq
        self._seq += 1
        score: float | None = None
        if self._worker is None:
            if seq % self.every_n == 0:
                score = self._check_inline(image)
        else:
            results = self._worker.take()
            if results:
                score = max(s for _, s in results)  # any unsafe verdict since last frame
            if seq % self.every_n == 0:
                self._worker.submit(seq, image)
        new_block = False
        if score is not None and score >= self.threshold:
            new_block = self._hold == 0
            self._hold = self.hold_frames + 1
            if new_block:
                self.events += 1
        blocked = self._hold > 0
        if blocked:
            self._hold -= 1
            self.blocked_frames += 1
        return Verdict(blocked, score, new_block)

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()


def create_gate(cfg: Any, generator: str, models_dir: str | Path, sync: bool) -> SafetyGate | None:
    """Build the gate from ``cfg.safety``.

    ``checker = "auto"``: no gate for the passthrough generator (its output is the graded
    camera image, nothing is generated); any real generator requires the classifier and
    fails to start without it (fail closed). ``"none"`` disables the gate explicitly.
    """
    s = cfg
    mode = s.checker
    if mode not in ("auto", "onnx", "none"):
        raise ValueError(f"safety.checker invalid: {mode!r}")
    if mode == "none" or (mode == "auto" and generator == "passthrough"):
        return None
    checker = OnnxNsfwChecker(Path(models_dir) / s.model)
    return SafetyGate(
        checker,
        threshold=s.threshold,
        hold_frames=s.hold_frames,
        every_n=s.every_n,
        background=not sync,
    )
