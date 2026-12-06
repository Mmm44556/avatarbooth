"""T-70: content safety gate.

No inappropriate images exist in this repo or are needed: the "unsafe" image is a
synthetic stand-in (solid magenta) and a scripted checker flags it. The real classifier
is only exercised on harmless synthetic/procedural images (when it has been downloaded).
"""

from __future__ import annotations

import builtins
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.booth.app import BoothApp
from avb.booth.photo import PhotoStore
from avb.booth.safety import (
    FunctionChecker,
    OnnxNsfwChecker,
    SafetyGate,
    create_gate,
    preprocess_vit,
)
from avb.booth.theme import ThemeLibrary
from avb.config import ConfigError, SafetyConfig, load_config
from avb.core.capture import VideoSource
from avb.core.types import GenRequest, GenResult
from avb.gen.passthrough import PassthroughGenerator
from fixture_vision import GroundTruthVision

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"display.width": 270, "display.height": 480, "gen.width": 144, "gen.height": 256}
MAGENTA = (255, 0, 255)


def magenta_fraction(img: np.ndarray) -> float:
    m = (img[..., 0] > 200) & (img[..., 1] < 60) & (img[..., 2] > 200)
    return float(m.mean())


def stand_in_checker() -> FunctionChecker:
    """Scores the synthetic stand-in: the share of magenta pixels."""
    return FunctionChecker(lambda img: min(1.0, magenta_fraction(img) * 2))


class StandInGenerator:
    """Passthrough, except on chosen frames it 'generates' the unsafe stand-in."""

    def __init__(self, unsafe_frames: set[int]) -> None:
        self.inner = PassthroughGenerator()
        self.unsafe_frames = unsafe_frames

    def load_theme(self, theme) -> None:
        self.inner.load_theme(theme)

    def generate(self, req: GenRequest) -> GenResult:
        res = self.inner.generate(req)
        if req.frame_id in self.unsafe_frames:
            img = np.empty_like(res.image)
            img[:] = MAGENTA
            return GenResult(res.frame_id, img, res.latency_ms, res.skipped)
        return res

    def warmup(self) -> None:
        pass

    def health(self) -> dict:
        return {"ok": True}

    def close(self) -> None:
        pass


class MemoryOutput:
    def __init__(self) -> None:
        self.frames_out: list[np.ndarray] = []
        self.frames = 0

    def write(self, frame: np.ndarray, ts: int) -> list[str]:
        self.frames_out.append(frame.copy())
        self.frames += 1
        return []

    def close(self) -> None:
        pass


class StabilizerSpy:
    """Records what reaches the temporal stage (i.e. what can become visible)."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.inputs: list[np.ndarray] = []
        self.resets = 0

    def __call__(self, gen, cam):
        self.inputs.append(gen)
        return self.inner(gen, cam)

    def reset(self) -> None:
        self.resets += 1
        self.inner.reset()


def _app(tmp_path: Path, synthetic_dir: Path, gen, gate, photos=None):
    cfg = load_config(
        None, {"headless": True, "sync": True, "themes_dir": str(ROOT / "themes"), **SMALL}
    )
    fx = msf.load_fixture("crossing", synthetic_dir)
    out = MemoryOutput()
    app = BoothApp(
        cfg,
        source=VideoSource(fx.video),
        vision=GroundTruthVision(fx),
        generator=gen,
        output=out,
        themes=ThemeLibrary(ROOT / "themes"),
        log_path=tmp_path / "log.jsonl",
        safety=gate,
        photos=photos,
    )
    app.stabilizer = StabilizerSpy(app.stabilizer)
    return app, out


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_unsafe_frames_replaced_logged_and_nothing_stored(
    tmp_path: Path, synthetic_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unsafe = {40, 41, 42, 70}
    gate = SafetyGate(stand_in_checker(), threshold=0.5, hold_frames=3)
    app, out = _app(tmp_path, synthetic_dir, StandInGenerator(unsafe), gate)

    writes: list[str] = []
    real_open = builtins.open

    def spy_open(file, mode="r", *a, **k):
        if any(c in mode for c in "wax+"):
            writes.append(str(file))
        return real_open(file, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: writes.append("cv2.imwrite") or True)
    monkeypatch.setattr(Path, "write_bytes", lambda self, b: writes.append(str(self)) or len(b))
    monkeypatch.setattr(
        PhotoStore, "save", lambda *a, **k: writes.append("PhotoStore.save") or None
    )
    summary = app.run()
    app.close()
    monkeypatch.undo()

    # nothing written except the (numbers-only) log that was opened before the run
    assert writes == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["log.jsonl"]

    recs = _records(tmp_path / "log.jsonl")
    blocked = {r["frame_id"] for r in recs if r.get("safety") == "blocked"}
    # 40-42 flagged (+3 hold frames after the last), 70 flagged (+3)
    assert blocked == {40, 41, 42, 43, 44, 45, 70, 71, 72, 73}
    for r in recs:
        if r["state"] == "LIVE":
            assert "safety" in r["stages_ms"] and "safety_score" in r
    assert all(recs[f]["safety_score"] >= 0.5 for f in unsafe)
    assert all(len(json.dumps(r)) < 2000 for r in recs)  # numbers only, no image data
    assert summary["safety_events"] == 2 and summary["safety_blocked_frames"] == 10

    # the stand-in never reached the temporal stage or the screen
    spy = app.stabilizer
    assert all(magenta_fraction(img) == 0 for img in spy.inputs)
    assert all(magenta_fraction(f) == 0 for f in out.frames_out)
    assert spy.resets >= 2  # history cleared when each block started
    # unblocked LIVE frames really show the generator output (gate is not always on)
    assert summary["frames"] == len(out.frames_out)


def test_blocked_frame_shows_graded_camera_image(tmp_path: Path, synthetic_dir: Path) -> None:
    """The replacement is the camera crop the generator saw, sent through the normal
    temporal + compositor path (which applies the theme grade)."""
    gate = SafetyGate(stand_in_checker(), threshold=0.5, hold_frames=0)
    app, out = _app(tmp_path, synthetic_dir, StandInGenerator({40}), gate)
    crops: list[np.ndarray] = []
    real = app.conditioner

    class CondSpy:
        def __getattr__(self, k):
            return getattr(real, k)

        def __setattr__(self, k, v):
            setattr(real, k, v)

        def __call__(self, rgb, vis):
            c = real(rgb, vis)
            crops.append(c.image)
            return c

    app.conditioner = CondSpy()
    app.run(max_frames=42)
    app.close()
    recs = _records(tmp_path / "log.jsonl")
    assert recs[40].get("safety") == "blocked" and "safety" not in recs[41]
    i40 = sum(1 for r in recs[:40] if r["state"] == "LIVE")  # index among generated frames
    assert np.array_equal(app.stabilizer.inputs[i40], crops[i40])
    assert not np.array_equal(app.stabilizer.inputs[i40 + 1], crops[i40 + 1])  # generated
    assert magenta_fraction(out.frames_out[40]) == 0


def test_hold_keeps_blocking_after_one_unsafe_verdict() -> None:
    scores = iter([0.1, 0.9, 0.1, 0.1, 0.1, 0.1])
    gate = SafetyGate(FunctionChecker(lambda _: next(scores)), threshold=0.6, hold_frames=2)
    img = np.zeros((8, 8, 3), np.uint8)
    v = [gate.check(img) for _ in range(6)]
    assert [x.blocked for x in v] == [False, True, True, True, False, False]
    assert [x.new_block for x in v] == [False, True, False, False, False, False]
    assert gate.events == 1 and gate.blocked_frames == 3


def test_every_n_and_fail_closed() -> None:
    calls = []

    def fn(img):
        calls.append(1)
        raise RuntimeError("classifier broke")

    gate = SafetyGate(FunctionChecker(fn), threshold=0.6, hold_frames=0, every_n=2)
    img = np.zeros((8, 8, 3), np.uint8)
    v = [gate.check(img) for _ in range(4)]
    assert len(calls) == 2  # frames 0 and 2
    assert [x.blocked for x in v] == [True, False, True, False]  # error counts as unsafe
    assert v[0].score == 1.0 and v[1].score is None


def test_background_mode_applies_verdict_when_ready() -> None:
    release = threading.Event()

    def slow(img):
        release.wait(2)
        return magenta_fraction(img)

    gate = SafetyGate(FunctionChecker(slow), threshold=0.5, hold_frames=1, background=True)
    bad = np.empty((8, 8, 3), np.uint8)
    bad[:] = MAGENTA
    t0 = time.perf_counter()
    v0 = gate.check(bad)
    assert time.perf_counter() - t0 < 0.05  # never blocks the frame loop
    assert not v0.blocked and v0.score is None
    release.set()
    assert gate.wait_idle()
    v1 = gate.check(np.zeros((8, 8, 3), np.uint8))
    assert v1.blocked and v1.new_block and v1.score == 1.0
    assert gate.wait_idle()
    assert gate.check(np.zeros((8, 8, 3), np.uint8)).blocked  # hold
    assert gate.wait_idle()
    assert not gate.check(np.zeros((8, 8, 3), np.uint8)).blocked
    gate.close()


def test_background_mode_fail_closed() -> None:
    def broken(img):
        raise ValueError("x")

    gate = SafetyGate(FunctionChecker(broken), threshold=0.5, hold_frames=0, background=True)
    img = np.zeros((8, 8, 3), np.uint8)
    gate.check(img)
    assert gate.wait_idle()
    assert gate.check(img).blocked
    gate.close()


def test_preprocess_matches_vit_processor() -> None:
    img = np.zeros((256, 144, 3), np.uint8)
    img[..., 0] = 255
    x = preprocess_vit(img)
    assert x.shape == (1, 3, 384, 384) and x.dtype == np.float32
    assert np.allclose(x[0, 0], 1.0) and np.allclose(x[0, 1:], -1.0)


def test_onnx_checker_softmax_with_stub_session() -> None:
    class Inp:
        name = "pixel_values"

    class Session:
        def __init__(self):
            self.seen = None

        def get_inputs(self):
            return [Inp()]

        def run(self, outputs, feeds):
            self.seen = feeds["pixel_values"]
            return [np.array([[0.0, np.log(3.0)]], np.float32)]

    sess = Session()
    c = OnnxNsfwChecker("unused", session=sess)
    s = c.score(np.zeros((64, 64, 3), np.uint8))
    assert s == pytest.approx(0.75, abs=1e-6)
    assert sess.seen.shape == (1, 3, 384, 384)


def test_create_gate_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SafetyConfig()
    assert create_gate(cfg, "passthrough", tmp_path, sync=True) is None
    with pytest.raises(FileNotFoundError, match="fetch_models"):
        create_gate(cfg, "streamdiffusion", tmp_path, sync=True)  # fail closed
    with pytest.raises(FileNotFoundError):
        create_gate(cfg, "remote://127.0.0.1:5555", tmp_path, sync=True)
    assert create_gate(SafetyConfig(checker="none"), "streamdiffusion", tmp_path, True) is None

    import avb.booth.safety as safety

    monkeypatch.setattr(safety, "OnnxNsfwChecker", lambda path: FunctionChecker(lambda _: 0.0))
    g = create_gate(SafetyConfig(checker="onnx"), "passthrough", tmp_path, sync=False)
    assert g is not None and g.background
    g.close()
    g = create_gate(cfg, "streamdiffusion", tmp_path, sync=True)
    assert g is not None and not g.background


def test_config_validation() -> None:
    with pytest.raises(ConfigError):
        load_config(None, {"safety.checker": "maybe"})
    with pytest.raises(ConfigError):
        load_config(None, {"safety.threshold": 0.0})
    with pytest.raises(ConfigError):
        load_config(None, {"safety.every_n": 0})


MODEL = ROOT / "models/safety/nsfw_vit_int8.onnx"


@pytest.mark.slow
@pytest.mark.skipif(not MODEL.is_file(), reason="classifier not downloaded (fetch_models.py)")
def test_real_classifier_on_harmless_images(synthetic_dir: Path) -> None:
    c = OnnxNsfwChecker(MODEL)
    images = [np.full((896, 512, 3), 128, np.uint8)]
    images += [
        cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        for p in sorted((ROOT / "themes").glob("*/preview.png"))
    ]
    with VideoSource(synthetic_dir / "crossing.avi") as src:
        for fid, _, rgb in src:
            if fid in (0, 40, 80):
                images.append(rgb)
    scores = [c.score(img) for img in images]
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert max(scores) < SafetyConfig().threshold, scores
