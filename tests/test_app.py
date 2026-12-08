"""T-52: headless end-to-end pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.booth.app import BoothApp
from avb.booth.output import FileOutput
from avb.booth.state import State
from avb.booth.theme import ThemeLibrary
from avb.config import load_config
from avb.core.capture import VideoSource
from avb.core.types import GenRequest, GenResult
from avb.gen.base import GenerationError, ThemeParams
from avb.gen.passthrough import PassthroughGenerator
from fixture_vision import GroundTruthVision

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"display.width": 270, "display.height": 480, "gen.width": 144, "gen.height": 256}


class Recorder:
    """Generator wrapper: records themes and requests; can fail on chosen frames."""

    def __init__(self, fail_frames: range = range(0), down_probes: int = 10) -> None:
        self.inner = PassthroughGenerator()
        self.themes: list[ThemeParams] = []
        self.requests: list[int] = []
        self.images: list[np.ndarray] = []
        self.fail_frames = fail_frames
        self.down_probes = down_probes  # health checks until the "restarted" server is up
        self._down = 0

    def load_theme(self, theme: ThemeParams) -> None:
        self.themes.append(theme)
        self.inner.load_theme(theme)

    def generate(self, req: GenRequest) -> GenResult:
        self.requests.append(req.frame_id)
        self.images.append(req.image.copy())
        if req.frame_id in self.fail_frames:
            self._down = self.down_probes
            raise GenerationError("simulated crash")
        return self.inner.generate(req)

    def warmup(self) -> None:
        pass

    def health(self) -> dict:
        if self._down > 0:
            self._down -= 1
            return {"ok": False}
        return {"ok": True}

    def close(self) -> None:
        pass


def _app(
    tmp_path: Path,
    synthetic_dir: Path,
    scenario: str = "crossing",
    gen=None,
    gestures=None,
    sync: bool = True,
    **over,
) -> tuple[BoothApp, Path]:
    cfg = load_config(
        None, {"headless": True, "sync": sync, "themes_dir": str(ROOT / "themes"), **SMALL, **over}
    )
    fx = msf.load_fixture(scenario, synthetic_dir)
    out = FileOutput(tmp_path / "out.mp4", fps=30)
    log = tmp_path / "log.jsonl"
    app = BoothApp(
        cfg,
        source=VideoSource(fx.video, realtime=not sync),
        vision=GroundTruthVision(fx, gestures),
        generator=gen or PassthroughGenerator(),
        output=out,
        themes=ThemeLibrary(ROOT / "themes"),
        log_path=log,
    )
    return app, log


def _records(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()]


@pytest.mark.parametrize("scenario", ["crossing", "enter_exit", "three_people"])
def test_end_to_end_frame_counts_and_log(
    tmp_path: Path, synthetic_dir: Path, scenario: str
) -> None:
    app, log = _app(tmp_path, synthetic_dir, scenario)
    summary = app.run()
    app.close()
    n = msf.load_fixture(scenario, synthetic_dir).meta["frame_count"]
    assert summary["frames"] == n and summary["output_frames"] == n
    with VideoSource(tmp_path / "out.mp4") as src:
        assert sum(1 for _ in src) == n
    recs = _records(log)
    assert [r["frame_id"] for r in recs] == list(range(n))
    for r in recs:
        st = r["stages_ms"]
        assert {"vision", "state", "output", "total"} <= set(st)
        assert all(isinstance(v, float) and v >= 0 for v in st.values())
        if r["state"] == "LIVE":
            assert {"conditioning", "generate", "temporal", "composite"} <= set(st)
    assert any(r["state"] == "LIVE" for r in recs)
    assert "IDLE->LIVE" in summary["state_history"]


def test_people_leaving_returns_to_idle(tmp_path: Path, synthetic_dir: Path) -> None:
    app, log = _app(tmp_path, synthetic_dir, "enter_exit")
    s = app.run()
    app.close()
    meta = msf.load_fixture("enter_exit", synthetic_dir).meta["frames"]
    empty_tail = next(i for i in range(len(meta) - 1, -1, -1) if meta[i]["persons"])
    if len(meta) - 1 - empty_tail > 62:  # >2 s empty at the end
        assert s["state_history"][-1] == "LIVE->IDLE"
    idle = [r for r in _records(log) if r["state"] == "IDLE"]
    assert all("generate" not in r["stages_ms"] for r in idle)  # no generation when idle


def test_photo_flow_captures_in_memory_only(tmp_path: Path, synthetic_dir: Path) -> None:
    from avb.core.gestures import RaiseHand, TakePhoto

    def script(fid, persons):
        if fid == 30:
            return [TakePhoto(persons[0].track_id, fid * 33)]
        if fid == 40:
            return [RaiseHand(persons[0].track_id, fid * 33, "right")]
        return []

    app, log = _app(
        tmp_path, synthetic_dir, "crossing", gestures=script, **{"state.countdown_s": 1.0}
    )
    s = app.run()
    app.close()
    hist = s["state_history"]
    assert hist[:5] == [
        "IDLE->LIVE",
        "LIVE->CONSENT",
        "CONSENT->COUNTDOWN",
        "COUNTDOWN->CAPTURE",
        "CAPTURE->SHARE",
    ]
    assert app.last_capture is not None and app.last_capture.shape == (480, 270, 3)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["log.jsonl", "out.mp4"]
    assert any("capture_photo" in r.get("actions", []) for r in _records(log))


def test_generator_crash_goes_to_maintenance_and_recovers(
    tmp_path: Path, synthetic_dir: Path
) -> None:
    gen = Recorder(fail_frames=range(40, 41))
    app, log = _app(tmp_path, synthetic_dir, "crossing", gen=gen)
    s = app.run()
    app.close()
    assert "LIVE->MAINTENANCE" in s["state_history"]
    assert "MAINTENANCE->IDLE" in s["state_history"]
    recs = _records(log)
    assert recs[40]["gen_error"] == "simulated crash"
    maint = [r for r in recs if r["state"] == "MAINTENANCE"]
    assert maint and all("generate" not in r["stages_ms"] for r in maint)
    assert recs[-1]["state"] == "LIVE"  # people still there after recovery
    assert s["output_frames"] == s["frames"]  # output never stopped


def test_theme_switch_by_key_and_no_double_grading(tmp_path: Path, synthetic_dir: Path) -> None:
    gen = Recorder()
    app, _ = _app(tmp_path, synthetic_dir, "crossing", gen=gen)
    start = app.theme.id
    app.run(max_frames=40)
    assert app.state.state is State.LIVE  # keys only switch themes while LIVE
    app.pending_keys = ["next"]
    app.run(max_frames=45)
    app.close()
    assert app.theme.id == ThemeLibrary(ROOT / "themes").next_id(start)
    assert all(t.tint is None and t.tint_strength == 0 for t in gen.themes)


def test_live_mode_async_generation(tmp_path: Path, synthetic_dir: Path) -> None:
    app, log = _app(
        tmp_path, synthetic_dir, "crossing", sync=False, gen=PassthroughGenerator(delay_ms=50)
    )
    s = app.run()
    app.close()
    n = msf.load_fixture("crossing", synthetic_dir).meta["frame_count"]
    # live mode may drop input frames when behind; the file output keeps the timeline
    assert 0 < s["frames"] <= n and s["output_frames"] == n
    recs = _records(log)
    lagged = [r for r in recs if "gen_frame" in r]
    assert lagged and all(r["gen_frame"] <= r["frame_id"] for r in lagged)


@pytest.mark.slow
def test_cli_headless_with_real_vision(tmp_path: Path, synthetic_dir: Path) -> None:
    from avb.cli import main

    out, log = tmp_path / "cli.mp4", tmp_path / "cli.jsonl"
    rc = main(
        [
            "--source",
            str(synthetic_dir / "approach.avi"),
            "--generator",
            "passthrough",
            "--output",
            f"file:{out}",
            "--headless",
            "--sync",
            "--log",
            str(log),
        ]
    )
    assert rc == 0
    n = msf.load_fixture("approach", synthetic_dir).meta["frame_count"]
    assert len(_records(log)) == n
    with VideoSource(out) as src:
        assert sum(1 for _ in src) == n


@pytest.mark.slow
@pytest.mark.skipif(
    not list((ROOT / "fixtures/real").glob("*.mp4")),
    reason="[HUMAN] no real fixtures in fixtures/real/ (T-14)",
)
def test_cli_headless_on_real_fixtures(tmp_path: Path) -> None:
    from avb.cli import main

    for video in sorted((ROOT / "fixtures/real").glob("*.mp4")):
        log = tmp_path / f"{video.stem}.jsonl"
        rc = main(
            [
                "--source",
                str(video),
                "--output",
                f"file:{tmp_path / video.name}",
                "--headless",
                "--sync",
                "--log",
                str(log),
            ]
        )
        assert rc == 0
        with VideoSource(video) as a, VideoSource(tmp_path / video.name) as b:
            assert sum(1 for _ in a) == sum(1 for _ in b) == len(_records(log))


@pytest.mark.slow
def test_passthrough_pipeline_reaches_30fps(synthetic_dir: Path, tmp_path: Path) -> None:
    import bench

    r = bench.bench_e2e(synthetic_dir / "crossing.avi", tmp_path)
    assert r["fps"] >= 30, r


def test_latency_is_logged_from_capture_to_output(tmp_path: Path, synthetic_dir: Path) -> None:
    app, log = _app(tmp_path, synthetic_dir, "crossing")
    app.run()
    app.close()
    live = [r for r in _records(log) if r["state"] == "LIVE"]
    assert live and all("latency_ms" in r for r in live)
    # sync: capture -> output covers vision and everything after it for the same frame
    assert all(r["latency_ms"] >= r["stages_ms"]["vision"] for r in live)
    assert all("latency_ms" not in r for r in _records(log) if r["state"] == "IDLE")


def test_null_output_counts_frames() -> None:
    import numpy as np

    from avb.booth.output import NullOutput, open_output

    out = open_output("null")
    assert isinstance(out, NullOutput)
    assert out.write(np.zeros((4, 4, 3), np.uint8), 0) == [] and out.frames == 1


def test_mask_and_background_come_from_the_generated_frame(
    tmp_path: Path, synthetic_dir: Path
) -> None:
    """A video generator returns decodes of older camera frames (V2): compose with that
    frame's mask / camera image, or the cutout lags the generated person."""

    class Lagging:
        def __init__(self) -> None:
            self.inner = PassthroughGenerator()
            self.seen: list[int] = []
            self.returned: list[int] = []

        def load_theme(self, theme: ThemeParams) -> None:
            self.inner.load_theme(theme)

        def generate(self, req: GenRequest) -> GenResult:
            self.seen.append(req.frame_id)
            src = self.seen[-4] if len(self.seen) >= 4 else req.frame_id
            self.returned.append(src)
            res = self.inner.generate(req)
            return GenResult(src, res.image, res.latency_ms, False)

        def warmup(self) -> None:
            pass

        def health(self) -> dict:
            return {"ok": True}

        def close(self) -> None:
            pass

    gen = Lagging()
    app, _log = _app(tmp_path, synthetic_dir, gen=gen, **{"cutout.clean_plate": False})
    conds: dict[int, object] = {}
    used: list[tuple[object, object]] = []
    real_compose = app.compositor.compose

    class CondSpy:
        def __init__(self, inner) -> None:
            self.inner = inner

        def __getattr__(self, name: str):
            return getattr(self.inner, name)

        def __call__(self, rgb, vis):
            c = self.inner(rgb, vis)
            conds[vis.frame_id] = c
            return c

    cond_spy = CondSpy(app.conditioner)

    def compose_spy(gen, mask, camera=None):
        used.append((mask, camera))
        return real_compose(gen, mask, camera=camera)

    app.conditioner = cond_spy  # type: ignore[assignment]
    app.compositor.compose = compose_spy  # type: ignore[method-assign]
    app.run(max_frames=40)
    app.close()
    masks = {id(c.mask): fid for fid, c in conds.items()}  # type: ignore[attr-defined]
    cams = {id(c.image): fid for fid, c in conds.items()}  # type: ignore[attr-defined]
    assert len(used) == len(gen.returned) and gen.returned != gen.seen
    assert [masks[id(m)] for m, _c in used] == gen.returned
    assert [cams[id(c)] for _m, c in used] == gen.returned


def test_cutout_uses_generated_outline_on_the_live_camera(
    tmp_path: Path, synthetic_dir: Path
) -> None:
    """The mask follows the person the model drew. The background is that frame's camera
    image, so the scene keeps moving instead of freezing on an empty-scene snapshot."""

    class GenSeg:
        def __init__(self) -> None:
            self.calls = 0

        def segment(self, rgb, ts):
            self.calls += 1
            m = np.zeros(rgb.shape[:2], np.float32)
            m[10:20, 10:20] = 1.0
            return m, None

        def close(self) -> None:
            pass

    app, _log = _app(tmp_path, synthetic_dir, "enter_exit", **{"conditioning.follow_people": "off"})
    assert app.theme is not None
    app.theme.mode = "person_on_camera"  # demo themes are full_frame; this checks the cutout
    app.compositor.set_theme(app.theme)
    seg = GenSeg()
    app.gen_segmenter = seg
    used: list[tuple[np.ndarray, np.ndarray]] = []
    conds: list = []
    real = app.compositor.compose
    real_cond = app.conditioner

    class CondSpy:
        def __getattr__(self, name: str):
            return getattr(real_cond, name)

        def __call__(self, rgb, vis):
            c = real_cond(rgb, vis)
            conds.append(c)
            return c

    def spy(gen, mask, camera=None):
        used.append((mask, camera))
        return real(gen, mask, camera=camera)

    app.conditioner = CondSpy()  # type: ignore[assignment]
    app.compositor.compose = spy  # type: ignore[method-assign]
    app.run()
    app.close()
    assert app.theme is not None and app.theme.mode == "person_on_camera"
    assert app._clean_plate is None
    assert used and seg.calls == len(used) and len(conds) == len(used)
    assert all(m[15, 15] == 1.0 and m[0, 0] == 0.0 for m, _c in used)  # generated outline
    assert [id(c) for _m, c in used] == [id(cond.image) for cond in conds]
    assert len({c.tobytes() for _m, c in used}) > 1  # the lens frame changes as people move


# ------------------------------------------------------------- T-86 new visitor / pending


class StreamGen(PassthroughGenerator):
    """A video-like generator: nothing for the first ``warm`` frames after each reset."""

    def __init__(self, warm: int = 3) -> None:
        super().__init__()
        self.warm, self.left, self.resets = warm, warm, 0

    def reset_stream(self) -> None:
        self.resets += 1
        self.left = self.warm

    def generate(self, req: GenRequest) -> GenResult:
        if self.left > 0:
            self.left -= 1
            return GenResult(req.frame_id, req.image, 0.0, pending=True)
        return super().generate(req)


def test_pending_result_keeps_previous_output(tmp_path: Path, synthetic_dir: Path) -> None:
    gen = StreamGen(warm=3)
    app, log = _app(tmp_path, synthetic_dir, "enter_exit", gen=gen)
    app.run()
    app.close()
    recs = _records(log)
    pending = [r for r in recs if r.get("gen_pending")]
    assert len(pending) == 3
    # nothing generated is on screen for those frames: no capture->output latency for them
    assert all("latency_ms" not in r for r in pending)
    assert any("latency_ms" in r for r in recs if r["state"] == "LIVE")


def test_entering_idle_resets_the_generator_stream(tmp_path: Path, synthetic_dir: Path) -> None:
    gen = StreamGen(warm=2)
    app, log = _app(tmp_path, synthetic_dir, "enter_exit", gen=gen, **{"state.live_to_idle_s": 0.1})
    app.run()
    app.close()
    recs = _records(log)
    to_idle = [r for r in recs if any(t.endswith(":zone empty") for t in r.get("transitions", []))]
    assert to_idle and gen.resets == len(to_idle)
    assert all(r.get("gen_reset") for r in to_idle)


def test_gen_worker_clear_forgets_the_last_result() -> None:
    from avb.booth.app import GenWorker

    w = GenWorker(PassthroughGenerator())
    try:
        img = np.zeros((8, 8, 3), np.uint8)
        w.submit(GenRequest(0, 0, img, {}, "t", 0), None)
        for _ in range(200):
            if w.latest() is not None:
                break
            import time

            time.sleep(0.005)
        assert w.latest() is not None
        w.clear()
        assert w.latest() is None
    finally:
        w.close()


@pytest.mark.parametrize(("spec", "warmups"), [("passthrough", 1), ("remote://x:5555", 0)])
def test_booth_warms_up_only_local_generators(
    monkeypatch, synthetic_dir: Path, spec: str, warmups: int
) -> None:
    """T-88: avb-server warms up before binding; the booth does not warm it up again."""

    class Counting(PassthroughGenerator):
        warmups = 0

        def warmup(self) -> None:
            Counting.warmups += 1

    monkeypatch.setattr("avb.gen.factory.create_generator", lambda *_a, **_k: Counting())
    monkeypatch.setattr("avb.core.vision.Vision.from_config", lambda *_a, **_k: object())
    cfg = load_config(
        None,
        {
            "headless": True,
            "sync": True,
            "output": "null",
            "generator": spec,
            "safety.checker": "none",
            "themes_dir": str(ROOT / "themes"),
            **SMALL,
        },
    )
    fx = msf.load_fixture("enter_exit", synthetic_dir)
    app = BoothApp.from_config(cfg, source=VideoSource(fx.video, realtime=False))
    try:
        assert Counting.warmups == warmups
    finally:
        app.close()


def test_same_decode_is_composed_once(tmp_path: Path, synthetic_dir: Path) -> None:
    """T-89: a generator slower than the camera returns one decode for several ticks; it is
    checked, segmented and composed once, and the screen still shows it every tick."""

    class Repeating(PassthroughGenerator):
        """Like V2: each decode is returned for 3 consecutive camera frames."""

        last: tuple[int, np.ndarray] | None = None

        def generate(self, req: GenRequest) -> GenResult:
            src = req.frame_id - req.frame_id % 3
            if self.last is None or self.last[0] != src:
                self.last = (src, super().generate(req).image)
            return GenResult(src, self.last[1].copy(), 0.0)  # remote: a new array each time

    from avb.booth.safety import FunctionChecker, SafetyGate

    checked: list[int] = []
    gate = SafetyGate(FunctionChecker(lambda _img: checked.append(1) or 0.0), threshold=0.5)
    app, log = _app(tmp_path, synthetic_dir, "enter_exit", gen=Repeating())
    app.safety = gate
    composed: list[int] = []
    real = app.compositor.compose
    app.compositor.compose = lambda *a, **k: composed.append(1) or real(*a, **k)
    app.run()
    app.close()
    live = [r for r in _records(log) if r["state"] == "LIVE" and "gen_error" not in r]
    reused = [r for r in live if r.get("gen_reused")]
    assert reused and len(composed) + len(reused) == len(live)
    assert len(checked) == len(composed)  # one safety check per unique decode
    assert app.finish_reused == len(reused)


def test_booth_pauses_segmentation_only_when_idle_and_empty(
    tmp_path: Path, synthetic_dir: Path
) -> None:
    """T-91: no segmentation in an empty IDLE scene; on as soon as someone is confirmed."""
    app, log = _app(tmp_path, synthetic_dir, "enter_exit")
    seen: list[tuple[str, int, bool]] = []

    class Spy:
        def __init__(self, inner) -> None:
            self.inner = inner
            self.segment_enabled = True

        def process(self, fid, ts, rgb):
            r = self.inner.process(fid, ts, rgb)
            seen.append((app.state.state.value, len(r.persons), self.segment_enabled))
            return r

    app.vision = Spy(app.vision)
    app.run()
    app.close()
    assert any(not on for _s, _n, on in seen)  # paused at the start (empty IDLE)
    # set after the state update of the previous frame: LIVE frames are always segmented
    assert all(
        on for i, (s, _n, on) in enumerate(seen) if s == "LIVE" and i and seen[i - 1][0] == "LIVE"
    )


def test_close_survives_a_failing_close(tmp_path: Path, synthetic_dir: Path) -> None:
    """T-96: one close raising does not leave the rest open."""

    class Bad(PassthroughGenerator):
        def close(self) -> None:
            raise RuntimeError("driver hung")

    app, _log = _app(tmp_path, synthetic_dir, "enter_exit", gen=Bad())
    closed: list[str] = []
    app.output.close = lambda: closed.append("output")  # type: ignore[method-assign]
    app.vision.close = lambda: closed.append("vision")  # type: ignore[attr-defined]
    app.close()
    assert closed == ["output", "vision"]


def test_failed_build_closes_what_was_opened(monkeypatch, synthetic_dir: Path) -> None:
    """T-96: from_config failing half-way closes the generator and vision it opened."""
    closed: list[str] = []

    class Gen(PassthroughGenerator):
        def close(self) -> None:
            closed.append("generator")

    class Vis:
        def close(self) -> None:
            closed.append("vision")

    def no_output(*_a, **_k):
        raise RuntimeError("no display")

    monkeypatch.setattr("avb.gen.factory.create_generator", lambda *_a, **_k: Gen())
    monkeypatch.setattr("avb.core.vision.Vision.from_config", lambda *_a, **_k: Vis())
    monkeypatch.setattr("avb.booth.output.open_output", no_output)
    cfg = load_config(
        None,
        {
            "headless": True,
            "sync": True,
            "safety.checker": "none",
            "themes_dir": str(ROOT / "themes"),
            **SMALL,
        },
    )
    fx = msf.load_fixture("enter_exit", synthetic_dir)
    with pytest.raises(RuntimeError, match="no display"):
        BoothApp.from_config(cfg, source=VideoSource(fx.video, realtime=False))
    assert sorted(closed) == ["generator", "vision"]


def test_cond_miss_is_logged_and_history_depends_on_path(
    tmp_path: Path, synthetic_dir: Path
) -> None:
    """T-100: a result for a frame no longer kept is logged; frame generators keep few."""

    class Old(PassthroughGenerator):
        def generate(self, req: GenRequest) -> GenResult:
            res = super().generate(req)
            return GenResult(req.frame_id - 30, res.image, 0.0)  # far older than kept

    app, log = _app(tmp_path, synthetic_dir, "enter_exit", gen=Old())
    assert app._cond_history == 4  # passthrough: not the V2 restyle path
    app.run()
    app.close()
    live = [r for r in _records(log) if r["state"] == "LIVE"]
    assert live and all(r.get("cond_miss") for r in live)
    assert app.cond_misses == len(live) and len(app._conds) <= 4


def test_clean_plate_waits_for_a_really_empty_scene(tmp_path: Path, synthetic_dir: Path) -> None:
    """T-101: no plate while any pose is seen (unconfirmed / outside the zone), and only
    after cutout.plate_empty_frames empty frames."""
    import dataclasses

    app, _log = _app(
        tmp_path,
        synthetic_dir,
        "enter_exit",
        **{
            "conditioning.follow_people": "off",
            "cutout.clean_plate": True,
            "cutout.plate_empty_frames": 3,
        },
    )
    rgb = np.zeros((32, 32, 3), np.uint8)
    empty = app.vision.process(0, 0, rgb)
    empty = dataclasses.replace(empty, persons=[], detections=0)
    seen = dataclasses.replace(empty, detections=1)  # a half-entered, unconfirmed person
    for _ in range(10):
        app._maybe_capture_plate(rgb, seen)
    assert app._clean_plate is None
    for _ in range(2):
        app._maybe_capture_plate(rgb, empty)
    assert app._clean_plate is None  # not empty long enough
    app._maybe_capture_plate(rgb, empty)
    assert app._clean_plate is not None
    app.close()
