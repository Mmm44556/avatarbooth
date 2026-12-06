"""T-81: stability (OOM degradation, hang watchdog, camera reconnect, server
supervisor, crash recovery, memory watch)."""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.booth.app import BoothApp
from avb.booth.theme import ThemeLibrary
from avb.config import load_config
from avb.core.capture import CaptureError, ReconnectingSource
from avb.core.types import GenRequest, GenResult
from avb.gen.base import ControlNetSpec, GenerationError, GenerationOOM, ThemeParams, is_oom
from avb.gen.degrade import DegradingGenerator, degrade
from avb.gen.passthrough import PassthroughGenerator
from fixture_vision import GroundTruthVision

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"display.width": 270, "display.height": 480, "gen.width": 144, "gen.height": 256}
THEME = ThemeParams(
    "t",
    steps=3,
    controlnets=(ControlNetSpec("pose"), ControlNetSpec("canny"), ControlNetSpec("depth")),
)


def _req(i: int = 0) -> GenRequest:
    return GenRequest(i, i, np.zeros((16, 16, 3), np.uint8), {}, "t", 0)


# --------------------------------------------------------------------- OOM


def test_is_oom() -> None:
    class OutOfMemoryError(RuntimeError):  # torch.cuda.OutOfMemoryError lookalike
        pass

    assert is_oom(GenerationOOM("x")) and is_oom(OutOfMemoryError("x"))
    assert is_oom(GenerationError("server error: CUDA out of memory. Tried to allocate"))
    assert not is_oom(GenerationError("timeout"))


def test_degrade_levels() -> None:
    assert degrade(THEME, 0) is THEME
    l1, l2, l3 = (degrade(THEME, n) for n in (1, 2, 3))
    assert [c.kind for c in l1.controlnets] == ["pose"] and l1.steps == 3
    assert [c.kind for c in l2.controlnets] == ["pose"] and l2.steps == 1
    assert l3.controlnets == () and l3.steps == 1


class OOMUntil:
    """Fake backend: out of memory until the loaded theme is light enough."""

    def __init__(self, ok_when) -> None:
        self.ok_when = ok_when
        self.theme: ThemeParams | None = None
        self.loads: list[tuple[str, ThemeParams]] = []

    def load_theme(self, theme: ThemeParams) -> None:
        self.theme = theme
        self.loads.append(("normal", theme))

    def load_theme_low_memory(self, theme: ThemeParams) -> None:
        self.theme = theme
        self.loads.append(("low_memory", theme))

    def generate(self, req: GenRequest) -> GenResult:
        assert self.theme is not None
        if not self.ok_when(self.theme):
            raise GenerationOOM("CUDA out of memory")
        return GenResult(req.frame_id, req.image, 1.0)

    def warmup(self) -> None:
        pass

    def health(self) -> dict:
        return {"ok": True}

    def close(self) -> None:
        pass


def test_oom_steps_down_until_it_fits_and_retries_the_frame() -> None:
    inner = OOMUntil(lambda t: t.steps == 1)
    g = DegradingGenerator(inner)
    g.load_theme(THEME)
    res = g.generate(_req(7))  # level 1 still OOM, level 2 fits
    assert res.frame_id == 7 and g.level == 2 and g.ooms == 2
    assert [k for k, _ in inner.loads] == ["normal", "low_memory", "low_memory"]
    assert g.health()["degrade"]["level"] == 2
    # a later theme switch keeps the degraded level
    g.load_theme(ThemeParams("u", steps=4, controlnets=THEME.controlnets))
    assert inner.theme.steps == 1 and [c.kind for c in inner.theme.controlnets] == ["pose"]


def test_oom_at_lowest_level_is_a_generator_error() -> None:
    g = DegradingGenerator(OOMUntil(lambda t: False))
    g.load_theme(THEME)
    with pytest.raises(GenerationError, match="lowest quality level"):
        g.generate(_req())
    assert g.level == 3


def test_non_oom_errors_pass_through() -> None:
    class Broken(OOMUntil):
        def generate(self, req):
            raise GenerationError("other failure")

    g = DegradingGenerator(Broken(lambda t: True))
    g.load_theme(THEME)
    with pytest.raises(GenerationError, match="other failure"):
        g.generate(_req())
    assert g.level == 0


def test_streamdiffusion_low_memory_reload_frees_before_building() -> None:
    import avb.gen.streamdiffusion_backend as sdb
    from test_streamdiffusion_backend import FakeWrapper

    FakeWrapper.instances.clear()
    events: list[str] = []
    orig_release = sdb._release

    def release(w):
        events.append(f"release {FakeWrapper.instances.index(w)}")
        orig_release(w)

    def factory(**kw):
        events.append(f"build {len(FakeWrapper.instances)}")
        return FakeWrapper(**kw)

    sdb._release = release
    try:
        gen = sdb.StreamDiffusionGenerator(
            sdb.SDBackendConfig(model_id="m", controlnet_models=(("pose", "p"), ("canny", "c"))),
            THEME_SD := ThemeParams(
                "t", controlnets=(ControlNetSpec("pose"), ControlNetSpec("canny"))
            ),
            wrapper_factory=factory,
            require_cuda=False,
        )
        gen.load_theme_low_memory(degrade(THEME_SD, 1))  # fewer ControlNets: rebuild
        assert events == ["build 0", "release 0", "build 1"]
        assert gen.health()["controlnets"] == ["pose"]
        events.clear()
        gen.load_theme_low_memory(degrade(THEME_SD, 2))  # steps only: hot update
        assert events == [] and len(FakeWrapper.instances) == 2
    finally:
        sdb._release = orig_release


# ---------------------------------------------------------------- app helpers


class LoopedVision:
    """Ground-truth vision for a fixture looped by LoopSource (frame ids keep growing)."""

    def __init__(self, fx) -> None:
        self.inner = GroundTruthVision(fx)
        self.n = fx.meta["frame_count"]

    def process(self, fid, ts, rgb):
        v = self.inner.process(fid % self.n, ts, rgb)
        v.frame_id, v.timestamp_ms = fid, ts
        return v

    def close(self) -> None:
        pass


def _live_app(tmp_path, synthetic_dir, gen, source=None, frames=150, **over):
    import bench

    cfg = load_config(
        None,
        {
            "headless": True,
            "sync": False,
            "output": "null",
            "themes_dir": str(ROOT / "themes"),
            **SMALL,
            **over,
        },
    )
    fx = msf.load_fixture("crossing", synthetic_dir)
    from avb.booth.output import NullOutput

    app = BoothApp(
        cfg,
        source=source or bench.LoopSource(fx.video, frames, 30.0, (640, 360)),
        vision=LoopedVision(fx),
        generator=gen,
        output=NullOutput(),
        themes=ThemeLibrary(ROOT / "themes"),
        log_path=tmp_path / "log.jsonl",
    )
    return app


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


# ------------------------------------------------------------------ watchdog


class Hangs(PassthroughGenerator):
    def __init__(self, at: int, seconds: float) -> None:
        super().__init__()
        self.at, self.seconds = at, seconds

    def generate(self, req):
        if req.frame_id == self.at:
            time.sleep(self.seconds)
        return super().generate(req)


def test_hung_generator_goes_to_maintenance_and_recovers(
    tmp_path: Path, synthetic_dir: Path
) -> None:
    app = _live_app(tmp_path, synthetic_dir, Hangs(at=40, seconds=1.5), **{"gen.watchdog_s": 0.5})
    s = app.run()
    app.close()
    assert "LIVE->MAINTENANCE" in s["state_history"]
    assert "MAINTENANCE->IDLE" in s["state_history"]
    recs = [r for r in _records(tmp_path / "log.jsonl") if "frame_id" in r]
    assert any("stalled" in str(r.get("gen_error", "")) for r in recs)
    assert s["output_frames"] == s["frames"]  # the screen kept updating during the hang


# ------------------------------------------------------------ camera reconnect


class FakeCam:
    """Delivers ``n`` frames, then fails (unplugged)."""

    opened = 0

    def __init__(self, n: int) -> None:
        FakeCam.opened += 1
        self.n, self.i = n, 0

    def read(self):
        if self.i >= self.n:
            raise CaptureError("camera 0 stopped delivering frames (disconnected?)")
        self.i += 1
        return self.i - 1, 0, np.full((4, 4, 3), self.i, np.uint8)

    def close(self) -> None:
        pass


def test_reconnecting_source_survives_unplug() -> None:
    FakeCam.opened = 0
    attempts = []

    def open_fn():
        attempts.append(1)
        if 2 <= len(attempts) <= 4:  # unplugged for three retries
            raise CaptureError("cannot open camera 0")
        return FakeCam(3)

    sleeps: list[float] = []
    src = ReconnectingSource(open_fn, retry_s=0.25, sleep=sleeps.append)
    got = [src.read() for _ in range(6)]
    assert [f[0] for f in got] == list(range(6))  # ids continue across the reconnect
    assert all(
        np.array_equal(t[2], np.full((4, 4, 3), v, np.uint8))
        for t, v in zip(got, [1, 2, 3, 1, 2, 3], strict=True)
    )
    assert src.disconnects == 1 and src.reconnects == 1 and sleeps == [0.25] * 3
    ts = [f[1] for f in got]
    assert ts == sorted(ts)
    src.close()


def test_reconnecting_source_interrupt_unblocks_read() -> None:
    def open_fn():
        if open_fn.first:
            open_fn.first = False
            return FakeCam(0)
        raise CaptureError("gone")

    open_fn.first = True
    src = ReconnectingSource(open_fn, retry_s=0.05)
    out: list = []
    t = threading.Thread(target=lambda: out.append(src.read()))
    t.start()
    time.sleep(0.2)
    assert t.is_alive()  # blocked, retrying
    src.interrupt()
    t.join(1)
    assert not t.is_alive() and out == [None]


def test_bad_camera_index_fails_fast() -> None:
    def open_fn():
        raise CaptureError("cannot open camera 9")

    with pytest.raises(CaptureError):
        ReconnectingSource(open_fn)


class PausingSource:
    """Frames at 30 fps with a gap (camera away) in the middle."""

    def __init__(self, video: Path, frames: int, gap_at: int, gap_s: float) -> None:
        import bench

        self.inner = bench.LoopSource(video, frames, 30.0, (640, 360))
        self.gap_at, self.gap_s = gap_at, gap_s
        self.stop = threading.Event()

    def __iter__(self):
        for fid, ts, rgb in self.inner:
            if fid == self.gap_at and self.stop.wait(self.gap_s):
                return
            yield fid, ts, rgb

    def interrupt(self) -> None:
        self.stop.set()

    def close(self) -> None:
        pass


def test_output_stays_alive_while_camera_is_away(tmp_path: Path, synthetic_dir: Path) -> None:
    src = PausingSource(synthetic_dir / "crossing.avi", 90, gap_at=45, gap_s=1.6)
    app = _live_app(tmp_path, synthetic_dir, PassthroughGenerator(), source=src)
    s = app.run()
    app.close()
    recs = _records(tmp_path / "log.jsonl")
    stalls = [r for r in recs if r.get("event") == "camera_stall"]
    assert len(stalls) >= 2  # ~3 ticks in 1.6 s
    assert s["output_frames"] == s["frames"] + len(stalls)
    after = next(r for r in recs if r.get("frame_id") == 45)
    assert after["camera_stall_s"] >= 0.9


def test_quit_while_camera_is_away_does_not_hang(tmp_path: Path, synthetic_dir: Path) -> None:
    src = PausingSource(synthetic_dir / "crossing.avi", 90, gap_at=10, gap_s=30)

    class QuitOutput:
        frames = 0

        def write(self, frame, ts):
            self.frames += 1
            return ["quit"] if self.frames > 12 else []

        def close(self):
            pass

    app = _live_app(tmp_path, synthetic_dir, PassthroughGenerator(), source=src)
    app.output = QuitOutput()
    t0 = time.monotonic()
    app.run()
    app.close()
    assert time.monotonic() - t0 < 5


# ------------------------------------------------------------------ memory


def test_rss_is_sampled(tmp_path: Path, synthetic_dir: Path) -> None:
    app = _live_app(tmp_path, synthetic_dir, PassthroughGenerator(), frames=70)
    s = app.run()
    app.close()
    recs = [r for r in _records(tmp_path / "log.jsonl") if "rss_mb" in r]
    assert [r["frame_id"] for r in recs][:3] == [0, 30, 60]
    assert s["rss_mb"]["first"] > 10 and s["rss_mb"]["peak"] >= s["rss_mb"]["last"]
    assert all(r["mem_mb"] > 10 for r in recs)
    assert s["mem_mb"]["first"] > 10 and s["mem_mb"]["peak"] >= s["mem_mb"]["last"]


def test_mem_metric_ignores_freed_pages() -> None:
    """mem_mb must track memory really held: allocating 256 MB raises it, freeing lowers
    it again (RSS on macOS may stay high: freed pages are only marked reusable). Runs in a
    fresh interpreter: earlier tests leave freed pages the allocation would reuse."""
    import subprocess

    code = (
        "import numpy as np\n"
        "from avb.booth.app import mem_mb\n"
        "base = mem_mb()\n"
        "blocks = [np.ones(64 * 2**20, np.uint8) for _ in range(4)]\n"
        "held = mem_mb()\n"
        "del blocks\n"
        "print(base, held, mem_mb())\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60
    )
    base, held, freed = map(float, out.stdout.split())
    assert held - base > 200
    assert freed - base < 50


def test_soak_growth_math() -> None:
    import soak

    flat = [100.0] * 5 + [200.0 + (i % 3) for i in range(40)]
    g = soak.growth(flat, warmup=5)
    assert g["baseline_mb"] == pytest.approx(201.0, abs=0.5) and abs(g["growth_pct"]) < 1
    leak = [200.0 + i for i in range(40)]
    assert soak.growth(leak, warmup=0)["growth_pct"] > 10
    assert soak.growth([1.0] * 10, warmup=5)["growth_pct"] is None


@pytest.mark.slow
def test_soak_tool_runs(tmp_path: Path, synthetic_dir: Path) -> None:
    import soak

    r = soak.soak(0.25, warmup_s=1, theme_every_s=2, camera=(640, 360), out_dir=tmp_path)
    assert r["theme_switches"] >= 3 and r["rss_samples_mb"] and r["mem_samples_mb"]
    g = r["mem"]["growth_pct"]
    assert r["meets_5pct"] == (g is not None and g < 5.0)
    assert json.loads((tmp_path / "soak.json").read_text())["frames"] == r["frames"]


# ------------------------------------------------------------------ supervisor


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _supervisor(**kw):
    from avb.gen.supervisor import Supervisor

    port = _free_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    sup = Supervisor(
        [sys.executable, "-m", "avb.server_cli", "--bind", endpoint],
        endpoint,
        check_s=0.2,
        health_timeout_ms=300,
        env=env,
        log=lambda m: None,
        **kw,
    )
    return sup, endpoint


def test_supervisor_rejects_wildcard_port() -> None:
    from avb.gen.supervisor import Supervisor

    with pytest.raises(ValueError, match="fixed port"):
        Supervisor(["x"], "tcp://127.0.0.1:*")


@pytest.mark.slow
def test_supervisor_restarts_crashed_server() -> None:
    from avb.gen.remote import RemoteGenerator

    sup, endpoint = _supervisor(backoff_s=(0.1, 1.0))
    sup.start()
    try:
        assert sup.wait_ready(30)
        pid = sup.proc.pid
        os.kill(pid, signal.SIGKILL)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and (sup.proc.pid == pid or not sup.wait_ready(0.1)):
            time.sleep(0.05)
        assert sup.proc.pid != pid and sup.restarts == 1
        client = RemoteGenerator(endpoint, timeout_ms=2000)
        assert client.health()["ok"]
        client.close()
        assert any("exited" in what for _, what in sup.events)
    finally:
        sup.stop()
    assert sup.proc.poll() is not None  # child stopped with the supervisor


@pytest.mark.slow
@pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs SIGSTOP to simulate a hang")
def test_supervisor_kills_and_restarts_hung_server() -> None:
    sup, _ = _supervisor(hang_s=1.0, backoff_s=(0.1, 1.0))
    sup.start()
    try:
        assert sup.wait_ready(30)
        pid = sup.proc.pid
        os.kill(pid, signal.SIGSTOP)  # frozen: alive but never answers
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and (sup.proc.pid == pid or not sup.wait_ready(0.1)):
            time.sleep(0.05)
        assert sup.proc.pid != pid
        assert any("unresponsive" in what for _, what in sup.events)
    finally:
        sup.stop()


@pytest.mark.slow
def test_booth_recovers_to_idle_within_10s_after_server_crash(
    tmp_path: Path, synthetic_dir: Path
) -> None:
    """Acceptance: simulated generator-process crash -> IDLE again within 10 s."""
    from avb.gen.remote import RemoteGenerator

    # restart after 1.5 s: longer than the client timeout (500 ms), so the crash is seen.
    # (A restart faster than the timeout is hidden entirely: ZeroMQ reconnects and the
    # queued request succeeds; the screen only pauses.) Real servers take far longer.
    sup, endpoint = _supervisor(backoff_s=(1.5, 3.0))
    sup.start()
    try:
        assert sup.wait_ready(30)
        gen = RemoteGenerator(endpoint, timeout_ms=500)
        app = _live_app(tmp_path, synthetic_dir, gen, frames=30 * 16)
        killed: list[int] = []  # source timestamp (ms) of the frame at the crash
        inner_out = app.output

        class CrashWhileLive:
            """Kills the server once the booth has been LIVE for a while (a crash while
            idle and back before the next idle probe is, correctly, never noticed)."""

            frames = 0

            def write(self, frame, ts):
                self.frames += 1
                if not killed and app.state.state.value == "LIVE" and self.frames > 60:
                    killed.append(ts)
                    os.kill(sup.proc.pid, signal.SIGKILL)
                return inner_out.write(frame, ts)

            def close(self):
                pass

        app.output = CrashWhileLive()
        s = app.run()
        app.close()
    finally:
        sup.stop()
    hist = app.state.history
    assert killed, "the crash was not triggered"
    kill_ms = killed[0]
    maint = next(t for t in hist if t.dst.value == "MAINTENANCE")
    back = next(t for t in hist if t.src.value == "MAINTENANCE" and t.dst.value == "IDLE")
    assert maint.timestamp_ms >= kill_ms - 100
    assert back.timestamp_ms - kill_ms < 10_000, (kill_ms, back.timestamp_ms)
    assert s["state_history"][-1] in ("IDLE->LIVE", "MAINTENANCE->IDLE")
