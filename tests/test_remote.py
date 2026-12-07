"""T-21: generation server + RemoteGenerator (ZeroMQ; raw / jpeg / shm)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np
import pytest

from avb.core.types import GenRequest, GenResult
from avb.gen import protocol as P
from avb.gen.base import ControlNetSpec, GenerationError, LoraSpec, ThemeParams
from avb.gen.factory import create_generator
from avb.gen.passthrough import PassthroughGenerator
from avb.gen.remote import RemoteGenerator
from avb.gen.server import GenServer

ROOT = Path(__file__).resolve().parents[1]


def _img(h: int = 96, w: int = 128, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), np.uint8)


def _smooth(h: int = 128, w: int = 128) -> np.ndarray:
    """Photo-like content (gradients + shapes): what JPEG is designed for."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([x * 255 // w, y * 255 // h, (x + y) * 127 // (w + h) + 64], -1)
    img = img.astype(np.uint8)
    img[h // 4 : h // 2, w // 4 : w // 2] = (220, 60, 40)
    return img


def _req(i: int, img: np.ndarray, control: dict | None = None) -> GenRequest:
    return GenRequest(i, i * 33, img, control or {}, "t", 0)


# ------------------------------------------------------------------------ protocol


def test_protocol_roundtrip() -> None:
    img = _img()
    assert np.array_equal(P.decode_image(P.encode_image(img, "raw"), list(img.shape), "raw"), img)
    j = P.decode_image(P.encode_image(img, "jpeg", 95), list(img.shape), "jpeg")
    assert j.shape == img.shape
    gray = np.zeros((10, 12), np.uint8)
    assert P.decode_image(P.encode_image(gray, "raw"), [10, 12], "raw").shape == (10, 12)
    theme = ThemeParams(
        theme_id="x",
        tint=(1, 2, 3),
        lora=(LoraSpec("a.safetensors", 0.5),),
        controlnets=(ControlNetSpec("pose", 0.8),),
        params_version=4,
    )
    assert P.theme_from_dict(P.theme_to_dict(theme)) == theme
    with pytest.raises(P.ProtocolError):
        P.loads(b"not json")
    with pytest.raises(P.ProtocolError):
        P.decode_image(b"abc", [2, 2, 3], "raw")


# --------------------------------------------------------- in-process server tests


class Recorder(PassthroughGenerator):
    """Passthrough that remembers the control maps it received and can fail on demand."""

    def __init__(self) -> None:
        super().__init__()
        self.controls: list[dict[str, tuple]] = []
        self.fail_next = False

    def generate(self, req: GenRequest) -> GenResult:
        self.controls.append({k: v.shape for k, v in req.control.items()})
        if self.fail_next:
            self.fail_next = False
            raise GenerationError("boom")
        return super().generate(req)


@pytest.fixture
def server() -> Iterator[tuple[str, Recorder]]:
    gen = Recorder()
    srv = GenServer(gen, "tcp://127.0.0.1:*")
    endpoint = srv.start()
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_ms": 20}, daemon=True)
    t.start()
    yield endpoint, gen
    srv.stop()
    t.join(2)


@pytest.mark.parametrize("transport", ["raw", "jpeg", "shm"])
def test_600_frames_no_loss(server, transport: str) -> None:
    endpoint, _ = server
    client = RemoteGenerator(endpoint, transport=transport)
    local = PassthroughGenerator()
    img = _smooth()
    expected = local.generate(_req(0, img)).image
    try:
        ids = []
        for i in range(600):
            res = client.generate(_req(i, img))
            ids.append(res.frame_id)
            assert res.image.shape == img.shape
            if i % 100 == 0:
                if transport == "jpeg":
                    assert np.abs(res.image.astype(int) - expected).mean() < 6
                else:
                    assert np.array_equal(res.image, expected)  # lossless transports
        assert ids == list(range(600))
        assert client.health()["frames"] >= 600
    finally:
        client.close()


def test_reset_and_pending_are_forwarded() -> None:
    """T-86: the reset request reaches reset_stream; pending results keep their flag."""

    class Stream(PassthroughGenerator):
        resets = 0

        def reset_stream(self) -> None:
            self.resets += 1

        def generate(self, req: GenRequest) -> GenResult:
            return GenResult(req.frame_id, req.image, 0.0, pending=True)

    gen = Stream()
    srv = GenServer(gen, "tcp://127.0.0.1:*")
    endpoint = srv.start()
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_ms": 20}, daemon=True)
    t.start()
    client = RemoteGenerator(endpoint)
    try:
        client.reset_stream()
        assert gen.resets == 1
        assert client.generate(_req(0, _img())).pending
    finally:
        client.close()
        srv.stop()
        t.join(2)


def test_timeout_without_restart_does_not_resend_theme() -> None:
    """T-88: a slow reply is not a restart: the theme (a V2 stream rebuild) is not re-sent;
    a restarted server (new boot_id) gets it back at once."""

    class Slow(PassthroughGenerator):
        themes = 0
        slow_next = False

        def load_theme(self, theme: ThemeParams) -> None:
            self.themes += 1
            super().load_theme(theme)

        def generate(self, req: GenRequest) -> GenResult:
            if self.slow_next:
                self.slow_next = False
                time.sleep(0.3)
            return super().generate(req)

    gen = Slow()
    srv = GenServer(gen, "tcp://127.0.0.1:*")
    endpoint = srv.start()
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_ms": 20}, daemon=True)
    t.start()
    client = RemoteGenerator(endpoint, timeout_ms=100)
    try:
        client.load_theme(ThemeParams(theme_id="night"))
        client.generate(_req(0, _img()))
        gen.slow_next = True
        with pytest.raises(GenerationError, match="unavailable"):
            client.generate(_req(1, _img()))
        time.sleep(0.35)  # the server finishes the slow request and keeps running
        client.generate(_req(2, _img()))
        assert gen.themes == 1 and client.theme_resends == 0

        srv.boot_id = "restarted"  # what a new server process would answer with
        client.generate(_req(3, _img()))
        assert gen.themes == 2 and client.theme_resends == 1
    finally:
        client.close()
        srv.stop()
        t.join(2)


def test_theme_hot_switch_and_controls(server) -> None:
    endpoint, gen = server
    client = RemoteGenerator(endpoint)
    img = _img()
    try:
        a = client.generate(_req(0, img)).image
        client.load_theme(
            ThemeParams(theme_id="red", tint=(255, 0, 0), tint_strength=0.6, params_version=2)
        )
        b = client.generate(
            _req(
                1,
                img,
                {"pose": np.zeros((96, 128, 3), np.uint8), "canny": np.zeros((96, 128), np.uint8)},
            )
        ).image
        assert not np.array_equal(a, b)
        assert gen.theme.theme_id == "red" and client.health()["params_version"] == 2
        assert gen.controls[-1] == {"pose": (96, 128, 3), "canny": (96, 128)}
    finally:
        client.close()


def test_server_side_error_is_reported_and_connection_survives(server) -> None:
    endpoint, gen = server
    client = RemoteGenerator(endpoint)
    try:
        gen.fail_next = True
        with pytest.raises(GenerationError, match="boom"):
            client.generate(_req(0, _img()))
        assert client.failures == 0  # not a connection failure
        assert client.generate(_req(1, _img())).frame_id == 1
        assert client.health()["server_errors"] == 1
    finally:
        client.close()


def test_shm_segments_are_released(server) -> None:
    endpoint, _ = server
    client = RemoteGenerator(endpoint, transport="shm")
    client.generate(_req(0, _img()))
    names = [client._req_shm.name, client._rep_shm.name]
    client.generate(_req(1, _img(200, 300)))  # bigger image -> segments reallocated
    assert names[0] not in (client._req_shm.name, client._rep_shm.name)
    names += [client._req_shm.name, client._rep_shm.name]
    client.close()
    for name in names:
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)


def test_factory_remote() -> None:
    from avb.config import GenConfig

    g = create_generator("remote://127.0.0.1:5999", GenConfig(transport="jpeg", timeout_ms=123))
    assert isinstance(g, RemoteGenerator) and g.address == "tcp://127.0.0.1:5999"
    assert g.transport == "jpeg" and g.timeout_ms == 123
    g.close()


# ------------------------------------------------------ real process: kill/restart


def _spawn(bind: str) -> tuple[subprocess.Popen[str], str]:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.Popen(
        [sys.executable, "-m", "avb.server_cli", "--bind", bind],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
    )
    line = proc.stdout.readline()  # type: ignore[union-attr]
    assert line.startswith("READY "), line
    return proc, line.split()[1]


@pytest.mark.slow
@pytest.mark.parametrize("transport", ["raw", "shm"])
def test_kill_detected_within_1s_and_reconnects(transport: str) -> None:
    proc, endpoint = _spawn("tcp://127.0.0.1:*")
    client = RemoteGenerator(endpoint, transport=transport)  # default timeout (500 ms)
    theme = ThemeParams(theme_id="night", tint=(0, 0, 255), tint_strength=0.5)
    try:
        client.load_theme(theme)
        for i in range(30):
            client.generate(_req(i, _img()))

        proc.send_signal(signal.SIGKILL)
        proc.wait(5)
        t0 = time.perf_counter()
        with pytest.raises(GenerationError, match="unavailable"):
            client.generate(_req(30, _img()))
        detect_s = time.perf_counter() - t0
        assert detect_s < 1.0, detect_s
        assert client.health()["ok"] is False

        proc, _ = _spawn(endpoint)  # restart on the same endpoint
        res = client.generate(_req(31, _img()))  # reconnects by itself
        assert res.frame_id == 31
        h = client.health()
        assert h["ok"] and h["theme_id"] == "night"  # theme re-sent after reconnect
    finally:
        client.close()
        proc.send_signal(signal.SIGTERM)
        proc.wait(5)


@pytest.mark.slow
def test_server_cli_graceful_sigterm() -> None:
    proc, _ = _spawn("tcp://127.0.0.1:*")
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(5) == 0
