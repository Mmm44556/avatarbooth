"""T-51: outputs. File output frame count / timestamps; window and Spout/Syphon/NDI via
fake backends (no display, no GPU sharing libraries needed)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from avb.booth.output import (
    FileOutput,
    NdiOutput,
    OutputError,
    SpoutOutput,
    SyphonOutput,
    WindowOutput,
    letterbox,
    open_output,
    rotate,
)
from avb.core.capture import ImageSequenceSource, VideoSource

W, H = 160, 288  # small 9:16 frames keep the tests fast


def _frame(i: int) -> np.ndarray:
    f = np.zeros((H, W, 3), np.uint8)
    f[:] = (i * 7) % 200 + 20  # frame index readable from the mean gray
    f[:20, :20] = (255, 0, 0)  # top-left red marker (orientation checks)
    return f


def _index(rgb: np.ndarray) -> float:
    return float(rgb[40:, 40:].mean())


@pytest.mark.parametrize("ext", [".mp4", ".avi"])
def test_file_output_frame_count_and_timestamps(tmp_path: Path, ext: str) -> None:
    out = FileOutput(tmp_path / f"o{ext}", fps=30)
    n = 45
    for i in range(n):
        out.write(_frame(i), 1000 + round(i * 1000 / 30))  # input PTS, offset start
    out.close()
    with VideoSource(tmp_path / f"o{ext}") as src:
        got = list(src)
    assert len(got) == n == out.frames
    for i, (fid, ts, rgb) in enumerate(got):
        assert fid == i
        assert abs(ts - i * 1000 / 30) <= 1.0  # constant-rate timestamps from 0
        assert abs(_index(rgb) - ((i * 7) % 200 + 20)) < 8  # right frame in the slot


def test_file_output_fills_gaps_and_drops_early_frames(tmp_path: Path) -> None:
    out = FileOutput(tmp_path / "png/", fps=10)
    ts = [0, 100, 400, 410, 500]  # gap after 100 ms; 410 arrives early for slot 4
    for i, t in enumerate(ts):
        out.write(_frame(i), t)
    out.close()
    assert out.frames == 6 and out.repeated == 2 and out.dropped == 1
    frames = [rgb for _, _, rgb in ImageSequenceSource(tmp_path / "png", fps=10)]
    assert len(frames) == 6
    idx = [round(_index(f)) for f in frames]
    expected = [(i * 7) % 200 + 20 for i in (0, 1, 1, 1, 2, 4)]  # slots 0..5
    assert idx == expected  # PNG is lossless: exact


def test_file_output_rotation_and_errors(tmp_path: Path) -> None:
    out = FileOutput(tmp_path / "rot/", fps=30, rotate_deg=90)
    out.write(_frame(0), 0)
    img = cv2.imread(str(tmp_path / "rot" / "000000.png"))
    assert img.shape == (W, H, 3)
    assert img[5, H - 5, 2] == 255  # marker: top-left -> top-right after 90 deg clockwise
    with pytest.raises(OutputError, match="unsupported"):
        FileOutput(tmp_path / "x.gif")


def test_rotate_helper() -> None:
    f = _frame(0)
    assert rotate(f, 0) is f
    assert rotate(f, 180)[-1, -1, 0] == 255 and rotate(f, 270).shape == (W, H, 3)
    with pytest.raises(ValueError):
        rotate(f, 45)


class FakeCV:
    WINDOW_NORMAL, WINDOW_FULLSCREEN, WND_PROP_FULLSCREEN = 0, 1, 0

    def __init__(self, keys=()):
        self.keys = list(keys)
        self.shown: list[np.ndarray] = []
        self.calls: list[tuple] = []

    def namedWindow(self, name, flags):
        self.calls.append(("named", name))

    def moveWindow(self, name, x, y):
        self.calls.append(("move", x, y))

    def resizeWindow(self, name, w, h):
        self.calls.append(("resize", w, h))

    def setWindowProperty(self, name, prop, value):
        self.calls.append(("fullscreen", value))

    def imshow(self, name, img):
        self.shown.append(img)

    def waitKeyEx(self, delay):
        return self.keys.pop(0) if self.keys else -1

    def destroyWindow(self, name):
        self.calls.append(("destroy", name))


def test_letterbox_fits_without_stretching() -> None:
    src = np.full((200, 100, 3), 128, np.uint8)
    out = letterbox(src, 400, 200)
    assert out.shape == (200, 400, 3)
    assert out[0, 0].tolist() == [0, 0, 0]  # left pad
    assert out[0, 400 - 1].tolist() == [0, 0, 0]  # right pad
    assert list(out[100, 200]) == [128, 128, 128]  # centred content


def test_window_output_with_fake_backend() -> None:
    cv = FakeCV(keys=[ord("p"), -1, 2555904, ord("f"), ord("y"), 27, ord("z")])
    # screen matches rotated frame so letterbox is a no-op (orientation check stays simple)
    win = WindowOutput(backend=cv, rotate_deg=90, position=(1920, 0), screen_size=(H, W))
    assert ("move", 1920, 0) in cv.calls and ("resize", H, W) in cv.calls
    assert not any(c[0] == "fullscreen" for c in cv.calls)
    keys = [win.write(_frame(i), i * 33) for i in range(7)]
    assert keys == [["photo"], [], ["next"], ["fullscreen"], ["yes"], ["quit"], []]
    assert ("resize", H // 2, W // 2) in cv.calls  # F leaves "fullscreen"
    shown = cv.shown[0]
    assert shown.shape == (W, H, 3) and tuple(shown[5, H - 5]) == (0, 0, 255)  # BGR, rotated
    win.close()
    assert cv.calls[-1] == ("destroy", "avatarbooth")


def test_window_output_without_gui_explains_opencv_install() -> None:
    class NoGui:
        WINDOW_NORMAL = 0

        def namedWindow(self, name, flags):
            raise cv2.error("The function is not implemented")

    with pytest.raises(OutputError, match="4.11"):
        WindowOutput(backend=NoGui())


def test_spout_syphon_ndi_with_fake_modules() -> None:
    sent = {}

    class Sender:
        def setSenderName(self, n):
            sent["name"] = n

        def sendImage(self, buf, w, h, fmt, invert, host_fbo):
            sent["img"] = (len(buf), w, h, fmt)
            return True

        def setFrameSync(self, n):
            sent["sync"] = n

    sp = SpoutOutput("booth", module=SimpleNamespace(SpoutSender=Sender))
    sp.write(_frame(0), 0)
    assert sent["name"] == "booth" and sent["img"] == (W * H * 4, W, H, 0x1908)
    assert sent["sync"] == "booth"

    published = []

    class Server:
        def __init__(self, name):
            self.device = "metal"
            self.name = name

        def publish_frame_texture(self, tex):
            published.append(tex)

        def stop(self):
            published.append("stopped")

    textures = []

    def create(device, w, h):
        textures.append((device, w, h))
        return {"w": w, "h": h}

    def copy(img, tex):
        assert img.shape == (tex["h"], tex["w"], 4) and img[0, 0, 3] == 255
        tex["data"] = img

    sy = SyphonOutput(
        "booth", module=SimpleNamespace(SyphonMetalServer=Server), utils=(create, copy)
    )
    sy.write(_frame(0), 0)
    sy.write(_frame(1), 33)
    assert textures == [("metal", W, H)]  # texture reused at the same size
    assert len(published) == 2
    sy.close()
    assert published[-1] == "stopped"

    log = []

    class Frame:
        pass

    class SendCreate:
        ndi_name = ""

    ndi = SimpleNamespace(
        initialize=lambda: True,
        SendCreate=SendCreate,
        send_create=lambda s: log.append(("create", s.ndi_name)) or "sender",
        VideoFrameV2=Frame,
        FOURCC_VIDEO_TYPE_BGRX="BGRX",
        send_send_video_v2=lambda snd, fr: log.append(("send", fr.data.shape, fr.FourCC)),
        send_destroy=lambda s: log.append(("destroy",)),
        destroy=lambda: log.append(("deinit",)),
    )
    nd = NdiOutput("booth", module=ndi)
    nd.write(_frame(0), 0)
    nd.close()
    assert log == [("create", "booth"), ("send", (H, W, 4), "BGRX"), ("destroy",), ("deinit",)]


def test_missing_optional_packages_give_clear_errors() -> None:
    import importlib.util

    for cls, mod in ((SpoutOutput, "SpoutGL"), (SyphonOutput, "syphon"), (NdiOutput, "NDIlib")):
        if importlib.util.find_spec(mod) is None:
            with pytest.raises(OutputError, match="optional package"):
                cls()


def test_open_output_factory(tmp_path: Path) -> None:
    display = SimpleNamespace(rotate=0, fps=25, screen=0)
    out = open_output(f"file:{tmp_path}/a.mp4", display)
    assert isinstance(out, FileOutput) and out.fps == 25
    with pytest.raises(OutputError, match="headless"):
        open_output("window", display, headless=True)
    with pytest.raises(ValueError, match="unknown output"):
        open_output("hologram", display)
