"""T-10: frame sources."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from avb.core.capture import (
    CaptureError,
    ImageSequenceSource,
    VideoSource,
    WebcamSource,
    open_source,
)

W, H = 64, 48


def _frame_bgr(i: int) -> np.ndarray:
    """Frame i: brightness encodes the index; a pure-red (RGB) square checks channel order."""
    f = np.full((H, W, 3), (i * 5) % 200 + 20, np.uint8)
    f[:16, :16] = (0, 0, 255)  # BGR red
    return f


def _write_video(path: Path, n: int, fps: float, fourcc: str) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (W, H))
    assert w.isOpened()
    for i in range(n):
        w.write(_frame_bgr(i))
    w.release()
    return path


@pytest.fixture(params=[("mp4v", "mp4", 30.0), ("MJPG", "avi", 25.0)], ids=["mp4", "avi"])
def video(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[Path, int, float]:
    fourcc, ext, fps = request.param
    n = 45
    return _write_video(tmp_path / f"clip.{ext}", n, fps, fourcc), n, fps


def _brightness(rgb: np.ndarray) -> float:
    return float(rgb[16:, 16:].mean())


def test_video_frame_count_and_timestamps(video: tuple[Path, int, float]) -> None:
    path, n, fps = video
    with VideoSource(path) as src:
        assert (src.width, src.height, src.fps) == (W, H, fps)
        frames = list(src)
    assert len(frames) == n
    assert [f[0] for f in frames] == list(range(n))
    assert [f[1] for f in frames] == [round(i * 1000 / fps) for i in range(n)]
    for i, (_, _, rgb) in enumerate(frames):
        assert rgb.shape == (H, W, 3) and rgb.dtype == np.uint8
        assert abs(_brightness(rgb) - ((i * 5) % 200 + 20)) < 4  # right frame, right order
        r, g, b = rgb[4:12, 4:12].reshape(-1, 3).mean(axis=0)
        assert r > 200 and g < 50 and b < 50  # converted to RGB


def test_video_loop_continues_ids_and_timestamps(video: tuple[Path, int, float]) -> None:
    path, n, fps = video
    with VideoSource(path, loop=True) as src:
        frames = [src.read() for _ in range(2 * n + 3)]
    assert all(f is not None for f in frames)
    assert [f[0] for f in frames] == list(range(2 * n + 3))
    assert [f[1] for f in frames] == [round(i * 1000 / fps) for i in range(2 * n + 3)]


def test_video_realtime_paces_by_pts(tmp_path: Path) -> None:
    path = _write_video(tmp_path / "c.mp4", 10, 20.0, "mp4v")
    now = [100.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    with VideoSource(path, realtime=True, clock=lambda: now[0], sleep=sleep) as src:
        list(src)
    assert now[0] - 100.0 == pytest.approx(9 * 0.05)  # last PTS = 450 ms
    assert len(slept) == 9


def test_video_errors(tmp_path: Path) -> None:
    with pytest.raises(CaptureError, match="not found"):
        VideoSource(tmp_path / "missing.mp4")
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(CaptureError, match="cannot open video"):
        VideoSource(bad)


def test_image_sequence(tmp_path: Path) -> None:
    for i in range(5):
        cv2.imwrite(str(tmp_path / f"f{i:03d}.png"), _frame_bgr(i))
    (tmp_path / "notes.txt").write_text("ignored")
    with ImageSequenceSource(tmp_path, fps=24) as src:
        frames = list(src)
    assert [f[0] for f in frames] == [0, 1, 2, 3, 4]
    assert [f[1] for f in frames] == [0, 42, 83, 125, 167]
    assert frames[0][2][8, 8].tolist() == [255, 0, 0]
    with pytest.raises(CaptureError, match="no images"):
        ImageSequenceSource([])


class _FakeCap:
    def __init__(self, opened: bool = True, frames: int = 3) -> None:
        self.opened, self.frames, self.props, self.released = opened, frames, {}, False

    def isOpened(self) -> bool:  # noqa: N802 (OpenCV API)
        return self.opened

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = value
        return prop != cv2.CAP_PROP_WB_TEMPERATURE  # pretend WB is unsupported

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.frames <= 0:
            return False, None
        self.frames -= 1
        return True, _frame_bgr(0)

    def release(self) -> None:
        self.released = True


def test_webcam_missing_reports_clear_error() -> None:
    with pytest.raises(CaptureError, match=r"cannot open camera 7: .*camera"):
        WebcamSource(7, capture_factory=lambda i: _FakeCap(opened=False))


def test_webcam_reads_and_reports_disconnect() -> None:
    cap = _FakeCap(frames=2)
    t = iter([10.0, 10.0, 10.04, 10.1])
    src = WebcamSource(
        0,
        width=1280,
        height=720,
        fps=30,
        white_balance=4500,
        capture_factory=lambda i: cap,
        clock=lambda: next(t),
    )
    assert cap.props[cv2.CAP_PROP_FRAME_WIDTH] == 1280
    assert src.unsupported == ["white_balance"]
    f0, f1 = src.read(), src.read()
    assert (f0[0], f0[1]) == (0, 0) and (f1[0], f1[1]) == (1, 40)
    assert f0[2][8, 8].tolist() == [255, 0, 0]
    with pytest.raises(CaptureError, match="stopped delivering"):
        src.read()
    src.close()
    assert cap.released


def test_open_source_dispatch(tmp_path: Path) -> None:
    v = _write_video(tmp_path / "v.mp4", 3, 30.0, "mp4v")
    assert isinstance(open_source(str(v)), VideoSource)
    seq = tmp_path / "seq"
    seq.mkdir()
    cv2.imwrite(str(seq / "a.png"), _frame_bgr(0))
    assert isinstance(open_source(str(seq)), ImageSequenceSource)
    with pytest.raises(CaptureError, match="not found"):
        open_source(str(tmp_path / "nope.mp4"))


class _LiveCap(_FakeCap):
    """A camera that keeps producing numbered frames (value = frame number)."""

    def __init__(self, frames: int = 1000, period_s: float = 0.002) -> None:
        super().__init__(frames=frames)
        self.n, self.period_s = 0, period_s

    def read(self) -> tuple[bool, np.ndarray | None]:
        import time

        time.sleep(self.period_s)
        if self.frames <= 0:
            return False, None
        self.frames -= 1
        self.n += 1
        return True, np.full((4, 4, 3), self.n % 256, np.uint8)


def test_latest_only_returns_the_newest_frame_and_sets_buffer() -> None:
    """T-95: a slow consumer gets the newest grabbed frame, not the next queued one."""
    import time

    cap = _LiveCap()
    src = WebcamSource(0, fourcc="MJPG", capture_factory=lambda i: cap, latest_only=True)
    try:
        assert cap.props[cv2.CAP_PROP_BUFFERSIZE] == 1
        assert cap.props[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(*"MJPG")
        first = src.read()
        time.sleep(0.1)  # the consumer is busy; the camera keeps going
        second = src.read()
        assert (first[0], second[0]) == (0, 1)  # ids stay consecutive
        assert int(second[2][0, 0, 0]) - int(first[2][0, 0, 0]) > 5  # frames were skipped
        assert src.overwritten > 5
    finally:
        src.close()
    assert cap.released


def test_latest_only_reports_disconnect() -> None:
    src = WebcamSource(0, capture_factory=lambda i: _LiveCap(frames=2), latest_only=True)
    try:
        with pytest.raises(CaptureError, match="stopped delivering"):
            for _ in range(5):
                src.read()
    finally:
        src.close()
