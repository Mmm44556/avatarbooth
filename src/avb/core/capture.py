"""Frame sources (SPEC 4.1).

Every source implements ``read() -> (frame_id, timestamp_ms, rgb) | None``:

- ``frame_id`` increases by 1 per returned frame, starting at 0 (also across loops).
- ``timestamp_ms`` is the video PTS for files (continues increasing across loops),
  ``index * 1000 / fps`` for image sequences, and a monotonic clock for cameras.
- ``rgb`` is ``(H, W, 3) uint8`` RGB.
- ``None`` means end of stream. Camera failures raise :class:`CaptureError` instead,
  so callers can tell "finished" from "broken" (reconnect is T-81).
"""

from __future__ import annotations

import contextlib
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

Frame = tuple[int, int, np.ndarray]
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


class CaptureError(RuntimeError):
    """A source could not be opened or stopped delivering frames unexpectedly."""


class FrameSource(Protocol):
    def read(self) -> Frame | None: ...
    def close(self) -> None: ...


class _SourceBase:
    """Context manager + iterator helpers shared by all sources."""

    def read(self) -> Frame | None:  # pragma: no cover - overridden
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - overridden
        pass

    def __enter__(self) -> _SourceBase:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[Frame]:
        while (frame := self.read()) is not None:
            yield frame


def _bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


class VideoSource(_SourceBase):
    """Video file. Timestamps come from the container PTS (``CAP_PROP_POS_MSEC``).

    ``loop``: restart at the end; frame ids and timestamps keep increasing.
    ``realtime``: sleep so frames are returned at their PTS pace (live simulation);
    off by default so headless / ``--sync`` runs go as fast as possible.
    """

    def __init__(
        self,
        path: str | Path,
        loop: bool = False,
        realtime: bool = False,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise CaptureError(f"video file not found: {self.path}")
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise CaptureError(f"cannot open video (unsupported codec/container?): {self.path}")
        self.loop = loop
        self.realtime = realtime
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 30.0
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._clock, self._sleep = clock, sleep
        self._frame_id = 0
        self._loop_offset_ms = 0.0
        self._last_pts_ms = -1.0  # PTS of the previous frame within the current pass
        self._frames_in_pass = 0
        self._start: float | None = None

    @property
    def frame_count(self) -> int:
        """Frame count reported by the container (may be approximate for some codecs)."""
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def _grab(self) -> tuple[np.ndarray, float] | None:
        ok, frame = self._cap.read()
        if not ok:
            return None
        pts = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
        # Fallback for backends without usable PTS: derive it from the frame index.
        if pts <= self._last_pts_ms or (pts == 0.0 and self._frames_in_pass > 0):
            pts = self._frames_in_pass * 1000.0 / self.fps
        self._last_pts_ms = pts
        self._frames_in_pass += 1
        return frame, pts

    def read(self) -> Frame | None:
        got = self._grab()
        if got is None and self.loop and self._frames_in_pass > 0:
            self._loop_offset_ms += self._last_pts_ms + 1000.0 / self.fps
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._last_pts_ms, self._frames_in_pass = -1.0, 0
            got = self._grab()
        if got is None:
            return None
        frame, pts = got
        ts_ms = self._loop_offset_ms + pts
        if self.realtime:
            now = self._clock()
            if self._start is None:
                self._start = now - ts_ms / 1000.0
            delay = self._start + ts_ms / 1000.0 - now
            if delay > 0:
                self._sleep(delay)
        fid = self._frame_id
        self._frame_id += 1
        return fid, int(round(ts_ms)), _bgr_to_rgb(frame)

    def close(self) -> None:
        self._cap.release()


class ImageSequenceSource(_SourceBase):
    """Folder of images (sorted by name) or an explicit list; timestamps = i * 1000 / fps."""

    def __init__(self, paths: str | Path | list[str | Path], fps: float = 30.0) -> None:
        if isinstance(paths, (str, Path)):
            folder = Path(paths)
            if not folder.is_dir():
                raise CaptureError(f"image folder not found: {folder}")
            files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        else:
            files = [Path(p) for p in paths]
        if not files:
            raise CaptureError(f"no images found in {paths}")
        if fps <= 0:
            raise CaptureError("fps must be positive")
        self.files, self.fps = files, fps
        self._i = 0

    def read(self) -> Frame | None:
        if self._i >= len(self.files):
            return None
        path = self.files[self._i]
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise CaptureError(f"cannot read image: {path}")
        fid = self._i
        self._i += 1
        return fid, int(round(fid * 1000.0 / self.fps)), _bgr_to_rgb(img)

    def close(self) -> None:
        pass


def _camera_hint() -> str:
    if sys.platform == "darwin":
        return (
            "check the camera is connected and that this terminal/app has camera permission "
            "(System Settings > Privacy & Security > Camera)"
        )
    if sys.platform.startswith("linux"):
        return "check the device exists (ls /dev/video*) and the user is in the 'video' group"
    return "check the camera is connected and not in use by another application"


class WebcamSource(_SourceBase):
    """Live camera via OpenCV. Applies resolution/fps and, if requested and supported,
    manual exposure / white balance (avoids flicker from venue lighting).

    T-95: the driver buffer is set to 1 frame where supported, ``fourcc`` (e.g. "MJPG")
    avoids the bandwidth limit of raw YUY2 at 1080p, and ``latest_only`` runs a grab
    thread that keeps only the newest frame (timestamped when grabbed): a slow consumer
    gets the current picture, not one that waited in the driver queue.
    """

    def __init__(
        self,
        index: int = 0,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        manual_exposure: bool = False,
        exposure: float | None = None,
        white_balance: int | None = None,
        capture_factory: Callable[[int], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        fourcc: str = "",
        latest_only: bool = False,
    ) -> None:
        self.index = index
        self._cap = (capture_factory or cv2.VideoCapture)(index)
        if self._cap is None or not self._cap.isOpened():
            raise CaptureError(f"cannot open camera {index}: {_camera_hint()}")
        self.unsupported: list[str] = []  # settings the driver refused (logged by caller)
        if fourcc:  # before the size: some drivers only offer 1080p30 compressed
            if len(fourcc) != 4:
                raise CaptureError(f"camera fourcc must be 4 characters, got {fourcc!r}")
            if not self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc)):
                self.unsupported.append("fourcc")
        if width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            self._cap.set(cv2.CAP_PROP_FPS, fps)
        if latest_only and not self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1):
            self.unsupported.append("buffersize")
        if manual_exposure:
            if not self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25):  # V4L2 "manual" value
                self.unsupported.append("auto_exposure")
            if exposure is not None and not self._cap.set(cv2.CAP_PROP_EXPOSURE, exposure):
                self.unsupported.append("exposure")
        if white_balance is not None and not (
            self._cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            and self._cap.set(cv2.CAP_PROP_WB_TEMPERATURE, white_balance)
        ):
            self.unsupported.append("white_balance")
        self._clock = clock
        self._t0 = clock()
        self._frame_id = 0
        self.overwritten = 0  # latest_only: grabbed frames nobody read (were not stale)
        self._grabbed: tuple[float, np.ndarray] | None = None
        self._grab_error: str | None = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._grabber: threading.Thread | None = None
        if latest_only:
            self._grabber = threading.Thread(target=self._grab, name="avb-cam", daemon=True)
            self._grabber.start()

    def _grab(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            t = self._clock()
            with self._cond:
                if not ok or frame is None:
                    self._grab_error = "stopped delivering frames (disconnected?)"
                    self._cond.notify_all()
                    return
                if self._grabbed is not None:
                    self.overwritten += 1
                self._grabbed = (t, frame)
                self._cond.notify_all()

    def read(self) -> Frame | None:
        if self._grabber is not None:
            with self._cond:
                while self._grabbed is None and self._grab_error is None:
                    self._cond.wait(0.5)
                if self._grabbed is None:
                    raise CaptureError(f"camera {self.index} {self._grab_error}")
                t, frame = self._grabbed
                self._grabbed = None
        else:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                raise CaptureError(f"camera {self.index} stopped delivering frames (disconnected?)")
            t = self._clock()
        ts_ms = int(round((t - self._t0) * 1000.0))
        fid = self._frame_id
        self._frame_id += 1
        return fid, ts_ms, _bgr_to_rgb(frame)

    def close(self) -> None:
        self._stop.set()
        if self._grabber is not None:
            self._grabber.join(2.0)
        self._cap.release()


class ReconnectingSource(_SourceBase):
    """A live camera that survives disconnects (T-81): when ``read`` fails, the camera is
    closed and reopened every ``retry_s`` until it works again. Frame ids and timestamps
    continue (timestamps from this source's own clock, so the gap is visible downstream).

    ``read`` blocks while the camera is away; :meth:`interrupt` makes it return ``None``
    (end of stream) so a shutting-down reader thread can finish.
    """

    def __init__(
        self,
        open_fn: Callable[[], Any],
        retry_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._open_fn = open_fn
        self.retry_s = retry_s
        self._clock = clock
        self._stop = threading.Event()
        self._sleep = sleep or (lambda s: self._stop.wait(s))
        self._src: Any = open_fn()  # the first open must work: fail fast on a bad index
        self._t0 = clock()
        self._frame_id = 0
        self.disconnects = 0
        self.reconnects = 0
        self.last_error: str | None = None

    @property
    def connected(self) -> bool:
        return self._src is not None

    def read(self) -> Frame | None:
        while not self._stop.is_set():
            if self._src is None:
                try:
                    self._src = self._open_fn()
                    self.reconnects += 1
                except CaptureError as e:
                    self.last_error = str(e)
                    self._sleep(self.retry_s)
                    continue
            try:
                frame = self._src.read()
            except CaptureError as e:
                frame = None
                self.last_error = str(e)
            if frame is None:  # lost (or the driver ended the stream)
                self.disconnects += 1
                with contextlib.suppress(Exception):
                    self._src.close()
                self._src = None
                continue
            _, _, rgb = frame
            fid = self._frame_id
            self._frame_id += 1
            return fid, int(round((self._clock() - self._t0) * 1000.0)), rgb
        return None

    def interrupt(self) -> None:
        self._stop.set()

    def close(self) -> None:
        self._stop.set()
        if self._src is not None:
            self._src.close()
            self._src = None


def open_source(
    spec: str,
    *,
    loop: bool = False,
    realtime: bool = False,
    fps: float = 30.0,
    camera: Any = None,
) -> FrameSource:
    """Open ``spec``: a camera index ("0"), an image folder, or a video file.

    ``camera`` is an optional object with CameraConfig fields (width, height, fps, ...).
    """
    if spec.isdigit():
        kw: dict[str, Any] = {"latest_only": True}
        if camera is not None:
            kw = {
                k: getattr(camera, k)
                for k in ("width", "height", "fps", "manual_exposure", "exposure", "white_balance")
            }
            kw["fourcc"] = str(getattr(camera, "fourcc", ""))
            kw["latest_only"] = bool(getattr(camera, "latest_only", True))
        retry = float(getattr(camera, "reconnect_s", 1.0)) if camera is not None else 1.0
        return ReconnectingSource(lambda: WebcamSource(int(spec), **kw), retry_s=retry)
    path = Path(spec)
    if path.is_dir():
        return ImageSequenceSource(path, fps=fps)
    return VideoSource(path, loop=loop, realtime=realtime)
