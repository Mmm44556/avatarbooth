"""Outputs (SPEC 4.11, T-51): window, file, Spout / Syphon / NDI.

Every output takes finished frames: ``(H, W, 3) uint8 RGB`` at output resolution, already
composed (and mirrored by the compositor: D-24); outputs never mirror. ``display.rotate``
is applied here, as the very last step, for LED walls mounted rotated.

- ``WindowOutput``: OpenCV ``imshow`` (already a dependency; no pygame). Keys come back
  from ``write()`` as booth key names. The backend is injectable so tests run without a
  display. Fullscreen is a window resized to the monitor; we never use exclusive
  fullscreen, which on Windows changes the OS display mode to the frame size.
- ``FileOutput``: MP4 / AVI through OpenCV, or a PNG sequence (``file:dir/``). Frames
  are placed by timestamp at a constant rate: gaps repeat the last frame and frames that
  arrive too early are dropped, so the video's timestamps match the input's.
- ``SpoutOutput`` (Windows, SpoutGL, BSD-3-Clause), ``SyphonOutput`` (macOS,
  syphon-python, MIT), ``NdiOutput`` (ndi-python, MIT wrapper around the NDI SDK, which
  has its own license terms: D-25). Optional packages, imported lazily; not in
  ``uv.lock``.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np


class OutputError(RuntimeError):
    pass


class Output(Protocol):
    def write(self, frame: np.ndarray, timestamp_ms: int) -> list[str]:
        """Show / send one frame. Returns booth keys pressed (window outputs only)."""
        ...

    def close(self) -> None: ...


def rotate(frame: np.ndarray, degrees: int) -> np.ndarray:
    codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    if degrees == 0:
        return frame
    if degrees not in codes:
        raise ValueError(f"rotate must be 0/90/180/270, got {degrees}")
    return cv2.rotate(frame, codes[degrees])


def letterbox(frame: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    """Scale ``frame`` to fit inside ``dst_w``×``dst_h``, pad with black. Never stretches."""
    h, w = frame.shape[:2]
    if (w, h) == (dst_w, dst_h):
        return frame
    scale = min(dst_w / w, dst_h / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((dst_h, dst_w) + frame.shape[2:], dtype=frame.dtype)
    x0, y0 = (dst_w - nw) // 2, (dst_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def monitor_size(index: int = 0) -> tuple[int, int]:
    """Pixel size of monitor ``index`` (primary if unknown). Does not change the mode."""
    try:
        from screeninfo import get_monitors

        mons = get_monitors()
        if mons:
            m = mons[index] if 0 <= index < len(mons) else mons[0]
            return int(m.width), int(m.height)
    except Exception:  # noqa: BLE001 - optional package / headless
        pass
    if sys.platform == "win32":
        import ctypes

        return int(ctypes.windll.user32.GetSystemMetrics(0)), int(
            ctypes.windll.user32.GetSystemMetrics(1)
        )
    return 1920, 1080


# ---------------------------------------------------------------------- window

# waitKeyEx codes for arrows differ per platform; both common variants are mapped
KEYMAP: dict[int, str] = {
    ord("p"): "photo",
    ord("P"): "photo",
    ord("y"): "yes",
    ord("Y"): "yes",
    ord("n"): "no",
    ord("N"): "no",
    ord("h"): "hud",
    ord("H"): "hud",
    ord("f"): "fullscreen",
    ord("F"): "fullscreen",
    ord("q"): "quit",
    ord("Q"): "quit",
    27: "quit",
    2424832: "prev",
    65361: "prev",
    63234: "prev",
    81: "prev",
    2555904: "next",
    65363: "next",
    63235: "next",
    83: "next",
}


class WindowOutput:
    """OpenCV window sized to the monitor. ``position`` is the monitor's top-left
    (see ``screen_origin``). Content is letterboxed; the OS display mode is not changed."""

    def __init__(
        self,
        name: str = "avatarbooth",
        fullscreen: bool = True,
        rotate_deg: int = 0,
        position: tuple[int, int] = (0, 0),
        backend: Any = None,
        screen_size: tuple[int, int] | None = None,
    ) -> None:
        self.cv = backend or cv2
        self.name, self.rotate_deg = name, rotate_deg
        self.fullscreen = fullscreen
        self._pos = position
        self._screen_w, self._screen_h = screen_size or monitor_size()
        try:
            self.cv.namedWindow(name, self.cv.WINDOW_NORMAL)
        except cv2.error as e:
            raise OutputError(
                "OpenCV has no GUI (namedWindow not implemented). On Windows OpenCV 5.x "
                "wheels often ship without highgui; install a 4.x GUI build: "
                "uv pip install opencv-contrib-python==4.11.0.86"
            ) from e
        self.cv.moveWindow(name, int(position[0]), int(position[1]))
        self._apply_fullscreen()
        self.frames = 0

    def _apply_fullscreen(self) -> None:
        # Exclusive OpenCV fullscreen (WND_PROP_FULLSCREEN) changes the Windows display
        # mode to the frame size (e.g. 1080×1920). Resize the window to the monitor
        # instead and letterbox the 9:16 content.
        if self.fullscreen:
            w, h = self._screen_w, self._screen_h
        else:
            w, h = max(1, self._screen_w // 2), max(1, self._screen_h // 2)
        resize = getattr(self.cv, "resizeWindow", None)
        if callable(resize):
            resize(self.name, int(w), int(h))
        if self.fullscreen:
            self.cv.moveWindow(self.name, int(self._pos[0]), int(self._pos[1]))

    def write(self, frame: np.ndarray, timestamp_ms: int) -> list[str]:
        img = cv2.cvtColor(rotate(frame, self.rotate_deg), cv2.COLOR_RGB2BGR)
        if self.fullscreen:
            img = letterbox(img, self._screen_w, self._screen_h)
        self.cv.imshow(self.name, img)
        self.frames += 1
        keys = []
        code = self.cv.waitKeyEx(1)
        if code != -1 and code in KEYMAP:
            key = KEYMAP[code]
            if key == "fullscreen":
                self.fullscreen = not self.fullscreen
                self._apply_fullscreen()
            keys.append(key)
        return keys

    def close(self) -> None:
        self.cv.destroyWindow(self.name)


def screen_origin(index: int) -> tuple[int, int]:
    """Top-left of monitor ``index`` via the optional ``screeninfo`` package (MIT);
    (0, 0) for the primary monitor or when it is not installed."""
    if index == 0:
        return (0, 0)
    try:
        from screeninfo import get_monitors
    except ImportError as e:
        raise OutputError(
            "display.screen > 0 needs the optional 'screeninfo' package (MIT): "
            "uv pip install screeninfo"
        ) from e
    mons = get_monitors()
    if index >= len(mons):
        raise OutputError(f"display.screen={index} but only {len(mons)} monitor(s) found")
    return (mons[index].x, mons[index].y)


# ------------------------------------------------------------------------ null


class NullOutput:
    """Discards frames (after the display rotation, so the cost matches a real output).
    For benchmarks and soak tests, where encoding a file would distort the numbers."""

    def __init__(self, rotate_deg: int = 0) -> None:
        self.rotate_deg = rotate_deg
        self.frames = 0

    def write(self, frame: np.ndarray, timestamp_ms: int) -> list[str]:
        rotate(frame, self.rotate_deg)
        self.frames += 1
        return []

    def close(self) -> None:
        pass


# ------------------------------------------------------------------------ file


class FileOutput:
    """``.mp4`` (mp4v) / ``.avi`` (MJPG) video, or a PNG sequence when ``path`` is a
    directory (ends with ``/`` or has no suffix). Frame ``i`` sits at ``i * 1000 / fps``
    ms after the first frame's timestamp."""

    def __init__(self, path: str | Path, fps: float = 30.0, rotate_deg: int = 0) -> None:
        p = str(path)
        self.path = Path(p)
        self.fps, self.rotate_deg = float(fps), rotate_deg
        self.png = p.endswith("/") or self.path.suffix == ""
        if not self.png and self.path.suffix.lower() not in (".mp4", ".avi"):
            raise OutputError(f"unsupported output file type {self.path.suffix!r} (mp4/avi/dir)")
        self._writer: Any = None
        self._t0: int | None = None
        self._last: np.ndarray | None = None
        self.frames = 0  # frames in the file
        self.dropped = 0
        self.repeated = 0
        if self.png:
            self.path.mkdir(parents=True, exist_ok=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def _open(self, w: int, h: int) -> None:
        fourcc = cv2.VideoWriter_fourcc(*("mp4v" if self.path.suffix.lower() == ".mp4" else "MJPG"))
        self._writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (w, h))
        if not self._writer.isOpened():
            raise OutputError(f"cannot open video writer for {self.path}")

    def _emit(self, bgr: np.ndarray) -> None:
        if self.png:
            cv2.imwrite(str(self.path / f"{self.frames:06d}.png"), bgr)
        else:
            if self._writer is None:
                self._open(bgr.shape[1], bgr.shape[0])
            self._writer.write(bgr)
        self.frames += 1

    def write(self, frame: np.ndarray, timestamp_ms: int) -> list[str]:
        bgr = cv2.cvtColor(rotate(frame, self.rotate_deg), cv2.COLOR_RGB2BGR)
        if self._t0 is None:
            self._t0 = timestamp_ms
        index = int(round((timestamp_ms - self._t0) * self.fps / 1000.0))
        if index < self.frames:  # arrived early: the slot is already filled
            self.dropped += 1
            return []
        while self._last is not None and self.frames < index:  # gap: hold last frame
            self._emit(self._last)
            self.repeated += 1
        self._emit(bgr)
        self._last = bgr
        return []

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


# --------------------------------------------------------- Spout / Syphon / NDI


def _optional(module: str, package: str, platform_note: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise OutputError(
            f"output needs the optional package {package!r} ({platform_note}); "
            "see docs/DECISIONS.md D-25"
        ) from e


def _rgba(frame: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_RGB2RGBA))


class SpoutOutput:
    """Windows: share frames with TouchDesigner etc. via Spout (SpoutGL, BSD-3-Clause)."""

    def __init__(self, name: str = "avatarbooth", rotate_deg: int = 0, module: Any = None) -> None:
        self.spout = module or _optional("SpoutGL", "SpoutGL", "Windows only")
        self.gl_rgba = 0x1908  # GL_RGBA; avoids importing PyOpenGL just for the constant
        self.name, self.rotate_deg = name, rotate_deg
        self.sender = self.spout.SpoutSender()
        self.sender.setSenderName(name)

    def write(self, frame: np.ndarray, timestamp_ms: int) -> list[str]:
        img = _rgba(rotate(frame, self.rotate_deg))
        h, w = img.shape[:2]
        if not self.sender.sendImage(img.tobytes(), w, h, self.gl_rgba, False, 0):
            raise OutputError("Spout sendImage failed")
        self.sender.setFrameSync(self.name)
        return []

    def close(self) -> None:
        release = getattr(self.sender, "releaseSender", None)
        if callable(release):
            release()


class SyphonOutput:
    """macOS: share frames via Syphon (syphon-python, MIT; Metal server)."""

    def __init__(
        self,
        name: str = "avatarbooth",
        rotate_deg: int = 0,
        module: Any = None,
        utils: tuple[Any, Any] | None = None,
    ) -> None:
        self.syphon = module or _optional("syphon", "syphon-python", "macOS only")
        if utils is None:
            from syphon.utils.numpy import copy_image_to_mtl_texture
            from syphon.utils.raw import create_mtl_texture

            utils = (create_mtl_texture, copy_image_to_mtl_texture)
        self._create_texture, self._copy = utils
        self.rotate_deg = rotate_deg
        self.server = self.syphon.SyphonMetalServer(name)
        self.texture: Any = None
        self._size: tuple[int, int] | None = None

    def write(self, frame: np.ndarray, timestamp_ms: int) -> list[str]:
        img = _rgba(rotate(frame, self.rotate_deg))
        h, w = img.shape[:2]
        if self._size != (w, h):
            self.texture = self._create_texture(self.server.device, w, h)
            self._size = (w, h)
        self._copy(img, self.texture)
        self.server.publish_frame_texture(self.texture)
        return []

    def close(self) -> None:
        self.server.stop()


class NdiOutput:
    """Network video via NDI (ndi-python wrapper, MIT; NDI SDK under its own terms)."""

    def __init__(self, name: str = "avatarbooth", rotate_deg: int = 0, module: Any = None) -> None:
        self.ndi = module or _optional("NDIlib", "ndi-python", "NDI SDK runtime required")
        if not self.ndi.initialize():
            raise OutputError("NDI initialize() failed (is the NDI runtime installed?)")
        settings = self.ndi.SendCreate()
        settings.ndi_name = name
        self.sender = self.ndi.send_create(settings)
        if self.sender is None:
            raise OutputError("NDI send_create() failed")
        self.frame = self.ndi.VideoFrameV2()
        self.frame.FourCC = self.ndi.FOURCC_VIDEO_TYPE_BGRX
        self.rotate_deg = rotate_deg

    def write(self, frame: np.ndarray, timestamp_ms: int) -> list[str]:
        bgrx = np.ascontiguousarray(
            cv2.cvtColor(rotate(frame, self.rotate_deg), cv2.COLOR_RGB2BGRA)
        )
        self.frame.data = bgrx
        self.ndi.send_send_video_v2(self.sender, self.frame)
        return []

    def close(self) -> None:
        self.ndi.send_destroy(self.sender)
        self.ndi.destroy()


# --------------------------------------------------------------------- factory


def open_output(spec: str, display: Any = None, headless: bool = False) -> Output:
    """``window`` | ``spout`` | ``syphon`` | ``ndi`` | ``file:<path>`` (SPEC 4.15) | ``null``."""
    rot = int(getattr(display, "rotate", 0)) if display is not None else 0
    fps = float(getattr(display, "fps", 30)) if display is not None else 30.0
    if spec.startswith("file:"):
        return FileOutput(spec[len("file:") :], fps=fps, rotate_deg=rot)
    if spec == "null":
        return NullOutput(rotate_deg=rot)
    if spec == "window":
        if headless:
            raise OutputError("--headless cannot use the window output; use file:<path>")
        screen = int(getattr(display, "screen", 0)) if display is not None else 0
        return WindowOutput(
            rotate_deg=rot,
            position=screen_origin(screen),
            screen_size=monitor_size(screen),
        )
    if spec == "spout":
        return SpoutOutput(rotate_deg=rot)
    if spec == "syphon":
        return SyphonOutput(rotate_deg=rot)
    if spec == "ndi":
        return NdiOutput(rotate_deg=rot)
    raise ValueError(
        f"unknown output {spec!r} (window | spout | syphon | ndi | file:<path> | null)"
    )
