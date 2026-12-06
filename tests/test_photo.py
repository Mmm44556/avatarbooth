"""T-60: photo flow. Nothing is written without consent (file system intercepted);
retention purge with a fake clock; stored photo has no UI."""

from __future__ import annotations

import builtins
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.booth.app import BoothApp
from avb.booth.photo import PhotoStore
from avb.booth.theme import ThemeLibrary
from avb.config import load_config
from avb.core.capture import VideoSource
from avb.core.gestures import RaiseHand, TakePhoto
from avb.gen.passthrough import PassthroughGenerator
from fixture_vision import GroundTruthVision

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"display.width": 270, "display.height": 480, "gen.width": 144, "gen.height": 256}


class Clock:
    def __init__(self, t: float = 1_800_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class Null:
    frames = 0

    def write(self, frame, ts):
        return []

    def close(self):
        pass


class WriteSpy:
    """Intercepts every way the process could create or write a file."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.paths: list[str] = []
        real_open, real_os_open = builtins.open, os.open
        real_imwrite = cv2.imwrite
        real_write_bytes, real_replace = Path.write_bytes, Path.replace

        def spy_open(file, mode="r", *a, **k):
            if any(c in mode for c in "wax+"):
                self.paths.append(str(file))
            return real_open(file, mode, *a, **k)

        def spy_os_open(path, flags, *a, **k):
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                self.paths.append(str(path))
            return real_os_open(path, flags, *a, **k)

        monkeypatch.setattr(builtins, "open", spy_open)
        monkeypatch.setattr(os, "open", spy_os_open)
        monkeypatch.setattr(
            cv2,
            "imwrite",
            lambda p, *a, **k: (self.paths.append(str(p)), real_imwrite(p, *a, **k))[1],
        )
        monkeypatch.setattr(
            Path, "write_bytes", lambda s, d: (self.paths.append(str(s)), real_write_bytes(s, d))[1]
        )
        monkeypatch.setattr(
            Path, "replace", lambda s, t: (self.paths.append(str(t)), real_replace(s, t))[1]
        )


def _app(tmp_path: Path, synthetic_dir: Path, script, clock: Clock, mode: str = "lan_qr"):
    cfg = load_config(
        None,
        {
            "headless": True,
            "sync": True,
            "photo.share_mode": mode,
            "photo.directory": str(tmp_path / "photos"),
            "state.countdown_s": 1.0,
            **SMALL,
        },
    )
    fx = msf.load_fixture("crossing", synthetic_dir)
    store = PhotoStore(tmp_path / "photos", 24, clock=clock) if mode == "lan_qr" else None
    return BoothApp(
        cfg,
        source=VideoSource(fx.video),
        vision=GroundTruthVision(fx, script),
        generator=PassthroughGenerator(),
        output=Null(),
        themes=ThemeLibrary(ROOT / "themes"),
        photos=store,
    )


def _gest(photo_at: int, confirm_at: int | None):
    def script(fid, persons):
        if fid == photo_at:
            return [TakePhoto(persons[0].track_id, fid * 33)]
        if confirm_at is not None and fid == confirm_at:
            return [RaiseHand(persons[0].track_id, fid * 33, "right")]
        return []

    return script


@pytest.mark.parametrize("case", ["timeout", "declined", "no_request"])
def test_no_file_written_without_consent(
    tmp_path: Path, synthetic_dir: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    script = _gest(30, None) if case != "no_request" else _gest(-1, None)
    app = _app(tmp_path, synthetic_dir, script, Clock())
    spy = WriteSpy(monkeypatch)
    if case == "declined":
        app.run(max_frames=35)
        app.pending_keys = ["no"]
    app.run()
    app.close()
    assert spy.paths == []  # nothing at all, anywhere
    assert not (tmp_path / "photos").exists()
    assert app.last_photo is None


def test_consented_photo_is_saved_without_ui(
    tmp_path: Path, synthetic_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    app = _app(tmp_path, synthetic_dir, _gest(30, 40), clock)
    app.ui = __import__("avb.booth.ui", fromlist=["UIOverlay"]).UIOverlay(270, 480, "en")
    spy = WriteSpy(monkeypatch)
    app.run()
    app.close()
    files = sorted((tmp_path / "photos").iterdir())
    assert len(files) == 1 and files[0].suffix == ".jpg"
    assert all(str(tmp_path / "photos") in p for p in spy.paths)  # only the photo dir
    assert app.last_photo is not None and app.last_photo.path == files[0]
    saved = cv2.cvtColor(cv2.imread(str(files[0])), cv2.COLOR_BGR2RGB)
    assert saved.shape == app.last_capture.shape
    assert np.abs(saved.astype(int) - app.last_capture).mean() < 3  # = UI-free capture (JPEG)
    assert app.last_photo.expires_s == int(clock.t + 24 * 3600)


def test_display_only_mode_never_stores(
    tmp_path: Path, synthetic_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, synthetic_dir, _gest(30, 40), Clock(), mode="display_only")
    spy = WriteSpy(monkeypatch)
    app.run()
    app.close()
    assert app.last_capture is not None  # shown on screen during SHARE...
    assert spy.paths == [] and not (tmp_path / "photos").exists()  # ...never stored


def test_retention_purge_with_fake_clock(tmp_path: Path) -> None:
    clock = Clock()
    store = PhotoStore(tmp_path, retention_hours=24, clock=clock)
    img = np.full((32, 18, 3), 128, np.uint8)
    a = store.save(img, consent=True)
    clock.t += 3600
    b = store.save(img, consent=True)
    assert store.get(a.token) == a and store.get(b.token) == b
    assert store.purge() == 0
    clock.t += 23 * 3600 - 1
    assert store.purge() == 0 and store.get(a.token) is not None
    clock.t += 1  # a expires exactly 24 h after it was taken
    assert store.get(a.token) is None
    assert store.purge() == 1 and not a.path.exists() and b.path.exists()
    clock.t += 3600
    assert store.purge() == 1 and store.photos() == []
    with pytest.raises(PermissionError):
        store.save(img, consent=False)
    with pytest.raises(ValueError):
        PhotoStore(tmp_path, retention_hours=0)


def test_app_purges_expired_photos_on_its_own(tmp_path: Path, synthetic_dir: Path) -> None:
    clock = Clock()
    old = PhotoStore(tmp_path / "photos", 24, clock=Clock(clock.t - 25 * 3600))
    stale = old.save(np.zeros((8, 8, 3), np.uint8), consent=True)
    app = _app(tmp_path, synthetic_dir, _gest(-1, None), clock)
    app.run(max_frames=5)
    app.close()
    assert not stale.path.exists()


def test_tokens_are_random_and_unguessable(tmp_path: Path) -> None:
    store = PhotoStore(tmp_path, clock=Clock())
    toks = {store.save(np.zeros((4, 4, 3), np.uint8), True).token for _ in range(20)}
    assert len(toks) == 20 and all(len(t) >= 21 for t in toks)
    assert store.get("x" * 22) is None
