"""T-61: share modes. LAN page serves only unexpired photos via random-token links."""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.booth.app import BoothApp
from avb.booth.photo import PhotoStore
from avb.booth.share import ShareServer, lan_address, qr_image
from avb.booth.theme import ThemeLibrary
from avb.booth.ui import UIOverlay, UIView
from avb.config import load_config
from avb.core.capture import VideoSource
from avb.core.gestures import RaiseHand, TakePhoto
from avb.gen.passthrough import PassthroughGenerator
from fixture_vision import GroundTruthVision

ROOT = Path(__file__).resolve().parents[1]


class Clock:
    def __init__(self) -> None:
        self.t = 1_800_000_000.0

    def __call__(self) -> float:
        return self.t


def _get(url: str) -> tuple[int, bytes, dict]:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


@pytest.fixture
def served(tmp_path: Path):
    clock = Clock()
    store = PhotoStore(tmp_path, retention_hours=1, clock=clock)
    srv = ShareServer(store, "127.0.0.1", 0, host="127.0.0.1")
    yield store, srv, clock
    srv.close()


def test_valid_link_serves_page_and_photo(served) -> None:
    store, srv, _ = served
    img = np.zeros((64, 36, 3), np.uint8)
    img[:, :18] = (255, 0, 0)
    photo = store.save(img, consent=True)
    url = srv.url(photo.token)
    assert url == f"http://127.0.0.1:{srv.port}/p/{photo.token}"
    code, body, headers = _get(url)
    assert code == 200 and f"/p/{photo.token}.jpg".encode() in body
    assert headers["Cache-Control"] == "no-store" and headers["Referrer-Policy"] == "no-referrer"
    code, jpg, headers = _get(url + ".jpg")
    assert code == 200 and headers["Content-Type"] == "image/jpeg"
    dec = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert dec.shape == (64, 36, 3) and dec[30, 5, 2] > 200  # red (BGR) on the left


def test_expired_unknown_and_other_paths_are_404(served) -> None:
    store, srv, clock = served
    photo = store.save(np.zeros((8, 8, 3), np.uint8), consent=True)
    base = f"http://127.0.0.1:{srv.port}"
    for path in (
        "/",
        "/p/",
        "/p/" + "A" * 22,
        "/photos",
        f"/{photo.path.name}",
        f"/p/{photo.token}/../..",
        "/p/../" + photo.path.name,
    ):
        assert _get(base + path)[0] == 404, path
    assert _get(srv.url(photo.token))[0] == 200
    clock.t += 3600  # expires after the retention period, even before purge runs
    assert _get(srv.url(photo.token))[0] == 404
    assert _get(srv.url(photo.token) + ".jpg")[0] == 404


def test_qr_encodes_the_link() -> None:
    url = "http://192.168.0.10:8765/p/" + "x" * 22
    q = qr_image(url, 300)
    assert q.shape == (300, 300, 3)
    assert cv2.QRCodeDetector().detectAndDecode(q)[0] == url
    assert lan_address().count(".") == 3


def test_share_screen_shows_qr_or_display_only_text() -> None:
    o = UIOverlay(540, 960, language="en")
    url = "http://10.0.0.5:8765/p/" + "t" * 22
    frame = np.full((960, 540, 3), 80, np.uint8)
    shown = o.render(frame, UIView("SHARE", share_url=url, retention_hours=24))
    assert cv2.QRCodeDetector().detectAndDecode(shown)[0] == url
    texts = [t.text for t in o.texts(UIView("SHARE", share_url=url, retention_hours=24))]
    assert any("24 h" in t for t in texts)
    only = [t.text for t in o.texts(UIView("SHARE"))]
    assert any("not stored" in t for t in only)
    assert cv2.QRCodeDetector().detectAndDecode(o.render(frame, UIView("SHARE")))[0] == ""


def test_app_lan_qr_flow_end_to_end(tmp_path: Path, synthetic_dir: Path) -> None:
    def script(fid, persons):
        if fid == 30:
            return [TakePhoto(persons[0].track_id, fid * 33)]
        if fid == 40:
            return [RaiseHand(persons[0].track_id, fid * 33, "right")]
        return []

    class Collect:
        frames: list = []

        def write(self, f, ts):
            self.frames.append(f)
            return []

        def close(self):
            pass

    cfg = load_config(
        None,
        {
            "headless": True,
            "sync": True,
            "ui.language": "en",
            "photo.share_mode": "lan_qr",
            "state.countdown_s": 1.0,
            "display.width": 540,
            "display.height": 960,
            "gen.width": 144,
            "gen.height": 256,
        },
    )
    store = PhotoStore(tmp_path, 24)
    srv = ShareServer(store, "127.0.0.1", 0, host="127.0.0.1")
    fx = msf.load_fixture("crossing", synthetic_dir)
    out = Collect()
    app = BoothApp(
        cfg,
        source=VideoSource(fx.video),
        vision=GroundTruthVision(fx, script),
        generator=PassthroughGenerator(),
        output=out,
        themes=ThemeLibrary(ROOT / "themes"),
        ui=True,
        photos=store,
        share=srv,
    )
    app.run()
    app.close()  # also stops the server
    assert app.last_photo is not None
    decoded = {cv2.QRCodeDetector().detectAndDecode(f)[0] for f in out.frames[-10:]}
    assert srv.url(app.last_photo.token) in decoded  # the SHARE screen links to it
    assert app.last_photo.path.exists()
