"""T-53: UI overlay + HUD. UI only on the screen output, never in photo captures."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.booth import ui as ui_mod
from avb.booth.app import BoothApp
from avb.booth.theme import ThemeLibrary
from avb.booth.ui import UIOverlay, UIView, find_font, hud_lines
from avb.config import load_config
from avb.core.capture import VideoSource
from avb.core.gestures import RaiseHand, TakePhoto
from avb.gen.passthrough import PassthroughGenerator
from fixture_vision import GroundTruthVision

ROOT = Path(__file__).resolve().parents[1]
W, H = 270, 480
SMALL = {"display.width": W, "display.height": H, "gen.width": 144, "gen.height": 256}


class Collect:
    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []
        self.keys: dict[int, list[str]] = {}

    def write(self, frame, ts):
        self.frames.append(frame.copy())
        return self.keys.get(len(self.frames) - 1, [])

    def close(self):
        pass


def _photo_script(fid, persons):
    if fid == 30:
        return [TakePhoto(persons[0].track_id, fid * 33)]
    if fid == 40:
        return [RaiseHand(persons[0].track_id, fid * 33, "right")]
    return []


def _run(synthetic_dir: Path, ui: bool, hud: bool = False, **over):
    cfg = load_config(
        None,
        {
            "headless": True,
            "sync": True,
            "hud": hud,
            "ui.language": "en",
            "state.countdown_s": 1.0,
            **SMALL,
            **over,
        },
    )
    fx = msf.load_fixture("crossing", synthetic_dir)
    out = Collect()
    app = BoothApp(
        cfg,
        source=VideoSource(fx.video),
        vision=GroundTruthVision(fx, _photo_script),
        generator=PassthroughGenerator(),
        output=out,
        themes=ThemeLibrary(ROOT / "themes"),
        ui=ui,
    )
    recs = []
    orig = app.process

    def process(*a):
        r = orig(*a)
        recs.append(r)
        return r

    app.process = process  # type: ignore[method-assign]
    app.run()
    app.close()
    return app, out, recs


def test_ui_only_on_screen_never_in_capture(synthetic_dir: Path) -> None:
    with_ui, shown, recs = _run(synthetic_dir, ui=True)
    raw_app, raw, _ = _run(synthetic_dir, ui=False)
    assert len(shown.frames) == len(raw.frames)
    cap_idx = next(i for i, r in enumerate(recs) if "capture_photo" in r.get("actions", []))
    # the capture equals the UI-free frame of that moment, bit for bit
    assert with_ui.last_capture is not None
    assert np.array_equal(with_ui.last_capture, raw.frames[cap_idx])
    assert np.array_equal(with_ui.last_capture, raw_app.last_capture)
    # ...while the screen showed something else (flash) at that frame
    assert np.abs(shown.frames[cap_idx].astype(int) - raw.frames[cap_idx]).mean() > 50
    # UI is visible on screen in every state that has UI
    for i, r in enumerate(recs):
        if r["state"] in ("IDLE", "LIVE", "CONSENT", "COUNTDOWN", "SHARE"):
            assert not np.array_equal(shown.frames[i], raw.frames[i]), (i, r["state"])


def test_hud_shows_previous_log_record(synthetic_dir: Path, monkeypatch) -> None:
    drawn: list[list[str]] = []
    real = ui_mod.draw_hud
    monkeypatch.setattr(
        ui_mod, "draw_hud", lambda img, lines: (drawn.append(lines), real(img, lines))
    )
    _, _, recs = _run(synthetic_dir, ui=True, hud=True)
    assert len(drawn) == len(recs) - 1  # frame 0 has no previous record yet
    for t, lines in enumerate(drawn, start=1):
        assert lines == hud_lines(recs[t - 1])
    live = next(r for r in recs if r["state"] == "LIVE" and "gen_latency_ms" in r)
    text = "\n".join(hud_lines(live))
    assert f"total {live['stages_ms']['total']:.1f} ms" in text
    assert f"generate {live['stages_ms']['generate']:.1f} ms" in text
    assert f"gen latency {live['gen_latency_ms']:.1f} ms" in text


def test_hud_key_toggles(synthetic_dir: Path) -> None:
    cfg = load_config(None, {"headless": True, "sync": True, "ui.language": "en", **SMALL})
    fx = msf.load_fixture("crossing", synthetic_dir)
    out = Collect()
    out.keys = {5: ["hud"]}
    app = BoothApp(
        cfg,
        source=VideoSource(fx.video),
        vision=GroundTruthVision(fx),
        generator=PassthroughGenerator(),
        output=out,
        themes=ThemeLibrary(ROOT / "themes"),
        ui=True,
    )
    app.run(max_frames=10)
    app.close()
    assert app.hud_on

    def hud_pixels(f: np.ndarray) -> int:  # green HUD text in the top-left corner
        r, g = f[:80, :150, 0].astype(int), f[:80, :150, 1].astype(int)
        return int(((g > 200) & (r < 170)).sum())

    assert hud_pixels(out.frames[3]) == 0 and hud_pixels(out.frames[8]) > 30


def test_texts_per_state_en() -> None:
    o = UIOverlay(W, H, language="en")
    texts = lambda v: [t.text for t in o.texts(v)]  # noqa: E731
    assert "Step in" in texts(UIView("IDLE"))[0]
    live = texts(UIView("LIVE", theme_name="Jade Tide FC"))
    assert live[0] == "Jade Tide FC" and any("hand" in t for t in live[1:])
    consent = texts(UIView("CONSENT", remaining_s=7.2, retention_hours=24))
    assert any("24 h" in t for t in consent) and any("(8 s)" in t for t in consent)
    assert [texts(UIView("COUNTDOWN", remaining_s=r))[0] for r in (2.9, 1.5, 0.2)] == [
        "3",
        "2",
        "1",
    ]
    assert texts(UIView("SHARE")) == ["Photo taken!", "Shown only, not stored"]  # T-61
    assert "please wait" in texts(UIView("MAINTENANCE"))[0]
    assert UIOverlay(W, H, language="en", hints=False).texts(UIView("LIVE", "X")) == [
        o.texts(UIView("LIVE", "X"))[0]
    ]
    frame = np.full((H, W, 3), 60, np.uint8)
    flash = o.render(frame, UIView("CAPTURE"))
    assert flash.mean() > 150 and frame.mean() == 60  # input untouched


def test_layer_cache_and_speed() -> None:
    o = UIOverlay(1080, 1920, language="en")
    v = UIView("LIVE", theme_name="Nebula Comets FC")
    assert o.layer(v) is o.layer(v)
    frame = np.full((1920, 1080, 3), 90, np.uint8)
    o.render(frame, v)
    t = []
    for _ in range(20):
        t0 = time.perf_counter()
        o.render(frame, v)
        t.append((time.perf_counter() - t0) * 1000)
    assert float(np.median(t)) < 5.0


def test_language_and_fonts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_font(str(tmp_path / "missing.ttf"))
    with pytest.raises(ValueError):
        UIOverlay(W, H, language="fr")
    o = UIOverlay(W, H, language="zh-TW")
    if o.font_path is None:
        assert o.language == "en"  # no CJK font: English fallback, never tofu boxes
    else:
        assert o.language == "zh-TW"
        layer = o.layer(UIView("IDLE"))[1]
        assert layer.max() > 0  # CJK text was rendered


def test_hud_input_inset_only_with_hud() -> None:
    o = UIOverlay(320, 180, language="en", hints=False)
    frame = np.zeros((180, 320, 3), np.uint8)
    inset = np.full((48, 84, 3), 200, np.uint8)
    view = UIView("LIVE", "X")
    plain = o.render(frame, view, None, hud_input=inset)
    assert plain[30:60, 240:300].max() < 50  # no HUD -> no inset
    shown = o.render(frame, view, {"stages_ms": {}}, hud_input=inset)
    assert shown[30:60, 240:300].mean() > 150  # top-right corner shows the input
    assert frame.max() == 0  # the composed frame (photos) is untouched
