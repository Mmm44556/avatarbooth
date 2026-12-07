"""On-screen UI and HUD (T-53).

The UI is drawn on a *copy* of the composed frame, only for the screen output. The
composed frame itself (``BoothApp.last_frame``) and photo captures never contain UI.

- Text layers (idle title, theme name, hints, consent text, countdown digit, ...) are
  rendered once per distinct content into an RGBA layer and cached; per frame only the
  layer's rows are alpha-blended. Text uses Pillow with a CJK-capable font (config
  ``ui.font``, else ``assets/fonts/``, else common system fonts); without one, the UI
  falls back to English drawn with OpenCV's built-in font. Fonts are never bundled.
- The HUD (operators, toggled with H) shows the previous frame's log record (the current
  frame's own timings are not complete until it has been written), drawn with OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from avb.booth.compositor import blend_over, row_spans

STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "idle_title": "Step in and become a football star!",
        "idle_sub": "Stand in front of the screen",
        "hint_theme": "Raise your left / right hand: change team",
        "hint_photo": "Frame your face with both hands: take a photo",
        "consent_title": "Take a photo?",
        "consent_body": "Kept on this device for {hours} h, then deleted.",
        "consent_yes": "Raise your hand to agree ({secs} s)",
        "share_title": "Photo taken!",
        "share_scan": "Scan to download (valid {hours} h)",
        "share_display_only": "Shown only, not stored",
        "maintenance": "Getting ready... please wait",
        "camera_lost": "Camera reconnecting... please wait",
    },
    "zh-TW": {
        "idle_title": "走近一點，變身足球明星！",
        "idle_sub": "請站到螢幕前",
        "hint_theme": "舉左手／右手：換隊伍",
        "hint_photo": "雙手比框：拍照",
        "consent_title": "要拍照嗎？",
        "consent_body": "照片只存在本機 {hours} 小時，之後自動刪除。",
        "consent_yes": "舉手表示同意（{secs} 秒）",
        "share_title": "拍好了！",
        "share_scan": "掃描 QR code 下載（{hours} 小時內有效）",
        "share_display_only": "僅顯示，不會儲存",
        "maintenance": "準備中，請稍候…",
        "camera_lost": "相機重新連線中，請稍候…",
    },
}

FONT_CANDIDATES = (
    "assets/fonts",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msjh.ttc",
    "C:/Windows/Fonts/msyh.ttc",
)


def find_font(configured: str = "") -> str | None:
    if configured:
        if not Path(configured).is_file():
            raise FileNotFoundError(f"ui.font not found: {configured}")
        return configured
    for cand in FONT_CANDIDATES:
        p = Path(cand)
        if p.is_dir():
            fonts = sorted(f for f in p.iterdir() if f.suffix.lower() in (".ttf", ".otf", ".ttc"))
            if fonts:
                return str(fonts[0])
        elif p.is_file():
            return str(p)
    return None


@dataclass(frozen=True)
class UIView:
    """What the UI shows this frame (derived from the state machine)."""

    state: str
    theme_name: str = ""
    remaining_s: float = 0.0
    retention_hours: float = 24.0
    share_url: str = ""  # SHARE in lan_qr mode: QR code target; empty = display only


@dataclass(frozen=True)
class _Text:
    text: str
    size: float  # fraction of frame height
    y: float  # center, fraction of frame height
    color: tuple[int, int, int] = (255, 255, 255)
    box: bool = True  # dark rounded backdrop for readability


class UIOverlay:
    def __init__(
        self, width: int, height: int, language: str = "zh-TW", font: str = "", hints: bool = True
    ) -> None:
        self.w, self.h = width, height
        self.font_path = find_font(font)
        if language not in STRINGS:
            raise ValueError(f"ui.language must be one of {sorted(STRINGS)}")
        # CJK text needs a real font; OpenCV's built-in font is ASCII only
        self.language = language if (self.font_path or language == "en") else "en"
        self.s = STRINGS[self.language]
        self.hints = hints
        self._cache: dict[tuple, tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]] = {}
        self._pil_fonts: dict[int, Any] = {}

    # ------------------------------------------------------------- text layers

    def texts(self, v: UIView) -> list[_Text]:
        s = self.s
        if v.state == "IDLE":
            return [_Text(s["idle_title"], 0.04, 0.42), _Text(s["idle_sub"], 0.025, 0.5)]
        if v.state == "LIVE":
            out = [_Text(v.theme_name, 0.03, 0.06)] if v.theme_name else []
            if self.hints:
                out += [_Text(s["hint_theme"], 0.02, 0.80), _Text(s["hint_photo"], 0.02, 0.84)]
            return out
        if v.state == "CONSENT":
            hours = f"{v.retention_hours:g}"
            secs = str(int(np.ceil(v.remaining_s)))
            return [
                _Text(s["consent_title"], 0.04, 0.36),
                _Text(s["consent_body"].format(hours=hours), 0.022, 0.43),
                _Text(s["consent_yes"].format(secs=secs), 0.025, 0.49, (255, 230, 120)),
            ]
        if v.state == "COUNTDOWN":
            n = max(1, int(np.ceil(v.remaining_s)))
            return [_Text(str(n), 0.2, 0.45, box=False)]
        if v.state == "SHARE":
            if v.share_url:
                hours = f"{v.retention_hours:g}"
                return [
                    _Text(s["share_title"], 0.04, 0.12),
                    _Text(s["share_scan"].format(hours=hours), 0.022, 0.62),
                ]
            return [
                _Text(s["share_title"], 0.04, 0.12),
                _Text(s["share_display_only"], 0.022, 0.18),
            ]
        if v.state == "MAINTENANCE":
            return [_Text(s["maintenance"], 0.03, 0.5)]
        if v.state == "CAMERA_LOST":
            return [_Text(s["camera_lost"], 0.03, 0.5)]
        return []

    def _pil_font(self, px: int) -> Any:
        if px not in self._pil_fonts:
            from PIL import ImageFont

            self._pil_fonts[px] = ImageFont.truetype(self.font_path, px)
        return self._pil_fonts[px]

    def _draw(self, layer: np.ndarray, t: _Text) -> None:
        px = max(10, int(t.size * self.h))
        cy = int(t.y * self.h)
        if self.font_path:
            from PIL import Image, ImageDraw

            img = Image.fromarray(layer, "RGBA")
            d = ImageDraw.Draw(img)
            font = self._pil_font(px)
            x0, y0, x1, y1 = d.textbbox((0, 0), t.text, font=font)
            tw, th = x1 - x0, y1 - y0
            x, y = (self.w - tw) // 2 - x0, cy - th // 2 - y0
            if t.box:
                pad = px // 3
                d.rounded_rectangle(
                    (x + x0 - pad, y + y0 - pad, x + x1 + pad, y + y1 + pad),
                    radius=pad,
                    fill=(0, 0, 0, 150),
                )
            d.text((x, y), t.text, font=font, fill=(*t.color, 255))
            layer[:] = np.asarray(img)
            return
        scale = px / 30.0
        thick = max(1, int(scale * 2))
        (tw, th), base = cv2.getTextSize(t.text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
        x, y = (self.w - tw) // 2, cy + th // 2
        if t.box:
            pad = px // 3
            cv2.rectangle(
                layer, (x - pad, y - th - pad), (x + tw + pad, y + base + pad), (0, 0, 0, 150), -1
            )
        cv2.putText(
            layer,
            t.text,
            (x, y),
            cv2.FONT_HERSHEY_DUPLEX,
            scale,
            (*t.color, 255),
            thick,
            cv2.LINE_AA,
        )

    def layer(self, v: UIView) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
        texts = self.texts(v)
        qr = v.share_url if v.state == "SHARE" else ""
        key = (tuple(texts), qr)
        if key not in self._cache:
            rgba = np.zeros((self.h, self.w, 4), np.uint8)
            for t in texts:
                self._draw(rgba, t)
            if qr:
                from avb.booth.share import qr_image

                size = int(min(self.w, self.h) * 0.4)
                x, y = (self.w - size) // 2, int(self.h * 0.66)
                y = min(y, self.h - size)
                rgba[y : y + size, x : x + size, :3] = qr_image(qr, size)
                rgba[y : y + size, x : x + size, 3] = 255
            alpha = rgba[..., 3].astype(np.float32) / 255.0
            self._cache[key] = (np.ascontiguousarray(rgba[..., :3]), alpha, row_spans(alpha))
            if len(self._cache) > 64:  # countdown / consent seconds create a few variants
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    # ------------------------------------------------------------------ render

    def render(
        self,
        frame: np.ndarray,
        v: UIView,
        hud: dict[str, Any] | None = None,
        hud_input: np.ndarray | None = None,
    ) -> np.ndarray:
        """A new frame with the UI (and HUD, if given) on top; ``frame`` is not modified.

        ``hud_input``: the image sent to the generator, shown as a corner inset with the
        HUD so operators can tell a dark / backlit camera from a generation artefact."""
        if v.state == "CAPTURE":  # camera flash
            out = cv2.addWeighted(frame, 0.3, np.full_like(frame, 255), 0.7, 0.0)
        else:
            out = frame.copy()
            rgb, alpha, rows = self.layer(v)
            for y0, y1 in rows:
                out[y0:y1] = blend_over(out[y0:y1], rgb[y0:y1], alpha[y0:y1])
        if hud is not None:
            draw_hud(out, hud_lines(hud))
            if hud_input is not None:
                draw_inset(out, hud_input, "gen input")
        return out


def hud_lines(rec: dict[str, Any]) -> list[str]:
    """HUD text from one log record (the same numbers as the JSON log)."""
    st = rec.get("stages_ms", {})
    total = st.get("total", 0.0)
    lines = [
        f"frame {rec.get('frame_id')}  {rec.get('state')}  people {rec.get('persons')}",
        f"theme {rec.get('theme')}",
        f"total {total:.1f} ms",
    ]
    for k in ("vision", "conditioning", "generate", "safety", "temporal", "composite", "output"):
        if k in st:
            lines.append(f"{k} {st[k]:.1f} ms")
    if "gen_latency_ms" in rec:
        skipped = " (skipped)" if rec.get("gen_skipped") else ""
        lines.append(f"gen latency {rec['gen_latency_ms']:.1f} ms{skipped}")
    if rec.get("safety") == "blocked":
        lines.append(f"SAFETY BLOCKED (score {rec.get('safety_score', '-')})")
    if "gen_error" in rec:
        lines.append(f"gen error: {str(rec['gen_error'])[:40]}")
    return lines


def draw_inset(img: np.ndarray, inset: np.ndarray, label: str, frac: float = 0.28) -> None:
    """Draw ``inset`` (any size, RGB) in the top-right corner of ``img``, in place."""
    h, w = img.shape[:2]
    iw = max(16, int(w * frac))
    ih = max(16, int(iw * inset.shape[0] / max(inset.shape[1], 1)))
    ih = min(ih, h // 2)
    m = max(4, w // 100)
    x0, y0 = w - iw - m, int(h * 0.12)
    y0 = min(y0, h - ih - m)
    img[y0 : y0 + ih, x0 : x0 + iw] = cv2.resize(inset, (iw, ih), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih), (120, 255, 120), 2)
    scale = max(0.4, h / 1920 * 0.9)
    cv2.putText(
        img,
        label,
        (x0 + 6, y0 + int(24 * scale / 0.9)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (120, 255, 120),
        1,
        cv2.LINE_AA,
    )


def draw_hud(img: np.ndarray, lines: list[str]) -> None:
    scale = max(0.4, img.shape[0] / 1920 * 0.9)
    lh = int(28 * scale / 0.9)
    h = lh * len(lines) + lh // 2
    w = int(img.shape[1] * 0.55)
    sub = img[:h, :w]
    sub[:] = (sub.astype(np.uint16) * 2 // 5).astype(np.uint8)  # darken backdrop
    for i, line in enumerate(lines):
        cv2.putText(
            img,
            line,
            (10, lh * (i + 1)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (120, 255, 120),
            1,
            cv2.LINE_AA,
        )
