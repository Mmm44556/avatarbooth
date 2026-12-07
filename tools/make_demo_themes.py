"""Draw the demo theme images (background / overlay / preview) procedurally.

Fictional teams only, drawn from shapes and gradients: no real brands, crests, sponsors
or players. ``theme.toml`` files are hand-written; this script only (re)draws images:

    uv run python tools/make_demo_themes.py            # all demo themes
    uv run python tools/make_demo_themes.py --only jade_tide
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W, H = 1080, 1920  # portrait LED wall (output default)


@dataclass(frozen=True)
class Demo:
    id: str
    name: str
    sky_top: tuple[int, int, int]
    sky_bottom: tuple[int, int, int]
    pitch: tuple[int, int, int]
    primary: tuple[int, int, int]
    secondary: tuple[int, int, int]
    emblem: str  # "comet" | "wave" | "flame"


DEMOS = (
    Demo(
        "nebula_comets",
        "NEBULA COMETS FC",
        (18, 10, 48),
        (88, 52, 140),
        (34, 110, 60),
        (70, 40, 160),
        (210, 210, 230),
        "comet",
    ),
    Demo(
        "jade_tide",
        "JADE TIDE FC",
        (120, 190, 235),
        (225, 240, 250),
        (52, 140, 70),
        (20, 150, 140),
        (245, 245, 245),
        "wave",
    ),
    Demo(
        "ember_foxes",
        "EMBER FOXES FC",
        (40, 20, 50),
        (240, 120, 60),
        (44, 100, 50),
        (235, 110, 30),
        (25, 25, 25),
        "flame",
    ),
)


def _vgrad(h: int, w: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> np.ndarray:
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    img = (1 - t) * np.array(top, np.float32) + t * np.array(bottom, np.float32)
    return np.repeat(img, w, axis=1).astype(np.uint8)


def background(d: Demo, w: int = W, h: int = H) -> np.ndarray:
    horizon = int(h * 0.55)
    img = _vgrad(h, w, d.sky_top, d.sky_bottom)
    # stands: darker bands with a crowd-like dotted texture (deterministic)
    stands = _vgrad(
        horizon - int(h * 0.30),
        w,
        tuple(c // 3 for c in d.primary),
        tuple(c // 2 for c in d.primary),
    )
    rng = np.random.default_rng(7)
    sh, sw = stands.shape[:2]
    cells = rng.integers(0, 4, (sh // 16 + 1, sw // 16 + 1), np.uint8) * 12  # crowd specks
    dots = np.kron(cells, np.ones((16, 16), np.uint8))[:sh, :sw, None]
    stands = cv2.add(stands, np.repeat(dots, 3, 2))
    img[int(h * 0.30) : horizon] = stands
    # floodlights
    for x in (w // 6, w * 5 // 6):
        cv2.circle(img, (x, int(h * 0.22)), 28, (255, 250, 230), -1, cv2.LINE_AA)
        glow = np.zeros_like(img)
        cv2.circle(glow, (x, int(h * 0.22)), 140, (90, 90, 70), -1, cv2.LINE_AA)
        img = cv2.add(img, cv2.GaussianBlur(glow, (0, 0), 50))
    # pitch with perspective stripes and lines
    pitch = _vgrad(h - horizon, w, tuple(int(c * 0.8) for c in d.pitch), d.pitch)
    for i in range(0, 12, 2):
        y0 = int((h - horizon) * (i / 12) ** 1.6)
        y1 = int((h - horizon) * ((i + 1) / 12) ** 1.6)
        pitch[y0:y1] = cv2.add(pitch[y0:y1], (12, 18, 12, 0))
    img[horizon:] = pitch
    white = (235, 240, 235)
    cv2.line(img, (0, horizon + 6), (w, horizon + 6), white, 4, cv2.LINE_AA)
    cv2.line(img, (w // 2 - 60, horizon + 6), (w // 2 - 420, h), white, 4, cv2.LINE_AA)
    cv2.line(img, (w // 2 + 60, horizon + 6), (w // 2 + 420, h), white, 4, cv2.LINE_AA)
    cv2.ellipse(img, (w // 2, int(h * 0.80)), (330, 90), 0, 0, 360, white, 4, cv2.LINE_AA)
    return img


def _emblem(canvas: np.ndarray, d: Demo, c: tuple[int, int], r: int) -> None:
    """A fictional geometric badge (shield + simple motif), RGBA canvas."""
    x, y = c
    shield = np.array(
        [[x - r, y - r], [x + r, y - r], [x + r, y + r // 3], [x, y + r], [x - r, y + r // 3]],
        np.int32,
    )
    cv2.fillPoly(canvas, [shield], (*d.primary, 255), cv2.LINE_AA)
    cv2.polylines(canvas, [shield], True, (*d.secondary, 255), 6, cv2.LINE_AA)
    col = (*d.secondary, 255)
    if d.emblem == "comet":
        cv2.circle(canvas, (x + r // 4, y - r // 5), r // 4, col, -1, cv2.LINE_AA)
        for k in range(3):
            cv2.line(
                canvas,
                (x + r // 4 - 10, y - r // 5 + 10),
                (x - r // 2 - k * 8, y + r // 3 + k * 12),
                col,
                5,
                cv2.LINE_AA,
            )
    elif d.emblem == "wave":
        xs = np.arange(x - r * 3 // 4, x + r * 3 // 4)
        for k in range(2):
            ys = y + k * r // 3 - r // 6 + (np.sin((xs - x) / r * 6.3) * r / 8).astype(int)
            cv2.polylines(
                canvas, [np.stack([xs, ys], 1).astype(np.int32)], False, col, 7, cv2.LINE_AA
            )
    else:  # flame
        flame = np.array(
            [
                [x, y - r * 2 // 3],
                [x + r // 3, y],
                [x + r // 6, y + r // 2],
                [x - r // 6, y + r // 2],
                [x - r // 3, y],
            ],
            np.int32,
        )
        cv2.fillPoly(canvas, [flame], col, cv2.LINE_AA)


def overlay(d: Demo, w: int = W, h: int = H) -> np.ndarray:
    """Scoreboard-style frame: opaque bottom bar + badge, transparent everywhere else."""
    ov = np.zeros((h, w, 4), np.uint8)
    bar_y = h - 220
    cv2.rectangle(ov, (40, bar_y), (w - 40, h - 60), (*d.primary, 230), -1, cv2.LINE_AA)
    cv2.rectangle(ov, (40, bar_y), (w - 40, h - 60), (*d.secondary, 255), 4, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(d.name, font, 2.0, 4)
    cv2.putText(
        ov,
        d.name,
        (w // 2 - tw // 2 + 60, bar_y + 80 + th // 2),
        font,
        2.0,
        (*d.secondary, 255),
        4,
        cv2.LINE_AA,
    )
    _emblem(ov, d, (140, bar_y + 80), 70)
    # thin corner brackets at the top
    for x0, sx in ((40, 1), (w - 40, -1)):
        cv2.line(ov, (x0, 60), (x0 + sx * 160, 60), (*d.secondary, 255), 6, cv2.LINE_AA)
        cv2.line(ov, (x0, 60), (x0, 220), (*d.secondary, 255), 6, cv2.LINE_AA)
    return ov


def preview(bg: np.ndarray, ov: np.ndarray) -> np.ndarray:
    a = ov[..., 3:].astype(np.float32) / 255.0
    comp = (bg * (1 - a) + ov[..., :3] * a).astype(np.uint8)
    return cv2.resize(comp, (W // 4, H // 4), interpolation=cv2.INTER_AREA)


def write(d: Demo, themes_dir: Path) -> None:
    out = themes_dir / d.id
    out.mkdir(parents=True, exist_ok=True)
    bg, ov = background(d), overlay(d)
    cv2.imwrite(
        str(out / "background.png"),
        cv2.cvtColor(bg, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_PNG_COMPRESSION, 9],
    )
    cv2.imwrite(
        str(out / "overlay.png"),
        cv2.cvtColor(ov, cv2.COLOR_RGBA2BGRA),
        [cv2.IMWRITE_PNG_COMPRESSION, 9],
    )
    cv2.imwrite(str(out / "preview.png"), cv2.cvtColor(preview(bg, ov), cv2.COLOR_RGB2BGR))
    # landscape screens (w > h) use these instead of cover-cropping the portrait frame
    cv2.imwrite(
        str(out / "background_landscape.png"),
        cv2.cvtColor(background(d, H, W), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_PNG_COMPRESSION, 9],
    )
    cv2.imwrite(
        str(out / "overlay_landscape.png"),
        cv2.cvtColor(overlay(d, H, W), cv2.COLOR_RGBA2BGRA),
        [cv2.IMWRITE_PNG_COMPRESSION, 9],
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--themes-dir", default=str(ROOT / "themes"))
    ap.add_argument("--only")
    args = ap.parse_args(argv)
    for d in DEMOS:
        if args.only in (None, d.id):
            write(d, Path(args.themes_dir))
            print(f"drew {d.id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
