"""T-40: theme.toml validation, brand blocklist, demo themes, hot reload."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

import make_demo_themes
from avb.booth.theme import (
    BRAND_SAFE_NEGATIVE,
    ThemeError,
    ThemeLibrary,
    find_blocked,
    load_blocklist,
    load_theme,
)
from avb.config import AppConfig

ROOT = Path(__file__).resolve().parents[1]
THEMES = ROOT / "themes"
DEMO_IDS = ["ember_foxes", "jade_tide", "nebula_comets"]

MINIMAL = """name = "Test Rovers"
[generation]
prompt = "a football player in a plain green jersey"
"""


def _theme(tmp_path: Path, toml: str, bg: bool = True, tid: str = "t") -> Path:
    d = tmp_path / tid
    d.mkdir(parents=True, exist_ok=True)
    (d / "theme.toml").write_text(toml, encoding="utf-8")
    if bg:
        cv2.imwrite(str(d / "background.png"), np.zeros((32, 18, 3), np.uint8))
    return d


def test_demo_themes_are_valid() -> None:
    lib = ThemeLibrary(THEMES)
    assert lib.ids == DEMO_IDS and not lib.errors
    assert AppConfig().theme in lib.ids  # default theme exists
    for t in lib.themes.values():
        assert t.params.negative_prompt.startswith(BRAND_SAFE_NEGATIVE)
        assert t.params.theme_id == t.id and t.params.prompt
        assert t.background is not None and t.background.shape == (1920, 1080, 3)
        assert t.overlay is not None and t.overlay.shape == (1920, 1080, 4)
        assert t.overlay[960, 540, 3] == 0  # transparent center
        assert t.preview is not None
        assert [c.kind for c in t.params.controlnets] == list(t.controls)
    ember = lib.get("ember_foxes")
    assert ember.mode == "full_frame"
    assert ember.appearance == "camera"
    assert [(c.kind, c.weight) for c in ember.params.controlnets] == [("pose", 0.8)]
    nebula = lib.get("nebula_comets")
    assert nebula.mode == "full_frame" and nebula.appearance == "camera"
    assert nebula.character is None
    assert nebula.params.strength == 0.7
    assert lib.next_id("nebula_comets") == "ember_foxes"  # wraps around
    assert lib.next_id("jade_tide", -1) == "ember_foxes"


def test_minimal_theme_defaults(tmp_path: Path) -> None:
    t = load_theme(_theme(tmp_path, MINIMAL), blocklist=[])
    assert t.name == "Test Rovers" and t.mode == "person_on_plate"
    assert t.controls == ("pose",) and t.params.strength == 0.5 and t.params.steps == 2
    assert t.appearance == "camera" and t.character is None
    assert t.overlay is None and t.preview is None and t.look.feather_px == 8


@pytest.mark.parametrize(
    ("toml", "match"),
    [
        ('[generation]\nprompt = "x"\n', "missing required key 'name'"),
        ('name = "A"\n', "missing required key 'generation.prompt'"),
        (MINIMAL + 'strength = "high"\n', r"generation\.strength must be float, got str"),
        (MINIMAL + "steps = 2.5\n", r"generation\.steps must be int, got float"),
        (MINIMAL + "strenght = 0.5\n", r"unknown key 'generation\.strenght'"),
        ('colour = "red"\n' + MINIMAL, "unknown key 'colour'"),
        (MINIMAL + "strength = 1.5\n", r"generation\.strength must be in"),
        (MINIMAL + "steps = 9\n", r"generation\.steps must be in"),
        (MINIMAL + 'controls = ["normal"]\n', "unknown kind 'normal'"),
        (MINIMAL + 'appearance = "swap"\n', "generation.appearance must be one of"),
        (
            MINIMAL + 'appearance = "character"\ncontrols = ["pose", "canny"]\n',
            "cannot use canny",
        ),
        (MINIMAL + '[[generation.controlnet]]\nkind = "canny"\n', "not in generation.controls"),
        (MINIMAL + '[[generation.lora]]\npath = "nope.safetensors"\n', "file not found"),
        ('mode = "split"\n' + MINIMAL, "mode must be one of"),
        (MINIMAL + "[look]\ntint = [300, 0, 0]\n", r"look\.tint must be"),
        (MINIMAL + "[look]\nfeather_px = true\n", r"look\.feather_px must be int, got bool"),
        ('name = "A"\ngeneration = "x"\n', r"\[generation\] must be a table"),
        ("name = \n", "invalid TOML"),
    ],
)
def test_validation_errors_are_clear(tmp_path: Path, toml: str, match: str) -> None:
    d = _theme(tmp_path, toml)
    with pytest.raises(ThemeError, match=match) as e:
        load_theme(d, blocklist=[])
    assert "theme.toml" in str(e.value)  # names the file


def test_character_appearance_loads_image(tmp_path: Path) -> None:
    d = _theme(tmp_path, MINIMAL + 'appearance = "character"\n')
    with pytest.raises(ThemeError, match=r"layout\.character: file not found"):
        load_theme(d, blocklist=[])
    pink = np.full((20, 10, 3), (200, 30, 80), np.uint8)
    cv2.imwrite(str(d / "character.png"), cv2.cvtColor(pink, cv2.COLOR_RGB2BGR))
    t = load_theme(d, blocklist=[])
    assert t.appearance == "character" and t.character is not None
    assert t.character.shape[2] == 3 and t.character[0, 0].tolist() == [200, 30, 80]


def test_layout_files(tmp_path: Path) -> None:
    with pytest.raises(ThemeError, match=r"layout\.background: file not found"):
        load_theme(_theme(tmp_path, MINIMAL, bg=False), blocklist=[])
    t = load_theme(_theme(tmp_path, 'mode = "full_frame"\n' + MINIMAL, bg=False, tid="ff"), [])
    assert t.background is None  # full_frame does not need a plate
    d = _theme(tmp_path, MINIMAL, tid="ov")
    cv2.imwrite(str(d / "overlay.png"), np.zeros((8, 8, 3), np.uint8))  # no alpha
    with pytest.raises(ThemeError, match="alpha channel"):
        load_theme(d, blocklist=[])


def test_blocklist_matching() -> None:
    terms = load_blocklist(THEMES / "_blocklist.txt")
    assert "nike" in terms and "real madrid" in terms and "梅西" in terms
    assert find_blocked("A player in a NIKE shirt", terms) == ["nike"]
    assert find_blocked("real-madrid style kit", terms) == ["real madrid"]
    assert find_blocked("Real_Madrid", terms) == ["real madrid"]
    assert find_blocked("穿著梅西的球衣", terms) == ["梅西"]
    # whole words only for ASCII terms: no false positives inside other words
    assert find_blocked("pumpkin orange, nikel trim, inspired by arsenals of color", terms) == []
    for demo in DEMO_IDS:
        text = (THEMES / demo / "theme.toml").read_text(encoding="utf-8")
        assert find_blocked(text, terms) == []


def test_blocklisted_theme_fails(tmp_path: Path) -> None:
    terms = load_blocklist(THEMES / "_blocklist.txt")
    toml = MINIMAL.replace("plain green jersey", "Manchester-United jersey")
    with pytest.raises(ThemeError, match="blocklisted"):
        load_theme(_theme(tmp_path, toml), blocklist=terms)
    d = _theme(tmp_path, MINIMAL, tid="files")
    (d / "notes.md").write_text("logo idea: like Adidas stripes", encoding="utf-8")
    with pytest.raises(ThemeError, match="notes.md"):
        load_theme(d, blocklist=terms)
    d2 = _theme(tmp_path, MINIMAL, tid="fname")
    cv2.imwrite(str(d2 / "puma_logo.png"), np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ThemeError, match="puma_logo"):
        load_theme(d2, blocklist=terms)
    # the library picks up themes/_blocklist.txt by itself
    root = tmp_path / "lib"
    root.mkdir()
    (root / "_blocklist.txt").write_text("blockedco\n", encoding="utf-8")
    _theme(root, MINIMAL.replace("green", "BlockedCo"))
    with pytest.raises(ThemeError, match="blockedco"):
        ThemeLibrary(root)
    lib = ThemeLibrary(root, strict=False)
    assert lib.ids == [] and "blockedco" in lib.errors["t"]


def test_hot_reload(tmp_path: Path) -> None:
    root = tmp_path / "themes"
    shutil.copytree(THEMES / "jade_tide", root / "jade_tide")
    shutil.copy(THEMES / "_blocklist.txt", root / "_blocklist.txt")
    lib = ThemeLibrary(root)
    assert lib.poll() == []
    v0 = lib.get("jade_tide").params.params_version
    f = root / "jade_tide" / "theme.toml"
    f.write_text(f.read_text().replace("strength = 0.7", "strength = 0.6"))
    assert lib.poll() == ["jade_tide"]
    t = lib.get("jade_tide")
    assert t.params.strength == 0.6 and t.params.params_version == v0 + 1
    # a broken edit keeps the last good version running and reports the error
    f.write_text(f.read_text().replace("strength = 0.6", 'strength = "lots"'))
    assert lib.poll() == []
    assert lib.get("jade_tide").params.strength == 0.6 and "strength" in lib.errors["jade_tide"]
    assert lib.poll() == []  # not retried until the files change again
    f.write_text(f.read_text().replace('strength = "lots"', "strength = 0.4"))
    assert lib.poll() == ["jade_tide"] and not lib.errors
    # new theme folder appears
    shutil.copytree(THEMES / "ember_foxes", root / "ember_foxes")
    assert lib.poll() == ["ember_foxes"] and lib.ids == ["ember_foxes", "jade_tide"]
    with pytest.raises(ThemeError, match="available"):
        lib.get("nope")


def test_demo_theme_images_deterministic(tmp_path: Path) -> None:
    for run in ("a", "b"):
        make_demo_themes.main(["--themes-dir", str(tmp_path / run), "--only", "jade_tide"])
    for name in ("background.png", "overlay.png", "preview.png"):
        a = cv2.imread(str(tmp_path / "a" / "jade_tide" / name), cv2.IMREAD_UNCHANGED)
        b = cv2.imread(str(tmp_path / "b" / "jade_tide" / name), cv2.IMREAD_UNCHANGED)
        assert np.array_equal(a, b)
