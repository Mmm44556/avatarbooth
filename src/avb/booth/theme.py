"""Themes: ``themes/<id>/theme.toml`` + images (SPEC 4.9, T-40).

Schema (unknown keys and wrong types are errors; paths are relative to the theme folder)::

    name = "Nebula Comets FC"            # required, display name
    description = ""
    mode = "person_on_plate"             # | "person_on_camera" | "full_frame"

    [generation]
    prompt = "..."                       # required
    negative_prompt = ""                 # appended to the brand-safety defaults
    strength = 0.5                       # 0..1
    guidance_scale = 1.0
    seed = 42
    steps = 2
    appearance = "camera"                # only camera restyle (D-35); "character" is rejected
    controls = ["pose"]                  # SD1.5 ControlNet maps; V2 restyle ignores these
    [[generation.controlnet]]            # optional, overrides weight / model per kind
    kind = "pose"
    weight = 0.8
    model = ""                           # empty: gen.controlnet_<kind> from config
    [[generation.lora]]
    path = "lora.safetensors"
    weight = 0.8

    [look]
    tint = [40, 60, 200]                 # optional RGB grade
    tint_strength = 0.15
    feather_px = 8                       # mask feather (compositor, T-41)
    rim_light = 0.0                      # 0..1

    [layout]
    background = "background.png"        # required in person_on_plate mode
    overlay = "overlay.png"              # optional RGBA frame, drawn last
    preview = "preview.png"              # optional menu thumbnail
    background_landscape = "background_landscape.png"  # optional, used when output w > h
    overlay_landscape = "overlay_landscape.png"        # optional, used when output w > h

Brand safety: ``themes/_blocklist.txt`` (one term per line, ``#`` comments, maintained by
a human) lists real brands / clubs / players. A theme fails validation when any term
appears in its text files (theme.toml, *.txt, *.md) or file names. Matching ignores case
and treats spaces, ``-``, ``_`` and ``.`` alike; ASCII terms match whole words only.
Images cannot be scanned this way: their content stays a human review item (SPEC 7).
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from avb.gen.base import ControlNetSpec, LoraSpec, ThemeParams

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

BRAND_SAFE_NEGATIVE = "logo, text, watermark, brand, signature, sponsor, emblem, crest"
# person_on_plate: generated people over background.png; person_on_camera: generated
# people over the real camera background; full_frame: the whole generated image
MODES = ("person_on_plate", "person_on_camera", "full_frame")
APPEARANCES = ("camera",)
CONTROL_KINDS = ("pose", "canny", "depth")
TEXT_SUFFIXES = (".toml", ".txt", ".md")


class ThemeError(ValueError):
    """Invalid theme; the message names the file and the offending key."""


@dataclass(frozen=True)
class Look:
    tint: tuple[int, int, int] | None = None
    tint_strength: float = 0.0
    feather_px: int = 8
    rim_light: float = 0.0


@dataclass
class Theme:
    id: str
    name: str
    path: Path
    mode: str
    params: ThemeParams
    controls: tuple[str, ...]
    look: Look
    background: np.ndarray | None  # (H, W, 3) uint8 RGB
    overlay: np.ndarray | None  # (H, W, 4) uint8 RGBA
    preview: np.ndarray | None
    description: str = ""
    # landscape variants (output wider than tall); None -> the portrait asset is cover-cropped
    background_landscape: np.ndarray | None = None
    overlay_landscape: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ schema checks

_SCHEMA: dict[str, Any] = {
    "name": str,
    "description": str,
    "mode": str,
    "generation": {
        "prompt": str,
        "negative_prompt": str,
        "strength": float,
        "guidance_scale": float,
        "seed": int,
        "steps": int,
        "appearance": str,
        "controls": list,
        "controlnet": list,
        "lora": list,
    },
    "look": {"tint": list, "tint_strength": float, "feather_px": int, "rim_light": float},
    "layout": {
        "background": str,
        "overlay": str,
        "preview": str,
        "background_landscape": str,
        "overlay_landscape": str,
    },
}
_REQUIRED = ("name", "generation.prompt")


def _type_name(v: Any) -> str:
    return type(v).__name__


def _check(data: dict[str, Any], schema: dict[str, Any], where: Path, prefix: str = "") -> None:
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if key not in schema:
            known = ", ".join(sorted(schema))
            raise ThemeError(f"{where}: unknown key {dotted!r} (known: {known})")
        tp = schema[key]
        if isinstance(tp, dict):
            if not isinstance(value, dict):
                raise ThemeError(f"{where}: [{dotted}] must be a table, got {_type_name(value)}")
            _check(value, tp, where, dotted + ".")
            continue
        ok = isinstance(value, tp) and not (tp in (int, float) and isinstance(value, bool))
        if tp is float and isinstance(value, int) and not isinstance(value, bool):
            ok = True
        if not ok:
            raise ThemeError(
                f"{where}: {dotted} must be {tp.__name__}, got {_type_name(value)} ({value!r})"
            )


def _get(data: dict[str, Any], dotted: str) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _range(where: Path, key: str, v: float, lo: float, hi: float) -> float:
    if not lo <= v <= hi:
        raise ThemeError(f"{where}: {key} must be in [{lo}, {hi}], got {v}")
    return float(v)


# ---------------------------------------------------------------------- blocklist


def _norm(text: str) -> str:
    return re.sub(r"[\s_\-.]+", " ", text.lower()).strip()


def load_blocklist(path: Path) -> list[str]:
    if not path.is_file():
        return []
    terms = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            terms.append(_norm(line))
    return terms


def find_blocked(text: str, terms: list[str]) -> list[str]:
    hay = _norm(text)
    hits = []
    for term in terms:
        if term.isascii():
            if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", hay):
                hits.append(term)
        elif term in hay:
            hits.append(term)
    return hits


def check_blocklist(theme_dir: Path, terms: list[str]) -> None:
    if not terms:
        return
    for f in sorted(theme_dir.rglob("*")):
        rel = f.relative_to(theme_dir)
        hits = find_blocked(str(rel), terms)
        if f.is_file() and f.suffix.lower() in TEXT_SUFFIXES:
            hits += find_blocked(f.read_text(encoding="utf-8", errors="replace"), terms)
        if hits:
            raise ThemeError(
                f"{theme_dir / rel}: contains blocklisted term(s) {sorted(set(hits))} "
                "(themes/_blocklist.txt): themes must not use real brands, clubs or players"
            )


# ------------------------------------------------------------------------ loading


def _read_image(path: Path, alpha: bool) -> np.ndarray:
    flag = cv2.IMREAD_UNCHANGED if alpha else cv2.IMREAD_COLOR
    img = cv2.imread(str(path), flag)
    if img is None:
        raise ThemeError(f"{path}: cannot read image")
    if alpha:
        if img.ndim != 3 or img.shape[2] != 4:
            raise ThemeError(f"{path}: overlay needs an alpha channel (RGBA PNG)")
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_theme(
    theme_dir: str | Path, blocklist: list[str] | None = None, version: int = 0
) -> Theme:
    """Parse and validate one theme folder. Raises :class:`ThemeError`."""
    theme_dir = Path(theme_dir)
    toml_path = theme_dir / "theme.toml"
    if not toml_path.is_file():
        raise ThemeError(f"{theme_dir}: missing theme.toml")
    try:
        data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ThemeError(f"{toml_path}: invalid TOML: {e}") from e
    _check(data, _SCHEMA, toml_path)
    for key in _REQUIRED:
        if not _get(data, key):
            raise ThemeError(f"{toml_path}: missing required key {key!r}")
    if blocklist is None:
        blocklist = load_blocklist(theme_dir.parent / "_blocklist.txt")
    check_blocklist(theme_dir, blocklist)

    w = toml_path
    gen = data.get("generation", {})
    look_d = data.get("look", {})
    layout = data.get("layout", {})
    mode = data.get("mode", "person_on_plate")
    if mode not in MODES:
        raise ThemeError(f"{w}: mode must be one of {MODES}, got {mode!r}")

    appearance = gen.get("appearance", "camera")
    if appearance == "character":
        raise ThemeError(
            f"{w}: generation.appearance 'character' is removed; "
            "live restyle uses the camera (D-35)"
        )
    if appearance not in APPEARANCES:
        raise ThemeError(
            f"{w}: generation.appearance must be one of {APPEARANCES}, got {appearance!r}"
        )
    controls = tuple(gen.get("controls", ["pose"]))
    for c in controls:
        if c not in CONTROL_KINDS:
            raise ThemeError(f"{w}: generation.controls: unknown kind {c!r} {CONTROL_KINDS}")
    cn_over: dict[str, ControlNetSpec] = {}
    for i, item in enumerate(gen.get("controlnet", [])):
        where = f"generation.controlnet[{i}]"
        if not isinstance(item, dict):
            raise ThemeError(f"{w}: {where} must be a table")
        _check(item, {"kind": str, "weight": float, "model": str}, w, where + ".")
        kind = item.get("kind", "")
        if kind not in controls:
            raise ThemeError(f"{w}: {where}.kind {kind!r} is not in generation.controls")
        weight = _range(w, where + ".weight", item.get("weight", 1.0), 0.0, 2.0)
        cn_over[kind] = ControlNetSpec(kind, weight, item.get("model", ""))
    controlnets = tuple(cn_over.get(k, ControlNetSpec(k, 1.0)) for k in controls)

    loras = []
    for i, item in enumerate(gen.get("lora", [])):
        where = f"generation.lora[{i}]"
        if not isinstance(item, dict):
            raise ThemeError(f"{w}: {where} must be a table")
        _check(item, {"path": str, "weight": float}, w, where + ".")
        if not item.get("path"):
            raise ThemeError(f"{w}: {where}.path is required")
        lp = theme_dir / item["path"]
        if not lp.is_file():
            raise ThemeError(f"{w}: {where}.path: file not found: {lp}")
        loras.append(LoraSpec(str(lp), _range(w, where + ".weight", item.get("weight", 1.0), 0, 2)))

    tint = look_d.get("tint")
    if tint is not None:
        if len(tint) != 3 or not all(isinstance(c, int) and 0 <= c <= 255 for c in tint):
            raise ThemeError(f"{w}: look.tint must be [r, g, b] integers 0..255, got {tint!r}")
        tint = (int(tint[0]), int(tint[1]), int(tint[2]))
    look = Look(
        tint=tint,
        tint_strength=_range(w, "look.tint_strength", look_d.get("tint_strength", 0.0), 0, 1),
        feather_px=int(_range(w, "look.feather_px", look_d.get("feather_px", 8), 0, 200)),
        rim_light=_range(w, "look.rim_light", look_d.get("rim_light", 0.0), 0, 1),
    )

    neg = BRAND_SAFE_NEGATIVE
    if gen.get("negative_prompt"):
        neg = f"{neg}, {gen['negative_prompt']}"
    params = ThemeParams(
        theme_id=theme_dir.name,
        prompt=gen["prompt"],
        negative_prompt=neg,
        strength=_range(w, "generation.strength", gen.get("strength", 0.5), 0.01, 1.0),
        guidance_scale=_range(
            w, "generation.guidance_scale", gen.get("guidance_scale", 1.0), 0, 20
        ),
        seed=int(gen.get("seed", 42)),
        steps=int(_range(w, "generation.steps", gen.get("steps", 2), 1, 4)),
        lora=tuple(loras),
        controlnets=controlnets,
        tint=look.tint,
        tint_strength=look.tint_strength,
        params_version=version,
    )

    def image(key: str, alpha: bool, required: bool) -> np.ndarray | None:
        name = layout.get(key, f"{key}.png")
        p = theme_dir / name
        if not p.is_file():
            if required or key in layout:
                raise ThemeError(f"{w}: layout.{key}: file not found: {p}")
            return None
        return _read_image(p, alpha)

    return Theme(
        id=theme_dir.name,
        name=data["name"],
        path=theme_dir,
        mode=mode,
        params=params,
        controls=controls,
        look=look,
        background=image("background", False, mode == "person_on_plate"),
        overlay=image("overlay", True, False),
        preview=image("preview", False, False),
        description=data.get("description", ""),
        background_landscape=image("background_landscape", False, False),
        overlay_landscape=image("overlay_landscape", True, False),
    )


# ------------------------------------------------------------------------ library


def _is_theme_dir(p: Path) -> bool:
    return p.is_dir() and not p.name.startswith(("_", ".")) and (p / "theme.toml").is_file()


class ThemeLibrary:
    """All themes under ``themes_dir``, with mtime-based hot reload for development.

    ``poll()`` reloads themes whose files changed. A reload that fails validation keeps
    the previous version and records the error in ``errors`` (the booth keeps running).
    """

    def __init__(self, themes_dir: str | Path = "themes", strict: bool = True) -> None:
        self.root = Path(themes_dir)
        self.themes: dict[str, Theme] = {}
        self.errors: dict[str, str] = {}
        self._stamps: dict[str, tuple[Any, ...]] = {}
        self._versions: dict[str, int] = {}
        self._blocklist_stamp: Any = None
        for d in sorted(p for p in self.root.iterdir() if _is_theme_dir(p)):
            try:
                self._load(d)
            except ThemeError as e:
                if strict:
                    raise
                self.errors[d.name] = str(e)
        if not self.themes and strict:
            raise ThemeError(f"{self.root}: no valid themes")

    @property
    def ids(self) -> list[str]:
        return sorted(self.themes)

    def get(self, theme_id: str) -> Theme:
        if theme_id not in self.themes:
            raise ThemeError(f"unknown theme {theme_id!r}; available: {', '.join(self.ids)}")
        return self.themes[theme_id]

    def next_id(self, theme_id: str, step: int = 1) -> str:
        ids = self.ids
        i = ids.index(theme_id) if theme_id in ids else -1
        return ids[(i + step) % len(ids)]

    def _blocklist(self) -> list[str]:
        return load_blocklist(self.root / "_blocklist.txt")

    def _stamp(self, d: Path) -> tuple[Any, ...]:
        files = sorted(f for f in d.rglob("*") if f.is_file())
        bl = self.root / "_blocklist.txt"
        extra = [bl.stat().st_mtime_ns] if bl.is_file() else []
        return tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files) + tuple(extra)

    def _load(self, d: Path) -> Theme:
        version = self._versions.get(d.name, -1) + 1
        theme = load_theme(d, self._blocklist(), version)
        self.themes[d.name] = theme
        self._versions[d.name] = version
        self._stamps[d.name] = self._stamp(d)
        self.errors.pop(d.name, None)
        return theme

    def poll(self) -> list[str]:
        """Reload changed / new themes; return ids that now have a new version."""
        changed = []
        for d in sorted(p for p in self.root.iterdir() if _is_theme_dir(p)):
            stamp = self._stamp(d)
            if self._stamps.get(d.name) == stamp:
                continue
            self._stamps[d.name] = stamp  # do not retry a broken file every poll
            try:
                self._load(d)
                changed.append(d.name)
            except ThemeError as e:
                self.errors[d.name] = str(e)
        return changed
