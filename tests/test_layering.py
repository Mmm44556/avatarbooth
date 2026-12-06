"""T-01: core must not import gen/booth; gen must not import booth."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "avb"

RULES = {
    "core": ("avb.gen", "avb.booth"),
    "gen": ("avb.booth",),
}


def _imports(path: Path, src: Path) -> list[str]:
    """Absolute module names imported by ``path`` (relative imports resolved)."""
    pkg_parts = list(path.relative_to(src.parent).parts[:-1])
    names: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            names.append(mod)
            names.extend(f"{mod}.{a.name}" for a in node.names)
    return names


def _violations(layer: str, src: Path = SRC) -> list[str]:
    bad = []
    for path in sorted((src / layer).rglob("*.py")):
        for name in _imports(path, src):
            for banned in RULES[layer]:
                if name == banned or name.startswith(banned + "."):
                    bad.append(f"{path.relative_to(src)} imports {name}")
    return bad


@pytest.mark.parametrize("layer", sorted(RULES))
def test_layering(layer: str) -> None:
    assert _violations(layer) == []


def test_checker_detects_violation(tmp_path: Path) -> None:
    fake = tmp_path / "avb"
    (fake / "core" / "sub").mkdir(parents=True)
    (fake / "core" / "bad.py").write_text("from ..booth import state\n")
    (fake / "core" / "sub" / "worse.py").write_text("import avb.gen.base\nfrom ... import gen\n")
    found = _violations("core", fake)
    assert any("bad.py imports avb.booth" in v for v in found)
    assert any("worse.py imports avb.gen" in v for v in found)
    assert "core/sub/worse.py imports avb.gen" in found  # `from ... import gen`
