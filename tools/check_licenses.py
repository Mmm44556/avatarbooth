"""License gate for `make check` (T-02).

1. Installed Python packages: GPL/AGPL/LGPL/non-commercial/unknown licenses fail,
   unless an override with a reason is listed in ``tools/license_policy.toml``.
2. ``models/manifest.toml``: every weight needs source / license / approval status;
   denied or unknown licenses fail; unapproved weights must not be referenced by the
   default config, ``config.example.toml`` or any shipped theme (``themes/*/theme.toml``).

Exit code 0 = OK, 1 = violations (each printed with the offending package / model id).
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MODEL_FIELDS = ("id", "file", "source", "license", "approved")
LONG_LICENSE_TEXT = 100  # longer `License:` fields are full texts, not names


# --------------------------------------------------------------------------- policy


@dataclass
class Policy:
    deny_patterns: list[re.Pattern[str]]
    allow: set[str]
    allow_models: set[str]
    exempt: set[str]
    overrides: dict[str, dict[str, str]]

    @classmethod
    def load(cls, path: Path) -> Policy:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        overrides = {_norm_pkg(k): v for k, v in data.get("packages", {}).items()}
        for name, ov in overrides.items():
            if not ov.get("license") or not ov.get("reason"):
                raise ValueError(f"policy override for {name!r} needs 'license' and 'reason'")
        return cls(
            deny_patterns=[re.compile(p, re.IGNORECASE) for p in data.get("deny_patterns", [])],
            allow={s.casefold() for s in data.get("allow", [])},
            allow_models={s.casefold() for s in data.get("allow_models", [])},
            exempt={_norm_pkg(s) for s in data.get("exempt", [])},
            overrides=overrides,
        )

    def classify_term(self, term: str, *, model: bool = False) -> str:
        """Return 'denied', 'allowed' or 'unknown' for a single license name / SPDX id."""
        if any(p.search(term) for p in self.deny_patterns):
            return "denied"
        key = term.strip().casefold()
        if key in self.allow or (model and key in self.allow_models):
            return "allowed"
        return "unknown"


def _norm_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


# ----------------------------------------------------------- SPDX-ish expressions

_OPERATOR = re.compile(r"\s(?:OR|AND|WITH)\s|/", re.IGNORECASE)
_TOKEN = re.compile(r"\(|\)|\s+(?:OR|AND|WITH)\s+|\s*/\s*", re.IGNORECASE)


def _tokenize(expr: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    for m in _TOKEN.finditer(expr):
        if expr[pos : m.start()].strip():
            tokens.append(expr[pos : m.start()].strip())
        tok = m.group().strip().upper()
        tokens.append("OR" if tok == "/" else tok)
        pos = m.end()
    if expr[pos:].strip():
        tokens.append(expr[pos:].strip())
    return tokens


_RANK = {"allowed": 0, "unknown": 1, "denied": 2}


def evaluate(expr: str, policy: Policy, *, model: bool = False) -> tuple[str, str]:
    """Evaluate a license expression. Returns (status, offending_term).

    ``A OR B`` passes if either alternative passes (we may choose); ``A AND B`` needs
    both; ``X WITH exception`` is judged on X. A `/` between names is treated as OR.
    """
    expr = expr.strip()
    whole = policy.classify_term(expr, model=model)
    # Plain names (no operators) may contain parentheses, e.g. trove names like
    # "GNU General Public License v3 (GPLv3)": judge them as one term.
    if whole == "allowed" or not _OPERATOR.search(expr):
        return (whole, expr)
    tokens = _tokenize(expr)
    pos = 0
    rank = _RANK

    def worst(a: tuple[str, str], b: tuple[str, str]) -> tuple[str, str]:
        return a if rank[a[0]] >= rank[b[0]] else b

    def best(a: tuple[str, str], b: tuple[str, str]) -> tuple[str, str]:
        return a if rank[a[0]] <= rank[b[0]] else b

    def parse_or() -> tuple[str, str]:
        nonlocal pos
        res = parse_and()
        while pos < len(tokens) and tokens[pos] == "OR":
            pos += 1
            res = best(res, parse_and())
        return res

    def parse_and() -> tuple[str, str]:
        nonlocal pos
        res = parse_atom()
        while pos < len(tokens) and tokens[pos] == "AND":
            pos += 1
            res = worst(res, parse_atom())
        return res

    def parse_atom() -> tuple[str, str]:
        nonlocal pos
        if pos >= len(tokens):
            return ("unknown", expr)
        tok = tokens[pos]
        pos += 1
        if tok == "(":
            res = parse_or()
            if pos < len(tokens) and tokens[pos] == ")":
                pos += 1
            return res
        res = (policy.classify_term(tok, model=model), tok)
        if pos < len(tokens) and tokens[pos] == "WITH":
            pos += 2  # skip the exception id
        return res

    if not tokens:
        return ("unknown", expr)
    result = parse_or()
    if pos != len(tokens):
        return ("unknown", expr)
    return result


# ------------------------------------------------------------------ packages


@dataclass
class PackageInfo:
    name: str
    version: str
    expression: str | None = None
    license_field: str | None = None
    classifiers: list[str] = field(default_factory=list)

    @classmethod
    def from_dist(cls, dist: metadata.Distribution) -> PackageInfo:
        m = dist.metadata
        return cls(
            name=m["Name"],
            version=m["Version"],
            expression=m.get("License-Expression"),
            license_field=m.get("License"),
            classifiers=[
                c.split("::")[-1].strip()
                for c in (m.get_all("Classifier") or [])
                if c.startswith("License ::") and c.count("::") >= 2
            ],
        )

    def detected_license(self) -> str | list[str] | None:
        """License from metadata: PEP 639 expression > trove classifiers > short field.

        Classifiers come back as a list of alternatives (any one may be chosen).
        """
        if self.expression:
            return self.expression.strip()
        if self.classifiers:
            return list(self.classifiers)
        lf = (self.license_field or "").strip()
        if lf and "\n" not in lf and len(lf) <= LONG_LICENSE_TEXT and lf.upper() != "UNKNOWN":
            return lf
        return None


def installed_packages() -> list[PackageInfo]:
    seen: dict[str, PackageInfo] = {}
    for dist in metadata.distributions():
        info = PackageInfo.from_dist(dist)
        seen.setdefault(_norm_pkg(info.name), info)
    return sorted(seen.values(), key=lambda p: _norm_pkg(p.name))


def check_packages(packages: Iterable[PackageInfo], policy: Policy) -> list[str]:
    errors = []
    for pkg in packages:
        key = _norm_pkg(pkg.name)
        if key in policy.exempt:
            continue
        override = policy.overrides.get(key)
        lic = override["license"] if override else pkg.detected_license()
        label = f"package {pkg.name} {pkg.version}"
        if lic is None:
            errors.append(f"{label}: license unknown (no usable metadata); add an override")
            continue
        if isinstance(lic, list):
            results = [(policy.classify_term(c), c) for c in lic]
            status, term = min(results, key=lambda r: _RANK[r[0]])
            lic = " OR ".join(lic)
        else:
            status, term = evaluate(lic, policy)
        if status == "denied":
            errors.append(f"{label}: license {lic!r} is not allowed (matched {term!r})")
        elif status == "unknown":
            errors.append(f"{label}: license {lic!r} not in allow list (unknown term {term!r})")
    return errors


# -------------------------------------------------------------------- models


def load_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return list(tomllib.loads(path.read_text(encoding="utf-8")).get("model", []))


def check_manifest(models: list[dict[str, Any]], policy: Policy) -> list[str]:
    errors = []
    seen: set[str] = set()
    for i, entry in enumerate(models):
        mid = entry.get("id") or f"<entry #{i + 1}>"
        missing = [f for f in REQUIRED_MODEL_FIELDS if entry.get(f) in (None, "")]
        if missing:
            errors.append(f"model {mid}: missing field(s) {', '.join(missing)}")
        if mid in seen:
            errors.append(f"model {mid}: duplicate id")
        seen.add(mid)
        if "approved" in entry and not isinstance(entry["approved"], bool):
            errors.append(f"model {mid}: 'approved' must be true/false")
        lic = entry.get("license")
        if lic:
            status, term = evaluate(str(lic), policy, model=True)
            if status == "denied":
                errors.append(f"model {mid}: license {lic!r} is not allowed (matched {term!r})")
            elif status == "unknown":
                errors.append(
                    f"model {mid}: license {lic!r} not in allow list (unknown term {term!r})"
                )
    return errors


def _strings(obj: Any, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path, obj


def _is_model_key(path: str) -> bool:
    leaf = re.sub(r"\[\d+\]$", "", path.rsplit(".", 1)[-1]).lower()
    return leaf in ("model", "models", "weights") or leaf.endswith(("_model", "_models"))


def default_config_sources(root: Path) -> list[tuple[str, Any]]:
    """Configs that ship as defaults: AppConfig defaults, config.example.toml, themes."""
    sources: list[tuple[str, Any]] = []
    sys.path.insert(0, str(root / "src"))
    try:
        from avb.config import AppConfig

        sources.append(("AppConfig defaults", dataclasses.asdict(AppConfig())))
    finally:
        sys.path.pop(0)
    example = root / "config.example.toml"
    if example.is_file():
        sources.append((example.name, tomllib.loads(example.read_text(encoding="utf-8"))))
    for theme in sorted((root / "themes").glob("*/theme.toml")):
        rel = theme.relative_to(root).as_posix()
        sources.append((rel, tomllib.loads(theme.read_text(encoding="utf-8"))))
    return sources


def check_references(models: list[dict[str, Any]], sources: list[tuple[str, Any]]) -> list[str]:
    by_ref: dict[str, dict[str, Any]] = {}
    for m in models:
        for ref in (m.get("id"), m.get("file")):
            if ref:
                by_ref[str(ref)] = m
                by_ref.setdefault(Path(str(ref)).name, m)
    errors = []
    for src_name, data in sources:
        for path, value in _strings(data):
            entry = by_ref.get(value) or by_ref.get(Path(value).name)
            if entry is not None:
                if entry.get("approved") is not True:
                    errors.append(
                        f"{src_name}: {path} = {value!r} references unapproved model "
                        f"{entry.get('id')!r}"
                    )
            elif _is_model_key(path) and value:
                errors.append(
                    f"{src_name}: {path} = {value!r} is not registered in models/manifest.toml"
                )
    return errors


# ---------------------------------------------------------------------- main


def run(
    root: Path = ROOT,
    policy_path: Path | None = None,
    manifest_path: Path | None = None,
    packages: Iterable[PackageInfo] | None = None,
) -> list[str]:
    policy = Policy.load(policy_path or root / "tools" / "license_policy.toml")
    models = load_manifest(manifest_path or root / "models" / "manifest.toml")
    pkgs = list(installed_packages() if packages is None else packages)
    return (
        check_packages(pkgs, policy)
        + check_manifest(models, policy)
        + check_references(models, default_config_sources(root))
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--policy", type=Path)
    ap.add_argument("--manifest", type=Path)
    args = ap.parse_args(argv)
    errors = run(args.root, args.policy, args.manifest)
    if errors:
        print(f"check_licenses: {len(errors)} problem(s):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    n_pkgs = len(installed_packages())
    n_models = len(load_manifest(args.manifest or args.root / "models" / "manifest.toml"))
    print(f"check_licenses: OK ({n_pkgs} packages, {n_models} model entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
