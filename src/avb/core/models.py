"""Resolve model ids from ``models/manifest.toml`` to local files."""

from __future__ import annotations

import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


class ModelNotAvailable(FileNotFoundError):
    pass


def resolve_model(model_id: str, models_dir: str | Path = "models") -> Path:
    """Path of the weight file for ``model_id``; clear error if unknown or not downloaded."""
    models_dir = Path(models_dir)
    manifest = models_dir / "manifest.toml"
    if not manifest.is_file():
        raise ModelNotAvailable(f"model manifest not found: {manifest}")
    entries = tomllib.loads(manifest.read_text(encoding="utf-8")).get("model", [])
    for e in entries:
        if e.get("id") == model_id:
            path = models_dir / e["file"]
            if not path.is_file():
                raise ModelNotAvailable(
                    f"model {model_id!r} not downloaded ({path}); "
                    "run: uv run python tools/fetch_models.py"
                )
            return path
    raise ModelNotAvailable(f"model id {model_id!r} is not listed in {manifest}")


def resolve_model_ref(ref: str, models_dir: str | Path = "models") -> str:
    """Generation weights (D-06): a manifest id of a downloaded Hugging Face snapshot
    (``hf_repo`` entries, e.g. ``sd15-base``) becomes its local folder ``models/hf/<id>``;
    anything else (a path, or an HF repo id during development) is returned unchanged.

    Raises :class:`ModelNotAvailable` when the id is in the manifest but not downloaded or
    not approved, so a missing weight fails with the command that fixes it.
    """
    if not ref:
        return ref
    models_dir = Path(models_dir)
    manifest = models_dir / "manifest.toml"
    if not manifest.is_file():
        return ref
    for e in tomllib.loads(manifest.read_text(encoding="utf-8")).get("model", []):
        if e.get("id") != ref:
            continue
        if e.get("approved") is not True:
            raise ModelNotAvailable(f"model {ref!r} is not approved (docs/DECISIONS.md D-06)")
        path = models_dir / e["file"]
        missing = [f for f in e.get("files", {}) if not (path / f).is_file()]
        if e.get("hf_repo") and (not path.is_dir() or missing):
            flag = " --generation" if e.get("group") == "generation" else ""
            raise ModelNotAvailable(
                f"model {ref!r} not downloaded ({path}); "
                f"run: uv run python tools/fetch_models.py{flag}"
            )
        if not e.get("hf_repo") and not path.is_file():
            raise ModelNotAvailable(
                f"model {ref!r} not downloaded ({path}); run: uv run python tools/fetch_models.py"
            )
        return str(path)
    return ref
