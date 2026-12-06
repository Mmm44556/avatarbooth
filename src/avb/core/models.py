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
