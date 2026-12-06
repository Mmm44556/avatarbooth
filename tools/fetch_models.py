"""Download model weights listed in ``models/manifest.toml`` and verify their sha256 (T-03).

- Entries without ``url`` (e.g. generation weights awaiting D-06) are skipped.
- Every entry must have a ``license``; downloadable entries must have ``sha256``.
- A file already present with the right hash is not downloaded again.
- A file present with the wrong hash is re-downloaded (reported).
- A download whose hash does not match is deleted and reported; exit code 1.

Downloads go to a temporary file in the destination folder and are renamed into place
only after the hash matches, so an interrupted run never leaves a bad file behind.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1 << 20


class FetchError(RuntimeError):
    pass


@dataclass
class Outcome:
    id: str
    status: str  # "downloaded" | "present" | "skipped" | "error"
    detail: str = ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def load_entries(manifest: Path) -> list[dict[str, Any]]:
    entries = list(tomllib.loads(manifest.read_text(encoding="utf-8")).get("model", []))
    problems = []
    for i, e in enumerate(entries):
        mid = e.get("id") or f"<entry #{i + 1}>"
        if not e.get("license"):
            problems.append(f"{mid}: missing 'license'")
        if e.get("url") and not e.get("sha256"):
            problems.append(f"{mid}: has 'url' but no 'sha256'")
        if not e.get("file"):
            problems.append(f"{mid}: missing 'file'")
    if problems:
        raise FetchError("invalid manifest: " + "; ".join(problems))
    return entries


def _download(url: str, dest: Path, timeout: float) -> tuple[Path, str]:
    """Stream ``url`` into a temp file next to ``dest``; return (temp path, sha256)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=dest.parent)
    tmp = Path(tmp_name)
    h = hashlib.sha256()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "avb-fetch-models"})
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(req, timeout=timeout) as resp:
            for chunk in iter(lambda: resp.read(CHUNK), b""):
                h.update(chunk)
                f.write(chunk)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp, h.hexdigest()


def fetch_entry(entry: dict[str, Any], models_dir: Path, timeout: float = 60.0) -> Outcome:
    mid = entry["id"]
    url = entry.get("url")
    if not url:
        return Outcome(mid, "skipped", "no url (not downloadable yet)")
    expected = str(entry["sha256"]).lower()
    dest = models_dir / entry["file"]
    note = ""
    if dest.is_file():
        actual = sha256_file(dest)
        if actual == expected:
            return Outcome(mid, "present", str(dest))
        note = f"existing file had sha256 {actual}, re-downloaded; "
    try:
        tmp, actual = _download(url, dest, timeout)
    except Exception as e:  # network / HTTP errors
        return Outcome(mid, "error", f"{note}download failed from {url}: {e}")
    if actual != expected:
        tmp.unlink(missing_ok=True)
        return Outcome(
            mid, "error", f"{note}sha256 mismatch for {url}: expected {expected}, got {actual}"
        )
    os.replace(tmp, dest)
    return Outcome(mid, "downloaded", f"{note}{dest}")


def fetch_all(
    manifest: Path, models_dir: Path, only: list[str] | None = None, timeout: float = 60.0
) -> list[Outcome]:
    entries = load_entries(manifest)
    if only:
        unknown = set(only) - {e["id"] for e in entries}
        if unknown:
            raise FetchError(f"unknown model id(s): {', '.join(sorted(unknown))}")
        entries = [e for e in entries if e["id"] in only]
    return [fetch_entry(e, models_dir, timeout) for e in entries]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=ROOT / "models" / "manifest.toml")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--only", nargs="+", metavar="ID", help="fetch only these model ids")
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args(argv)
    try:
        outcomes = fetch_all(args.manifest, args.models_dir, args.only, args.timeout)
    except FetchError as e:
        print(f"fetch_models: {e}", file=sys.stderr)
        return 1
    for o in outcomes:
        stream = sys.stderr if o.status == "error" else sys.stdout
        print(f"{o.status:10s} {o.id}  {o.detail}", file=stream)
    return 1 if any(o.status == "error" for o in outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
