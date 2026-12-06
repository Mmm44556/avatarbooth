"""Download model weights listed in ``models/manifest.toml`` and verify their sha256 (T-03).

- Entries without ``url`` (e.g. generation weights awaiting D-06) are skipped.
- Every entry must have a ``license``; downloadable entries must have ``sha256``.
- A file already present with the right hash is not downloaded again.
- A file present with the wrong hash is re-downloaded (reported).
- A download whose hash does not match is deleted and reported; exit code 1.

Downloads go to a temporary file in the destination folder and are renamed into place
only after the hash matches, so an interrupted run never leaves a bad file behind.

Hugging Face entries (generation weights, D-06): ``hf_repo`` + ``revision`` (a pinned
commit) + a ``[model.files]`` table mapping each file to ``sha256:<hex>`` (LFS files) or
``sha1:<hex>`` (small files, git blob hash). Only the listed files are fetched (e.g. the
full-precision diffusers weights the StreamDiffusion wrapper loads, not every variant in
the repo) into ``models/<file>/``. ``drop_components`` removes pipeline parts we never use
from ``model_index.json`` after it has been verified (e.g. the safety checker: content
safety is booth/safety.py). Entries with ``group = "generation"`` are only fetched with
``--generation`` (the NVIDIA host); ``optional = true`` entries only when named in
``--only``. An existing file counts as present when its size matches (``--verify``
re-hashes everything).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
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


HF_URL = "https://huggingface.co/{repo}/resolve/{rev}/{path}"
_HASH = re.compile(r"^(sha256:[0-9a-f]{64}|sha1:[0-9a-f]{40})$")


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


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
        if e.get("hf_repo"):
            if not re.fullmatch(r"[0-9a-f]{40}", str(e.get("revision", ""))):
                problems.append(f"{mid}: 'hf_repo' needs 'revision' = a 40-hex commit")
            files = e.get("files") or {}
            if not files:
                problems.append(f"{mid}: 'hf_repo' needs a [model.files] table")
            bad = [f for f, h in files.items() if not _HASH.match(str(h))]
            if bad:
                problems.append(f"{mid}: file hash must be sha256:<64 hex> or sha1:<40 hex>: {bad}")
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


def _verify(path: Path, spec: str) -> tuple[bool, str]:
    algo, expected = spec.split(":", 1)
    actual = sha256_file(path) if algo == "sha256" else git_blob_sha1(path.read_bytes())
    return actual == expected, actual


def _drop_components(index: Path, names: list[str]) -> None:
    data = json.loads(index.read_text(encoding="utf-8"))
    for n in names:
        if n in data:
            data[n] = [None, None]  # diffusers: component not loaded
    index.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def fetch_hf_entry(
    entry: dict[str, Any], models_dir: Path, timeout: float = 600.0, verify: bool = False
) -> Outcome:
    mid, repo, rev = entry["id"], entry["hf_repo"], entry["revision"]
    root = models_dir / entry["file"]
    drop = list(entry.get("drop_components", []))
    downloaded = present = 0
    for rel, spec in entry["files"].items():
        dest = root / rel
        patched = rel == "model_index.json" and bool(drop)
        if dest.is_file():
            size = (entry.get("sizes") or {}).get(rel)
            if patched:  # verified before patching; its hash changed on purpose
                ok = True
            elif verify:
                ok = _verify(dest, spec)[0]
            else:  # fast check; the hash was verified when it was downloaded
                ok = size is None or dest.stat().st_size == size
            if ok:
                present += 1
                continue
        url = HF_URL.format(repo=repo, rev=rev, path=rel)
        try:
            tmp, _ = _download(url, dest, timeout)
        except Exception as e:  # network / HTTP errors
            return Outcome(mid, "error", f"download failed from {url}: {e}")
        ok, actual = _verify(tmp, spec)
        if not ok:
            tmp.unlink(missing_ok=True)
            return Outcome(mid, "error", f"hash mismatch for {url}: expected {spec}, got {actual}")
        os.replace(tmp, dest)
        if patched:
            _drop_components(dest, drop)
        downloaded += 1
    if downloaded:
        return Outcome(mid, "downloaded", f"{root} ({downloaded} new, {present} present)")
    return Outcome(mid, "present", str(root))


def fetch_entry(
    entry: dict[str, Any], models_dir: Path, timeout: float = 60.0, verify: bool = False
) -> Outcome:
    mid = entry["id"]
    if entry.get("hf_repo"):
        return fetch_hf_entry(entry, models_dir, max(timeout, 600.0), verify)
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
    manifest: Path,
    models_dir: Path,
    only: list[str] | None = None,
    timeout: float = 60.0,
    generation: bool = False,
    verify: bool = False,
) -> list[Outcome]:
    entries = load_entries(manifest)
    if only:
        unknown = set(only) - {e["id"] for e in entries}
        if unknown:
            raise FetchError(f"unknown model id(s): {', '.join(sorted(unknown))}")
        entries = [e for e in entries if e["id"] in only]
    out = []
    for e in entries:
        if not only and e.get("optional"):
            out.append(Outcome(e["id"], "skipped", "optional (fetch with --only)"))
        elif not only and e.get("group") == "generation" and not generation:
            out.append(Outcome(e["id"], "skipped", "generation weight (fetch with --generation)"))
        elif e.get("approved") is not True and e.get("group") == "generation":
            out.append(Outcome(e["id"], "skipped", "not approved (D-06)"))
        else:
            out.append(fetch_entry(e, models_dir, timeout, verify))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=ROOT / "models" / "manifest.toml")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--only", nargs="+", metavar="ID", help="fetch only these model ids")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument(
        "--generation",
        action="store_true",
        help="also fetch the generation weights (~7 GB; for the NVIDIA host)",
    )
    ap.add_argument("--verify", action="store_true", help="re-hash files that are present")
    args = ap.parse_args(argv)
    try:
        outcomes = fetch_all(
            args.manifest, args.models_dir, args.only, args.timeout, args.generation, args.verify
        )
    except FetchError as e:
        print(f"fetch_models: {e}", file=sys.stderr)
        return 1
    for o in outcomes:
        stream = sys.stderr if o.status == "error" else sys.stdout
        print(f"{o.status:10s} {o.id}  {o.detail}", file=stream)
    return 1 if any(o.status == "error" for o in outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
