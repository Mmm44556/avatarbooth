"""T-03: model download tool (local HTTP server, no internet)."""

from __future__ import annotations

import hashlib
import http.server
import threading
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest

import check_licenses
import fetch_models as fm

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = b"fake-model-weights" * 1000
SHA = hashlib.sha256(PAYLOAD).hexdigest()


class _Server:
    def __init__(self) -> None:
        self.hits: Counter[str] = Counter()
        self.files: dict[str, bytes] = {"/a.task": PAYLOAD, "/b.task": b"other"}
        hits, files = self.hits, self.files

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                hits[self.path] += 1
                body = files.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def server() -> Iterator[_Server]:
    s = _Server()
    yield s
    s.httpd.shutdown()


def _manifest(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "manifest.toml"
    p.write_text(body)
    return p


def _entry(mid: str, url: str, sha: str = SHA, file: str | None = None) -> str:
    return (
        f'[[model]]\nid = "{mid}"\nfile = "{file or "mp/" + mid + ".task"}"\nurl = "{url}"\n'
        f'sha256 = "{sha}"\nsource = "https://example.invalid"\nlicense = "Apache-2.0"\n'
        "approved = true\n\n"
    )


def test_download_and_no_repeat(tmp_path: Path, server: _Server) -> None:
    m = _manifest(tmp_path, _entry("a", server.url + "/a.task"))
    models = tmp_path / "models"
    first = fm.fetch_all(m, models)
    assert [o.status for o in first] == ["downloaded"]
    assert (models / "mp" / "a.task").read_bytes() == PAYLOAD
    second = fm.fetch_all(m, models)
    assert [o.status for o in second] == ["present"]
    assert server.hits["/a.task"] == 1  # not downloaded again


def test_hash_mismatch_errors_and_leaves_no_file(tmp_path: Path, server: _Server) -> None:
    m = _manifest(tmp_path, _entry("b", server.url + "/b.task"))  # b.task != SHA
    models = tmp_path / "models"
    (out,) = fm.fetch_all(m, models)
    assert out.status == "error" and "sha256 mismatch" in out.detail and SHA in out.detail
    assert list((models / "mp").iterdir()) == []  # temp file cleaned up, nothing renamed
    assert fm.main(["--manifest", str(m), "--models-dir", str(models)]) == 1


def test_corrupt_existing_file_is_replaced(tmp_path: Path, server: _Server) -> None:
    m = _manifest(tmp_path, _entry("a", server.url + "/a.task"))
    dest = tmp_path / "models" / "mp" / "a.task"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"truncated")
    (out,) = fm.fetch_all(m, tmp_path / "models")
    assert out.status == "downloaded" and "re-downloaded" in out.detail
    assert fm.sha256_file(dest) == SHA


def test_http_error_reported(tmp_path: Path, server: _Server) -> None:
    m = _manifest(tmp_path, _entry("gone", server.url + "/missing.task"))
    (out,) = fm.fetch_all(m, tmp_path / "models")
    assert out.status == "error" and "404" in out.detail


def test_entries_without_url_skipped_and_only(tmp_path: Path, server: _Server) -> None:
    body = _entry("a", server.url + "/a.task") + (
        '[[model]]\nid = "gen-base"\nfile = "gen/base.safetensors"\n'
        'source = "https://example.invalid"\nlicense = "Apache-2.0"\napproved = false\n'
    )
    m = _manifest(tmp_path, body)
    outs = {o.id: o.status for o in fm.fetch_all(m, tmp_path / "models")}
    assert outs == {"a": "downloaded", "gen-base": "skipped"}
    assert [o.id for o in fm.fetch_all(m, tmp_path / "models", only=["gen-base"])] == ["gen-base"]
    with pytest.raises(fm.FetchError, match="nope"):
        fm.fetch_all(m, tmp_path / "models", only=["nope"])


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ('[[model]]\nid = "x"\nfile = "x.task"\nurl = "http://h/x"\nsha256 = "00"\n', "license"),
        ('[[model]]\nid = "y"\nfile = "y.task"\nurl = "http://h/y"\nlicense = "MIT"\n', "sha256"),
    ],
)
def test_invalid_manifest(tmp_path: Path, body: str, match: str) -> None:
    with pytest.raises(fm.FetchError, match=match):
        fm.load_entries(_manifest(tmp_path, body))


def test_real_manifest_is_complete() -> None:
    entries = fm.load_entries(ROOT / "models" / "manifest.toml")  # raises if incomplete
    assert entries, "manifest should list the MediaPipe models"
    for e in entries:
        assert e["license"], e["id"]
        if e.get("url"):
            # downloadable = approved, non-generation weights only (generation waits for D-06)
            assert len(e["sha256"]) == 64 and e["approved"] is True, e["id"]
            assert e["file"].split("/")[0] in ("mediapipe", "safety"), e["id"]
    ids = {e["id"] for e in entries}
    assert {"mp-pose-full", "mp-selfie-multiclass", "mp-face-landmarker"} <= ids
    policy = check_licenses.Policy.load(ROOT / "tools" / "license_policy.toml")
    assert check_licenses.check_manifest(entries, policy) == []
