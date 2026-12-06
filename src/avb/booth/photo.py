"""Photo storage with retention (SPEC 4.10, T-60).

Only the final composed frame (no UI) is stored, only after on-screen consent, and only
when the share mode stores photos at all (``photo.share_mode = "lan_qr"``; the default
``display_only`` shows the photo and stores nothing). Files are deleted automatically
after ``photo.retention_hours``.

File name = ``<expires_unix_s>_<token>.jpg``: the expiry is part of the name, so purging
needs no index (nothing to corrupt or lose) and works across restarts. The token is a
random URL-safe secret (128 bit); it doubles as the share-link key (T-61), so it must
never be written to logs.
"""

from __future__ import annotations

import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_NAME = re.compile(r"^(\d{10,})_([A-Za-z0-9_-]{16,})\.jpg$")


@dataclass(frozen=True)
class Photo:
    token: str
    path: Path
    expires_s: int

    def valid(self, now_s: float) -> bool:
        return now_s < self.expires_s and self.path.is_file()


class PhotoStore:
    def __init__(
        self,
        directory: str | Path = "photos",
        retention_hours: float = 24.0,
        clock: Callable[[], float] = time.time,
        jpeg_quality: int = 92,
    ) -> None:
        if retention_hours <= 0:
            raise ValueError("photo.retention_hours must be > 0")
        self.dir = Path(directory)
        self.retention_s = retention_hours * 3600.0
        self.clock = clock
        self.jpeg_quality = jpeg_quality

    def save(self, frame: np.ndarray, consent: bool) -> Photo:
        """Store one composed RGB frame. ``consent`` must be True (explicit, on screen)."""
        if consent is not True:
            raise PermissionError("photos are stored only after explicit on-screen consent")
        self.dir.mkdir(parents=True, exist_ok=True)
        token = secrets.token_urlsafe(16)
        expires = int(self.clock() + self.retention_s)
        path = self.dir / f"{expires}_{token}.jpg"
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not ok:
            raise OSError("JPEG encoding failed")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(buf.tobytes())
        tmp.replace(path)  # atomic: a half-written photo is never served
        return Photo(token, path, expires)

    def photos(self) -> list[Photo]:
        if not self.dir.is_dir():
            return []
        out = []
        for f in sorted(self.dir.iterdir()):
            m = _NAME.match(f.name)
            if m:
                out.append(Photo(m.group(2), f, int(m.group(1))))
        return out

    def get(self, token: str) -> Photo | None:
        """The photo for ``token`` if it exists and has not expired."""
        now = self.clock()
        for p in self.photos():
            if secrets.compare_digest(p.token, token) and p.valid(now):
                return p
        return None

    def purge(self) -> int:
        """Delete expired photos (and stale partial writes). Returns how many."""
        now = self.clock()
        n = 0
        for p in self.photos():
            if now >= p.expires_s:
                p.path.unlink(missing_ok=True)
                n += 1
        if self.dir.is_dir():
            for part in self.dir.glob("*.part"):
                if now - part.stat().st_mtime > 60:
                    part.unlink(missing_ok=True)
                    n += 1
        return n
