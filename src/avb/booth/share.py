"""Photo sharing, "local network page + QR code" mode (SPEC 4.10, T-61).

A minimal HTTP server on the booth machine. The only URLs are
``/p/<token>`` (a small page with the photo and a download link) and
``/p/<token>.jpg`` (the photo). The token is the photo's 128-bit random secret from
:class:`PhotoStore`; anything else, unknown tokens and expired photos answer 404. No
listing, no other files. Responses are ``no-store`` and send no referrer.

This is plain HTTP on the venue LAN: the token keeps links unguessable, but anyone on
the same network who sees a link can open it until it expires. The final sharing method
is still open (D-09); "display only" (no server, nothing stored) is the default.
"""

from __future__ import annotations

import html
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np

from avb.booth.photo import PhotoStore

_PATH = re.compile(r"^/p/([A-Za-z0-9_-]{16,64})(\.jpg)?$")
_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}
_PAGE = """<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>avatarbooth</title>
<style>body{{margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center}}
img{{max-width:100%;max-height:85vh}}a{{color:#9cf;display:inline-block;margin:1em}}</style>
</head><body><img src="{img}" alt="photo"><br>
<a href="{img}" download="avatarbooth.jpg">下載 Download</a>
<p>{expires}</p></body></html>"""


def lan_address() -> str:
    """This machine's LAN IP (no packet is sent: UDP connect only picks a route)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return str(s.getsockname()[0])
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class ShareServer:
    def __init__(
        self, store: PhotoStore, bind: str = "0.0.0.0", port: int = 8765, host: str = ""
    ) -> None:
        self.store = store
        store_ref = store

        class Handler(BaseHTTPRequestHandler):
            server_version = "avb"
            sys_version = ""

            def log_message(self, *args: Any) -> None:  # never log tokens
                pass

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                for k, v in _HEADERS.items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                m = _PATH.match(self.path.split("?", 1)[0])
                photo = store_ref.get(m.group(1)) if m else None
                if photo is None:
                    self._send(404, b"not found", "text/plain; charset=utf-8")
                    return
                if m.group(2):  # type: ignore[union-attr]
                    self._send(200, photo.path.read_bytes(), "image/jpeg")
                    return
                import datetime as dt

                exp = dt.datetime.fromtimestamp(photo.expires_s).strftime("%Y-%m-%d %H:%M")
                page = _PAGE.format(
                    img=html.escape(f"/p/{photo.token}.jpg"),
                    expires=html.escape(f"此連結到 {exp} 失效 / expires {exp}"),
                )
                self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")

            do_HEAD = do_GET  # noqa: N815

        self.httpd = ThreadingHTTPServer((bind, port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.host = host or lan_address()
        self._thread = threading.Thread(
            target=self.httpd.serve_forever, name="avb-share", daemon=True
        )
        self._thread.start()

    def url(self, token: str) -> str:
        return f"http://{self.host}:{self.port}/p/{token}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def qr_image(text: str, size: int) -> np.ndarray:
    """(size, size, 3) uint8 RGB QR code with a white quiet zone (OpenCV encoder)."""
    q = cv2.QRCodeEncoder.create().encode(text)
    q = cv2.copyMakeBorder(q, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    q = cv2.resize(q, (size, size), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(q, cv2.COLOR_GRAY2RGB)
