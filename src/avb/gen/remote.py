"""RemoteGenerator: a Generator that forwards to ``avb-server`` over ZeroMQ.

Lazy-Pirate REQ client: each request waits at most ``timeout_ms``; on timeout the socket
is discarded (a REQ socket cannot be reused after a lost reply) and a fresh one is
connected on the next call, which is how the client reconnects after a server restart.
Every reply carries the server's ``boot_id``: the theme is re-sent only when it changes
(a restarted server lost it), not after a timeout of a server that kept running, which
would rebuild a video generator's whole stream (T-88). Servers without ``boot_id``:
re-sent after any failure.

Transports: ``raw`` and ``jpeg`` send pixels in the message; ``shm`` (same machine only)
puts request and reply pixels in shared memory owned by this client.
"""

from __future__ import annotations

import threading
import time
from multiprocessing import shared_memory
from typing import Any

import numpy as np
import zmq

from avb.core.types import GenRequest, GenResult
from avb.gen import protocol as P
from avb.gen import shm as SHM
from avb.gen.base import GenerationError, ThemeParams


class RemoteGenerator:
    def __init__(
        self,
        address: str,
        timeout_ms: int = 500,
        transport: str = "raw",
        jpeg_quality: int = 90,
    ) -> None:
        if transport not in P.ENCODINGS:
            raise ValueError(f"transport must be one of {P.ENCODINGS}")
        self.address = address
        self.timeout_ms = timeout_ms
        self.transport = transport
        self.jpeg_quality = jpeg_quality
        self._ctx = zmq.Context()
        self._sock: zmq.Socket | None = None
        self._theme: ThemeParams | None = None
        self._theme_dirty = False
        self._boot_id: str | None = None  # of the server that answered last
        self.theme_resends = 0
        self._req_shm: shared_memory.SharedMemory | None = None
        self._rep_shm: shared_memory.SharedMemory | None = None
        self.last_error: str | None = None
        self.failures = 0
        # the booth calls generate (worker thread) and health (main thread); a ZeroMQ
        # socket must only be used by one thread at a time
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ transport

    def _socket(self) -> zmq.Socket:
        if self._sock is None:
            s = self._ctx.socket(zmq.REQ)
            s.setsockopt(zmq.LINGER, 0)
            s.connect(self.address)
            self._sock = s
        return self._sock

    def _reset(self) -> None:
        if self._sock is not None:
            self._sock.close(0)
            self._sock = None

    def _call(
        self, header: dict[str, Any], payload: list[bytes] | None = None
    ) -> tuple[dict[str, Any], list[zmq.Frame]]:
        with self._lock:
            return self._call_locked(header, payload)

    def _call_locked(
        self, header: dict[str, Any], payload: list[bytes] | None
    ) -> tuple[dict[str, Any], list[zmq.Frame]]:
        sock = self._socket()
        try:
            sock.send_multipart([P.dumps(header), *(payload or [])], copy=False)
            if not sock.poll(self.timeout_ms, zmq.POLLIN):
                raise TimeoutError(f"no reply from {self.address} within {self.timeout_ms} ms")
            frames = sock.recv_multipart(copy=False)
        except (TimeoutError, zmq.ZMQError) as e:
            self._fail(str(e))
            raise GenerationError(f"generation server unavailable: {e}") from e
        reply = P.loads(frames[0].bytes)
        bid = reply.get("boot_id")
        restarted = bid is not None and self._boot_id is not None and bid != self._boot_id
        if bid is not None:
            self._boot_id = bid
        if restarted and self._theme is not None and header.get("type") != "theme":
            self._resend_theme_locked()
        if not reply.get("ok"):
            # the server answered, so the connection is fine; the request failed
            self.last_error = reply.get("error", "unknown server error")
            raise GenerationError(f"server error: {self.last_error}")
        self.last_error = None
        return reply, frames[1:]

    def _resend_theme_locked(self) -> None:
        assert self._theme is not None
        self.theme_resends += 1
        try:
            self._call_locked({"type": "theme", "params": P.theme_to_dict(self._theme)}, None)
            self._theme_dirty = False
        except GenerationError:
            self._theme_dirty = True

    def _fail(self, msg: str) -> None:
        self._reset()
        self.last_error = msg
        self.failures += 1
        if self._boot_id is None:  # server without boot_id: cannot tell a restart apart
            self._theme_dirty = self._theme is not None

    def _ensure_shm(self, nbytes: int) -> None:
        for attr in ("_req_shm", "_rep_shm"):
            seg = getattr(self, attr)
            if seg is None or seg.size < nbytes:
                if seg is not None:
                    seg.close()
                    seg.unlink()
                setattr(self, attr, SHM.create(nbytes))

    # ------------------------------------------------------------------ Generator

    def load_theme(self, theme: ThemeParams) -> None:
        self._theme = theme
        try:
            self._call({"type": "theme", "params": P.theme_to_dict(theme)})
            self._theme_dirty = False
        except GenerationError:
            self._theme_dirty = True
            raise

    def generate(self, req: GenRequest) -> GenResult:
        if self._theme_dirty and self._theme is not None:
            self.load_theme(self._theme)
        t0 = time.perf_counter()
        header: dict[str, Any] = {
            "type": "generate",
            "frame_id": req.frame_id,
            "timestamp_ms": req.timestamp_ms,
            "theme_id": req.theme_id,
            "params_version": req.params_version,
            "jpeg_quality": self.jpeg_quality,
        }
        payload: list[bytes] = []
        img = np.ascontiguousarray(req.image)
        if self.transport == "shm":
            self._ensure_shm(img.nbytes)
            assert self._req_shm is not None and self._rep_shm is not None
            SHM.view(self._req_shm, img.shape)[...] = img
            header["image"] = {
                "shape": list(img.shape),
                "encoding": "shm",
                "shm": self._req_shm.name,
            }
            header["reply_encoding"] = "shm"
            header["reply_shm"] = self._rep_shm.name
        else:
            header["image"] = {"shape": list(img.shape), "encoding": self.transport, "frame": 0}
            header["reply_encoding"] = self.transport
            payload.append(P.encode_image(img, self.transport, self.jpeg_quality))
        control = {}
        for name, cimg in req.control.items():  # control maps are small: raw in-message
            control[name] = {"shape": list(cimg.shape), "encoding": "raw", "frame": len(payload)}
            payload.append(P.encode_image(cimg, "raw"))
        header["control"] = control

        reply, frames = self._call(header, payload)
        ref = reply["image"]
        if ref["encoding"] == "shm":
            assert self._rep_shm is not None
            out = SHM.view(self._rep_shm, tuple(ref["shape"])).copy()
        else:
            out = P.decode_image(frames[ref["frame"]].buffer, ref["shape"], ref["encoding"])
        rtt = (time.perf_counter() - t0) * 1000.0
        return GenResult(
            int(reply["frame_id"]),
            out,
            rtt,
            bool(reply.get("skipped", False)),
            bool(reply.get("pending", False)),
        )

    def warmup(self) -> None:
        self._call({"type": "warmup"})

    def reset_stream(self) -> None:
        self._call({"type": "reset"})

    def health(self) -> dict[str, Any]:
        try:
            reply, _ = self._call({"type": "health"})
        except GenerationError as e:
            return {"ok": False, "backend": "remote", "address": self.address, "error": str(e)}
        h = dict(reply["health"])
        h["remote"] = {
            "address": self.address,
            "transport": self.transport,
            "failures": self.failures,
        }
        return h

    def close(self) -> None:
        self._reset()
        for attr in ("_req_shm", "_rep_shm"):
            seg = getattr(self, attr)
            if seg is not None:
                seg.close()
                seg.unlink()
                setattr(self, attr, None)
        self._ctx.term()
