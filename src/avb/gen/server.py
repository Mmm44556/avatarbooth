"""Generation server: runs any Generator behind a ZeroMQ REP socket (SPEC 2, 4.5).

Single-threaded on purpose: generation is sequential on one GPU, and a REP socket
serializes clients. A generator failure is reported to the client (``ok: false``)
instead of killing the server.
"""

from __future__ import annotations

import threading
import time
import uuid
from multiprocessing import shared_memory
from typing import Any

import numpy as np
import zmq

from avb.core.types import GenRequest
from avb.gen import protocol as P
from avb.gen import shm as SHM
from avb.gen.base import Generator


class GenServer:
    def __init__(self, generator: Generator, bind: str = "tcp://127.0.0.1:5555") -> None:
        self.generator = generator
        self.bind = bind
        self.endpoint = ""
        self._ctx = zmq.Context()
        self._sock: zmq.Socket | None = None
        self._stop = threading.Event()
        self._shm: dict[str, shared_memory.SharedMemory] = {}
        self._started = time.monotonic()
        # sent with every reply: clients re-send their theme only when this changes (a
        # restarted server), not after every timeout (T-88)
        self.boot_id = uuid.uuid4().hex[:12]
        self.requests = 0
        self.errors = 0

    def start(self) -> str:
        """Bind (``tcp://host:*`` picks a free port) and return the actual endpoint."""
        self._sock = self._ctx.socket(zmq.REP)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.bind(self.bind)
        self.endpoint = self._sock.getsockopt_string(zmq.LAST_ENDPOINT)
        return self.endpoint

    def stop(self) -> None:
        self._stop.set()

    def serve_forever(self, poll_ms: int = 100) -> None:
        if self._sock is None:
            self.start()
        assert self._sock is not None
        poller = zmq.Poller()
        poller.register(self._sock, zmq.POLLIN)
        try:
            while not self._stop.is_set():
                if not dict(poller.poll(poll_ms)):
                    continue
                frames = self._sock.recv_multipart(copy=False)
                header, payload = self._handle([f.buffer for f in frames])
                header["boot_id"] = self.boot_id
                self._sock.send_multipart([P.dumps(header), *payload], copy=False)
        finally:
            self.close()

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close(0)
            self._sock = None
        for seg in self._shm.values():
            seg.close()
        self._shm.clear()
        self._ctx.term()

    # ------------------------------------------------------------------ handling

    def _segment(self, name: str) -> shared_memory.SharedMemory:
        seg = self._shm.get(name)
        if seg is None:
            seg = self._shm[name] = SHM.attach(name)
        return seg

    def _read_image(self, ref: dict[str, Any], payload: list[memoryview]) -> np.ndarray:
        if ref["encoding"] == "shm":
            return SHM.view(self._segment(ref["shm"]), tuple(ref["shape"])).copy()
        return P.decode_image(payload[ref["frame"]], ref["shape"], ref["encoding"])

    def _handle(self, frames: list[memoryview]) -> tuple[dict[str, Any], list[bytes]]:
        self.requests += 1
        try:
            header = P.loads(bytes(frames[0]))
            kind = header.get("type")
            if kind == "generate":
                return self._generate(header, frames[1:])
            if kind == "theme":
                self.generator.load_theme(P.theme_from_dict(header["params"]))
                return {"ok": True}, []
            if kind == "health":
                h = dict(self.generator.health())
                h.update(
                    server_uptime_s=round(time.monotonic() - self._started, 3),
                    server_requests=self.requests,
                    server_errors=self.errors,
                )
                return {"ok": True, "health": h}, []
            if kind == "warmup":
                self.generator.warmup()
                return {"ok": True}, []
            if kind == "reset":
                reset = getattr(self.generator, "reset_stream", None)
                if callable(reset):
                    reset()
                return {"ok": True}, []
            raise P.ProtocolError(f"unknown request type {kind!r}")
        except Exception as e:  # report, keep serving
            self.errors += 1
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}, []

    def _generate(
        self, h: dict[str, Any], payload: list[memoryview]
    ) -> tuple[dict[str, Any], list[bytes]]:
        img = self._read_image(h["image"], payload)
        control = {k: self._read_image(ref, payload) for k, ref in h.get("control", {}).items()}
        req = GenRequest(
            int(h["frame_id"]),
            int(h["timestamp_ms"]),
            img,
            control,
            str(h.get("theme_id", "")),
            int(h.get("params_version", 0)),
        )
        res = self.generator.generate(req)
        out = np.ascontiguousarray(res.image)
        reply: dict[str, Any] = {
            "ok": True,
            "frame_id": res.frame_id,
            "latency_ms": res.latency_ms,
            "skipped": res.skipped,
            "pending": res.pending,
        }
        enc = h.get("reply_encoding", "raw")
        if enc == "shm":
            SHM.view(self._segment(h["reply_shm"]), out.shape)[...] = out
            reply["image"] = {"shape": list(out.shape), "encoding": "shm"}
            return reply, []
        reply["image"] = {"shape": list(out.shape), "encoding": enc, "frame": 0}
        return reply, [P.encode_image(out, enc, int(h.get("jpeg_quality", 90)))]
