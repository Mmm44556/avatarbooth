"""Wire protocol between RemoteGenerator and avb-server (ZeroMQ REQ/REP, multipart).

Every message is ``[header_json, *payload_frames]``.

Requests (``header["type"]``):
- ``generate``: frame_id, timestamp_ms, theme_id, params_version, ``image`` (ImageRef),
  ``control`` {name: ImageRef}; payload frames hold raw/JPEG bytes in order.
- ``theme``: ``params`` (ThemeParams as dict).
- ``health`` / ``warmup``.

Replies: ``{"ok": true, ...}`` (+ payload) or ``{"ok": false, "error": "..."}``.

ImageRef = {"shape": [h, w, c], "encoding": "raw" | "jpeg" | "shm", "frame": i}
(``frame`` indexes the payload frames; shm images carry ``shm``/``offset`` instead).
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import cv2
import numpy as np

from avb.gen.base import ControlNetSpec, LoraSpec, ThemeParams

ENCODINGS = ("raw", "jpeg", "shm")


class ProtocolError(ValueError):
    pass


def dumps(header: dict[str, Any]) -> bytes:
    return json.dumps(header, separators=(",", ":")).encode()


def loads(data: bytes) -> dict[str, Any]:
    try:
        header = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ProtocolError(f"bad header: {e}") from e
    if not isinstance(header, dict):
        raise ProtocolError("header must be a JSON object")
    return header


def encode_image(img: np.ndarray, encoding: str, quality: int = 90) -> bytes:
    if encoding == "raw":
        return np.ascontiguousarray(img).tobytes()
    if encoding == "jpeg":
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise ProtocolError("JPEG encoding failed")
        return buf.tobytes()
    raise ProtocolError(f"unsupported encoding {encoding!r}")


def decode_image(data: bytes | memoryview, shape: list[int], encoding: str) -> np.ndarray:
    shape_t = tuple(int(s) for s in shape)
    if encoding == "raw":
        expected = int(np.prod(shape_t))
        if len(data) != expected:
            raise ProtocolError(f"raw image: expected {expected} bytes, got {len(data)}")
        return np.frombuffer(data, np.uint8).reshape(shape_t).copy()
    if encoding == "jpeg":
        flag = cv2.IMREAD_COLOR if len(shape_t) == 3 else cv2.IMREAD_GRAYSCALE
        img = cv2.imdecode(np.frombuffer(data, np.uint8), flag)
        if img is None:
            raise ProtocolError("JPEG decoding failed")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
        if img.shape != shape_t:
            raise ProtocolError(f"decoded shape {img.shape} != {shape_t}")
        return img
    raise ProtocolError(f"unsupported encoding {encoding!r}")


def theme_to_dict(theme: ThemeParams) -> dict[str, Any]:
    return dataclasses.asdict(theme)


def theme_from_dict(d: dict[str, Any]) -> ThemeParams:
    d = dict(d)
    d["lora"] = tuple(LoraSpec(**x) for x in d.get("lora", ()))
    d["controlnets"] = tuple(ControlNetSpec(**x) for x in d.get("controlnets", ()))
    if d.get("tint") is not None:
        d["tint"] = tuple(d["tint"])
    return ThemeParams(**d)
