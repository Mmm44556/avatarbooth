"""The booth pipeline (T-52): source -> vision -> state -> conditioning -> generation ->
temporal -> compositor -> output, with a JSON log line per frame.

Threads:
- a reader thread runs the source and Vision (MediaPipe) and hands frames over through a
  small queue, so vision for frame t+1 overlaps the rest of the pipeline for frame t.
  ``sync`` (headless, deterministic): the queue blocks and every frame is processed in
  order. Live: when the main loop falls behind, the oldest frame is dropped.
- ``sync``: generation runs inline, so frame t's output always shows generation t.
  Live: a :class:`GenWorker` keeps only the newest request; the main loop composes the
  newest finished result with the conditioning (mask, crop input) of *that* request, so
  masks always match the generated image they cut.

Images never touch the disk here: the log holds numbers only, and a captured photo stays
in memory (``last_capture``) until the photo module (T-60) stores it with consent.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import json
import queue
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from avb.booth.compositor import Compositor
from avb.booth.conditioning import Conditioned, Conditioner, crop_resize, fit_crop, target_crop
from avb.booth.photo import Photo, PhotoStore
from avb.booth.safety import SafetyGate
from avb.booth.state import Action, BoothStateMachine, State
from avb.booth.temporal import TemporalStabilizer
from avb.booth.theme import Theme, ThemeLibrary
from avb.booth.ui import UIOverlay, UIView
from avb.booth.upscale import Upscaler
from avb.config import restyle_path_enabled
from avb.core.types import GenRequest, GenResult, VisionResult
from avb.gen.base import GenerationError, Generator

RSS_EVERY = 30
ACTIVE = (State.LIVE, State.CONSENT, State.COUNTDOWN, State.CAPTURE, State.SHARE)
_STOP = object()
STALL_TICK_S = 0.5
COND_HISTORY = 48  # frames (~2 s): covers V2's chunk + pipeline lag
COND_HISTORY_FRAME = 4  # frame-by-frame generators answer the request they were given
IDLE_PROBE_S = 2.0


def rss_mb() -> float:
    """Resident memory of this process in MB (includes freed-but-reusable pages on macOS)."""
    import psutil

    return round(psutil.Process().memory_info().rss / 2**20, 1)


def _mac_footprint() -> float | None:
    """macOS ``phys_footprint`` (what Activity Monitor calls Memory), via task_info."""
    import ctypes
    import ctypes.util

    names = [
        "resident_size",
        "resident_size_peak",
        "device",
        "device_peak",
        "internal",
        "internal_peak",
        "external",
        "external_peak",
        "reusable",
        "reusable_peak",
        "purgeable_volatile_pmap",
        "purgeable_volatile_resident",
        "purgeable_volatile_virtual",
        "compressed",
        "compressed_peak",
        "compressed_lifetime",
        "phys_footprint",
    ]

    class TaskVMInfo(ctypes.Structure):
        _fields_ = [  # noqa: RUF012 - ctypes layout
            ("virtual_size", ctypes.c_uint64),
            ("region_count", ctypes.c_int32),
            ("page_size", ctypes.c_int32),
            *[(n, ctypes.c_uint64) for n in names],
        ]

    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        task = ctypes.c_uint.in_dll(libc, "mach_task_self_")
        info = TaskVMInfo()
        count = ctypes.c_uint(ctypes.sizeof(info) // 4)
        if libc.task_info(task, 22, ctypes.byref(info), ctypes.byref(count)) != 0:  # TASK_VM_INFO
            return None
        return round(info.phys_footprint / 2**20, 1)
    except (OSError, ValueError, AttributeError):
        return None


def mem_mb() -> float:
    """Memory this process really holds, in MB: the leak-watch metric (T-81, D-30).

    RSS is misleading on macOS: freed malloc pages are marked reusable (MADV_FREE) and stay
    counted as resident until the system needs them, so RSS climbs for many minutes with
    no leak. macOS: ``phys_footprint``; Windows: private bytes; Linux: RSS.
    """
    if sys.platform == "darwin":
        fp = _mac_footprint()
        if fp is not None:
            return fp
    import psutil

    mi = psutil.Process().memory_info()
    if sys.platform == "win32" and hasattr(mi, "private"):
        return round(mi.private / 2**20, 1)
    return round(mi.rss / 2**20, 1)


def _close_quietly(obj: Any) -> None:
    close = getattr(obj, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception as e:  # noqa: BLE001 - shutting down: report, close the rest
        print(f"avb: closing {type(obj).__name__} failed: {type(e).__name__}: {e}", flush=True)


class GenWorker:
    """Background generation with latest-request-wins semantics (live mode)."""

    def __init__(self, gen: Generator, clock: Callable[[], float] = time.monotonic) -> None:
        self.gen = gen
        self.clock = clock
        self._busy_since: float | None = None  # a request is being generated since
        self._lock = threading.Condition()
        self._pending: tuple[GenRequest, Any] | None = None
        self._result: tuple[GenResult, Any] | None = None
        self.error: str | None = None
        self._unreported: str | None = None  # latched until the main loop takes it
        self.dropped = 0
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="avb-gen", daemon=True)
        self._thread.start()

    def submit(self, req: GenRequest, context: Any) -> None:
        with self._lock:
            if self._pending is not None:
                self.dropped += 1  # the generator is busy: an older request is replaced
            self._pending = (req, context)
            self._lock.notify()

    def latest(self) -> tuple[GenResult, Any] | None:
        with self._lock:
            return self._result

    def clear(self) -> None:
        """Forget the last result and any queued request (a new visitor starts clean)."""
        with self._lock:
            self._result = None
            self._pending = None

    def _run(self) -> None:
        while True:
            with self._lock:
                while self._pending is None and not self._stop:
                    self._lock.wait()
                if self._stop:
                    return
                req, ctx = self._pending  # type: ignore[misc]
                self._pending = None
                self._busy_since = self.clock()
            try:
                res = self.gen.generate(req)
                with self._lock:
                    self._result = (res, ctx)
                    self.error = None
            except GenerationError as e:
                with self._lock:
                    self.error = self._unreported = str(e)
            except Exception as e:  # noqa: BLE001 - a dead worker froze the last frame
                with self._lock:
                    self.error = self._unreported = f"{type(e).__name__}: {e}"
            finally:
                with self._lock:
                    self._busy_since = None

    def take_error(self) -> str | None:
        """The last failure since the previous call, even if a later request succeeded
        (a fast server restart must still be seen and logged)."""
        with self._lock:
            err, self._unreported = self._unreported, None
            return err

    def stalled_s(self) -> float:
        """How long the current request has been running (0 when idle)."""
        with self._lock:
            return 0.0 if self._busy_since is None else self.clock() - self._busy_since

    def close(self) -> None:
        with self._lock:
            self._stop = True
            self._lock.notify()
        self._thread.join(2)


class BoothApp:
    def __init__(
        self,
        cfg: Any,
        *,
        source: Any,
        vision: Any,
        generator: Generator,
        output: Any,
        themes: ThemeLibrary,
        log_path: str | Path | None = None,
        force_live: bool = False,
        clock: Callable[[], float] = time.perf_counter,
        ui: bool | None = None,
        photos: PhotoStore | None = None,
        share: Any = None,
        safety: SafetyGate | None = None,
        gen_segmenter: Any = None,
    ) -> None:
        self.cfg = cfg
        # segments the *generated* image (cutout.mask = "generated"); None = camera mask
        self.gen_segmenter = gen_segmenter
        self._gen_seg_ts = 0
        self._clean_plate: np.ndarray | None = None  # empty scene, memory only
        self._empty_frames = 0
        self.source, self.vision, self.gen, self.output = source, vision, generator, output
        self.themes = themes
        self.sync = bool(cfg.sync)
        self.force_live = force_live  # benchmarks: run the generation path every frame
        self.clock = clock
        cw, ch = cfg.content_size()
        c = cfg.conditioning
        self.restyle_path = restyle_path_enabled(cfg)
        self.conditioner = Conditioner(
            cfg.gen.width,
            cfg.gen.height,
            controls=() if self.restyle_path else ("pose",),
            margin=c.margin,
            crop_omega=c.crop_omega,
            canny_low=c.canny_low,
            canny_high=c.canny_high,
            landmark_alpha=c.landmark_alpha,
            follow_people=c.follow_people == "on"
            or (c.follow_people == "auto" and not self.restyle_path),
        )
        self.stabilizer = TemporalStabilizer(enabled=not self.restyle_path)
        self.compositor = Compositor(cw, ch, mirror=cfg.mirror, upscale=Upscaler())
        self.state = BoothStateMachine.from_config(cfg.state)
        self.worker = None if self.sync else GenWorker(generator)
        self.watchdog_s = float(cfg.gen.watchdog_s)  # live: a request running longer = stalled
        self._next_probe = 0.0
        self.theme: Theme | None = None
        self.theme_switches = 0
        self._theme_requests: collections.deque[int] = collections.deque()
        self.gen_healthy = True
        self.pending_keys: list[str] = []
        self.last_capture: np.ndarray | None = None
        self._capture_pending = False
        self.photos = photos  # None: "display_only" share mode, nothing is ever stored
        self.last_photo: Photo | None = None
        self.share = share  # ShareServer in lan_qr mode
        self.safety = safety  # None: passthrough (nothing generated) or explicitly disabled
        self._safety_info: dict[str, Any] = {}
        self._t_safety = 0.0
        self._capture_t: dict[int, float] = {}
        self._last_ts = 0
        self._stall_since: float | None = None
        # recent conditioning by frame id: a video generator (V2) returns decodes of older
        # camera frames, and the mask / camera background must come from that same frame
        self._conds: OrderedDict[int, Conditioned] = OrderedDict()
        # only a video generator (V2, restyle path) returns decodes of older frames (T-100)
        self._cond_history = COND_HISTORY if self.restyle_path else COND_HISTORY_FRAME
        self.cond_misses = 0  # result for a frame no longer kept: fell back to the newest
        # the last composed output and what it was made from: a video generator slower than
        # the camera returns the same decode for several ticks; it is composed once (T-89)
        self._finish_key: tuple | None = None
        self._finish_out: np.ndarray | None = None
        self._finish_info: dict[str, Any] = {}
        self.finish_reused = 0
        self.rss_mb: list[float] = []  # sampled every RSS_EVERY frames (T-81 memory watch)
        self.mem_mb: list[float] = []  # same instants, mem_mb() (the metric soak judges)
        self._consent = False  # set by CONSENT->COUNTDOWN, cleared after the capture
        self._next_purge = 0.0
        show_ui = (not cfg.headless) if ui is None else ui
        self.ui = UIOverlay(cw, ch, cfg.ui.language, cfg.ui.font, cfg.ui.hints) if show_ui else None
        self.hud_on = bool(cfg.hud)
        self._last_record: dict[str, Any] | None = None
        self.last_frame: np.ndarray | None = None
        self.quit = False
        self.frames = 0
        self._log = open(log_path, "w", encoding="utf-8") if log_path else None  # noqa: SIM115
        self._stage_sums: dict[str, float] = {}
        self._dark = np.zeros((ch, cw, 3), np.uint8)
        self.set_theme(cfg.theme)

    # ------------------------------------------------------------------ themes

    def set_theme(self, theme_id: str) -> None:
        theme = self.themes.get(theme_id)
        # color grading is the compositor's job: the generator gets no tint (no double grade)
        params = dataclasses.replace(theme.params, tint=None, tint_strength=0.0)
        self.gen.load_theme(params)
        self.compositor.set_theme(theme)
        if self.restyle_path:
            self.conditioner.controls = ()
        else:
            controls = tuple(k for k in theme.controls if k != "depth" or self.conditioner.depth)
            self.conditioner.controls = controls
        self.stabilizer.reset()
        if self.theme is not None:
            self.theme_switches += 1
        self.theme = theme

    def request_theme_step(self, step: int = 1) -> None:
        """Thread-safe: switch theme on the main thread at the start of the next frame."""
        self._theme_requests.append(step)

    def _apply(self, actions: list[Action]) -> list[str]:
        done = []
        for a in actions:
            assert self.theme is not None
            if a in (Action.NEXT_THEME, Action.PREV_THEME):
                step = 1 if a is Action.NEXT_THEME else -1
                self.set_theme(self.themes.next_id(self.theme.id, step))
            elif a is Action.RESET_TEMPORAL:
                self.stabilizer.reset()
            elif a is Action.CAPTURE_PHOTO:
                # taken from this frame's composed output (no UI) once it exists;
                # stored only via the photo module (T-60)
                self._capture_pending = True
            done.append(a.value)
        return done

    # -------------------------------------------------------------------- frame

    def idle_frame(self) -> np.ndarray:
        return self.compositor.compose_empty()

    def _generate(self, cond: Conditioned, fid: int, ts: int) -> tuple[np.ndarray | None, dict]:
        assert self.theme is not None
        control = dict(cond.control)
        if cond.keep is not None and float(cond.keep.max()) > 0.0:
            # one channel repeated so the existing image transport can carry it
            level = (np.clip(cond.keep, 0.0, 1.0) * 255.0).astype(np.uint8)
            control["keep"] = np.repeat(level[..., None], 3, axis=2)
        req = GenRequest(
            fid,
            ts,
            cond.image,
            control,
            self.theme.id,
            self.theme.params.params_version,
        )
        info: dict[str, Any] = {}
        self._conds[fid] = cond
        while len(self._conds) > self._cond_history:
            self._conds.popitem(last=False)
        if self.worker is None:
            try:
                res = self.gen.generate(req)
            except GenerationError as e:
                self.gen_healthy = False
                info["gen_error"] = str(e)
                return None, info
            self.gen_healthy = True
            info.update(gen_latency_ms=round(res.latency_ms, 3), gen_skipped=res.skipped)
            if res.pending:
                info["gen_pending"] = True
                return None, info
            return self._finish(res, self._cond_for(res, cond, info)), info
        self.worker.submit(req, cond)
        stalled = self.worker.stalled_s()
        if stalled > self.watchdog_s:
            # a hung generator never raises: the watchdog turns it into an error
            self.gen_healthy = False
            info["gen_error"] = f"generator stalled for {stalled:.1f} s"
            return None, info
        err = self.worker.take_error()
        if err:
            self.gen_healthy = False
            info["gen_error"] = err
        latest = self.worker.latest()
        if latest is None:
            return None, info
        res, ctx = latest
        self.gen_healthy = err is None
        info.update(
            gen_frame=res.frame_id, gen_latency_ms=round(res.latency_ms, 3), gen_skipped=res.skipped
        )
        if res.pending:  # a video stream with no decode yet: keep the previous output
            info["gen_pending"] = True
            return None, info
        return self._finish(res, self._cond_for(res, ctx, info)), info

    def _cond_for(self, res: GenResult, fallback: Conditioned, info: dict) -> Conditioned:
        """The conditioning of the frame ``res`` was generated from; if it is no longer
        kept, the fallback (mask / background may then be off by the lag) is logged."""
        cond = self._conds.get(res.frame_id)
        if cond is not None:
            return cond
        self.cond_misses += 1
        info["cond_miss"] = True
        return fallback

    def _reset_generation(self, stream: bool) -> dict[str, Any]:
        """New visitor: nothing of the previous one may show (T-86, privacy).
        ``stream``: also reset the generator's temporal state (on entering IDLE, so a video
        generator re-prepares while nobody watches)."""
        if self.worker is not None:
            self.worker.clear()
        self._finish_key = self._finish_out = None
        if not stream:
            return {}
        reset = getattr(self.gen, "reset_stream", None)
        if not callable(reset):
            return {}
        try:
            reset()
        except GenerationError as e:
            return {"gen_reset_error": str(e)}
        return {"gen_reset": True}

    def _result_key(self, res: GenResult) -> tuple:
        """What the composed output depends on: the decode (source frame id + a sparse
        sample of its pixels; remote results are new arrays), theme, background plate."""
        img = res.image
        sample = np.ascontiguousarray(
            img[:: max(img.shape[0] // 24, 1), :: max(img.shape[1] // 24, 1)]
        )
        theme = (self.theme.id, self.theme.params.params_version) if self.theme else None
        return (res.frame_id, img.shape, hash(sample.tobytes()), theme, id(self._clean_plate))

    def _finish(self, res: GenResult, cond: Conditioned) -> np.ndarray:
        key = self._result_key(res)
        if key == self._finish_key and self._finish_out is not None:
            # same decode as last tick: no safety submit, segmentation or compositing again;
            # a block in progress keeps the cached (camera) frame until a new decode arrives
            self.finish_reused += 1
            self._t_temporal = self._t_compose = self._t_safety = 0.0
            self._safety_info.update(self._finish_info, gen_reused=True)
            return self._finish_out
        out = self._finish_new(res, cond)
        out.setflags(write=False)  # shared by later ticks: nobody may draw on it
        self._finish_key, self._finish_out = key, out
        self._finish_info = dict(self._safety_info)
        return out

    def _finish_new(self, res: GenResult, cond: Conditioned) -> np.ndarray:
        image = res.image
        if self.safety is not None:
            ts = self.clock()
            v = self.safety.check(image)
            self._t_safety = (self.clock() - ts) * 1000
            if v.score is not None:
                self._safety_info["safety_score"] = round(v.score, 4)
            if v.blocked:
                # show the camera crop instead (graded by the compositor like any frame);
                # the unsafe image must not survive in the temporal history either
                image = cond.image
                self._safety_info["safety"] = "blocked"
                if v.new_block:
                    self.stabilizer.reset()
        t0 = self.clock()
        stable = self.stabilizer(image, cond.image)
        t1 = self.clock()
        mask, camera = self._cutout(stable, cond, blocked=image is cond.image)
        out = self.compositor.compose(stable, mask, camera=camera, keep=cond.keep)
        self._t_temporal, self._t_compose = (t1 - t0) * 1000, (self.clock() - t1) * 1000
        return out

    def _cutout(
        self, gen: np.ndarray, cond: Conditioned, blocked: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """(person mask, camera background) for compositing ``gen``."""
        mode = self.theme.mode if self.theme is not None else "full_frame"
        if mode == "full_frame" or blocked:
            return cond.mask, cond.image
        mask = cond.mask
        if self.gen_segmenter is not None:
            # the outline the model actually drew (it rarely matches the camera person)
            self._gen_seg_ts += 33
            prob, _cls = self.gen_segmenter.segment(gen, self._gen_seg_ts)
            if prob.shape != gen.shape[:2]:
                prob = cv2.resize(
                    prob, (gen.shape[1], gen.shape[0]), interpolation=cv2.INTER_LINEAR
                )
            mask = prob.astype(np.float32)
        camera = cond.image  # the lens frame this generation came from
        plate = self._clean_plate
        if mode == "person_on_camera" and plate is not None and plate.shape == camera.shape:
            camera = plate  # only when cutout.clean_plate captured an empty scene
        return mask, camera

    def _maybe_capture_plate(self, rgb: np.ndarray, vis: VisionResult) -> None:
        """Keep an empty-scene camera view for person_on_camera (memory only)."""
        busy = bool(vis.persons) or getattr(vis, "detections", 0) > 0
        if not self.cfg.cutout.clean_plate or busy or self.conditioner.follow_people:
            self._empty_frames = 0
            return
        self._empty_frames += 1
        settled = self._empty_frames - self.cfg.cutout.plate_empty_frames
        if settled < 0 or settled % self.cfg.cutout.plate_every:
            return  # not empty long enough yet, or not a refresh frame
        fh, fw = rgb.shape[:2]
        box = fit_crop(
            *target_crop([], fw, fh, self.conditioner.aspect), fw, fh, self.conditioner.aspect
        )
        self._clean_plate = crop_resize(rgb, box, self.conditioner.gen_w, self.conditioner.gen_h)

    def process(
        self,
        fid: int,
        ts: int,
        rgb: np.ndarray,
        vis: VisionResult,
        t_vision_ms: float,
        t_capture: float | None = None,
    ) -> dict[str, Any]:
        """One frame. ``t_capture``: clock time the frame left the source (for latency)."""
        t0 = self.clock()
        if t_capture is not None:
            self._capture_t[fid] = t_capture
            if len(self._capture_t) > 256:
                self._capture_t.pop(next(iter(self._capture_t)))
        stages: dict[str, float] = {"vision": round(t_vision_ms, 3)}
        self._maybe_capture_plate(rgb, vis)
        while self._theme_requests:
            assert self.theme is not None
            self.set_theme(self.themes.next_id(self.theme.id, self._theme_requests.popleft()))
        step = self.state.update(vis, self.gen_healthy, self.pending_keys)
        self.pending_keys = []
        reset_info: dict[str, Any] = {}
        for tr in step.transitions:
            if tr.src is State.CONSENT and tr.dst is State.COUNTDOWN:
                self._consent = True
            elif tr.dst in (State.LIVE, State.IDLE, State.MAINTENANCE):
                self._consent = False  # declined, timed out, finished or interrupted
            if tr.dst is State.IDLE and tr.src is not State.IDLE:
                reset_info.update(self._reset_generation(stream=True))
                self.last_frame = None
            elif tr.src is State.IDLE and tr.dst is State.LIVE:
                reset_info.update(self._reset_generation(stream=False))
        actions = self._apply(step.actions)
        if hasattr(self.vision, "segment_enabled"):
            # nobody here: no segmentation (it restarts while a person is confirmed, before
            # IDLE -> LIVE, so the mask is warm when generation starts) (T-91)
            on = self.force_live or self.state.state is not State.IDLE or bool(vis.persons)
            self.vision.segment_enabled = on
        self._purge_photos()
        t1 = self.clock()
        stages["state"] = round((t1 - t0) * 1000, 3)

        info: dict[str, Any] = dict(reset_info)
        frame: np.ndarray | None = None
        shown_src: int | None = None  # frame id whose camera image the output shows
        gen_input: np.ndarray | None = None  # HUD inset only; never stored
        active = self.force_live or self.state.state in ACTIVE
        if self.state.state is State.MAINTENANCE and not self.force_live:
            frame = self._dark
            self._probe_generator()
        elif active:
            tc = self.clock()
            cond = self.conditioner(rgb, vis)
            gen_input = cond.image
            stages["conditioning"] = round((self.clock() - tc) * 1000, 3)
            self._t_temporal = self._t_compose = self._t_safety = 0.0
            self._safety_info = {}
            tg = self.clock()
            frame, gen_info = self._generate(cond, fid, ts)
            info.update(gen_info)
            info.update(self._safety_info)
            total_gen = (self.clock() - tg) * 1000
            stages["temporal"] = round(self._t_temporal, 3)
            stages["composite"] = round(self._t_compose, 3)
            if self.safety is not None:
                stages["safety"] = round(self._t_safety, 3)
            stages["generate"] = round(
                total_gen - self._t_temporal - self._t_compose - self._t_safety, 3
            )
            if frame is None:
                frame = self.last_frame if self.last_frame is not None else self.idle_frame()
            else:
                shown_src = info.get("gen_frame", fid)
        else:
            tc = self.clock()
            frame = self.idle_frame()
            stages["composite"] = round((self.clock() - tc) * 1000, 3)
            if not self.sync:
                # nothing is generated while idle: check the generator now and then, so a
                # crashed server shows the maintenance screen before someone walks in
                self._probe_generator(IDLE_PROBE_S)
        self.last_frame = frame
        if self._capture_pending:
            self.last_capture = frame.copy()
            self._capture_pending = False
            info.update(self._store_capture(self.last_capture))

        shown = frame
        if self.ui is not None:
            tu = self.clock()
            view = UIView(
                state=self.state.state.value,
                theme_name=self.theme.name if self.theme else "",
                remaining_s=self.state.remaining_s(ts),
                retention_hours=self.cfg.photo.retention_hours,
                share_url=self._share_url(),
            )
            inset = None
            if self.hud_on and gen_input is not None:
                inset = gen_input[:, ::-1] if self.compositor.mirror else gen_input
            shown = self.ui.render(
                frame, view, self._last_record if self.hud_on else None, hud_input=inset
            )
            stages["ui"] = round((self.clock() - tu) * 1000, 3)
        to = self.clock()
        keys = self.output.write(shown, ts)
        t_out = self.clock()
        stages["output"] = round((t_out - to) * 1000, 3)
        latency = None
        if shown_src is not None and shown_src in self._capture_t:
            # camera frame leaves the source -> its generated version has been output
            latency = round((t_out - self._capture_t[shown_src]) * 1000, 3)
        if "quit" in keys:
            self.quit = True
        if "hud" in keys:
            self.hud_on = not self.hud_on
        self.pending_keys = [k for k in keys if k in ("photo", "yes", "no", "next", "prev")]
        stages["total"] = round((self.clock() - t0) * 1000 + t_vision_ms, 3)

        for k, v in stages.items():
            self._stage_sums[k] = self._stage_sums.get(k, 0.0) + v
        self.frames += 1
        rec: dict[str, Any] = {
            "frame_id": fid,
            "timestamp_ms": ts,
            "state": self.state.state.value,
            "persons": len(vis.persons),
            "theme": self.theme.id if self.theme else None,
            "stages_ms": stages,
            **info,
        }
        if latency is not None:
            rec["latency_ms"] = latency
        if self.frames % RSS_EVERY == 1:
            rec["rss_mb"] = rss_mb()
            rec["mem_mb"] = mem_mb()
            self.rss_mb.append(rec["rss_mb"])
            self.mem_mb.append(rec["mem_mb"])
        if self._stall_since is not None:
            rec["camera_stall_s"] = round(time.monotonic() - self._stall_since, 3)
            self._stall_since = None
        self._last_ts = ts
        if step.transitions:
            rec["transitions"] = [
                f"{t.src.value}->{t.dst.value}:{t.reason}" for t in step.transitions
            ]
        if actions:
            rec["actions"] = actions
        if self._log is not None:
            self._log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._last_record = rec
        return rec

    def _store_capture(self, frame: np.ndarray) -> dict[str, Any]:
        consent, self._consent = self._consent, False
        if self.photos is None:
            return {"photo": "display_only"}
        if not consent:  # cannot happen through the state machine; refuse anyway
            return {"photo": "refused_no_consent"}
        self.last_photo = self.photos.save(frame, consent=True)
        return {"photo": "saved", "photo_expires_s": self.last_photo.expires_s}  # no token

    def _share_url(self) -> str:
        if self.state.state is not State.SHARE or self.share is None or self.last_photo is None:
            return ""
        return str(self.share.url(self.last_photo.token))

    def _purge_photos(self) -> None:
        if self.photos is None:
            return
        now = self.photos.clock()
        if now >= self._next_purge:
            self.photos.purge()
            self._next_purge = now + 60.0

    def _probe_generator(self, interval_s: float = 0.25) -> None:
        if not self.sync:  # live: rate-limited, a remote probe can take its timeout
            now = time.monotonic()
            if now < self._next_probe:
                return
            self._next_probe = now + interval_s
            if self.worker is not None and self.worker.stalled_s() > self.watchdog_s:
                self.gen_healthy = False
                return
        try:
            self.gen_healthy = bool(self.gen.health().get("ok", True))
        except Exception:  # noqa: BLE001 - an unreachable generator is simply unhealthy
            self.gen_healthy = False
        if self.gen_healthy and self.worker is not None:
            self.worker.error = None

    # ---------------------------------------------------------------------- run

    def _reader(self, q: queue.Queue, stop: threading.Event) -> None:
        try:
            for fid, ts, rgb in self.source:
                if stop.is_set():
                    break
                t0 = self.clock()
                vis = self.vision.process(fid, ts, rgb)
                item = (fid, ts, rgb, vis, (self.clock() - t0) * 1000, t0)
                if self.sync:
                    while not stop.is_set():
                        try:
                            q.put(item, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                else:
                    try:
                        q.put_nowait(item)
                    except queue.Full:  # live: keep the newest frame
                        with contextlib.suppress(queue.Empty):
                            q.get_nowait()
                        q.put_nowait(item)
        except Exception as e:  # noqa: BLE001 - surfaced by run()
            q.put(e)
        q.put(_STOP)

    def run(self, max_frames: int | None = None) -> dict[str, Any]:
        q: queue.Queue = queue.Queue(maxsize=2)
        stop = threading.Event()
        reader = threading.Thread(
            target=self._reader, args=(q, stop), name="avb-vision", daemon=True
        )
        t_start = self.clock()
        reader.start()
        error: BaseException | None = None
        try:
            while not self.quit and (max_frames is None or self.frames < max_frames):
                try:
                    item = q.get(timeout=None if self.sync else STALL_TICK_S)
                except queue.Empty:  # live: no camera frame (reconnecting): keep the screen
                    self._stall_tick()
                    continue
                if item is _STOP:
                    break
                if isinstance(item, BaseException):
                    error = item
                    break
                self.process(*item)
        finally:
            stop.set()
            interrupt = getattr(self.source, "interrupt", None)
            if callable(interrupt):
                interrupt()  # a reconnecting camera would otherwise block the reader
            while reader.is_alive():
                try:
                    q.get_nowait()
                except queue.Empty:
                    reader.join(0.05)
        wall = self.clock() - t_start
        if error is not None:
            raise error
        n = max(self.frames, 1)
        return {
            "frames": self.frames,
            "wall_s": round(wall, 3),
            "fps": round(self.frames / wall, 2) if wall > 0 else 0.0,
            "mean_stage_ms": {k: round(v / n, 3) for k, v in self._stage_sums.items()},
            "output_frames": getattr(self.output, "frames", None),
            "gen_dropped": self.worker.dropped if self.worker else 0,
            "safety_blocked_frames": self.safety.blocked_frames if self.safety else 0,
            "safety_events": self.safety.events if self.safety else 0,
            "state_history": [f"{t.src.value}->{t.dst.value}" for t in self.state.history],
            "rss_mb": {
                "first": self.rss_mb[0] if self.rss_mb else None,
                "last": self.rss_mb[-1] if self.rss_mb else None,
                "peak": max(self.rss_mb) if self.rss_mb else None,
            },
            "mem_mb": {
                "first": self.mem_mb[0] if self.mem_mb else None,
                "last": self.mem_mb[-1] if self.mem_mb else None,
                "peak": max(self.mem_mb) if self.mem_mb else None,
            },
        }

    def _stall_tick(self) -> None:
        """No frame from the source for STALL_TICK_S (camera lost / reconnecting): keep the
        output alive (windows stay responsive, LED walls do not freeze on an old frame)."""
        now = time.monotonic()
        if self._stall_since is None:
            self._stall_since = now
        frame = self.idle_frame()
        if self.ui is not None:
            frame = self.ui.render(frame, UIView(state="CAMERA_LOST"))
        self._last_ts += int(STALL_TICK_S * 1000)
        keys = self.output.write(frame, self._last_ts)
        if "quit" in keys:
            self.quit = True
        if self._log is not None:
            stall = round(now - self._stall_since, 3)
            self._log.write(json.dumps({"event": "camera_stall", "stall_s": stall}) + "\n")

    def close(self) -> None:
        """Close everything; one failing close does not leave the others open (T-96)."""
        if self.worker is not None:
            _close_quietly(self.worker)
        objs = (self.output, self.gen, self.vision, self.source, self.share, self.safety)
        for obj in (*objs, self.gen_segmenter):
            _close_quietly(obj)
        if self._log is not None:
            self._log.close()
            self._log = None

    # ------------------------------------------------------------------ factory

    @classmethod
    def from_config(
        cls,
        cfg: Any,
        log_path: str | Path | None = None,
        force_live: bool = False,
        source: Any = None,
    ) -> BoothApp:
        """Build everything from ``cfg``; ``source`` replaces ``cfg.source`` (benchmarks)."""
        from avb.booth.output import open_output
        from avb.booth.safety import create_gate
        from avb.core.capture import open_source
        from avb.core.vision import Vision
        from avb.gen.factory import create_generator

        # a failure half-way (no camera, model missing ...) closes what was already opened,
        # so a retry does not find the camera or the server port still busy (T-96)
        with contextlib.ExitStack() as stack:

            def opened(obj: Any) -> Any:
                stack.callback(_close_quietly, obj)
                return obj

            themes = ThemeLibrary(cfg.themes_dir)
            restyle = restyle_path_enabled(cfg)
            if restyle:
                print(
                    "avb: restyle path (no segmentation, no ControlNet maps, no DIS)",
                    flush=True,
                )
            # before anything opens a camera or loads a generator: fail closed without classifier
            safety = opened(create_gate(cfg.safety, cfg.generator, cfg.models_dir, cfg.sync))
            if source is None:  # a source passed in stays the caller's to close
                source = open_source(
                    cfg.source, realtime=not cfg.sync, camera=cfg.camera, fps=cfg.display.fps
                )
                opened(source)
            side = cfg.vision.infer_max_side
            if restyle and (side == 0 or side > 640):
                side = 640
            # V2 restyle skips segmentation, unless a theme composites the generated people
            # over a background (person_on_plate / person_on_camera): that needs the mask
            cutout = any(themes.get(t).mode != "full_frame" for t in themes.ids)
            if restyle and cutout:
                print("avb: person cutout themes present: segmentation stays on", flush=True)
            gen_segmenter = None
            if cutout and cfg.cutout.mask == "generated":
                from avb.core.models import resolve_model
                from avb.core.vision import MediaPipeSegmenter

                gen_segmenter = opened(
                    MediaPipeSegmenter(
                        resolve_model(cfg.vision.seg_model, cfg.models_dir), category_mask=False
                    )
                )
            vision = opened(
                Vision.from_config(
                    cfg.vision,
                    cfg.models_dir,
                    cfg.gestures,
                    segment=not restyle or cutout,
                    infer_max_side=side,
                    seg_classes=False,  # nothing in the booth reads the multiclass map (T-91)
                )
            )
            generator = opened(create_generator(cfg.generator, cfg.gen, cfg.models_dir))
            if not cfg.generator.startswith("remote://"):
                # avb-server warms up before it binds; a second warm-up would only reset a
                # video generator's stream once more (T-88)
                generator.warmup()
            output = opened(open_output(cfg.output, cfg.display, cfg.headless))
            photos = (
                PhotoStore(cfg.photo.directory, cfg.photo.retention_hours)
                if cfg.photo.share_mode == "lan_qr"
                else None
            )
            share = None
            if photos is not None:
                from avb.booth.share import ShareServer

                p = cfg.photo
                share = opened(ShareServer(photos, p.share_bind, p.share_port, p.share_host))
            app = cls(
                cfg,
                source=source,
                vision=vision,
                generator=generator,
                output=output,
                themes=themes,
                log_path=log_path,
                force_live=force_live,
                photos=photos,
                share=share,
                safety=safety,
                gen_segmenter=gen_segmenter,
            )
            stack.pop_all()  # built: the app owns and closes everything from here
            return app
