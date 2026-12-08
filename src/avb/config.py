"""Central configuration.

Precedence (lowest -> highest): dataclass defaults < ``config.toml`` < CLI overrides.
TOML sections map 1:1 to the nested dataclasses below (``[camera]``, ``[vision]`` ...);
top-level scalar keys map to :class:`AppConfig` fields. Unknown keys are errors so
typos never silently fall back to defaults.
"""

from __future__ import annotations

import dataclasses
import sys
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on 3.10 only
    import tomli as tomllib


class ConfigError(ValueError):
    """Invalid configuration (unknown key, wrong type, bad value)."""


@dataclass
class CameraConfig:
    width: int = 1920
    height: int = 1080
    fps: int = 30
    manual_exposure: bool = False
    exposure: float | None = None
    white_balance: int | None = None
    reconnect_s: float = 1.0  # retry interval after the camera is lost (T-81)
    fourcc: str = ""  # e.g. "MJPG": 1080p30 over USB without the raw YUY2 bandwidth limit
    # grab thread keeps only the newest frame (driver buffer 1): no stale queued frames
    latest_only: bool = True


@dataclass
class VisionConfig:
    num_poses: int = 3
    enter_frames: int = 5
    exit_frames: int = 30
    # Interaction zone, normalized (x0, y0, x1, y1) in camera coordinates.
    interaction_zone: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    mask_ema: float = 0.6  # weight of the newest frame in the mask EMA
    face_landmarks: bool = False
    infer_max_side: int = 960  # models run on the frame scaled to this long side (0 = full)
    # Model ids from models/manifest.toml (must be approved; see tools/check_licenses.py)
    pose_model: str = "mp-pose-full"
    seg_model: str = "mp-selfie-multiclass"
    face_model: str = "mp-face-landmarker"


@dataclass
class GestureConfig:
    raise_hand_s: float = 0.8
    frame_hands_s: float = 1.0
    cooldown_s: float = 2.0


@dataclass
class ConditioningConfig:
    # "auto": zoom the generation crop onto the people, except on the V2 restyle path
    # (a moving virtual camera reads as scene motion there and adds ghosting);
    # "on" / "off" force it. Off = the whole camera frame at the generation aspect.
    follow_people: str = "auto"
    margin: float = 0.15  # crop margin around the people, fraction of their box
    crop_omega: float = 6.0  # crop spring stiffness (rad/s); higher = follows faster
    landmark_alpha: float = 0.5  # pose-map landmark EMA weight of the newest frame
    canny_low: int = 100
    canny_high: int = 200


@dataclass
class CutoutConfig:
    """How generated people are cut out (person_on_plate / person_on_camera themes)."""

    # "generated": segment the generated image (its people's own outline: no halo of
    # generated background where the model drew the person smaller than the camera
    # mask); "camera": the camera person mask
    mask: str = "generated"
    # person_on_camera background is the camera frame the generation came from, so only
    # the person changes and the rest of the scene keeps moving with the lens.
    # clean_plate freezes an empty-scene snapshot instead (memory only); leave it off.
    clean_plate: bool = False
    plate_every: int = 15  # when clean_plate is on: refresh every n empty frames
    # nobody at all (no pose anywhere, confirmed or not, in or out of the zone) for this
    # many frames before the plate is taken: half-entered people stay out of it (T-101).
    # Unconfirmed people already count as "somebody"; this only rides out detector misses
    plate_empty_frames: int = 5


@dataclass
class GenConfig:
    # generation resolution; must have the same aspect as the output content (9:16 here)
    width: int = 512
    height: int = 896
    transport: str = "raw"  # "raw" | "jpeg" (across machines) | "shm" (same machine)
    jpeg_quality: int = 90
    timeout_ms: int = 500  # no reply in time -> generator reported unavailable
    passthrough_delay_ms: float = 0.0
    # StreamDiffusion (CUDA): the D-06 set approved on 2026-12-06. Manifest ids resolve to
    # models/hf/<id> (uv run python tools/fetch_models.py --generation); an HF repo id or
    # local path also works for internal evaluation.
    base_model: str = "sd15-base"
    lcm_lora: str = "lcm-lora-sd15"
    vae_model: str = "taesd"
    acceleration: str = "xformers"  # "tensorrt" (engines cached in models/trt/)
    similarity_filter: bool = True
    similarity_threshold: float = 1.0  # max 8x8-block mean abs diff, 64x64 gray, 0..255
    similarity_max_skip: int = 10
    # ControlNet model ids per control kind (T-33), approved with D-06. Depth stays off:
    # it needs a depth estimator in the conditioning path (cn-depth-sd15 is optional).
    controlnet_pose: str = "cn-openpose-sd15"
    controlnet_canny: str = "cn-canny-sd15"
    controlnet_depth: str = ""
    watchdog_s: float = 5.0  # live: a generate call running longer marks the generator hung
    swap_mode: str = "background"  # theme rebuilds: "background" (swap when ready) | "blocking"
    # StreamDiffusionV2 (T-35.b, prototype, D-34). Relative paths are under models_dir.
    v2_checkpoint: str = "streamdiffusionv2/wan_causal_dmd_v2v"
    v2_mode: str = "single"  # "single" | "single-wo"
    v2_use_taehv: bool = False  # official default; true is faster and softer (tiny VAE)
    v2_steps: int = 2
    v2_fps: int = 16  # model frame rate (passed to the V2 pipeline)
    v2_stall_s: float = 3.0  # chunks fed but no output this long -> error + stream reset
    # V2 keeps its first frames as permanent attention sinks; re-prepare once the scene has
    # left them (fraction of changed pixels, 0 = never) so old content stops ghosting in
    # 0: never rebuild mid-visit. A head turn used to look like a new scene and wipe the
    # KV cache (the face jumped). Set above 0 only to clear a sink that is ghosting.
    v2_refresh_changed: float = 0.0
    v2_refresh_min_s: float = 4.0
    v2_oom_retry_s: float = 30.0  # out of GPU memory: report it, retry after this long
    # true: play each chunk's frames in order until the next chunk (the official v2v
    # playback; up to one chunk later). false: show a new decode at once and drop the rest.
    v2_pace: bool = True
    # Booth shortcuts for video restyle (V2): no segmentation, ControlNet maps, or DIS.
    # Also auto-on when generator or server.generator is streamdiffusionv2.
    restyle_path: bool = False


@dataclass
class OutputConfig:
    width: int = 1080
    height: int = 1920
    rotate: int = 0  # 0 | 90 | 180 | 270
    screen: int = 0
    fps: int = 30


@dataclass
class StateConfig:
    idle_to_live_s: float = 0.5
    live_to_idle_s: float = 2.0
    consent_timeout_s: float = 8.0
    countdown_s: float = 3.0
    share_display_s: float = 10.0
    maintenance_recover_s: float = 1.0  # generator healthy this long -> leave MAINTENANCE
    auto_rotate_themes: bool = False


@dataclass
class UIConfig:
    language: str = "zh-TW"  # "zh-TW" | "en"; falls back to "en" without a CJK font
    font: str = ""  # TTF/OTF/TTC path; empty = search assets/fonts and system CJK fonts
    hints: bool = True  # gesture hints in LIVE


@dataclass
class PhotoConfig:
    directory: str = "photos"
    retention_hours: float = 24.0
    # D-09 is undecided; the privacy-safe default stores nothing.
    share_mode: str = "display_only"  # "display_only" | "lan_qr"
    # lan_qr: local web page; the QR on screen links to http://<share_host>:<share_port>/p/<token>
    share_bind: str = "0.0.0.0"
    share_port: int = 8765
    share_host: str = ""  # empty: this machine's LAN address


@dataclass
class SafetyConfig:
    # "auto": classifier for every real generator (startup fails without it), none for
    # passthrough; "onnx": always; "none": disabled explicitly (SPEC 4.14, T-70)
    checker: str = "auto"
    model: str = "safety/nsfw_vit_int8.onnx"  # relative to models_dir
    threshold: float = 0.6  # unsafe probability that blocks a frame ([HUMAN] tuning)
    # units: unique generated frames (a decode the booth shows for several ticks counts
    # once, D-36)
    hold_frames: int = 15  # keep blocking this many frames after an unsafe verdict
    every_n: int = 1  # classify every n-th generated frame


@dataclass
class ServerConfig:
    generator: str = "passthrough"
    bind: str = "tcp://127.0.0.1:5555"
    trt: bool = False
    # --supervise: a child that is not READY after this long is restarted. Covers the V2
    # model load (up to 600 s) + warm-up (up to 120 s) + margin (T-87)
    startup_s: float = 900.0
    # CPU thread pools of the server process (BLAS / OpenCV / torch); 0 = no limit
    cpu_threads: int = 2


@dataclass
class AppConfig:
    source: str = "0"
    theme: str = "nebula_comets"
    generator: str = "passthrough"
    output: str = "window"
    headless: bool = False
    sync: bool = False
    mirror: bool = True
    hud: bool = False
    themes_dir: str = "themes"
    models_dir: str = "models"
    # CPU thread pools of the booth process; 2 keeps booth + a V2 server on one machine
    # from filling every core (D-34). 0 = no limit (booth on its own machine) (T-97)
    cpu_threads: int = 2
    camera: CameraConfig = field(default_factory=CameraConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    gestures: GestureConfig = field(default_factory=GestureConfig)
    conditioning: ConditioningConfig = field(default_factory=ConditioningConfig)
    gen: GenConfig = field(default_factory=GenConfig)
    cutout: CutoutConfig = field(default_factory=CutoutConfig)
    display: OutputConfig = field(default_factory=OutputConfig)
    state: StateConfig = field(default_factory=StateConfig)
    photo: PhotoConfig = field(default_factory=PhotoConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    def content_size(self) -> tuple[int, int]:
        """Output content size before display rotation (what the compositor renders)."""
        d = self.display
        return (d.height, d.width) if d.rotate in (90, 270) else (d.width, d.height)

    def validate(self) -> None:
        if self.display.rotate not in (0, 90, 180, 270):
            raise ConfigError(f"display.rotate must be 0/90/180/270, got {self.display.rotate}")
        if self.gen.acceleration not in ("xformers", "tensorrt", "none"):
            raise ConfigError(f"gen.acceleration invalid: {self.gen.acceleration!r}")
        if self.gen.swap_mode not in ("background", "blocking"):
            raise ConfigError(f"gen.swap_mode invalid: {self.gen.swap_mode!r}")
        if self.gen.v2_mode not in ("single", "single-wo"):
            raise ConfigError(f"gen.v2_mode must be single|single-wo, got {self.gen.v2_mode!r}")
        if self.gen.v2_steps < 1 or self.gen.v2_steps > 4:
            raise ConfigError("gen.v2_steps must be in 1..4")
        if not 1 <= self.gen.v2_fps <= 60:
            raise ConfigError("gen.v2_fps must be in 1..60")
        if not 0.0 <= self.gen.v2_refresh_changed <= 1.0:
            raise ConfigError("gen.v2_refresh_changed must be in 0..1")
        if not 0.1 <= self.gen.v2_stall_s <= 60.0:
            raise ConfigError("gen.v2_stall_s must be in 0.1..60")
        if not 1.0 <= self.gen.v2_oom_retry_s <= 600.0:
            raise ConfigError("gen.v2_oom_retry_s must be in 1..600")
        if self.cpu_threads < 0 or self.server.cpu_threads < 0:
            raise ConfigError("cpu_threads must be >= 0 (0 = no limit)")
        if self.server.startup_s < 30.0:
            raise ConfigError("server.startup_s must be >= 30")
        if self.cutout.mask not in ("generated", "camera"):
            raise ConfigError("cutout.mask must be generated/camera")
        if len(self.camera.fourcc) not in (0, 4):
            raise ConfigError("camera.fourcc must be empty or 4 characters (e.g. MJPG)")
        if self.cutout.plate_empty_frames < 1:
            raise ConfigError("cutout.plate_empty_frames must be >= 1")
        if self.cutout.plate_every < 1:
            raise ConfigError("cutout.plate_every must be >= 1")
        if self.conditioning.follow_people not in ("auto", "on", "off"):
            raise ConfigError("conditioning.follow_people must be auto/on/off")
        if self.gen.transport not in ("jpeg", "raw", "shm"):
            raise ConfigError(f"gen.transport must be raw/jpeg/shm, got {self.gen.transport!r}")
        if self.photo.share_mode not in ("display_only", "lan_qr"):
            raise ConfigError(f"photo.share_mode invalid: {self.photo.share_mode!r}")
        if self.safety.checker not in ("auto", "onnx", "none"):
            raise ConfigError(f"safety.checker invalid: {self.safety.checker!r}")
        if not 0.0 < self.safety.threshold <= 1.0:
            raise ConfigError("safety.threshold must be within (0, 1]")
        if self.safety.every_n < 1 or self.safety.hold_frames < 0:
            raise ConfigError("safety.every_n must be >= 1 and safety.hold_frames >= 0")
        if not 0.0 < self.vision.mask_ema <= 1.0:
            raise ConfigError("vision.mask_ema must be within (0, 1]")
        x0, y0, x1, y1 = self.vision.interaction_zone
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ConfigError(f"vision.interaction_zone invalid: {self.vision.interaction_zone}")
        for name in ("width", "height"):
            if getattr(self.gen, name) <= 0 or getattr(self.gen, name) % 8:
                raise ConfigError(f"gen.{name} must be a positive multiple of 8")
        cw, ch = self.content_size()
        # 3 %: official V2 832×480 vs a 16:9 screen is 2.5 %; stretching that far is fine
        if abs((self.gen.width / self.gen.height) / (cw / ch) - 1.0) > 0.03:
            raise ConfigError(
                f"gen.width/height ({self.gen.width}x{self.gen.height}) must have the aspect "
                f"of the output content ({cw}x{ch}), or the picture is distorted; e.g. "
                f"{self.gen.width}x{round(self.gen.width * ch / cw / 8) * 8}"
            )


def _coerce(value: Any, tp: Any, where: str) -> Any:
    """Check/convert a TOML or CLI value against a (simple) type annotation."""
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = typing.get_args(tp)
        if value is None and type(None) in args:
            return None
        errors = []
        for arg in args:
            if arg is type(None):
                continue
            try:
                return _coerce(value, arg, where)
            except ConfigError as e:
                errors.append(str(e))
        raise ConfigError(f"{where}: {value!r} does not match {tp}")
    if origin is tuple:
        args = typing.get_args(tp)
        if not isinstance(value, (list, tuple)) or len(value) != len(args):
            raise ConfigError(f"{where}: expected {len(args)}-item list, got {value!r}")
        return tuple(
            _coerce(v, a, f"{where}[{i}]") for i, (v, a) in enumerate(zip(value, args, strict=True))
        )
    if tp is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{where}: expected bool, got {value!r}")
    if tp is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        raise ConfigError(f"{where}: expected int, got {value!r}")
    if tp is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        raise ConfigError(f"{where}: expected float, got {value!r}")
    if tp is str:
        if isinstance(value, str):
            return value
        raise ConfigError(f"{where}: expected str, got {value!r}")
    raise ConfigError(f"{where}: unsupported type {tp}")  # pragma: no cover


_REMOVED_KEYS = {
    "gen.v2_delay_s": "V2 no longer delays playback; delete the line from config.toml",
}


def _apply(obj: Any, data: dict[str, Any], prefix: str = "") -> None:
    hints = typing.get_type_hints(type(obj))
    fields = {f.name for f in dataclasses.fields(obj)}
    for key, value in data.items():
        where = f"{prefix}{key}"
        if key not in fields:
            if where in _REMOVED_KEYS:
                raise ConfigError(f"{where} was removed: {_REMOVED_KEYS[where]}")
            raise ConfigError(f"unknown config key: {where}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            if not isinstance(value, dict):
                raise ConfigError(f"{where}: expected a table/section")
            _apply(current, value, prefix=f"{where}.")
        else:
            setattr(obj, key, _coerce(value, hints[key], where))


def restyle_path_enabled(cfg: AppConfig) -> bool:
    """True for StreamDiffusionV2 (local or remote server in the same config)."""
    if cfg.gen.restyle_path:
        return True
    return cfg.generator == "streamdiffusionv2" or cfg.server.generator == "streamdiffusionv2"


def load_config(
    path: str | Path | None = None, overrides: dict[str, Any] | None = None
) -> AppConfig:
    """Build an :class:`AppConfig` from defaults, an optional TOML file and overrides.

    ``overrides`` uses dotted keys, e.g. ``{"gen.width": 768, "headless": True}``.
    """
    cfg = AppConfig()
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"config file not found: {p}")
        with p.open("rb") as f:
            try:
                data = tomllib.load(f)
            except tomllib.TOMLDecodeError as e:
                raise ConfigError(f"{p}: {e}") from e
        _apply(cfg, data)
    for dotted, value in (overrides or {}).items():
        *parents, leaf = dotted.split(".")
        nested: dict[str, Any] = {leaf: value}
        for parent in reversed(parents):
            nested = {parent: nested}
        _apply(cfg, nested)
    cfg.validate()
    return cfg


def config_to_dict(cfg: AppConfig) -> dict[str, Any]:
    return dataclasses.asdict(cfg)
