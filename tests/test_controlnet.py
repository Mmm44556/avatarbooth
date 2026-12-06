"""T-33: ControlNet + LoRA + theme hot switch (fake wrapper on any machine; CUDA marked)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from avb.booth.metrics import pose_error
from avb.config import ConfigError, GenConfig, load_config
from avb.core.types import GenRequest
from avb.gen.base import ControlNetSpec, GenerationError, LoraSpec, ThemeParams
from avb.gen.streamdiffusion_backend import SDBackendConfig, StreamDiffusionGenerator

POSE_MODEL, CANNY_MODEL = "cand/openpose", "cand/canny"


class Fake:
    """StreamDiffusionWrapper surface incl. ControlNet (signatures from the fork)."""

    instances: list[Fake] = []
    gate: threading.Event | None = None  # when set, construction blocks until released
    fail = False

    def __init__(self, **kw) -> None:
        if Fake.gate is not None and Fake.instances:  # only rebuilds block
            assert Fake.gate.wait(5)
        if Fake.fail and Fake.instances:
            raise RuntimeError("CUDA out of memory")
        self.kw = kw
        self.use_controlnet = kw["use_controlnet"]
        self.updates: list[dict] = []
        self.control_images: dict[int, np.ndarray] = {}
        self.tag = len(Fake.instances) + 1  # output value identifies the pipeline
        Fake.instances.append(self)

    def prepare(self, **kw) -> None:
        self.prepared = kw

    def update_stream_params(self, **kw) -> None:
        self.updates.append(kw)

    def update_control_image(self, index, image) -> None:
        if not self.use_controlnet:
            raise RuntimeError("ControlNet support not enabled")
        self.control_images[index] = np.asarray(image)

    def img2img(self, image):
        h, w = np.asarray(image).shape[:2]
        return np.full((1, h, w, 3), self.tag / 10.0, np.float32)

    def cleanup_controlnets(self) -> None:
        self.cleaned = True


@pytest.fixture(autouse=True)
def _reset():
    Fake.instances.clear()
    Fake.gate, Fake.fail = None, False
    yield
    if Fake.gate is not None:
        Fake.gate.set()


def _gen(theme: ThemeParams, swap_mode: str = "background") -> StreamDiffusionGenerator:
    cfg = SDBackendConfig(
        model_id="cand/base",
        width=64,
        height=64,
        controlnet_models=(("pose", POSE_MODEL), ("canny", CANNY_MODEL)),
        swap_mode=swap_mode,
    )
    return StreamDiffusionGenerator(cfg, theme, wrapper_factory=Fake, require_cuda=False)


CN2 = (ControlNetSpec("pose", 0.8), ControlNetSpec("canny", 0.4))


def _req(i: int = 0, control: dict | None = None) -> GenRequest:
    return GenRequest(i, i, np.full((64, 64, 3), 90, np.uint8), control or {}, "t", 0)


def test_controlnets_built_with_passthrough_preprocessor() -> None:
    _gen(ThemeParams(prompt="p", controlnets=CN2))
    kw = Fake.instances[0].kw
    assert kw["use_controlnet"] is True and kw["use_ipadapter"] is False
    assert kw["controlnet_config"] == [
        {
            "model_id": POSE_MODEL,
            "preprocessor": "passthrough",
            "conditioning_scale": 0.8,
            "enabled": True,
        },
        {
            "model_id": CANNY_MODEL,
            "preprocessor": "passthrough",
            "conditioning_scale": 0.4,
            "enabled": True,
        },
    ]


def test_control_maps_fed_each_frame_in_order() -> None:
    g = _gen(ThemeParams(controlnets=CN2))
    pose = np.zeros((32, 32, 3), np.uint8)
    pose[5:10] = 255  # other size -> resized to generation size
    g.generate(_req(0, {"pose": pose}))  # no canny map this frame -> blank map
    imgs = Fake.instances[0].control_images
    assert imgs[0].shape == (64, 64, 3) and imgs[0].max() == 255
    assert imgs[1].shape == (64, 64, 3) and imgs[1].max() == 0
    assert g.health()["controlnets"] == ["pose", "canny"]


def test_model_resolution_and_errors() -> None:
    _gen(ThemeParams(controlnets=(ControlNetSpec("pose", 1.0, model="theme/own-pose"),)))
    assert Fake.instances[0].kw["controlnet_config"][0]["model_id"] == "theme/own-pose"
    with pytest.raises(GenerationError, match="D-06"):
        _gen(ThemeParams(controlnets=(ControlNetSpec("depth"),)))  # no depth model set
    with pytest.raises(GenerationError, match="unknown ControlNet"):
        _gen(ThemeParams(controlnets=(ControlNetSpec("normal"),)))


def test_weight_change_is_a_hot_update() -> None:
    g = _gen(ThemeParams(prompt="a", controlnets=CN2))
    g.load_theme(ThemeParams(prompt="b", controlnets=(ControlNetSpec("pose", 0.3), CN2[1])))
    assert len(Fake.instances) == 1
    upd = Fake.instances[0].updates[-1]
    assert upd["prompt_list"] == [("b", 1.0)]
    assert [c["conditioning_scale"] for c in upd["controlnet_config"]] == [0.3, 0.4]
    assert g.theme.prompt == "b"


def test_structural_change_rebuilds_in_background_without_interrupting() -> None:
    g = _gen(ThemeParams(prompt="a", controlnets=CN2[:1]))
    Fake.gate = threading.Event()
    g.load_theme(ThemeParams(prompt="b", lora=(LoraSpec("b.safetensors"),), controlnets=CN2))
    assert g.rebuilding and g.health()["rebuilding"]
    for i in range(5):  # old pipeline keeps serving while the new one builds
        out = g.generate(_req(i, {"pose": np.zeros((64, 64, 3), np.uint8)}))
        assert int(out.image[0, 0, 0]) == 26  # pipeline 1 (0.1 * 255)
    assert g.theme.prompt == "a"
    Fake.gate.set()
    assert g.wait_ready(2)
    assert not g.rebuilding and g.theme.prompt == "b" and len(Fake.instances) == 2
    assert int(g.generate(_req(9)).image[0, 0, 0]) == 51  # pipeline 2
    assert Fake.instances[0].cleaned  # old ControlNets released


def test_newer_theme_supersedes_pending_build() -> None:
    g = _gen(ThemeParams(prompt="a"))
    Fake.gate = threading.Event()
    g.load_theme(ThemeParams(prompt="slow", lora=(LoraSpec("x.safetensors"),)))
    g.load_theme(ThemeParams(prompt="c"))  # same structure as running pipeline: hot update
    assert g.theme.prompt == "c"
    Fake.gate.set()
    assert g.wait_ready(2)
    assert g.theme.prompt == "c"  # the stale build was dropped, not swapped in


def test_failed_rebuild_keeps_old_theme_running() -> None:
    g = _gen(ThemeParams(prompt="a"))
    Fake.fail = True
    g.load_theme(ThemeParams(prompt="b", lora=(LoraSpec("x.safetensors"),)))
    assert g.wait_ready(2)
    assert g.theme.prompt == "a" and "out of memory" in g.health()["error"]
    assert g.generate(_req()).image.shape == (64, 64, 3)


def test_blocking_swap_mode() -> None:
    g = _gen(ThemeParams(prompt="a"), swap_mode="blocking")
    g.load_theme(ThemeParams(prompt="b", lora=(LoraSpec("x.safetensors"),)))
    assert not g.rebuilding and g.theme.prompt == "b" and len(Fake.instances) == 2


def test_stream_never_breaks_during_repeated_switches() -> None:
    """A generate loop runs while themes switch back and forth: no exception, no blank."""
    g = _gen(ThemeParams(prompt="a", controlnets=CN2[:1]))
    stop, errors, outs = threading.Event(), [], []

    def loop() -> None:
        i = 0
        while not stop.is_set():
            try:
                outs.append(g.generate(_req(i, {"pose": np.zeros((64, 64, 3), np.uint8)})))
            except Exception as e:  # noqa: BLE001
                errors.append(e)
            i += 1

    t = threading.Thread(target=loop)
    t.start()
    themes = [
        ThemeParams(prompt="b", controlnets=CN2),
        ThemeParams(prompt="c", lora=(LoraSpec("c.safetensors"),), controlnets=CN2[:1]),
        ThemeParams(prompt="d", controlnets=CN2[:1]),
    ]
    for th in themes:
        t0 = time.perf_counter()
        g.load_theme(th)
        assert g.wait_ready(1.0) and time.perf_counter() - t0 <= 1.0
        assert g.theme.prompt == th.prompt
    stop.set()
    t.join()
    assert not errors and outs and all(o.image.max() > 0 for o in outs)


def test_config_fields_and_factory() -> None:
    from avb.gen.factory import _create_backend

    cfg = load_config(None, {"gen.controlnet_pose": POSE_MODEL, "gen.swap_mode": "blocking"})
    assert cfg.gen.controlnet_pose == POSE_MODEL and cfg.gen.controlnet_depth == ""
    with pytest.raises(ConfigError):
        load_config(None, {"gen.swap_mode": "later"})
    with pytest.raises(GenerationError):  # Mac: no CUDA; the call still reaches the backend
        _create_backend("streamdiffusion", GenConfig(base_model="x", controlnet_pose="y"))


# ---------------------------------------------------------------------- metric


def _person(dx: float = 0.0, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    lm = rng.uniform(0.4, 0.6, (33, 2))
    lm[[11, 12, 23, 24]] = [[0.45, 0.3], [0.55, 0.3], [0.46, 0.5], [0.54, 0.5]]
    lm = (lm - 0.5) * scale + 0.5
    lm[:, 0] += dx
    return lm, np.ones(33)


def test_pose_error_metric() -> None:
    a = _person()
    assert pose_error([a], [a]).error == 0.0
    shifted = (a[0] + [0.02, 0.0], a[1])
    r = pose_error([a], [shifted])
    assert r.error == pytest.approx(0.02 / 0.2) and r.matched == 1 and r.missing == 0
    assert pose_error([a], []).missing == 1
    b = _person(dx=0.3)
    r2 = pose_error([a, b], [b, a])  # order does not matter
    assert r2.error == 0.0 and r2.matched == 2
    hidden = (a[0], np.zeros(33))
    assert pose_error([a], [hidden]).missing == 1


# ------------------------------------------------------------------------- CUDA

CUDA_MODEL = os.environ.get("AVB_CUDA_TEST_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5")
CUDA_POSE_CN = os.environ.get("AVB_CUDA_TEST_POSE_CN", "lllyasviel/control_v11p_sd15_openpose")
REAL = Path("fixtures/real")


@pytest.mark.cuda
@pytest.mark.slow
def test_cuda_theme_switch_uninterrupted_under_1s() -> None:
    """[CUDA] switching themes while streaming: no exception, no black frame, <= 1 s."""
    cfg = SDBackendConfig(model_id=CUDA_MODEL, controlnet_models=(("pose", CUDA_POSE_CN),))
    g = StreamDiffusionGenerator(cfg, ThemeParams(prompt="a football player, stadium"))
    g.warmup()
    img = np.full((512, 512, 3), 120, np.uint8)
    for th in (
        ThemeParams(prompt="an astronaut on the moon", strength=0.6),
        ThemeParams(prompt="a knight, castle", controlnets=(ControlNetSpec("pose", 0.8),)),
    ):
        t0 = time.perf_counter()
        g.load_theme(th)
        while g.rebuilding:
            out = g.generate(GenRequest(0, 0, img, {}, "t", 0)).image
            assert out.mean() > 5
        assert time.perf_counter() - t0 <= 1.0
    g.close()


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(not any(REAL.glob("*.mp4")), reason="[HUMAN] needs fixtures/real (T-14)")
def test_cuda_controlnet_improves_pose_consistency() -> None:
    """[CUDA] generated frames keep the input pose better with ControlNet pose on."""
    from avb.booth.conditioning import Conditioner
    from avb.booth.metrics import pose_error_images
    from avb.core.capture import VideoSource
    from avb.core.models import resolve_model
    from avb.core.vision import MediaPipePose, Vision

    video = sorted(REAL.glob("*.mp4"))[0]
    model = resolve_model("mp-pose-full", Path("models"))
    errors = {}
    for use_cn in (False, True):
        theme = ThemeParams(
            prompt="a football player in a red jersey, stadium",
            strength=0.6,
            controlnets=(ControlNetSpec("pose", 1.0),) if use_cn else (),
        )
        cfg = SDBackendConfig(model_id=CUDA_MODEL, controlnet_models=(("pose", CUDA_POSE_CN),))
        g = StreamDiffusionGenerator(cfg, theme)
        g.warmup()
        vision = Vision.from_config(load_config(None).vision, Path("models"))
        cond = Conditioner(512, 512, controls=("pose",))
        det_in, det_out = MediaPipePose(model), MediaPipePose(model)
        errs = []
        with VideoSource(video) as src:
            for fid, ts, rgb in src:
                if fid >= 90:
                    break
                c = cond(rgb, vision.process(fid, ts, rgb))
                out = g.generate(GenRequest(fid, ts, c.image, c.control, "t", 0)).image
                r = pose_error_images(
                    lambda im, t=ts, d=det_in: d.detect(im, t),
                    lambda im, t=ts, d=det_out: d.detect(im, t),
                    c.image,
                    out,
                )
                if r.matched:
                    errs.append(r.error)
        errors[use_cn] = float(np.mean(errs))
        g.close()
    assert errors[True] < errors[False], errors
