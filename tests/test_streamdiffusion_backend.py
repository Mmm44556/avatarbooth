"""T-31: StreamDiffusion backend. Glue logic tested with a fake wrapper (any machine);
real generation is marked ``cuda``."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from avb.config import GenConfig
from avb.core.types import GenRequest
from avb.gen.base import GenerationError, LoraSpec, ThemeParams
from avb.gen.factory import create_generator
from avb.gen.streamdiffusion_backend import (
    SDBackendConfig,
    StreamDiffusionGenerator,
    _default_wrapper_factory,
    approved_config,
    cuda_available,
    install_controlnet_aux_stub,
    install_diffusers_ipadapter_stub,
    strength_to_t_index,
)


@pytest.mark.parametrize(
    ("strength", "steps", "expected"),
    [(0.36, 2, [32, 45]), (0.5, 1, [25]), (1.0, 4, [0, 15, 30, 45]), (0.2, 3, [40, 42, 45])],
)
def test_strength_to_t_index(strength: float, steps: int, expected: list[int]) -> None:
    assert strength_to_t_index(strength, steps, 50) == expected


def test_strength_to_t_index_properties() -> None:
    for s in np.linspace(0.05, 1.0, 20):
        for k in (1, 2, 3, 4):
            idx = strength_to_t_index(float(s), k, 50)
            assert len(idx) == k and idx == sorted(set(idx)) and idx[0] >= 0 and idx[-1] < 50
    assert strength_to_t_index(0.8, 2)[0] < strength_to_t_index(0.3, 2)[0]  # more = earlier
    assert strength_to_t_index(0.05, 4, 50) == [46, 47, 48, 49]  # fits instead of failing
    with pytest.raises(ValueError):
        strength_to_t_index(0.0, 2)


class FakeWrapper:
    """Mimics the StreamDiffusionWrapper surface we use (signatures from the fork)."""

    instances: list[FakeWrapper] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.prepared: dict = {}
        self.updates: list[dict] = []
        self.calls = 0
        FakeWrapper.instances.append(self)

    def prepare(
        self, prompt, negative_prompt="", num_inference_steps=50, guidance_scale=1.2, delta=1.0, **_
    ):
        self.prepared = dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            delta=delta,
        )

    def update_stream_params(self, **kwargs) -> None:
        self.updates.append(kwargs)

    def img2img(self, image, prompt=None):
        self.calls += 1
        arr = np.asarray(image, np.float32) / 255.0
        return (1.0 - arr)[None]  # (1, H, W, 3) float in [0, 1], like output_type="np"


def _gen(theme: ThemeParams | None = None, **cfg) -> StreamDiffusionGenerator:
    FakeWrapper.instances.clear()
    return StreamDiffusionGenerator(
        SDBackendConfig(model_id="some/candidate", **cfg),
        theme=theme,
        wrapper_factory=FakeWrapper,
        require_cuda=False,
    )


def test_build_passes_expected_arguments() -> None:
    theme = ThemeParams(
        prompt="a striker in a stadium",
        strength=0.36,
        steps=2,
        seed=7,
        guidance_scale=1.1,
        lora=(LoraSpec("themes/a/lora.safetensors", 0.8),),
    )
    g = _gen(theme)
    w = FakeWrapper.instances[0]
    kw = w.kwargs
    assert kw["model_id_or_path"] == "some/candidate" and kw["mode"] == "img2img"
    assert kw["t_index_list"] == [32, 45] and kw["seed"] == 7 and kw["output_type"] == "np"
    assert kw["use_ipadapter"] is False and kw["use_controlnet"] is False
    assert kw["lora_dict"] == {
        "latent-consistency/lcm-lora-sdv1-5": 1.0,
        "themes/a/lora.safetensors": 0.8,
    }
    assert w.prepared["prompt"] == "a striker in a stadium"
    assert "logo" in w.prepared["negative_prompt"] and w.prepared["guidance_scale"] == 1.1
    assert g.health()["t_index_list"] == [32, 45]


def test_generate_converts_output_and_resizes() -> None:
    g = _gen(width=64, height=64)
    img = np.full((48, 80, 3), 100, np.uint8)  # wrong size -> resized to 64x64
    res = g.generate(GenRequest(3, 0, img, {}, "t", 0))
    assert res.image.shape == (64, 64, 3) and res.image.dtype == np.uint8
    assert res.frame_id == 3 and int(res.image[0, 0, 0]) == 155  # 1 - 100/255
    assert g.health()["frames"] == 1 and g.health()["ok"]


def test_hot_theme_update_vs_rebuild() -> None:
    g = _gen(ThemeParams(prompt="a", strength=0.5, steps=2))
    g.load_theme(ThemeParams(prompt="b", strength=0.6, steps=2, seed=9))
    assert len(FakeWrapper.instances) == 1  # no rebuild for prompt/strength/seed
    upd = FakeWrapper.instances[0].updates[-1]
    assert upd["prompt_list"] == [("b", 1.0)] and upd["seed"] == 9
    assert upd["t_index_list"] == strength_to_t_index(0.6, 2)
    g.load_theme(ThemeParams(prompt="c", lora=(LoraSpec("x.safetensors"),)))
    assert g.wait_ready(2)  # rebuilds run in the background since T-33
    assert len(FakeWrapper.instances) == 2  # LoRA change -> rebuild


def test_errors() -> None:
    with pytest.raises(GenerationError, match="base model"):
        StreamDiffusionGenerator(
            SDBackendConfig(model_id=""), wrapper_factory=FakeWrapper, require_cuda=False
        )
    if not cuda_available():
        with pytest.raises(GenerationError, match="CUDA"):
            StreamDiffusionGenerator(SDBackendConfig(model_id="x"))
        with pytest.raises(GenerationError):
            create_generator("streamdiffusion", GenConfig(base_model="x"))

    class Boom(FakeWrapper):
        def img2img(self, image, prompt=None):
            raise RuntimeError("CUDA out of memory")

    g = StreamDiffusionGenerator(
        SDBackendConfig(model_id="x"), wrapper_factory=Boom, require_cuda=False
    )
    with pytest.raises(GenerationError, match="out of memory"):
        g.generate(GenRequest(0, 0, np.zeros((512, 512, 3), np.uint8), {}, "t", 0))
    assert g.health()["ok"] is False


def test_controlnet_aux_stub_covers_streamdiffusion_imports() -> None:
    install_controlnet_aux_stub()
    import controlnet_aux

    assert controlnet_aux._avb_stub
    assert hasattr(controlnet_aux, "LineartDetector")
    assert hasattr(controlnet_aux, "OpenposeDetector")
    with pytest.raises(GenerationError, match="passthrough"):
        controlnet_aux.LineartDetector.from_pretrained("x")


def test_diffusers_ipadapter_stub_has_trt_processors() -> None:
    install_diffusers_ipadapter_stub()
    from diffusers_ipadapter.ip_adapter.attention_processor import (  # type: ignore[import-not-found]
        TRTIPAttnProcessor,
        TRTIPAttnProcessor2_0,
    )

    assert TRTIPAttnProcessor is not None and TRTIPAttnProcessor2_0 is not None


def test_wrapper_import_error_is_generation_error() -> None:
    import builtins

    orig = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        if name in {"streamdiffusion", "streamdiffusion.wrapper"}:
            raise ImportError("streamdiffusion missing")
        return orig(name, globals, locals, fromlist, level)

    with (
        patch("builtins.__import__", side_effect=fake_import),
        pytest.raises(GenerationError, match="CUDA_SETUP"),
    ):
        _default_wrapper_factory()


# ------------------------------------------------------------------------- CUDA


def _frame(seed: int = 0) -> np.ndarray:
    """A person-like test image: gradient background + figure (no real person)."""
    y, x = np.mgrid[0:512, 0:512]
    img = np.stack([x // 2, y // 2, 255 - (x + y) // 4], -1).astype(np.uint8)
    img[150:480, 200:310] = (200, 40, 40)
    img[80:160, 220:290] = (230, 190, 160)
    return img


@pytest.mark.cuda
def test_cuda_img2img_reasonable_and_reproducible() -> None:
    """[CUDA] 512x512 output is a real image (not black, not noise) and same seed repeats."""
    theme = ThemeParams(
        prompt="a football player in a red jersey, stadium, photo", strength=0.5, steps=2, seed=42
    )
    outs = []
    for _ in range(2):
        g = StreamDiffusionGenerator(approved_config(), theme=theme)
        g.warmup()
        frames = [g.generate(GenRequest(i, i * 33, _frame(), {}, "t", 0)).image for i in range(5)]
        outs.append(frames[-1])
        g.close()
    a, b = outs
    assert a.shape == (512, 512, 3) and a.dtype == np.uint8
    assert a.mean() > 15 and a.std() > 10  # not black / flat
    gray = a.mean(-1)
    hf = np.abs(np.diff(gray, axis=1)).mean()
    assert hf < 40  # not per-pixel noise (random noise gives ~85)
    assert np.abs(a.astype(int) - b).mean() < 3  # same seed -> same result (fp16 tolerance)


def test_hot_update_waits_for_the_running_frame() -> None:
    """T-96: a theme hot update never changes stream params while img2img runs."""
    import threading
    import time

    g = _gen(ThemeParams(prompt="a", strength=0.5, steps=2))
    w = FakeWrapper.instances[0]
    events: list[str] = []
    inside = threading.Event()
    real = w.img2img

    def slow_img2img(image, prompt=None):
        events.append("start")
        inside.set()
        time.sleep(0.1)
        events.append("end")
        return real(image, prompt)

    w.img2img = slow_img2img  # type: ignore[method-assign]
    w.update_stream_params = lambda **kw: events.append("update")  # type: ignore[method-assign]
    req = GenRequest(0, 0, np.zeros((64, 64, 3), np.uint8), {}, "t", 0)
    t = threading.Thread(target=g.generate, args=(req,))
    t.start()
    inside.wait(1)
    g.load_theme(ThemeParams(prompt="b", strength=0.6, steps=2))
    t.join(2)
    assert events == ["start", "end", "update"]
