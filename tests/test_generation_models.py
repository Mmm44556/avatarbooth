"""D-06 approved (2026-12-06): the generation defaults are manifest ids that resolve to
local snapshots under models/hf/, so an NVIDIA host runs after ``fetch_models.py
--generation`` without any HF repo id in the config."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from avb.config import GenConfig
from avb.core.models import ModelNotAvailable, resolve_model_ref
from avb.core.types import GenRequest
from avb.gen.base import ControlNetSpec, GenerationError, ThemeParams
from avb.gen.streamdiffusion_backend import SDBackendConfig, StreamDiffusionGenerator

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = """
[[model]]
id = "base"
file = "hf/base"
hf_repo = "org/base"
revision = "0000000000000000000000000000000000000000"
license = "CreativeML OpenRAIL-M"
approved = true
group = "generation"
[model.files]
"model_index.json" = "sha1:0"
"unet/w.safetensors" = "sha256:0"

[[model]]
id = "lora"
file = "hf/lora"
hf_repo = "org/lora"
revision = "0000000000000000000000000000000000000000"
license = "OpenRAIL++"
approved = true
group = "generation"
[model.files]
"w.safetensors" = "sha256:0"

[[model]]
id = "cn"
file = "hf/cn"
hf_repo = "org/cn"
revision = "0000000000000000000000000000000000000000"
license = "OpenRAIL"
approved = true
group = "generation"
[model.files]
"config.json" = "sha1:0"

[[model]]
id = "vae"
file = "hf/vae"
hf_repo = "org/vae"
revision = "0000000000000000000000000000000000000000"
license = "MIT"
approved = true
group = "generation"
[model.files]
"config.json" = "sha1:0"

[[model]]
id = "secret"
file = "hf/secret"
hf_repo = "org/secret"
revision = "0000000000000000000000000000000000000000"
license = "CreativeML OpenRAIL-M"
approved = false
group = "generation"
[model.files]
"config.json" = "sha1:0"
"""


def _models(tmp_path: Path, download: tuple[str, ...] = ("base", "lora", "cn", "vae")) -> Path:
    (tmp_path / "manifest.toml").write_text(MANIFEST)
    entries = {e["id"]: e for e in tomllib.loads(MANIFEST)["model"]}
    for mid in download:
        for f in entries[mid]["files"]:
            p = tmp_path / entries[mid]["file"] / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
    return tmp_path


def test_resolve_model_ref(tmp_path: Path) -> None:
    models = _models(tmp_path, download=("base",))
    assert resolve_model_ref("base", models) == str(models / "hf" / "base")
    assert resolve_model_ref("org/other", models) == "org/other"  # not a manifest id
    assert resolve_model_ref("", models) == ""
    with pytest.raises(ModelNotAvailable, match="fetch_models.py --generation"):
        resolve_model_ref("lora", models)  # listed, not downloaded
    with pytest.raises(ModelNotAvailable, match="not approved"):
        resolve_model_ref("secret", models)
    assert resolve_model_ref("base", tmp_path / "nowhere") == "base"  # no manifest


class FakeWrapper:
    instances: list[FakeWrapper] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        FakeWrapper.instances.append(self)

    def prepare(self, **_) -> None:
        pass

    def update_stream_params(self, **_) -> None:
        pass

    def update_control_image(self, index, image) -> None:
        pass

    def img2img(self, image, prompt=None):
        return (np.asarray(image, np.float32) / 255.0)[None]


def test_backend_loads_local_snapshots(tmp_path: Path) -> None:
    models = _models(tmp_path)
    FakeWrapper.instances.clear()
    g = StreamDiffusionGenerator(
        SDBackendConfig(
            model_id="base",
            lcm_lora="lora",
            vae_id="vae",
            controlnet_models=(("pose", "cn"),),
            models_dir=str(models),
            width=64,
            height=64,
            swap_mode="blocking",
        ),
        theme=ThemeParams(prompt="p", controlnets=(ControlNetSpec("pose", 0.8),)),
        wrapper_factory=FakeWrapper,
        require_cuda=False,
    )
    pose = np.zeros((64, 64, 3), np.uint8)
    g.generate(GenRequest(0, 0, np.zeros((64, 64, 3), np.uint8), {"pose": pose}, "t", 0))
    kw = FakeWrapper.instances[-1].kwargs
    hf = models / "hf"
    assert kw["model_id_or_path"] == str(hf / "base")
    assert kw["lora_dict"] == {str(hf / "lora"): 1.0}
    assert kw["vae_id"] == str(hf / "vae")
    assert [c["model_id"] for c in kw["controlnet_config"]] == [str(hf / "cn")]


def test_backend_missing_snapshot_is_a_generation_error(tmp_path: Path) -> None:
    models = _models(tmp_path, download=("base",))
    with pytest.raises(GenerationError, match="--generation"):
        StreamDiffusionGenerator(
            SDBackendConfig(model_id="base", lcm_lora="lora", models_dir=str(models)),
            theme=ThemeParams(prompt="p"),
            wrapper_factory=FakeWrapper,
            require_cuda=False,
        ).warmup()


def test_defaults_are_the_approved_d06_set() -> None:
    cfg = GenConfig()
    entries = {
        e["id"]: e for e in tomllib.loads((ROOT / "models" / "manifest.toml").read_text())["model"]
    }
    wanted = {
        cfg.base_model: "stable-diffusion-v1-5/stable-diffusion-v1-5",
        cfg.lcm_lora: "latent-consistency/lcm-lora-sdv1-5",
        cfg.vae_model: "madebyollin/taesd",
        cfg.controlnet_pose: "lllyasviel/control_v11p_sd15_openpose",
        cfg.controlnet_canny: "lllyasviel/control_v11p_sd15_canny",
    }
    for mid, repo in wanted.items():
        e = entries[mid]
        assert e["hf_repo"] == repo and e["approved"] is True and e["group"] == "generation"
        assert not e.get("optional"), f"{mid} is a default, it must be fetched by default"
    assert cfg.controlnet_depth == ""  # needs a depth estimator first
