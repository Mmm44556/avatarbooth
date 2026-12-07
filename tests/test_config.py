from __future__ import annotations

from pathlib import Path

import pytest

from avb.config import AppConfig, ConfigError, load_config, restyle_path_enabled


def test_defaults() -> None:
    cfg = load_config()
    assert cfg == AppConfig()
    assert cfg.generator == "passthrough"
    assert cfg.mirror is True
    assert cfg.photo.share_mode == "display_only"


def test_toml_and_overrides(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text(
        'source = "clip.mp4"\n'
        "[gen]\nwidth = 768\n"
        "[vision]\ninteraction_zone = [0.1, 0, 0.9, 1]\n"
        "[camera]\nexposure = 3\n"
    )
    cfg = load_config(p, {"gen.width": 512, "headless": True})
    assert cfg.source == "clip.mp4"
    assert cfg.gen.width == 512  # CLI override wins over file
    assert cfg.headless is True
    assert cfg.vision.interaction_zone == (0.1, 0.0, 0.9, 1.0)
    assert cfg.camera.exposure == 3.0


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("[gen]\nwidht = 512\n", "unknown config key: gen.widht"),
        ("[gen]\nwidth = '512'\n", "gen.width"),
        ("headless = 1\n", "headless"),
        ("gen = 3\n", "gen"),
        ("[display]\nrotate = 45\n", "rotate"),
        ("[gen]\nwidth = 500\n", "multiple of 8"),
        ("[gen]\nv2_delay_s = 0.5\n", "v2_delay_s was removed"),
        ("[gen]\nv2_fps = 0\n", "v2_fps"),
        ("[gen]\nv2_stall_s = 0\n", "v2_stall_s"),
        ("[vision]\ninteraction_zone = [0.5, 0, 0.2, 1]\n", "interaction_zone"),
    ],
)
def test_invalid_config(tmp_path: Path, text: str, match: str) -> None:
    p = tmp_path / "config.toml"
    p.write_text(text)
    with pytest.raises(ConfigError, match=match):
        load_config(p)


def test_restyle_path_follows_v2_server() -> None:
    cfg = load_config()
    assert restyle_path_enabled(cfg) is False
    cfg.server.generator = "streamdiffusionv2"
    assert restyle_path_enabled(cfg) is True
    cfg.server.generator = "passthrough"
    cfg.gen.restyle_path = True
    assert restyle_path_enabled(cfg) is True


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")


def test_server_startup_budget_is_configurable() -> None:
    """T-87: the supervisor start limit covers V2 load + warm-up by default."""
    from avb.config import ConfigError, load_config

    assert load_config(None).server.startup_s >= 600 + 120
    assert load_config(None, {"server.startup_s": 1800}).server.startup_s == 1800
    with pytest.raises(ConfigError):
        load_config(None, {"server.startup_s": 5})
