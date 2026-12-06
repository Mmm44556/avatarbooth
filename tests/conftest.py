from __future__ import annotations

import importlib.util

import pytest


def _cuda_available() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch  # only imported when installed (cuda extra); never by avb itself

    return bool(torch.cuda.is_available())


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not any("cuda" in item.keywords for item in items):
        return
    if _cuda_available():
        return
    skip = pytest.mark.skip(reason="CUDA not available on this machine")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory: pytest.TempPathFactory):
    """All synthetic scenarios (T-11), generated once per test session."""
    import make_synthetic_fixtures as msf

    out = tmp_path_factory.mktemp("synthetic")
    for name in msf.SCENARIOS:
        msf.write_fixture(name, out)
    return out
