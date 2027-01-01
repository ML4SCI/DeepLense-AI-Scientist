"""Tests for backend, inference backend, and sandbox name selection (#1205)."""

from __future__ import annotations

import numpy as np
import pytest

from dlens.schemas import SimConfig
from dlens.tools import _sim_backends
from dlens.tools._inference import get_infer_backend
from dlens.tools._sandbox import get_sandbox
from dlens.tools._sim_backends import get_backend


@pytest.mark.parametrize(
    ("getter", "raw_name", "expected_name"),
    [
        pytest.param(get_backend, "Mock", "mock", id="sim-capital"),
        pytest.param(get_backend, "", "mock", id="sim-empty-auto"),
        pytest.param(get_infer_backend, "Mock", "mock", id="infer-capital"),
        pytest.param(get_infer_backend, "", "centroid", id="infer-empty-auto"),
        pytest.param(get_sandbox, "Local", "local", id="sandbox-capital"),
        pytest.param(get_sandbox, "", "docker", id="sandbox-empty-docker"),
    ],
)


def test_pick_by_name_normalizes_case_and_empty_default(
    monkeypatch: pytest.MonkeyPatch,
    getter,
    raw_name: str,
    expected_name: str,
) -> None:
    monkeypatch.setattr(_sim_backends, "deeplense_available", lambda: False)
    assert getter(raw_name).name == expected_name



@pytest.mark.parametrize("name", ["deeplense", "auto"])
def test_get_backend_returns_deeplense_when_installed(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    monkeypatch.setattr(_sim_backends, "deeplense_available", lambda: True)
    assert get_backend(name).name == "deeplense"


@pytest.mark.parametrize("name", ["mock", "auto"])
def test_get_backend_passes_seed_to_mock(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    monkeypatch.setattr(_sim_backends, "deeplense_available", lambda: False)
    config = SimConfig(
        substructure_type="no_sub",
        model_config_name="Model_II",
        num_images=1,
    )
    one = get_backend(name, seed=1).generate(config)[0]
    two = get_backend(name, seed=2).generate(config)[0]
    assert not np.array_equal(one, two)