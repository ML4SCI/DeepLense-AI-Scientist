"""Regression tests for dataset-plan resource estimates (#1131)."""

import pytest

from dlens.agents._data_simulation import format_dataset_plan
from dlens.schemas import DatasetPlan


def _estimated_text(images, backend):
    """Return the complete disk and runtime estimate shown in the approval box."""
    plan = DatasetPlan(
        classes=[{"substructure_type": "cdm", "num_images": images}],
        model_config_name="Model_I",
    )
    lines = format_dataset_plan(plan, backend_name=backend).splitlines()
    return " | ".join(
        line.split(":", 1)[1].strip()
        for line in lines
        if "Estimated" in line
    )


@pytest.mark.parametrize(
    ("images", "backend", "expected"),
    [
        pytest.param(
            10_000,
            "mock",
            "~1.7 GB | ~50s (mock backend estimate)",
            id="disk-size-uses-gb",
        ),
        pytest.param(
            1,
            "deeplense",
            "~176.7 KB | < 1s to < 1s (deeplense backend approx.)",
            id="very-short-runtime",
        ),
        pytest.param(
            50,
            "deeplense",
            "~8.6 MB | ~5s to ~30s (deeplense backend approx.)",
            id="runtime-in-seconds",
        ),
        pytest.param(
            300,
            "deeplense",
            "~51.5 MB | ~30s to ~3.0 min (deeplense backend approx.)",
            id="runtime-crosses-into-minutes",
        ),
        pytest.param(
            100_000,
            "deeplense",
            "~16.8 GB | ~2.8 hr to ~16.7 hr (deeplense backend approx.)",
            id="runtime-in-hours",
        ),
        pytest.param(
            900,
            "deeplense",
            "~154.6 MB | ~1.5 min to ~9.0 min (deeplense backend approx.)",
            id="decimal-minute-precision",
        ),
        pytest.param(
            10_000,
            "mock",
            "~1.7 GB | ~50s (mock backend estimate)",
            id="disk-size-uses-eight-bytes-per-pixel",
        ),
    ],
)
def test_dataset_plan_estimate_text(images, backend, expected):
    assert _estimated_text(images, backend) == expected


@pytest.mark.parametrize(
    ("installed", "expected"),
    [
        pytest.param(
            False,
            "~171.8 MB | ~5s (mock backend estimate)",
            id="auto-selects-mock-when-unavailable",
        ),
        pytest.param(
            True,
            "~171.8 MB | ~1.7 min to ~10 min (deeplense backend approx.)",
            id="auto-selects-deeplense-when-available",
        ),
    ],
)
def test_auto_backend_estimate_text(monkeypatch, installed, expected):
    monkeypatch.setattr(
        "dlens.tools._dataset_plan.deeplense_available",
        lambda: installed,
    )
    assert _estimated_text(1_000, "auto") == expected


def test_mock_backend_longer_runtime_estimate_text():
    assert _estimated_text(1_000, "mock") == (
        "~171.8 MB | ~5s (mock backend estimate)"
    )
