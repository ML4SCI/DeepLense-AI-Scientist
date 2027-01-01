"""Tests for run_pipeline argument validation."""

import asyncio
import sys

import pytest

from scripts import run_pipeline as script


@pytest.mark.parametrize("value", ["0", "-1"])
def test_invalid_max_iterations_fail_before_pipeline(
    monkeypatch, capsys, value
):
    """Invalid iteration counts stop before the pipeline starts."""

    class BannerReached(Exception):
        pass

    def stop_at_banner(title):
        raise BannerReached(title)

    monkeypatch.setattr(script, "banner", stop_at_banner)

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_pipeline.py", "--max-iterations", value],
    )

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(script.main())

    assert exc_info.value.code == 2
    assert "--max-iterations: must be at least 1" in capsys.readouterr().err


def test_minimum_max_iterations_pass_validation(monkeypatch):
    """A maximum iteration count of 1 passes argument validation."""

    class PipelineReached(Exception):
        pass

    def stop_at_banner(title):
        raise PipelineReached(title)

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_pipeline.py", "--max-iterations", "1"],
    )
    monkeypatch.setattr(script, "banner", stop_at_banner)

    with pytest.raises(PipelineReached, match="AI-Scientist pipeline"):
        asyncio.run(script.main())


def test_simulate_and_assemble_passes_source_redshift_check(tmp_path):
    """Demo configs satisfy the real DeepLenseSim source-redshift check (#1038)."""
    from dlens.tools._sim_backends import MockBackend, _validate_source_redshift

    class CheckingMockBackend:
        name = "mock"

        def __init__(self):
            self._inner = MockBackend(seed=7)

        def generate(self, config, *, seed=None):
            _validate_source_redshift(config)
            return self._inner.generate(config, seed=seed)

    dataset = script.simulate_and_assemble(CheckingMockBackend(), tmp_path, n_images=2)
    assert dataset.num_samples == 6
    assert dataset.class_names == ["no_sub", "cdm", "vortex"]

@pytest.mark.parametrize("extra_args", [[], ["--max-iterations", "1"]])
def test_live_model_api_error_returns_one_with_settings(
    monkeypatch, capsys, extra_args
):
    """Unreachable live backend returns 1 with settings and no traceback."""
    from pydantic_ai.exceptions import ModelAPIError
    from pydantic_ai.models.function import FunctionModel

    from dlens.config import ModelSettings

    def fail_model(messages, info):
        raise ModelAPIError("fake-model", "secret-api-key-should-not-leak")

    monkeypatch.setattr(
        script, "build_model_from_env", lambda: FunctionModel(fail_model)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_pipeline.py", "--live", *extra_args],
    )

    rc = asyncio.run(script.main())
    err = capsys.readouterr().err

    assert rc == 1
    assert ModelSettings.from_env().describe() in err
    assert "secret-api-key-should-not-leak" not in err
    assert "DLENS_MODEL_" in err
    assert "--live" in err