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
