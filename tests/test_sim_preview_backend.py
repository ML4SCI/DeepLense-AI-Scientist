"""A preview must not repoint the process's matplotlib backend (#231)."""

from __future__ import annotations

from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")

from dlens.schemas import SimConfig, SubstructureType  # noqa: E402
from dlens.tools._sim_backends import MockBackend  # noqa: E402
from dlens.tools._sim_runner import execute_simulation  # noqa: E402


def _cfg(num_images: int = 2) -> SimConfig:
    return SimConfig(substructure_type=SubstructureType.CDM, num_images=num_images)


def test_the_preview_keeps_the_process_backend(tmp_path: Path) -> None:
    matplotlib.use("svg")
    before = matplotlib.get_backend()

    execute_simulation(
        _cfg(), backend=MockBackend(seed=0), output_root=tmp_path, make_preview=True
    )

    assert matplotlib.get_backend() == before, (
        "the preview switched the process's matplotlib backend: "
        f"{before} -> {matplotlib.get_backend()}"
    )


def test_the_preview_is_still_written(tmp_path: Path) -> None:
    execute_simulation(
        _cfg(), backend=MockBackend(seed=0), output_root=tmp_path, make_preview=True
    )

    previews = list(tmp_path.rglob("preview.png"))
    assert len(previews) == 1
    assert previews[0].stat().st_size > 0
