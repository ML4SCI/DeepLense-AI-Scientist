"""Defensive provenance capture for training results."""

from __future__ import annotations

import platform
import re
import subprocess
from pathlib import Path

from dlens.schemas._downstream import ProvenanceRecord
from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_GIT_TIMEOUT_SECONDS = 5


def _git_commit() -> str | None:
    """Return the current commit hash, or None outside a Git checkout."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            check=True,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = completed.stdout.strip().lower()
    return commit if _COMMIT_RE.fullmatch(commit) else None


def _git_dirty() -> bool | None:
    """Return whether tracked files have uncommitted changes, or None if unavailable.

    Untracked files are intentionally excluded. Run artifacts such as models,
    simulations, and datasets can appear in a checkout and are not evidence that
    the source code changed. A newly created source file is also not reported
    until it is tracked by Git.
    """
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=Path(__file__).resolve().parent,
            check=True,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(completed.stdout.strip())


def _torch_version() -> str | None:
    """Return the installed PyTorch version without making it a requirement."""
    try:
        import torch
    except (ImportError, OSError):
        return None
    version = getattr(torch, "__version__", None)
    return version if isinstance(version, str) else None


def make_provenance(
    *,
    backend: str,
    device: str,
    seed: int | None,
    architecture: ArchitectureSpec,
    training_config: TrainingConfig,
    rng_isolation: bool = False,
    augment_mode: str = "batch",
) -> ProvenanceRecord:
    """Capture reproducibility metadata without recording process secrets."""
    return ProvenanceRecord(
        git_commit=_git_commit(),
        git_dirty=_git_dirty(),
        python_version=platform.python_version(),
        pytorch_version=_torch_version(),
        device=device,
        seed=seed,
        rng_isolation=rng_isolation,
        augment_mode=augment_mode,
        backend=backend,
        # Pydantic keeps the caller's instances, so copy them (deep, for the
        # depths/widths lists) to stop later edits from changing the record.
        architecture=architecture.model_copy(deep=True),
        training_config=training_config.model_copy(deep=True),
    )
