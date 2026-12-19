"""--seeds validation in scripts/run_multi_seed.py (#368)."""

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_multi_seed.py"


class _Parsed(Exception):
    """Raised by the stubbed dataset_ref to stop main() once --seeds is validated."""


def _run_main(monkeypatch, tmp_path, seeds_arg):
    spec = importlib.util.spec_from_file_location(SCRIPT_PATH.stem, SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def stop(root, classes):
        raise _Parsed(module)

    monkeypatch.setattr(module, "dataset_ref", stop)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            SCRIPT_PATH.name,
            "--data-root",
            str(tmp_path),
            "--test-root",
            "t",
            "--artifact-root",
            "a",
            f"--seeds={seeds_arg}",
        ],
    )
    asyncio.run(module.main())


def test_run_multi_seed_rejects_duplicate_seeds(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        _run_main(monkeypatch, tmp_path, "0,0")
    assert exc_info.value.code == 2
    assert "--seeds must contain unique" in capsys.readouterr().err


def test_run_multi_seed_rejects_negative_seeds(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        _run_main(monkeypatch, tmp_path, "0,-1")
    assert exc_info.value.code == 2
    assert "--seeds must contain only non-negative" in capsys.readouterr().err


@pytest.mark.parametrize("seeds_arg", ["", ","])
def test_run_multi_seed_rejects_empty_seed_list(
    monkeypatch, tmp_path, capsys, seeds_arg
):
    with pytest.raises(SystemExit) as exc_info:
        _run_main(monkeypatch, tmp_path, seeds_arg)
    assert exc_info.value.code == 2
    assert "--seeds must contain at least one seed" in capsys.readouterr().err


@pytest.mark.parametrize("seeds_arg", ["1", "1,2", "10,20,30"])
def test_run_multi_seed_accepts_nonempty_seed_lists(monkeypatch, tmp_path, seeds_arg):
    with pytest.raises(_Parsed):
        _run_main(monkeypatch, tmp_path, seeds_arg)


@pytest.mark.parametrize(
    "flag",
    [
        "--pipeline-runs",
        "--num-candidates",
        "--rounds",
        "--candidate-epochs",
        "--tune-epochs",
        "--tune-iterations",
    ],
)
def test_run_multi_seed_rejects_non_positive_int_flags(monkeypatch, capsys, flag):
    spec = importlib.util.spec_from_file_location(SCRIPT_PATH.stem, SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_multi_seed.py", "--data-root", "d", "--test-root", "tr", "--val-dir", "v", "--train-dir", "t", "--artifact-root", "a", flag, "0"],
    )
    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())
    assert exc_info.value.code == 2
    assert f"{flag} must be >= 1" in capsys.readouterr().err

