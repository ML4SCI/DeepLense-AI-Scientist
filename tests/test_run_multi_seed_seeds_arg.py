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

    (tmp_path / "test").mkdir()
    monkeypatch.setattr(module, "dataset_ref", stop)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            SCRIPT_PATH.name,
            "--data-root",
            str(tmp_path),
            "--test-root",
            str(tmp_path / "test"),
            "--artifact-root",
            str(tmp_path / "artifacts"),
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


@pytest.mark.parametrize("seeds_arg", [str(2**64), str(2**65), f"0,{2**64}"])
def test_run_multi_seed_rejects_out_of_range_seeds(
    monkeypatch, tmp_path, capsys, seeds_arg
):
    with pytest.raises(SystemExit) as exc_info:
        _run_main(monkeypatch, tmp_path, seeds_arg)
    assert exc_info.value.code == 2
    assert "--seeds requires distinct unsigned 64-bit integers" in capsys.readouterr().err
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize("seeds_arg", ["0,x", "1.5"])
def test_run_multi_seed_rejects_malformed_seeds(
    monkeypatch, tmp_path, capsys, seeds_arg
):
    with pytest.raises(SystemExit) as exc_info:
        _run_main(monkeypatch, tmp_path, seeds_arg)
    assert exc_info.value.code == 2
    assert "--seeds requires comma-separated integers" in capsys.readouterr().err
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize(
    "seeds_arg", ["1", "1,2", "10,20,30", str(2**64 - 1), f"0,{2**64 - 1}"]
)
def test_run_multi_seed_accepts_nonempty_seed_lists(monkeypatch, tmp_path, seeds_arg):
    with pytest.raises(_Parsed):
        _run_main(monkeypatch, tmp_path, seeds_arg)


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--pipeline-runs", "0"),
        ("--num-candidates", "0"),
        ("--rounds", "0"),
        ("--candidate-epochs", "0"),
        ("--tune-epochs", "0"),
        ("--tune-iterations", "0"),
        # Above TrainingConfig's limit: --candidate-epochs used to fail only
        # after all of Experiment A.
        ("--candidate-epochs", "1001"),
        ("--tune-epochs", "1001"),
    ],
)
def test_run_multi_seed_rejects_non_positive_int_flags(monkeypatch, capsys, flag, value):
    spec = importlib.util.spec_from_file_location(SCRIPT_PATH.stem, SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def _fail(*args, **kwargs):
        raise AssertionError("must not be called when a flag is invalid")

    monkeypatch.setattr(module, "build_llm", _fail)
    monkeypatch.setattr(module, "ArchitectureSearch", _fail)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_multi_seed.py", "--data-root", "d", "--test-root", "tr", "--val-dir", "v", "--train-dir", "t", "--artifact-root", "a", flag, value],
    )
    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())
    assert exc_info.value.code == 2
    expected = f"{flag} must be <= 1000" if value == "1001" else f"{flag} must be >= 1"
    assert expected in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--candidate-epochs", "--tune-epochs"])
def test_run_multi_seed_accepts_epochs_at_the_training_config_limit(monkeypatch, tmp_path, flag):
    spec = importlib.util.spec_from_file_location(SCRIPT_PATH.stem, SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def stop(root, classes):
        raise _Parsed(module)

    (tmp_path / "test").mkdir()
    monkeypatch.setattr(module, "dataset_ref", stop)  # the first data step after the flag checks
    monkeypatch.setattr(sys, "argv", [
        SCRIPT_PATH.name, "--data-root", str(tmp_path), "--test-root", str(tmp_path / "test"),
        "--artifact-root", "a", flag, "1000",
    ])
    with pytest.raises(_Parsed):
        asyncio.run(module.main())

