import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_experiment_loop.py"


class _ReachedRef(RuntimeError):
    pass


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "_test_run_experiment_loop_args", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _patch_ref(monkeypatch, module, ref_calls):
    def stop_at_ref(*args, **kwargs):
        ref_calls.append((args, kwargs))
        raise _ReachedRef

    monkeypatch.setattr(module, "_ref", stop_at_ref)


def test_out_json_existing_directory_fails_before_ref(monkeypatch, tmp_path, capsys):
    data_root = tmp_path / "data"
    data_root.mkdir()
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--strategy",
            "random",
            "--out-json",
            str(out_dir),
        ],
    )

    module = _load_script()
    ref_calls = []
    _patch_ref(monkeypatch, module, ref_calls)

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert f"argument --out-json: {out_dir} is a directory" in error
    assert "pass a file path" in error
    assert not ref_calls
    assert out_dir.is_dir()
    assert not (out_dir / "experiment_loop_random.json").exists()


@pytest.mark.parametrize("epochs", [0, 1001])
def test_epochs_outside_supported_range_fail_before_ref(
    monkeypatch, tmp_path, capsys, epochs
):
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--strategy",
            "random",
            "--epochs",
            str(epochs),
        ],
    )

    module = _load_script()
    ref_calls = []
    _patch_ref(monkeypatch, module, ref_calls)

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert "argument --epochs: must be between 1 and 1000" in error
    assert f"(got {epochs})" in error
    assert not ref_calls
    assert not (data_root / "experiment_loop_random.json").exists()


def test_max_iterations_zero_fails_before_ref(monkeypatch, tmp_path, capsys):
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--strategy",
            "random",
            "--max-iterations",
            "0",
        ],
    )

    module = _load_script()
    ref_calls = []
    _patch_ref(monkeypatch, module, ref_calls)

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())

    assert exc_info.value.code == 2
    assert "--max-iterations must be >= 1" in capsys.readouterr().err
    assert not ref_calls
    assert not (data_root / "experiment_loop_random.json").exists()


def test_mistyped_data_root_fails_without_creating_typo(monkeypatch, tmp_path, capsys):
    typo = tmp_path / "data_typo"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(typo),
            "--strategy",
            "random",
        ],
    )

    module = _load_script()
    ref_calls = []
    _patch_ref(monkeypatch, module, ref_calls)

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())

    assert exc_info.value.code == 2
    assert f"--data-root does not exist or is not a directory: {typo}" in (
        capsys.readouterr().err
    )
    assert not ref_calls
    assert not typo.exists()


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--epochs", "1"),
        ("--epochs", "1000"),
        ("--max-iterations", "1"),
    ],
)
def test_valid_boundaries_reach_ref(monkeypatch, tmp_path, flag, value):
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--strategy",
            "random",
            flag,
            value,
        ],
    )

    module = _load_script()
    ref_calls = []
    _patch_ref(monkeypatch, module, ref_calls)

    with pytest.raises(_ReachedRef):
        asyncio.run(module.main())

    assert len(ref_calls) == 1
