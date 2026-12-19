"""Offline validation checks for scripts/run_ai_scientist.py."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_ai_scientist.py"
SPEC = importlib.util.spec_from_file_location("run_ai_scientist", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _make_dataset_dir(folder: Path, classes: list[str] | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for cls in classes or ["no_sub", "cdm", "axion"]:
        np.save(folder / f"{cls}_0.npy", np.zeros((4, 4), dtype=np.float32))
    return folder


def _run_main_with_argv(monkeypatch, argv: list[str]) -> int:
    monkeypatch.setattr(sys, "argv", ["run_ai_scientist.py", *argv])
    return pytest.importorskip("asyncio").run(MODULE.main())


def test_identical_train_and_val_dir_exits_with_error(tmp_path, monkeypatch, capsys):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train")

    with pytest.raises(SystemExit) as exc_info:
        _run_main_with_argv(
            monkeypatch,
            [
                "--data-root",
                str(data_root),
                "--train-dir",
                "train",
                "--val-dir",
                "train",
            ],
        )

    assert exc_info.value.code != 0
    err = capsys.readouterr().err.lower()
    assert "train" in err or "val" in err or "same" in err or "identical" in err


def test_trailing_slash_train_and_val_dir_exits_with_error(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train")

    with pytest.raises(SystemExit) as exc_info:
        _run_main_with_argv(
            monkeypatch,
            [
                "--data-root",
                str(data_root),
                "--train-dir",
                "train/",
                "--val-dir",
                "train",
            ],
        )

    assert exc_info.value.code != 0


def test_symlink_val_dir_pointing_to_train_exits_with_error(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    train_dir = _make_dataset_dir(data_root / "train")
    link_dir = data_root / "val_link"

    try:
        link_dir.symlink_to(train_dir, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symlink creation not permitted in this environment: {exc}")

    with pytest.raises(SystemExit) as exc_info:
        _run_main_with_argv(
            monkeypatch,
            [
                "--data-root",
                str(data_root),
                "--train-dir",
                "train",
                "--val-dir",
                "val_link",
            ],
        )

    assert exc_info.value.code != 0


def test_distinct_train_and_val_dirs_pass_validation_before_llm(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train")
    _make_dataset_dir(data_root / "val")

    with patch.object(
        MODULE, "build_llm", side_effect=RuntimeError("reached_after_validation")
    ):
        with pytest.raises(RuntimeError, match="reached_after_validation"):
            _run_main_with_argv(
                monkeypatch,
                [
                    "--data-root",
                    str(data_root),
                    "--train-dir",
                    "train",
                    "--val-dir",
                    "val",
                ],
            )


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        (flag, value)
        for flag in (
            "--top-k",
            "--num-candidates",
            "--rounds",
            "--candidate-epochs",
            "--tune-epochs",
            "--tune-iterations",
        )
        for value in ("0", "-1")
    ],
)
def test_invalid_numeric_arguments_exit_before_initialization(
    tmp_path, monkeypatch, capsys, flag, value
):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train_small")
    _make_dataset_dir(data_root / "val")
    out_json = tmp_path / "result.json"

    with (
        patch.object(
            MODULE, "build_llm", side_effect=AssertionError("build_llm was called")
        ),
        patch.object(
            MODULE,
            "ArchitectureSearch",
            side_effect=AssertionError("ArchitectureSearch was called"),
        ),
    ):
        with pytest.raises(SystemExit) as exc_info:
            _run_main_with_argv(
                monkeypatch,
                [
                    "--data-root",
                    str(data_root),
                    "--out-json",
                    str(out_json),
                    flag,
                    value,
                ],
            )

    assert exc_info.value.code == 2
    assert flag in capsys.readouterr().err
    assert not out_json.exists()
