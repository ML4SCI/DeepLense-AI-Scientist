"""run_budget_validity reports Kendall's tau-b, not the tie-blind local version."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import os
import pytest

from dlens.tools._rank_validity import kendall_tau_b

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "run_budget_validity.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_budget_validity", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_uses_the_library_tau_b():
    module = _load_script()
    assert module.kendall_tau_b is kendall_tau_b
    assert not hasattr(module, "kendall_tau")  # the tie-blind local copy is gone


def test_tied_accuracies_give_tau_b_not_tau_a():
    # Two candidates tie on short-budget accuracy; the old local function gave 0.8333.
    short = [0.9, 0.9, 0.8, 0.7]
    full = [0.95, 0.90, 0.85, 0.70]
    module = _load_script()
    assert round(module.kendall_tau_b(short, full), 4) == pytest.approx(0.9129, abs=1e-4)


def test_without_ties_the_value_is_unchanged():
    module = _load_script()
    assert module.kendall_tau_b([0.9, 0.8, 0.7], [0.1, 0.2, 0.3]) == -1.0


def test_length_mismatch_raises_value_error():
    module = _load_script()
    with pytest.raises(ValueError):
        module.kendall_tau_b([0.9, 0.8, 0.7], [0.1, 0.2])  # was IndexError
    with pytest.raises(ValueError):
        module.kendall_tau_b([0.9, 0.8], [0.1, 0.2, 0.3])  # was silently truncated


def test_constant_input_is_nan():
    module = _load_script()
    assert math.isnan(module.kendall_tau_b([0.5, 0.5, 0.5], [0.1, 0.2, 0.3]))


def test_refuses_each_published_e4_artifact(monkeypatch, capsys):
    module = _load_script()
    def _fail(*args, **kwargs):
        raise AssertionError("reached the dataset scan or a backend")
    monkeypatch.setattr(module, "_ref", _fail)
    monkeypatch.setattr("dlens.tools._torch_backends.TorchTrainBackend", _fail)
    for artifact in module.PUBLISHED_E4_ARTIFACTS:
        before = artifact.read_bytes() if artifact.exists() else None
        monkeypatch.setattr(
            "sys.argv",
            [
                "run_budget_validity.py",
                "--data-root",
                "dummy_root",
                "--train-dir",
                "train",
                "--val-dir",
                "val",
                "--out",
                str(artifact),
            ],
        )
        with pytest.raises(SystemExit) as exc:
            module.main()
        assert exc.value.code == 2
        if before is not None:
            assert artifact.read_bytes() == before
        err = capsys.readouterr().err
        assert "refusing to overwrite" in err


def test_refuses_symlink_to_published_e4_artifact(tmp_path, monkeypatch):
    module = _load_script()
    def _fail(*args, **kwargs):
        raise AssertionError("reached the dataset scan or a backend")
    monkeypatch.setattr(module, "_ref", _fail)
    monkeypatch.setattr("dlens.tools._torch_backends.TorchTrainBackend", _fail)
    target = module.PUBLISHED_E4_ARTIFACTS[0]
    link = tmp_path / "sneaky_link.json"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlinks not supported in this environment: {exc}")

    before = target.read_bytes() if target.exists() else None
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_budget_validity.py",
            "--data-root",
            "dummy_root",
            "--train-dir",
            "train",
            "--val-dir",
            "val",
            "--out",
            str(link),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    if before is not None:
        assert target.read_bytes() == before

def test_refuses_hard_link_to_published_e4_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_script()

    published = tmp_path / "e4_budget.json"
    published.write_bytes(b"published artifact")

    alias = tmp_path / "e4_hardlink.json"

    try:
        os.link(published, alias)
    except OSError as exc:
        pytest.skip(f"hard links not supported here: {exc}")

    monkeypatch.setattr(
        module,
        "PUBLISHED_E4_ARTIFACTS",
        (published,),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_budget_validity.py",
            "--data-root",
            str(tmp_path),
            "--train-dir",
            "train",
            "--val-dir",
            "val",
            "--out",
            str(alias),
        ],
    )

    def _fail(*args, **kwargs):
        raise AssertionError("reached the dataset scan or a backend")

    monkeypatch.setattr(module, "_ref", _fail)
    monkeypatch.setattr(
        "dlens.tools._torch_backends.TorchTrainBackend",
        _fail,
    )

    with pytest.raises(SystemExit) as exc:
        module.main()

    assert exc.value.code == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert published.read_bytes() == b"published artifact"


def test_refuses_different_case_path_on_case_insensitive_fs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_script()

    published = tmp_path / "e4_budget.json"
    published.write_bytes(b"published artifact")

    probe = tmp_path / "probe.txt"
    probe.write_text("probe", encoding="utf-8")

    if not (tmp_path / "PROBE.TXT").exists():
        pytest.skip("filesystem is case-sensitive")

    alias = tmp_path / "E4_BUDGET.JSON"

    monkeypatch.setattr(
        module,
        "PUBLISHED_E4_ARTIFACTS",
        (published,),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_budget_validity.py",
            "--data-root",
            str(tmp_path),
            "--train-dir",
            "train",
            "--val-dir",
            "val",
            "--out",
            str(alias),
        ],
    )

    def _fail(*args, **kwargs):
        raise AssertionError("reached the dataset scan or a backend")

    monkeypatch.setattr(module, "_ref", _fail)
    monkeypatch.setattr(
        "dlens.tools._torch_backends.TorchTrainBackend",
        _fail,
    )

    with pytest.raises(SystemExit) as exc:
        module.main()

    assert exc.value.code == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert published.read_bytes() == b"published artifact"


def test_allows_separate_out_past_guard(tmp_path, monkeypatch):
    module = _load_script()
    safe_out = tmp_path / "safe_out.json"
    reached = {"called": False}

    def _fail_fast(*args, **kwargs):
        reached["called"] = True
        raise RuntimeError("past_guard")

    import dlens.tools._training as training_mod

    monkeypatch.setattr(training_mod, "require_distinct_dirs", _fail_fast)
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_budget_validity.py",
            "--data-root",
            str(tmp_path),
            "--train-dir",
            "train",
            "--val-dir",
            "val",
            "--out",
            str(safe_out),
        ],
    )
    with pytest.raises(RuntimeError, match="past_guard"):
        module.main()
    assert reached["called"] is True


@pytest.mark.parametrize(
    "flag, value, message",
    [
        ("--epochs", "0", "--epochs: must be between 1 and 1000"),
        ("--epochs", "1001", "--epochs: must be between 1 and 1000"),
        ("--classes", "", "--classes must contain unique, nonempty class names"),
        ("--classes", "no_sub,,cdm", "--classes must contain unique, nonempty class names"),
        ("--classes", "no_sub,cdm,no_sub", "--classes must contain unique, nonempty class names"),
    ],
)
def test_invalid_arguments_fail_before_dataset_scan(
    monkeypatch, tmp_path, capsys, flag, value, message
):
    """Invalid epochs and class lists stop before dataset processing."""
    module = _load_script()
    out = tmp_path / "output.json"

    def _fail(*args, **kwargs):
        raise AssertionError("reached the dataset scan or a backend")

    monkeypatch.setattr(module, "_ref", _fail)

    monkeypatch.setattr(
        "sys.argv",
        [
            "run_budget_validity.py",
            "--data-root",
            str(tmp_path),
            "--train-dir",
            "train",
            "--val-dir",
            "val",
            "--out",
            str(out),
            flag,
            value,
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        module.main()

    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("epochs", ["1", "1000"])
def test_valid_epoch_boundaries_pass_validation(
    monkeypatch, tmp_path, epochs
):
    """The minimum and maximum supported epoch counts pass validation."""
    module = _load_script()

    class DatasetCheckReached(Exception):
        pass

    import dlens.tools._training as training_mod

    def stop_after_validation(*args, **kwargs):
        raise DatasetCheckReached

    monkeypatch.setattr(
        training_mod, "require_distinct_dirs", stop_after_validation
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_budget_validity.py",
            "--data-root", str(tmp_path),
            "--train-dir", "train",
            "--val-dir", "val",
            "--out", str(tmp_path / "safe.json"),
            "--epochs", epochs,
        ],
    )

    with pytest.raises(DatasetCheckReached):
        module.main()
