"""Regression tests ensuring script runtime guards raise real errors (surviving python -O)."""

from __future__ import annotations

import ast
import asyncio
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

CLASSES = ("no_sub", "cdm", "axion")


def _make_dataset_dirs(root: Path, *splits: str) -> None:
    for split in splits:
        d = root / split
        d.mkdir(parents=True, exist_ok=True)
        for cls in CLASSES:
            np.save(d / f"{cls}_0.npy", np.zeros((150, 150), dtype="float32"))


def test_final_test_evaluation_raises_runtime_error_before_arms_complete(monkeypatch):
    from scripts import run_paper_experiment as script

    monkeypatch.setitem(script._ARMS_COMPLETE, "done", False)
    with pytest.raises(RuntimeError, match="test evaluation attempted before both arms completed"):
        script.final_test_evaluation("unused", ["no_sub"], {})


def test_paper_experiment_wrong_model_raises_runtime_error(tmp_path, monkeypatch):
    from scripts import run_paper_experiment as script

    _make_dataset_dirs(tmp_path, "train_small", "val")
    (tmp_path / "test").mkdir()
    monkeypatch.setattr(
        script, "build_llm", lambda model_id=None: SimpleNamespace(model_name="gpt-5.6-luna")
    )
    monkeypatch.setattr("sys.argv", [
        "run_paper_experiment.py",
        "--data-root", str(tmp_path),
        "--test-root", str(tmp_path / "test"),
    ])

    with pytest.raises(RuntimeError, match="this run requires DLENS_LLM=gpt-5.2"):
        asyncio.run(script.main())


def test_finish_broader_search_tune_requires_test_root_at_parse_time(tmp_path, monkeypatch, capsys):
    from scripts import finish_broader_search as script

    monkeypatch.setattr("sys.argv", [
        "finish_broader_search.py",
        "--stage", "tune",
        "--data-root", str(tmp_path / "missing"),
        "--out", str(tmp_path / "out.json"),
    ])

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(script.main())

    assert exc_info.value.code == 2
    assert "--test-root is required for --stage tune" in capsys.readouterr().err

@pytest.mark.parametrize("stage", ["round3", "tune"])
def test_finish_broader_search_rejects_negative_seed_at_parse_time(
    stage, tmp_path, monkeypatch, capsys
):
    import dlens.tools._torch_backends as tb
    from scripts import finish_broader_search as script

    def _fail(*args, **kwargs):
        raise AssertionError("TorchTrainBackend must not be built for an invalid --seed")

    monkeypatch.setattr(tb, "TorchTrainBackend", _fail)
    _make_dataset_dirs(tmp_path, "train", "val")  # valid data: only the guard should stop the run

    argv = [
        "finish_broader_search.py",
        "--stage", stage,
        "--data-root", str(tmp_path),
        "--seed", "-1",
        "--out", str(tmp_path / "out.json"),
    ]
    if stage == "tune":
        test_dir = tmp_path / "test"
        test_dir.mkdir()
        argv += ["--test-root", str(test_dir)]
    monkeypatch.setattr("sys.argv", argv)

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(script.main())

    assert exc_info.value.code == 2
    assert "--seed must be >= 0" in capsys.readouterr().err


def test_finish_broader_search_tune_rejects_missing_test_root_at_parse_time(
    tmp_path, monkeypatch, capsys
):
    import dlens.tools._torch_backends as tb
    from scripts import finish_broader_search as script

    def _fail(*args, **kwargs):
        raise AssertionError("TorchTrainBackend must not be built for a missing --test-root")

    monkeypatch.setattr(tb, "TorchTrainBackend", _fail)
    _make_dataset_dirs(tmp_path, "train", "val")  # valid data: only the guard should stop the run

    missing = tmp_path / "tset"  # typo for "test"
    monkeypatch.setattr("sys.argv", [
        "finish_broader_search.py",
        "--stage", "tune",
        "--data-root", str(tmp_path),
        "--test-root", str(missing),
        "--out", str(tmp_path / "out.json"),
    ])

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(script.main())

    assert exc_info.value.code == 2
    assert str(missing) in capsys.readouterr().err
    
def test_data_simulation_demo_show_outputs_raises_runtime_error_without_metadata(tmp_path):
    from scripts import data_simulation_demo as script

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    out = SimpleNamespace(
        run_id="r1",
        backend="mock",
        num_generated=1,
        image_shape=(64, 64),
        pixel_value_range=(0.0, 1.0),
        output_dir=str(run_dir),
    )

    with pytest.raises(RuntimeError, match="metadata.json missing"):
        script.show_outputs(out)


def test_sanity_check_raises_runtime_error_on_unexpected_ping(monkeypatch):
    import dlens.core
    from scripts import sanity_check as script

    monkeypatch.setattr(dlens.core, "ping", lambda: "bad")
    with pytest.raises(RuntimeError, match="Unexpected ping\\(\\) result"):
        script.main()


def test_guarded_scripts_contain_no_assert_statements():
    repo_root = Path(__file__).resolve().parents[1]
    for rel_path in (
        "scripts/run_paper_experiment.py",
        "scripts/finish_broader_search.py",
        "scripts/data_simulation_demo.py",
        "scripts/sanity_check.py",
    ):
        tree = ast.parse((repo_root / rel_path).read_text(), filename=rel_path)
        assert_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert assert_lines == [], f"{rel_path} still has assert on line(s) {assert_lines}"


def test_runtime_guards_survive_python_optimize_flag(tmp_path):
    """All four runtime guards must still raise under `python -O`."""
    _make_dataset_dirs(tmp_path, "train_small", "val")
    (tmp_path / "test").mkdir()
    empty_run = tmp_path / "empty_run"
    empty_run.mkdir()

    probe = """
import asyncio
import contextlib
import io
import sys
from types import SimpleNamespace

from scripts import data_simulation_demo as demo
from scripts import finish_broader_search as finish
from scripts import run_paper_experiment as paper
from scripts import sanity_check as sanity
import dlens.core

data_root, empty_run = sys.argv[1], sys.argv[2]

# 1. final_test_evaluation guard
paper._ARMS_COMPLETE["done"] = False
try:
    paper.final_test_evaluation("unused", ["no_sub"], {})
    raise SystemExit("guard 1 did not fire under -O")
except RuntimeError as exc:
    if "test evaluation attempted before both arms completed" not in str(exc):
        raise SystemExit(f"unexpected guard 1 error: {exc!r}")

# 2. run_paper_experiment model check
paper.build_llm = lambda model_id=None: SimpleNamespace(model_name="gpt-5.6-luna")
sys.argv = [
    "run_paper_experiment.py",
    "--data-root", data_root,
    "--test-root", data_root + "/test",
]
try:
    asyncio.run(paper.main())
    raise SystemExit("guard 2 did not fire under -O")
except RuntimeError as exc:
    if "this run requires DLENS_LLM=gpt-5.2" not in str(exc):
        raise SystemExit(f"unexpected guard 2 error: {exc!r}")

# 3. finish_broader_search --test-root check
sys.argv = [
    "finish_broader_search.py",
    "--stage", "tune",
    "--data-root", data_root + "/missing",
    "--out", data_root + "/out.json",
]
stderr = io.StringIO()
try:
    with contextlib.redirect_stderr(stderr):
        asyncio.run(finish.main())
    raise SystemExit("guard 3 did not fire under -O")
except SystemExit as exc:
    if exc.code != 2 or "--test-root is required for --stage tune" not in stderr.getvalue():
        raise SystemExit(f"unexpected guard 3 exit: {exc.code!r}, {stderr.getvalue()!r}")

# 4. data_simulation_demo metadata.json check
out = SimpleNamespace(
    run_id="r1", backend="mock", num_generated=1, image_shape=(64, 64),
    pixel_value_range=(0.0, 1.0), output_dir=empty_run,
)
try:
    demo.show_outputs(out)
    raise SystemExit("guard 4 did not fire under -O")
except RuntimeError as exc:
    if "metadata.json missing" not in str(exc):
        raise SystemExit(f"unexpected guard 4 error: {exc!r}")

# 5. sanity_check ping() check
dlens.core.ping = lambda: "bad"
try:
    sanity.main()
    raise SystemExit("guard 5 did not fire under -O")
except RuntimeError as exc:
    if "Unexpected ping() result" not in str(exc):
        raise SystemExit(f"unexpected guard 5 error: {exc!r}")
"""

    proc = subprocess.run(
        [sys.executable, "-O", "-c", probe, str(tmp_path), str(empty_run)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"

@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--num-candidates", "0"),
        ("--top-k", "0"),
        ("--rounds", "0"),
        ("--candidate-epochs", "0"),
        ("--tune-epochs", "0"),
        ("--tune-iterations", "0"),
        # Above TrainingConfig's limit: used to fail only after Phase A.
        ("--candidate-epochs", "1001"),
        ("--tune-epochs", "1001"),
    ],
)
def test_run_paper_experiment_rejects_nonpositive_numeric_flags(
    flag: str,
    value: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import run_paper_experiment as script

    _make_dataset_dirs(tmp_path, "train_small", "val", "test")
    out_json = tmp_path / "paper_run.json"

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("Should not be called for invalid numeric flag")

    monkeypatch.setattr(script, "build_llm", _fail_if_called)
    monkeypatch.setattr(script, "ArchitectureSearch", _fail_if_called)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_paper_experiment.py",
            "--data-root",
            str(tmp_path),
            "--test-root",
            str(tmp_path / "test"),
            "--out-json",
            str(out_json),
            flag,
            value,
        ],
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())

    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert flag in err
    if value == "1001":
        assert f"{flag} must be <= 1000" in err
    assert not out_json.exists()


@pytest.mark.parametrize("flag", ["--candidate-epochs", "--tune-epochs"])
def test_run_paper_experiment_accepts_epochs_at_the_training_config_limit(
    flag: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_paper_experiment as script

    class ChecksPassed(Exception):
        pass

    def stop(root, classes):
        raise ChecksPassed

    _make_dataset_dirs(tmp_path, "train_small", "val", "test")
    monkeypatch.setattr(script, "_ref", stop)  # the first data step after the flag checks
    monkeypatch.setattr(sys, "argv", [
        "run_paper_experiment.py", "--data-root", str(tmp_path),
        "--test-root", str(tmp_path / "test"), "--out-json", str(tmp_path / "p.json"),
        flag, "1000",
    ])
    with pytest.raises(ChecksPassed):
        asyncio.run(script.main())


def test_run_paper_experiment_rejects_missing_test_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import run_paper_experiment as script

    _make_dataset_dirs(tmp_path, "train_small", "val")
    missing_test = tmp_path / "missing_test"
    out_json = tmp_path / "paper_run.json"

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("ArchitectureSearch should not be called when --test-root is missing")

    monkeypatch.setattr(
        script,
        "build_llm",
        lambda *a, **kw: SimpleNamespace(model_name="gpt-5.2"),
    )
    monkeypatch.setattr(script, "ArchitectureSearch", _fail_if_called)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_paper_experiment.py",
            "--data-root",
            str(tmp_path),
            "--test-root",
            str(missing_test),
            "--out-json",
            str(out_json),
        ],
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())

    assert exc.value.code == 2
    assert str(missing_test) in capsys.readouterr().err
    assert not out_json.exists()