"""Runner scripts reject the same training and validation folder (#473, #660)."""

import asyncio
import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# (script, name of its dataset-ref builder, extra required args)
RUNNERS = [
    ("scripts/run_ai_scientist.py", "_ref", []),
    ("scripts/run_experiment_loop.py", "_ref", []),
    ("scripts/run_paper_experiment.py", "_ref", ["--test-root", "t"]),
    ("scripts/run_multi_seed.py", "dataset_ref", ["--test-root", "t", "--artifact-root", "a"]),
    ("scripts/run_search_validity.py", "_ref",
     ["--mode", "e4", "--source", str(REPO_ROOT / "docs/ai_scientist_run.json"),
      "--epochs", "1", "--out", "o.json"]),
    ("scripts/run_budget_validity.py", "_ref", ["--out", "o.json"]),
    ("scripts/finish_broader_search.py", "_ref", ["--stage", "round3", "--out", "o.json"]),
]
IDS = [path for path, _, _ in RUNNERS]


class _RefBuilt(Exception):
    """Raised by the stubbed ref builder: main() got past the folder check."""


def _run_main(monkeypatch, tmp_path, runner, val_dir):
    rel_path, ref_name, extra = runner
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def stop(root, classes):
        raise _RefBuilt

    (tmp_path / "train").mkdir()
    (tmp_path / "val").mkdir()
    if "--test-root" in extra:
        (tmp_path / "test").mkdir()
        extra = [str(tmp_path / "test") if arg == "t" else arg for arg in extra]
    monkeypatch.setattr(module, ref_name, stop)
    monkeypatch.setattr(sys, "argv", [
        path.name, "--data-root", str(tmp_path), "--train-dir", "train", "--val-dir", val_dir, *extra,
    ])
    result = module.main()
    if inspect.iscoroutine(result):
        asyncio.run(result)


@pytest.mark.parametrize("val_dir", ["train", "./train", "val/../train"])
@pytest.mark.parametrize("runner", RUNNERS, ids=IDS)
def test_runner_rejects_same_train_and_val_dir(monkeypatch, tmp_path, capsys, runner, val_dir):
    with pytest.raises(SystemExit) as exc_info:
        _run_main(monkeypatch, tmp_path, runner, val_dir)
    assert exc_info.value.code == 2
    assert "must point to different directories" in capsys.readouterr().err


@pytest.mark.parametrize("runner", RUNNERS, ids=IDS)
def test_runner_accepts_different_train_and_val_dirs(monkeypatch, tmp_path, runner):
    with pytest.raises(_RefBuilt):
        _run_main(monkeypatch, tmp_path, runner, "val")


def _run_classification_main(monkeypatch, data_root, out, save_probabilities):
    from scripts import run_classification

    def stop(root, classes):
        raise _RefBuilt(root, classes)

    monkeypatch.setattr(run_classification, "_ref", stop)
    argv = [
        "run_classification.py", "--data-root", str(data_root), "--out-json", str(out),
    ]
    if save_probabilities:
        argv.append("--save-probabilities")
    monkeypatch.setattr(sys, "argv", argv)
    asyncio.run(run_classification.main())


@pytest.mark.parametrize("save_probabilities", [False, True])
def test_classification_rejects_symlinked_val_before_creating_output(
    monkeypatch, tmp_path, capsys, save_probabilities,
):
    train = tmp_path / "train"
    val = tmp_path / "val"
    train.mkdir()
    try:
        val.symlink_to(train, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")

    out = tmp_path / "output" / "results.json"
    with pytest.raises(SystemExit) as exc_info:
        _run_classification_main(monkeypatch, tmp_path, out, save_probabilities)
    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert "must point to different directories" in error
    assert str(train) in error
    assert str(val) in error
    assert not out.parent.exists()


@pytest.mark.parametrize("save_probabilities", [False, True])
def test_classification_accepts_distinct_train_and_val_dirs(
    monkeypatch, tmp_path, save_probabilities,
):
    (tmp_path / "train").mkdir()
    (tmp_path / "val").mkdir()

    out = tmp_path / "output" / "results.json"
    with pytest.raises(_RefBuilt) as exc_info:
        _run_classification_main(monkeypatch, tmp_path, out, save_probabilities)
    assert exc_info.value.args == (str(tmp_path / "train"), ["no_sub", "cdm", "axion"])
