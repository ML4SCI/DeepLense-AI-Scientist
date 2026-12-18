"""The held-out test root must differ from both training and validation (#500)."""

import asyncio
import sys

import pytest

from scripts import finish_broader_search, run_multi_seed, run_paper_experiment

RUNNERS = [
    (run_multi_seed, "dataset_ref", ["--artifact-root", "artifacts"]),
    (run_paper_experiment, "_ref", []),
    (finish_broader_search, "_ref", ["--stage", "tune", "--out", "out.json"]),
]


class _RefBuilt(Exception):
    """Stop as soon as the runner attempts to build its first dataset ref."""


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    for split in ("train", "val", "test"):
        (tmp_path / split).mkdir()
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run_main(monkeypatch, data_root, runner, test_root):
    module, ref_name, extra = runner

    def stop(root, classes):
        raise _RefBuilt(root)

    monkeypatch.setattr(module, ref_name, stop)
    argv = [
        module.__file__, "--data-root", str(data_root),
        "--train-dir", "train", "--val-dir", "val", *extra,
    ]
    if test_root is not None:
        argv += ["--test-root", str(test_root)]
    monkeypatch.setattr(sys, "argv", argv)
    asyncio.run(module.main())


@pytest.mark.parametrize("runner", RUNNERS, ids=["multi_seed", "paper", "broader_search"])
@pytest.mark.parametrize(
    ("split", "test_root"),
    [
        ("train", "{root}/train"),
        ("val", "{root}/val"),
        ("train", "train"),
        ("val", "val"),
        ("train", "./train"),
        ("val", "./val"),
        ("train", "val/../train"),
        ("val", "train/../val"),
    ],
)
def test_runner_rejects_test_root_reusing_train_or_val(
    monkeypatch, data_root, capsys, runner, split, test_root,
):
    with pytest.raises(SystemExit) as exc_info:
        _run_main(monkeypatch, data_root, runner, test_root.format(root=data_root))
    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert "--test-root" in error
    assert f"--{split}-dir" in error
    assert "must point to different directories" in error


@pytest.mark.parametrize("runner", RUNNERS, ids=["multi_seed", "paper", "broader_search"])
@pytest.mark.parametrize("split", ["train", "val"])
def test_runner_rejects_symlink_to_train_or_val(monkeypatch, data_root, capsys, runner, split):
    alias = data_root / "alias"
    try:
        alias.symlink_to(data_root / split, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")

    with pytest.raises(SystemExit) as exc_info:
        _run_main(monkeypatch, data_root, runner, alias)
    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert "--test-root" in error
    assert f"--{split}-dir" in error


@pytest.mark.parametrize("runner", RUNNERS, ids=["multi_seed", "paper", "broader_search"])
def test_runner_accepts_a_distinct_test_root(monkeypatch, data_root, runner):
    with pytest.raises(_RefBuilt) as exc_info:
        _run_main(monkeypatch, data_root, runner, data_root / "test")
    assert exc_info.value.args == (str(data_root / "train"),)


@pytest.mark.parametrize("test_root", [None, "val"])
def test_round3_does_not_require_a_distinct_test_root(monkeypatch, data_root, test_root):
    runner = (finish_broader_search, "_ref", ["--stage", "round3", "--out", "out.json"])
    with pytest.raises(_RefBuilt):
        _run_main(monkeypatch, data_root, runner, test_root)
