"""The held-out path is validated before either experiment starts (#1208)."""

import asyncio
import sys

import pytest

from scripts import run_multi_seed, run_paper_experiment


@pytest.mark.parametrize(
    ("module", "ref_name", "extra"),
    [
        (run_multi_seed, "dataset_ref", ["--artifact-root", "artifacts"]),
        (run_paper_experiment, "_ref", ["--out-json", "results.json"]),
    ],
    ids=["multi_seed", "paper"],
)
@pytest.mark.parametrize("is_file", [False, True], ids=["missing", "file"])
def test_runner_rejects_invalid_test_root(
    monkeypatch, tmp_path, capsys, module, ref_name, extra, is_file,
):
    monkeypatch.chdir(tmp_path)
    for split in ("train", "val"):
        (tmp_path / split).mkdir()
    test_root = tmp_path / "test"
    if is_file:
        test_root.touch()

    def unexpected(*args, **kwargs):
        pytest.fail("invalid --test-root must stop before dataset loading or LLM initialization")

    monkeypatch.setattr(module, ref_name, unexpected)
    monkeypatch.setattr(module, "build_llm", unexpected)
    if module is run_multi_seed:
        monkeypatch.setattr(module, "tune_and_test", unexpected)
    monkeypatch.setattr(sys, "argv", [
        module.__file__, "--data-root", str(tmp_path),
        "--train-dir", "train", "--val-dir", "val",
        "--test-root", str(test_root), *extra,
    ])

    with pytest.raises(SystemExit) as exc:
        asyncio.run(module.main())
    assert exc.value.code == 2
    assert f"--test-root does not exist or is not a directory: {test_root}" in capsys.readouterr().err
    assert not (tmp_path / "artifacts").exists()
    assert not (tmp_path / "results.json").exists()
