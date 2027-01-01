"""--classes parsing in the five runner scripts (#271)."""

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# (script, name of its dataset-ref builder, extra required args)
RUNNERS = [
    ("scripts/run_ai_scientist.py", "_ref", []),
    ("scripts/run_classification.py", "_ref", []),
    ("scripts/run_experiment_loop.py", "_ref", []),
    ("scripts/run_multi_seed.py", "dataset_ref", ["--test-root", "t", "--artifact-root", "a"]),
    ("scripts/run_paper_experiment.py", "_ref", ["--test-root", "t"]),
]
IDS = [path for path, _, _ in RUNNERS]


class _Parsed(Exception):
    """Raised by the stubbed ref builder to stop main() once --classes is parsed."""


def _run_main(monkeypatch, tmp_path, runner, classes_arg):
    rel_path, ref_name, extra = runner
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def stop(root, classes):
        raise _Parsed(classes)

    if "--test-root" in extra:
        (tmp_path / "test").mkdir()
        extra = [str(tmp_path / "test") if arg == "t" else arg for arg in extra]
    monkeypatch.setattr(module, ref_name, stop)
    monkeypatch.setattr(
        sys, "argv",
        [path.name, "--data-root", str(tmp_path), "--classes", classes_arg, *extra],
    )
    asyncio.run(module.main())


@pytest.mark.parametrize("runner", RUNNERS, ids=IDS)
def test_runner_strips_spaces_around_class_names(monkeypatch, tmp_path, runner):
    with pytest.raises(_Parsed) as exc_info:
        _run_main(monkeypatch, tmp_path, runner, "no_sub, cdm")
    assert exc_info.value.args[0] == ["no_sub", "cdm"]


@pytest.mark.parametrize("classes_arg", ["no_sub,,cdm", "no_sub,cdm,no_sub"])
@pytest.mark.parametrize("runner", RUNNERS, ids=IDS)
def test_runner_rejects_empty_or_duplicate_class_names(
    monkeypatch, tmp_path, capsys, runner, classes_arg
):
    with pytest.raises(SystemExit) as exc_info:
        _run_main(monkeypatch, tmp_path, runner, classes_arg)
    assert exc_info.value.code == 2
    assert "--classes must contain unique, nonempty class names" in capsys.readouterr().err
