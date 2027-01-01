from __future__ import annotations

import asyncio
import importlib.util
import inspect
from pathlib import Path
import sys
import pytest

SIX_SCRIPTS = [
    "run_ai_scientist.py",
    "run_classification.py",
    "run_experiment_loop.py",
    "model_comparison_eval.py",
    "paper2_eval.py",
    "run_paper_experiment.py",
]


class _StopAfterParse(RuntimeError):
    pass


def _raise_stop(*args, **kwargs):
    raise _StopAfterParse()


def _load_script(script_name: str):
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / script_name
    module_name = f"_test_dlens_script_{script_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _argv_for_script(script_name: str, target: str, data_root: Path) -> list[str]:
    if script_name in {
        "run_ai_scientist.py",
        "run_classification.py",
        "run_experiment_loop.py",
    }:
        return [
            script_name,
            "--data-root",
            str(data_root),
            "--out-json",
            target,
        ]
    if script_name == "run_paper_experiment.py":
        return [
            script_name,
            "--data-root",
            str(data_root),
            "--test-root",
            str(data_root),
            "--out-json",
            target,
        ]
    if script_name == "model_comparison_eval.py":
        return [
            script_name,
            "--models",
            "gpt-5.2",
            "--out",
            target,
        ]
    if script_name == "paper2_eval.py":
        return [
            script_name,
            "--prompts",
            "canonical",
            "--out",
            target,
        ]
    if script_name == "run_budget_validity.py":
        return [
            script_name,
            "--data-root",
            str(data_root),
            "--out",
            target,
        ]
    if script_name == "run_search_validity.py":
        return [
            script_name,
            "--mode",
            "e4",
            "--source",
            str(data_root / "source.json"),
            "--data-root",
            str(data_root),
            "--epochs",
            "1",
            "--out",
            target,
        ]
    if script_name == "finish_broader_search.py":
        return [
            script_name,
            "--stage",
            "round3",
            "--data-root",
            str(data_root),
            "--out",
            target,
        ]
    raise ValueError(f"Unexpected script name: {script_name}")


def _stop_after_parse_args(monkeypatch, module) -> None:
    if hasattr(module, "_ref"):
        monkeypatch.setattr(module, "_ref", _raise_stop)

    keep = {"main", "require_distinct_dirs", "escape_unencodable_stdout"}
    for attr_name, attr_val in vars(module).items():
        # Keep the startup steps real; stop at data loading or agent calls.
        if callable(attr_val) and attr_name not in keep:
            try:
                monkeypatch.setattr(module, attr_name, _raise_stop)
            except (AttributeError, TypeError):
                pass


@pytest.mark.parametrize("script_name", SIX_SCRIPTS)
@pytest.mark.parametrize(
    "case_kind,build_target,expected_parent",
    [
        (
            "nested_path",
            lambda tmp_path: str(tmp_path / "nested" / "sub" / "dir" / "out.json"),
            lambda tmp_path: tmp_path / "nested" / "sub" / "dir",
        ),
        (
            "existing_dir",
            lambda tmp_path: str(tmp_path / "out.json"),
            lambda tmp_path: tmp_path,
        ),
        (
            "bare_filename",
            lambda tmp_path: "out.json",
            lambda tmp_path: tmp_path,
        ),
    ],
    ids=["nested_path", "existing_dir", "bare_filename"],
)
def test_output_parent_dir_created_right_after_parsing(
    tmp_path,
    monkeypatch,
    script_name,
    case_kind,
    build_target,
    expected_parent,
):
    data_root = tmp_path / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)

    target = build_target(tmp_path)
    monkeypatch.setattr(sys, "argv", _argv_for_script(script_name, target, data_root))

    module = _load_script(script_name)
    _stop_after_parse_args(monkeypatch, module)

    main_fn = getattr(module, "main")
    try:
        if inspect.iscoroutinefunction(main_fn):
            asyncio.run(main_fn())
        else:
            main_fn()
    except _StopAfterParse:
        pass

    parent_dir = expected_parent(tmp_path)
    assert parent_dir.exists(), (
        f"Expected parent dir {parent_dir} to exist for {script_name} ({case_kind})"
    )
    assert parent_dir.is_dir()


@pytest.mark.parametrize(
    "script_name",
    [
        "run_classification.py",
        "run_ai_scientist.py",
        "run_paper_experiment.py",
        "paper2_eval.py",
        "run_budget_validity.py",
        "run_search_validity.py",
        "finish_broader_search.py",
        "model_comparison_eval.py",
    ],
)
def test_output_path_rejects_existing_directory(
    tmp_path, monkeypatch, capsys, script_name
):
    data_root = tmp_path / "data"
    data_root.mkdir()

    target = tmp_path / "output"
    target.mkdir()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        _argv_for_script(script_name, str(target), data_root),
    )

    module = _load_script(script_name)
    _stop_after_parse_args(monkeypatch, module)

    main_fn = getattr(module, "main")
    with pytest.raises(SystemExit) as exc_info:
        if inspect.iscoroutinefunction(main_fn):
            asyncio.run(main_fn())
        else:
            main_fn()

    assert exc_info.value.code == 2

    expected_flag = "--out" if "--out" in sys.argv else "--out-json"
    error = capsys.readouterr().err

    assert f"argument {expected_flag}: {target} is a directory" in error
    assert f"pass a file path such as {target / 'results.json'}" in error
