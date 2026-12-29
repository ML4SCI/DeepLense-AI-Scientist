"""Model-written text must not stop a run when stdout can't encode it."""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from dlens.tools._console import escape_unencodable_stdout
from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_console_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _redirect_stdout(monkeypatch, errors: str = "surrogateescape") -> io.BytesIO:
    """Make stdout behave like output redirected to a file on Windows."""
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252", errors=errors))
    return raw


@pytest.mark.parametrize("errors", ["strict", "surrogateescape"])
def test_unencodable_text_is_escaped_and_the_encoding_is_kept(monkeypatch, errors):
    raw = _redirect_stdout(monkeypatch, errors=errors)
    escape_unencodable_stdout()
    print("caf\u00e9 \u2192 done", flush=True)
    assert raw.getvalue().strip() == b"caf\xe9 \\u2192 done"


def test_a_chosen_error_handler_is_kept(monkeypatch):
    _redirect_stdout(monkeypatch, errors="replace")
    escape_unencodable_stdout()
    assert sys.stdout.errors == "replace"


def test_a_stdout_without_reconfigure_is_left_alone(monkeypatch):
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stream)
    escape_unencodable_stdout()
    print("\u2192", end="")
    assert stream.getvalue() == "\u2192"


@pytest.mark.parametrize(
    "name",
    [
        "compare_planners",
        "finish_broader_search",
        "run_ai_scientist",
        "run_budget_validity",
        "run_classification",
        "run_experiment_loop",
        "run_judge_reliability",
        "run_multi_seed",
        "run_paper_experiment",
        "run_planner_reliability",
        "run_planner_reliability_v2",
        "run_recovery_search_comparison",
        "run_search_validity",
        "run_sr_scientist",
        "run_two_stage_eval",
    ],
)
def test_scripts_that_print_model_text_escape_it(monkeypatch, name):
    module = _load_script(name)
    _redirect_stdout(monkeypatch)
    monkeypatch.setattr(sys, "argv", [f"{name}.py", "--help"])
    with pytest.raises(SystemExit):
        result = module.main()
        if inspect.isawaitable(result):
            asyncio.run(result)
    assert sys.stdout.errors == "backslashreplace"


def test_experiment_loop_saves_its_results_when_the_rationale_is_unencodable(
    monkeypatch, tmp_path
):
    for split_index, split in enumerate(("train", "val")):
        (tmp_path / split).mkdir()
        for class_index, name in enumerate(("no_sub", "cdm", "axion")):
            for i in range(2):
                value = split_index + (2 * class_index + i) / 10
                np.save(tmp_path / split / f"{name}_{i}.npy", np.full((8, 8), value, np.float32))

    rationale = "val accuracy 0.70 \u2192 0.80"

    def planner(messages, info):
        decision = {"action": "stop", "rationale": rationale, "updated_params": {}}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, decision)])

    module = _load_script("run_experiment_loop")
    monkeypatch.setattr(module, "_build_openai_model", lambda model_id: FunctionModel(planner))
    monkeypatch.setattr(module, "TorchTrainBackend", lambda output_root: MockTrainBackend())
    monkeypatch.setattr(module, "TorchInferBackend", MockInferBackend)
    out = tmp_path / "result.json"
    argv = ["--data-root", str(tmp_path), "--train-dir", "train", "--out-json", str(out)]
    monkeypatch.setattr(sys, "argv", ["run_experiment_loop.py", *argv])
    raw = _redirect_stdout(monkeypatch)

    assert asyncio.run(module.main()) == 0

    sys.stdout.flush()
    assert b"val accuracy 0.70 \\u2192 0.80" in raw.getvalue()
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["runs"][0]["planner_decision"]["rationale"] == rationale
