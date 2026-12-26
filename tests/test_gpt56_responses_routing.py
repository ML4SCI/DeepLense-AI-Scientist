"""gpt-5.6* ids must build OpenAIResponsesModel on every construction path (#848).

Construction only, no network: gpt-5.6* rejects function tools on chat
completions, so every path that builds an OpenAI model from a plain id has to
route it to the Responses API. Other ids keep building exactly what they
built before (OpenAIModel in the scripts).
"""

from __future__ import annotations

import importlib

import pytest
from pydantic_ai.models.openai import OpenAIResponsesModel

from dlens.agents._models import OpenAIModel
from scripts import model_comparison_eval

SCRIPT_MODULES = [
    "paper2_eval",
    "run_two_stage_eval",
    "run_planner_reliability_v2",
    "run_classification",
    "run_experiment_loop",
    "simulation_codegen_demo",
]


@pytest.fixture(autouse=True)
def _fake_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")


@pytest.mark.parametrize("module_name", SCRIPT_MODULES)
def test_script_builds_responses_model_for_gpt56(module_name):
    module = importlib.import_module(f"scripts.{module_name}")
    model = module._build_openai_model("gpt-5.6-luna")
    assert isinstance(model, OpenAIResponsesModel)
    assert model.model_name == "gpt-5.6-luna"


@pytest.mark.parametrize("module_name", SCRIPT_MODULES)
def test_script_builds_openai_model_for_other_ids(module_name):
    module = importlib.import_module(f"scripts.{module_name}")
    model = module._build_openai_model("gpt-5.2")
    assert type(model) is OpenAIModel
    assert model.model_name == "gpt-5.2"


def test_model_comparison_plain_gpt56_uses_responses_api():
    model = model_comparison_eval.build_model("gpt-5.6-luna")
    assert isinstance(model, OpenAIResponsesModel)
    assert model.model_name == "gpt-5.6-luna"


def test_model_comparison_responses_prefix_still_works():
    model = model_comparison_eval.build_model("responses:gpt-5.6-luna")
    assert isinstance(model, OpenAIResponsesModel)
    assert model.model_name == "gpt-5.6-luna"


def test_model_comparison_other_ids_unchanged():
    model = model_comparison_eval.build_model("gpt-5.2")
    assert type(model) is OpenAIModel
    assert model.model_name == "gpt-5.2"
