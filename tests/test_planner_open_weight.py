"""Planner on an open-weight model: typed decisions, no hosted fallback.

Issue #494, milestone 2. Everything here is offline: a scripted ``FunctionModel``
stands in for the local model, so no server, GPU or API key is needed.
"""

from __future__ import annotations

import asyncio

import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dlens.agents import _experiment_planner as planner_module
from dlens.agents._experiment_planner import ExperimentPlanner, ReActPlannerStrategy
from dlens.agents._scripted_planner import make_scripted_planner_model
from dlens.schemas._experiment import ExperimentState, PlannerAction


def _state() -> ExperimentState:
    return ExperimentState(hypothesis="Tune resnet18 on DeepLense Model_I.")


def _never_called(*args, **kwargs):
    raise AssertionError("the planner must not build another model")


def test_scripted_open_weight_planner_returns_typed_decisions(monkeypatch):
    monkeypatch.setattr(planner_module, "build_model_from_env", _never_called)
    model = make_scripted_planner_model([
        {
            "action": "train",
            "rationale": "Halve the learning rate.",
            "updated_params": {"learning_rate": 1e-4},
        },
    ])
    planner = ExperimentPlanner(model=model)

    # An injected model is used as-is; the local factory is not consulted.
    assert planner.config.model is model

    result = asyncio.run(planner.decide(_state()))

    assert result.output.action is PlannerAction.TRAIN
    assert result.output.updated_params["learning_rate"] == pytest.approx(1e-4)


def test_react_strategy_carries_the_open_weight_model(monkeypatch):
    monkeypatch.setattr(planner_module, "build_model_from_env", _never_called)
    model = make_scripted_planner_model([])
    strategy = ReActPlannerStrategy(ExperimentPlanner(model=model))

    # The default strategy and its name are unchanged; only the model differs.
    assert strategy.name == "react"
    assert strategy.planner.config.model is model


def test_invalid_output_exhausts_retries_without_a_hosted_fallback(monkeypatch):
    monkeypatch.setattr(planner_module, "build_model_from_env", _never_called)
    attempts: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempts.append(1)
        return ModelResponse(parts=[TextPart("I would lower the learning rate.")])

    planner = ExperimentPlanner(model=FunctionModel(respond), retries=2)

    # The run fails clearly instead of silently falling back to a hosted model.
    with pytest.raises(UnexpectedModelBehavior, match="retries"):
        asyncio.run(planner.decide(_state()))

    # One attempt plus the two configured retries, all on the same local model.
    assert len(attempts) == 3
