"""Tests for agent retry configuration validation."""

import asyncio
import json
import re

import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from dlens.agents._analysis import AnalysisAgent
from dlens.agents._architecture_search import (
    ArchitectureGenerator,
    ArchitectureJudge,
)
from dlens.agents._data_simulation import DataSimulationAgent
from dlens.agents._experiment_planner import ExperimentPlanner
from dlens.agents._inference import InferAgent
from dlens.agents._model_design import ModelDesignAgent
from dlens.agents._param_extraction import ParamExtractionAgent
from dlens.agents._report import ReportAgent
from dlens.agents._simulation_codegen import SimulationCodegenAgent
from dlens.agents._train import TrainAgent


AGENTS = [
    AnalysisAgent,
    ArchitectureGenerator,
    ArchitectureJudge,
    DataSimulationAgent,
    ExperimentPlanner,
    InferAgent,
    ModelDesignAgent,
    ParamExtractionAgent,
    ReportAgent,
    SimulationCodegenAgent,
    TrainAgent,
]

INVALID_RETRIES = [-1, True, False, 1.5, "2", None]


def make_invalid_model():
    calls = []

    def always_invalid(messages, info):
        calls.append(1)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    json.dumps({"bogus": 1}),
                )
            ]
        )

    return FunctionModel(always_invalid), calls


@pytest.mark.parametrize("agent_class", AGENTS)
@pytest.mark.parametrize("retries", INVALID_RETRIES)
def test_invalid_retries_raise_before_model_call(agent_class, retries):
    model, calls = make_invalid_model()

    expected = f"retries must be a non-negative integer, got {retries!r}"

    with pytest.raises(ValueError, match=re.escape(expected)):
        agent_class(model=model, retries=retries)

    assert calls == []


@pytest.mark.parametrize(
    "agent_class",
    [ModelDesignAgent, ExperimentPlanner],
)
@pytest.mark.parametrize(
    ("retries", "expected_calls"),
    [
        (0, 1),
        (2, 3),
    ],
    ids=["zero-retries", "two-retries"],
)
def test_valid_retries_preserve_model_call_count(agent_class, retries, expected_calls):
    model, calls = make_invalid_model()
    agent = agent_class(model=model, retries=retries)

    with pytest.raises(UnexpectedModelBehavior):
        asyncio.run(agent.arun("test"))

    assert len(calls) == expected_calls


@pytest.mark.parametrize(
    "agent_class",
    [ModelDesignAgent, ExperimentPlanner],
)
def test_default_retries_preserve_model_call_count(agent_class):
    model, calls = make_invalid_model()
    agent = agent_class(model=model)

    with pytest.raises(UnexpectedModelBehavior):
        asyncio.run(agent.arun("test"))

    assert len(calls) == 3
