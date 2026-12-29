"""Tests for explicit model precedence, config immutability, and config-only model selection."""

from __future__ import annotations

import pytest
from pydantic_ai.models.test import TestModel

from dlens.agents._analysis import AnalysisAgent
from dlens.agents._base import BaseAgentConfig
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
    DataSimulationAgent,
    ExperimentPlanner,
    InferAgent,
    ModelDesignAgent,
    ParamExtractionAgent,
    ReportAgent,
    SimulationCodegenAgent,
    TrainAgent,
]


@pytest.mark.parametrize("agent_class", AGENTS, ids=[cls.__name__ for cls in AGENTS])
def test_agent_explicit_model_precedence_and_config_immutability(agent_class):
    config_model = TestModel()
    explicit_model = TestModel()

    config = BaseAgentConfig(
        name="test",
        description="test agent",
        model=config_model,
    )

    agent = agent_class(config=config, model=explicit_model)

    assert agent._agent.model is explicit_model
    assert agent.config.model is explicit_model
    assert config.model is config_model

    config_only_agent = agent_class(config=config)

    assert config_only_agent._agent.model is config_model
    assert config_only_agent.config.model is config_model
