"""Human-in-the-loop behavior of DataSimulationAgent, fully offline.

Uses Pydantic AI's FunctionModel (via dlens.agents.make_scripted_sim_model) + the
mock backend, so no GPU, network, or live LLM is touched. Async agent methods are
driven with asyncio.run() to avoid extra test-only dependencies.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic_ai import DeferredToolRequests, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dlens.agents._data_simulation import (
    DataSimulationAgent,
    SimClarification,
    SimReport,
    extract_plan,
)
from dlens.agents._scripted import make_scripted_sim_model
from dlens.schemas import SimModelConfig, SubstructureType
from dlens.tools._sim_backends import MockBackend


def _agent(tmp_path: Path, **kw) -> DataSimulationAgent:
    model = kw.pop("model", None) or make_scripted_sim_model()
    return DataSimulationAgent(
        model=model, backend=MockBackend(seed=3), output_root=str(tmp_path),
        make_preview=False, **kw,
    )


def test_clarification_then_approval_then_report(tmp_path: Path):
    async def run():
        agent = _agent(tmp_path)
        r1 = await agent.arun("Generate some lensing images for me.")
        assert isinstance(r1.output, SimClarification)
        assert r1.output.options

        r2 = await agent.arun("CDM substructure, Euclid model, 4 images.")
        assert isinstance(r2.output, DeferredToolRequests)
        plan = extract_plan(r2.output)
        assert plan is not None
        assert plan.substructure_type == SubstructureType.CDM
        assert plan.model_config_name == SimModelConfig.MODEL_II
        assert agent.last_output is None  # approval is gating execution

        r3 = await agent.approve()
        assert isinstance(r3.output, SimReport)
        assert agent.last_output is not None
        assert agent.last_output.num_generated == 4
        assert agent.last_output.image_shape == (64, 64)

    asyncio.run(run())


def test_plan_approval_is_required_before_running(tmp_path: Path):
    async def run():
        model = make_scripted_sim_model(
            plan={"substructure_type": "no_sub", "model_config_name": "Model_I", "num_images": 2},
            clarify_after=0,
        )
        agent = _agent(tmp_path, model=model)
        turn = await agent.arun("Smooth lens, Model_I, 2 images.")
        assert isinstance(turn.output, DeferredToolRequests)
        assert agent.last_output is None  # paused, not executed
        final = await agent.approve()
        assert isinstance(final.output, SimReport)
        assert agent.last_output is not None and agent.last_output.num_generated == 2

    asyncio.run(run())


def test_reject_does_not_run_simulation(tmp_path: Path):
    async def run():
        agent = _agent(tmp_path)
        await agent.arun("Generate some lensing images for me.")
        turn = await agent.arun("CDM, Euclid, 4 images.")
        assert isinstance(turn.output, DeferredToolRequests)
        await agent.reject("On second thought, not now.")
        assert agent.last_output is None
        assert list(tmp_path.iterdir()) == []  # no output dirs created

    asyncio.run(run())


def test_approve_without_pending_raises(tmp_path: Path):
    async def run():
        agent = _agent(tmp_path)
        with pytest.raises(RuntimeError, match="awaiting approval"):
            await agent.approve()

    asyncio.run(run())


def test_send_while_plan_pending_raises(tmp_path: Path):
    async def run():
        agent = _agent(tmp_path)
        await agent.arun("Generate some lensing images for me.")
        turn = await agent.arun("CDM, Euclid, 4 images.")
        assert isinstance(turn.output, DeferredToolRequests)
        with pytest.raises(RuntimeError, match="awaiting approval"):
            await agent.arun("actually, make it 10 images")

    asyncio.run(run())


# --- A plan proposed while resuming (#118) --------------------------------- #


def _sim_returns(messages) -> list:
    return [p for m in messages for p in m.parts
            if getattr(p, "part_kind", "") == "tool-return" and p.tool_name == "run_simulation"]


def _propose(substructure: str, model_config: str) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart("run_simulation", {"config": {
        "substructure_type": substructure, "model_config_name": model_config, "num_images": 2,
    }})])


def _report(info: AgentInfo) -> ModelResponse:
    name = next(t.name for t in info.output_tools if "SimReport" in t.name)
    return ModelResponse(parts=[ToolCallPart(name, {"reasoning": "ran", "message": "done"})])


def _unanswered_tool_calls(messages) -> set[str]:
    calls = {p.tool_call_id for m in messages for p in m.parts if p.part_kind == "tool-call"}
    answered = {p.tool_call_id for m in messages for p in m.parts
                if p.part_kind in ("tool-return", "retry-prompt")}
    return calls - answered


def _recording(respond, seen: list) -> FunctionModel:
    def spy(messages, info):
        seen.append(messages)
        return respond(messages, info)

    return FunctionModel(spy)


def test_plan_revised_after_reject_can_be_approved(tmp_path: Path):
    """The repro from #118: after reject() the revised plan could not be approved,
    and the unanswered tool call made every later arun() fail."""

    def revise_after_reject(messages, info):
        returns = _sim_returns(messages)
        if not returns:
            return _propose("cdm", "Model_II")
        if isinstance(returns[-1].content, str) and len(returns) == 1:  # denied
            return _propose("cdm", "Model_I")
        return _report(info)

    seen: list = []

    async def run():
        agent = _agent(tmp_path, model=_recording(revise_after_reject, seen))
        first = await agent.arun("CDM, 2 images.")
        assert extract_plan(first.output).model_config_name == SimModelConfig.MODEL_II

        revised = await agent.reject("Use Model_I instead.")
        assert isinstance(revised.output, DeferredToolRequests)
        assert extract_plan(revised.output).model_config_name == SimModelConfig.MODEL_I
        assert agent.last_output is None
        with pytest.raises(RuntimeError, match="awaiting approval"):
            await agent.arun("Is that the new plan?")

        final = await agent.approve()
        assert isinstance(final.output, SimReport)
        assert agent.last_output is not None
        assert agent.last_output.config.model_config_name == SimModelConfig.MODEL_I

        # The session takes new messages again, with every tool call answered.
        follow_up = await agent.arun("Thanks.")
        assert isinstance(follow_up.output, SimReport)
        assert not _unanswered_tool_calls(seen[-1])

    asyncio.run(run())


def test_next_plan_after_approve_can_be_approved(tmp_path: Path):
    """A model that proposes one run at a time: the second plan arrives from approve()."""

    def one_class_at_a_time(messages, info):
        done = len(_sim_returns(messages))
        if done < 2:
            return _propose(("cdm", "no_sub")[done], "Model_II")
        return _report(info)

    seen: list = []

    async def run():
        agent = _agent(tmp_path, model=_recording(one_class_at_a_time, seen))
        await agent.arun("2 CDM and 2 no_sub images, Euclid.")

        second = await agent.approve()
        assert isinstance(second.output, DeferredToolRequests)
        assert extract_plan(second.output).substructure_type == SubstructureType.NO_SUBSTRUCTURE
        assert agent.last_output.config.substructure_type == SubstructureType.CDM

        final = await agent.approve()
        assert isinstance(final.output, SimReport)
        assert agent.last_output.config.substructure_type == SubstructureType.NO_SUBSTRUCTURE
        assert len([d for d in tmp_path.iterdir() if d.is_dir()]) == 2

        follow_up = await agent.arun("Thanks.")
        assert isinstance(follow_up.output, SimReport)
        assert not _unanswered_tool_calls(seen[-1])

    asyncio.run(run())
