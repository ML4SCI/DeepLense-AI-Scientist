"""Human-in-the-loop behavior of DataSimulationAgent, fully offline.

Uses Pydantic AI's FunctionModel (via dlens.agents.make_scripted_sim_model) + the
mock backend, so no GPU, network, or live LLM is touched. Async agent methods are
driven with asyncio.run() to avoid extra test-only dependencies.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic_ai import DeferredToolRequests, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.usage import UsageLimits

from dlens.agents._data_simulation import (
    DataSimulationAgent,
    SimClarification,
    SimReport,
    extract_dataset_plan,
    extract_plan,
    format_approval_plan,
    format_dataset_plan,
    format_plan,
)
from dlens.agents._scripted import make_scripted_sim_model
from dlens.prompts._simulation import DATASET_PLAN_PROMPT_ADDENDUM, SIM_SYSTEM_PROMPT
from dlens.schemas import DatasetPlan, SimConfig, SimModelConfig, SubstructureType
from dlens.tools._dataset_plan import estimate_dataset_plan_resources, load_manifest
from dlens.tools._sim_backends import MockBackend
from dlens.tools._simulation import SimDeps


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


def test_demo_banner_names_the_mock_backend_it_runs_even_with_deeplensesim_installed(
    tmp_path: Path, monkeypatch, capsys
):
    # An empty package makes DeepLenseSim importable; the demo still forces the mock backend.
    (tmp_path / "deeplense").mkdir()
    (tmp_path / "deeplense" / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)  # the demo writes its images to ./outputs
    demo_path = Path(__file__).resolve().parent.parent / "scripts" / "data_simulation_demo.py"
    spec = importlib.util.spec_from_file_location("data_simulation_demo", demo_path)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    monkeypatch.setattr(sys, "argv", ["data_simulation_demo.py"])

    assert asyncio.run(demo.main()) == 0

    out = capsys.readouterr().out
    assert "DeepLenseSim importable: True" in out
    assert "demo backend = 'mock'" in out
    assert "'deeplense'" not in out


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


# --- deps passed to arun() reach the approved run (#147) ------------------- #


class _NamedMock(MockBackend):
    def __init__(self, name: str):
        super().__init__(seed=0)
        self.name = name


def _two_roots(tmp_path: Path) -> tuple[Path, Path]:
    default_root, my_root = tmp_path / "agent", tmp_path / "mine"
    default_root.mkdir()
    my_root.mkdir()
    return default_root, my_root


def _agent_with_default(default_root: Path, model) -> DataSimulationAgent:
    return DataSimulationAgent(
        model=model, backend=_NamedMock("agent-default"), output_root=str(default_root),
        make_preview=False,
    )


def test_approve_runs_with_deps_passed_to_arun(tmp_path: Path):
    """The repro from #147: approve() used the agent's own deps, not the caller's."""
    default_root, my_root = _two_roots(tmp_path)
    model = make_scripted_sim_model(
        plan={"substructure_type": "no_sub", "model_config_name": "Model_I", "num_images": 2},
        clarify_after=0,
    )

    async def run():
        agent = _agent_with_default(default_root, model)
        my_deps = SimDeps(backend=_NamedMock("mine"), output_root=str(my_root), make_preview=False)
        await agent.arun("Smooth lens, Model_I, 2 images.", deps=my_deps)
        await agent.approve()

        out = my_deps.last_output
        assert out is not None and out.backend == "mine"
        assert Path(out.output_dir).parent == my_root
        assert list(default_root.iterdir()) == []
        assert agent.last_output is out
        assert agent._deps.last_output is None

    asyncio.run(run())


def test_revised_plan_after_reject_keeps_deps_passed_to_arun(tmp_path: Path):
    default_root, my_root = _two_roots(tmp_path)

    def revise_after_reject(messages, info):
        returns = _sim_returns(messages)
        if not returns:
            return _propose("cdm", "Model_II")
        if isinstance(returns[-1].content, str) and len(returns) == 1:  # denied
            return _propose("cdm", "Model_I")
        return _report(info)

    async def run():
        agent = _agent_with_default(default_root, FunctionModel(revise_after_reject))
        my_deps = SimDeps(backend=_NamedMock("mine"), output_root=str(my_root), make_preview=False)
        await agent.arun("CDM, 2 images.", deps=my_deps)

        revised = await agent.reject("Use Model_I instead.")
        assert isinstance(revised.output, DeferredToolRequests)
        await agent.approve()

        out = my_deps.last_output
        assert out is not None and out.backend == "mine"
        assert out.config.model_config_name == SimModelConfig.MODEL_I
        assert Path(out.output_dir).parent == my_root
        assert list(default_root.iterdir()) == []

    asyncio.run(run())


def test_resume_reuses_safe_run_options_from_arun(tmp_path: Path):
    """usage_limits and model_settings apply after approval too; nothing else is replayed."""
    limits = UsageLimits(request_limit=5)
    settings = {"temperature": 0.0}
    model = make_scripted_sim_model(
        plan={"substructure_type": "no_sub", "model_config_name": "Model_I", "num_images": 2},
        clarify_after=0,
    )

    async def run():
        agent = _agent(tmp_path, model=model)
        calls: list[dict] = []
        real_run = agent._agent.run

        async def spy_run(*args, **kwargs):
            calls.append(kwargs)
            return await real_run(*args, **kwargs)

        agent._agent.run = spy_run
        await agent.arun("Smooth lens, Model_I, 2 images.",
                         usage_limits=limits, model_settings=settings, infer_name=False)
        await agent.approve()

        resumed = calls[-1]
        assert set(resumed) == {"message_history", "deferred_tool_results", "deps",
                                "usage_limits", "model_settings"}
        assert resumed["usage_limits"] is limits
        assert resumed["model_settings"] is settings
        assert agent.last_output is not None

    asyncio.run(run())


def test_reset_clears_last_output_from_caller_deps(tmp_path: Path):
    default_root, my_root = _two_roots(tmp_path)
    model = make_scripted_sim_model(
        plan={"substructure_type": "no_sub", "model_config_name": "Model_I", "num_images": 2},
        clarify_after=0,
    )

    async def run():
        agent = _agent_with_default(default_root, model)
        my_deps = SimDeps(backend=_NamedMock("mine"), output_root=str(my_root), make_preview=False)
        await agent.arun("Smooth lens, Model_I, 2 images.", deps=my_deps)
        await agent.approve()
        assert agent.last_output is not None

        agent.reset()
        assert agent.last_output is None
        assert my_deps.last_output is not None  # the caller's object is left alone

    asyncio.run(run())


# --- A failed resume keeps the plan pending ------------------------------- #


def _fail_first_run(agent: DataSimulationAgent) -> None:
    """Make the next agent run raise a network error once, then behave normally."""
    real_run, calls = agent._agent.run, []

    async def flaky_run(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("simulated network error")
        return await real_run(*a, **k)

    agent._agent.run = flaky_run


def _pending_plan_agent(tmp_path: Path) -> DataSimulationAgent:
    model = make_scripted_sim_model(
        plan={"substructure_type": "no_sub", "model_config_name": "Model_I", "num_images": 2},
        clarify_after=0,
    )
    return _agent(tmp_path, model=model)


def test_approve_can_be_retried_after_failed_resume(tmp_path: Path):
    async def run():
        agent = _pending_plan_agent(tmp_path)
        turn = await agent.arun("Smooth lens, Model_I, 2 images.")
        assert isinstance(turn.output, DeferredToolRequests)

        _fail_first_run(agent)
        with pytest.raises(ConnectionError):
            await agent.approve()
        assert agent.last_output is None  # nothing ran yet

        final = await agent.approve()  # used to raise "No plan is awaiting approval"
        assert isinstance(final.output, SimReport)
        assert agent.last_output is not None and agent.last_output.num_generated == 2

    asyncio.run(run())


def test_reject_can_be_retried_after_failed_resume(tmp_path: Path):
    async def run():
        agent = _pending_plan_agent(tmp_path)
        turn = await agent.arun("Smooth lens, Model_I, 2 images.")
        assert isinstance(turn.output, DeferredToolRequests)

        _fail_first_run(agent)
        with pytest.raises(ConnectionError):
            await agent.reject("Not now.")
        assert agent.last_output is None

        await agent.reject("Not now.")  # used to raise "No plan is awaiting approval"
        assert agent.last_output is None  # rejected, so nothing was simulated
        assert list(tmp_path.iterdir()) == []

    asyncio.run(run())


# --- approve() runs only the plan that was shown ---------------------------- #


def _propose_many(*substructures: str) -> ModelResponse:
    """One model turn with several run_simulation calls, as parallel tool calls produce."""
    return ModelResponse(parts=[
        ToolCallPart("run_simulation", {"config": {
            "substructure_type": s, "model_config_name": "Model_II", "num_images": 2,
        }})
        for s in substructures
    ])


def _sim_dirs(root: Path) -> list[Path]:
    return [d for d in root.iterdir() if d.is_dir()]


def test_approve_runs_only_the_plan_that_was_shown(tmp_path: Path):
    """Two run_simulation calls in one turn: extract_plan() shows the first, so
    approve() must run only that one. The other used to run unseen, and its
    output replaced the approved run's in last_output."""

    def two_at_once(messages, info):
        if not _sim_returns(messages):
            return _propose_many("cdm", "no_sub")
        return _report(info)

    seen: list = []

    async def run():
        agent = _agent(tmp_path, model=_recording(two_at_once, seen))
        turn = await agent.arun("2 CDM and 2 no_sub images, Euclid.")
        assert isinstance(turn.output, DeferredToolRequests)
        assert len(turn.output.approvals) == 2
        assert extract_plan(turn.output).substructure_type == SubstructureType.CDM

        final = await agent.approve()
        assert isinstance(final.output, SimReport)
        assert len(_sim_dirs(tmp_path)) == 1
        assert agent.last_output.config.substructure_type == SubstructureType.CDM

        # The unshown call is answered with a denial that tells the model why.
        returns = _sim_returns(seen[-1])
        denied = [r for r in returns if isinstance(r.content, str)]
        assert len(returns) == 2 and len(denied) == 1
        assert "single run_simulation call" in denied[0].content
        assert not _unanswered_tool_calls(seen[-1])

    asyncio.run(run())


def test_unshown_plan_can_be_proposed_again_and_approved(tmp_path: Path):
    """The denied plan is not lost: the model proposes it again on its own, and
    it runs only after its own approval."""

    def two_then_resubmit(messages, info):
        returns = _sim_returns(messages)
        if not returns:
            return _propose_many("cdm", "no_sub")
        if len(returns) == 2:  # cdm ran, no_sub was denied: propose it alone
            return _propose_many("no_sub")
        return _report(info)

    async def run():
        agent = _agent(tmp_path, model=FunctionModel(two_then_resubmit))
        await agent.arun("2 CDM and 2 no_sub images, Euclid.")

        second = await agent.approve()
        assert isinstance(second.output, DeferredToolRequests)
        assert extract_plan(second.output).substructure_type == SubstructureType.NO_SUBSTRUCTURE
        assert len(_sim_dirs(tmp_path)) == 1
        assert agent.last_output.config.substructure_type == SubstructureType.CDM

        final = await agent.approve()
        assert isinstance(final.output, SimReport)
        assert len(_sim_dirs(tmp_path)) == 2
        assert agent.last_output.config.substructure_type == SubstructureType.NO_SUBSTRUCTURE

    asyncio.run(run())


def test_reject_denies_every_proposed_plan(tmp_path: Path):
    def two_at_once(messages, info):
        if not _sim_returns(messages):
            return _propose_many("cdm", "no_sub")
        return _report(info)

    async def run():
        agent = _agent(tmp_path, model=FunctionModel(two_at_once))
        await agent.arun("2 CDM and 2 no_sub images, Euclid.")
        await agent.reject("Not now.")
        assert agent.last_output is None
        assert _sim_dirs(tmp_path) == []

    asyncio.run(run())


def test_invalid_call_is_never_held_for_approval(tmp_path: Path):
    """_plan_call() relies on every pending call having valid arguments: Pydantic AI
    validates them before deferring and sends a retry prompt for an invalid call.
    So an invalid first call can't become the plan that is shown and run."""

    def invalid_then_valid(messages, info):
        if not any(p.part_kind in ("tool-return", "retry-prompt")
                   for m in messages for p in m.parts):
            return ModelResponse(parts=[
                ToolCallPart("run_simulation", {"config": {
                    "substructure_type": "cdm", "model_config_name": "Model_II",
                    "num_images": 500,  # above SimConfig's limit of 100
                }}),
                *_propose_many("no_sub").parts,
            ])
        return _report(info)

    async def run():
        agent = _agent(tmp_path, model=FunctionModel(invalid_then_valid))
        turn = await agent.arun("500 CDM and 2 no_sub images, Euclid.")
        assert isinstance(turn.output, DeferredToolRequests)
        assert len(turn.output.approvals) == 1
        assert extract_plan(turn.output).substructure_type == SubstructureType.NO_SUBSTRUCTURE

        await agent.approve()
        assert len(_sim_dirs(tmp_path)) == 1
        assert agent.last_output.config.substructure_type == SubstructureType.NO_SUBSTRUCTURE

    asyncio.run(run())


def test_approve_retry_reuses_completed_simulation(tmp_path: Path):
    """A retry after a post-tool model failure must not execute the simulation twice."""
    failure_state = {"raised": False}

    def fail_after_simulation_once(messages, info):
        returns = _sim_returns(messages)

        if not returns:
            return _propose("no_sub", "Model_I")

        if not failure_state["raised"]:
            failure_state["raised"] = True
            raise RuntimeError("Simulated LLM failure after simulation execution")

        return _report(info)

    async def run():
        agent = _agent(
            tmp_path,
            model=FunctionModel(fail_after_simulation_once),
        )

        turn = await agent.arun("Generate 2 smooth lensing images.")

        assert isinstance(turn.output, DeferredToolRequests)

        with pytest.raises(
            RuntimeError,
            match="after simulation execution",
        ):
            await agent.approve()

        # The first approval successfully executed the simulation.
        assert len(_sim_dirs(tmp_path)) == 1

        # Retrying should reuse the completed result.
        final = await agent.approve()

        assert isinstance(final.output, SimReport)
        assert len(_sim_dirs(tmp_path)) == 1, (
            "Retrying approve() executed the completed simulation again"
        )
        assert agent.last_output is not None
        assert agent.last_output.num_generated == 2

    asyncio.run(run())

def test_approve_retry_preserves_cached_result_across_repeated_failures(
    tmp_path: Path,
):
    """A cached result must survive multiple failed resume attempts."""
    failure_state = {"remaining": 2}

    def fail_twice_after_simulation(messages, info):
        returns = _sim_returns(messages)

        if not returns:
            return _propose("no_sub", "Model_I")

        if failure_state["remaining"] > 0:
            failure_state["remaining"] -= 1
            raise RuntimeError("Simulated LLM failure after simulation execution")

        return _report(info)

    async def run():
        agent = _agent(
            tmp_path,
            model=FunctionModel(fail_twice_after_simulation),
        )

        turn = await agent.arun("Generate 2 smooth lensing images.")
        assert isinstance(turn.output, DeferredToolRequests)

        # First approval executes the simulation, then the LLM fails.
        with pytest.raises(RuntimeError, match="after simulation execution"):
            await agent.approve()

        assert len(_sim_dirs(tmp_path)) == 1

        # Second approval reuses the cached result, but the LLM fails again.
        with pytest.raises(RuntimeError, match="after simulation execution"):
            await agent.approve()

        assert len(_sim_dirs(tmp_path)) == 1

        # Third approval must still reuse that same cached result.
        final = await agent.approve()

        assert isinstance(final.output, SimReport)
        assert len(_sim_dirs(tmp_path)) == 1
        assert agent.last_output is not None
        assert agent.last_output.num_generated == 2

    asyncio.run(run())

def test_reset_default_session_preserves_other_session_retry_cache(
    tmp_path: Path,
):
    """Resetting the default session must not clear another session's cache."""
    failure_state = {"raised": False}

    def fail_after_simulation_once(messages, info):
        returns = _sim_returns(messages)

        if not returns:
            return _propose("no_sub", "Model_I")

        if not failure_state["raised"]:
            failure_state["raised"] = True
            raise RuntimeError("Simulated failure after simulation execution")

        return _report(info)

    async def run():
        agent = _agent(
            tmp_path,
            model=FunctionModel(fail_after_simulation_once),
        )

        other_session = agent.create_session()

        turn = await agent.arun(
            "Generate 2 smooth lensing images.",
            session_id=other_session,
        )
        assert isinstance(turn.output, DeferredToolRequests)

        with pytest.raises(RuntimeError, match="after simulation execution"):
            await agent.approve(session_id=other_session)

        assert len(_sim_dirs(tmp_path)) == 1

        # Reset the default session, not the session with the pending retry.
        agent.reset()

        final = await agent.approve(session_id=other_session)

        assert isinstance(final.output, SimReport)
        assert len(_sim_dirs(tmp_path)) == 1, (
            "Resetting another session cleared the completed tool result"
        )

    asyncio.run(run())


def test_clear_session_discards_pending_plan(tmp_path: Path):
    async def run():
        agent = _agent(tmp_path)
        sid = agent.create_session()
        await agent.arun("Generate some lensing images.", session_id=sid)
        turn = await agent.arun("CDM, Euclid, 4 images.", session_id=sid)
        assert isinstance(turn.output, DeferredToolRequests)

        agent.clear_session(sid)
        assert not agent._session_store.get_history(sid)
        with pytest.raises(RuntimeError, match="No plan is awaiting approval"):
            await agent.approve(session_id=sid)
        assert not _sim_dirs(tmp_path)

        fresh = await agent.arun("Generate some lensing images.", session_id=sid)
        assert isinstance(fresh.output, SimClarification)

    asyncio.run(run())


def test_clear_session_preserves_other_retries_and_last_output(tmp_path: Path):
    """A proposed call can reuse another session's ID without owning its result."""

    async def run():
        fail = False
        reuse_id = None

        def respond(messages, info):
            if not _sim_returns(messages):
                plan = _propose("no_sub", "Model_I")
                if reuse_id is not None:
                    plan.parts[0].tool_call_id = reuse_id
                return plan
            if fail:
                raise RuntimeError("post-tool failure")
            return _report(info)

        agent = _agent(tmp_path, model=FunctionModel(respond))
        deps = SimDeps(backend=MockBackend(), output_root=str(tmp_path), make_preview=False)
        await agent.arun("Smooth lens, 2 images.", deps=deps)
        await agent.approve()  # Establish caller deps as the source of last_output.

        async def failed_approval(session):
            turn = await agent.arun("Smooth lens, 2 images.", session_id=session, deps=deps)
            with pytest.raises(RuntimeError, match="post-tool failure"):
                await agent.approve(session_id=session)
            return turn.output.approvals[0].tool_call_id

        fail = True
        sid, other = agent.create_session(), agent.create_session()
        sid_id = await failed_approval(sid)
        other_id = await failed_approval(other)
        cached = deps.completed_tool_calls[other_id]
        assert len(deps.completed_tool_calls) == 2
        output = agent.last_output
        assert output is not None

        # Clear an unstarted plan, then clear the owner of a different cached result.
        fresh = agent.create_session()
        reuse_id = other_id
        # A shallow copy of the deps still shares the retry cache.
        await agent.arun("Smooth lens, 2 images.", session_id=fresh, deps=replace(deps))
        agent.clear_session(fresh)
        assert deps.completed_tool_calls[other_id] is cached
        reuse_id = sid_id
        await agent.arun("Smooth lens, 2 images.", session_id=fresh, deps=deps)
        agent.clear_session(sid)
        assert deps.completed_tool_calls == {other_id: cached}
        assert agent._last_deps is deps and agent.last_output is output

        fail = False
        final = await agent.approve(session_id=other)
        assert isinstance(final.output, SimReport)
        assert len(_sim_dirs(tmp_path)) == 3
        await agent.approve(session_id=fresh)
        assert len(_sim_dirs(tmp_path)) == 4

    asyncio.run(run())


def _shared_id_sessions(tmp_path: Path):
    """Session A's approval fails after its simulation ran; session B then
    proposes a different plan under the same tool-call ID, as a model that
    numbers its calls per conversation does."""
    state = {"fail": False}

    def respond(messages, info):
        returns = _sim_returns(messages)
        if not returns:
            prompt = next(p.content for m in messages for p in m.parts
                          if p.part_kind == "user-prompt")
            plan = _propose("cdm" if "CDM" in prompt else "no_sub", "Model_I")
            plan.parts[0].tool_call_id = "call_0"
            return plan
        if state["fail"]:
            raise RuntimeError("post-tool failure")
        return _report(info)

    agent = _agent(tmp_path, model=FunctionModel(respond))
    a, b = agent.create_session(), agent.create_session()

    async def setup():
        await agent.arun("Smooth lens, 2 images.", session_id=a)
        state["fail"] = True
        with pytest.raises(RuntimeError, match="post-tool failure"):
            await agent.approve(session_id=a)
        state["fail"] = False
        a_run = agent.last_output.run_id
        turn = await agent.arun("CDM lens, 2 images.", session_id=b)
        assert extract_plan(turn.output).substructure_type == SubstructureType.CDM
        return a_run

    return agent, a, b, setup


def _sim_result(result) -> object:
    (part,) = _sim_returns(result.new_messages())
    return part.content


def test_rejected_plan_does_not_reuse_another_sessions_simulation(tmp_path: Path):
    async def run():
        agent, a, b, setup = _shared_id_sessions(tmp_path)
        a_run = await setup()

        rejected = await agent.reject(session_id=b)
        assert "declined" in str(_sim_result(rejected))
        assert a_run not in str(_sim_result(rejected))

        retried = await agent.approve(session_id=a)
        assert _sim_result(retried)["run_id"] == a_run
        assert len(_sim_dirs(tmp_path)) == 1

    asyncio.run(run())


def test_approved_plan_runs_its_own_simulation_when_another_session_shares_its_id(
    tmp_path: Path,
):
    async def run():
        agent, a, b, setup = _shared_id_sessions(tmp_path)
        a_run = await setup()

        approved = await agent.approve(session_id=b)
        b_out = _sim_result(approved)
        assert b_out["run_id"] != a_run
        assert agent.last_output.config.substructure_type == SubstructureType.CDM

        # A's retry still gets A's own run, without running it again.
        retried = await agent.approve(session_id=a)
        assert _sim_result(retried)["run_id"] == a_run
        assert len(_sim_dirs(tmp_path)) == 2

    asyncio.run(run())


def test_failed_approval_does_not_take_another_sessions_result_as_its_own(tmp_path: Path):
    async def run():
        agent, a, b, setup = _shared_id_sessions(tmp_path)
        a_run = await setup()

        # B's approval fails before its simulation runs, while A's result is
        # cached under the same ID. B's retry must run B's own plan.
        _fail_first_run(agent)
        with pytest.raises(ConnectionError):
            await agent.approve(session_id=b)
        retried = await agent.approve(session_id=b)
        assert _sim_result(retried)["run_id"] != a_run
        assert agent.last_output.config.substructure_type == SubstructureType.CDM
        assert len(_sim_dirs(tmp_path)) == 2

    asyncio.run(run())


def test_overlapping_approvals_keep_their_own_results_under_a_shared_id(tmp_path: Path):
    """A's simulation runs, and A waits in its post-tool model call while B's
    simulation runs under the same ID and B finishes. A's call then fails, so
    A's retry must reuse A's run: not B's, and without running A's plan again."""

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def respond(messages, info):
            prompt = next(p.content for m in messages for p in m.parts
                          if p.part_kind == "user-prompt")
            mine = "cdm" if "CDM" in prompt else "no_sub"
            if not _sim_returns(messages):
                plan = _propose(mine, "Model_I")
                plan.parts[0].tool_call_id = "call_0"
                return plan
            if mine == "no_sub" and not release.is_set():
                entered.set()
                await release.wait()
                raise RuntimeError("post-tool failure")
            return _report(info)

        agent = _agent(tmp_path, model=FunctionModel(respond))
        a, b = agent.create_session(), agent.create_session()
        await agent.arun("Smooth lens, 2 images.", session_id=a)
        await agent.arun("CDM lens, 2 images.", session_id=b)

        a_approval = asyncio.create_task(agent.approve(session_id=a))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            a_run = agent.last_output.run_id
            b_out = _sim_result(await agent.approve(session_id=b))
            assert b_out["run_id"] != a_run
            assert agent.last_output.config.substructure_type == SubstructureType.CDM
        finally:
            release.set()
            with pytest.raises(RuntimeError, match="post-tool failure"):
                await a_approval

        retried = await agent.approve(session_id=a)
        assert _sim_result(retried)["run_id"] == a_run
        assert len(_sim_dirs(tmp_path)) == 2

    asyncio.run(run())


def test_clear_session_refused_during_approval(tmp_path: Path):
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def pause_after_tool(messages, info):
            if not _sim_returns(messages):
                plan = _propose("no_sub", "Model_I")
                plan.parts[0].tool_call_id = "shared-id"
                return plan
            entered.set()
            await release.wait()
            return _report(info)

        agent = _agent(tmp_path, model=FunctionModel(pause_after_tool))
        sid, other = agent.create_session(), agent.create_session()
        for session in (sid, other):
            await agent.arun("Smooth lens, 2 images.", session_id=session)

        approval = asyncio.create_task(agent.approve(session_id=sid))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            history = agent._session_store.get_history(sid)
            pending = agent._pending[sid]
            cached = pending.deps.completed_tool_calls.copy()
            output = agent.last_output
            assert history and cached and output is not None

            with pytest.raises(RuntimeError, match="in progress"):
                agent.clear_session(sid)
            agent.clear_session(other)
            assert other not in agent._pending
            assert not agent._session_store.get_history(other)
            assert agent._session_store.get_history(sid) == history
            assert agent._pending[sid] is pending
            assert pending.deps.completed_tool_calls == cached
            assert agent.last_output is output
        finally:
            release.set()
            final = await approval
        assert isinstance(final.output, SimReport)
        assert sid not in agent._pending
        assert len(_sim_dirs(tmp_path)) == 1

    asyncio.run(run())


def test_concurrent_approvals_do_not_execute_simulation_twice(
    tmp_path: Path,
):
    """Overlapping approvals must not execute the same plan twice."""

    async def run():
        agent = _pending_plan_agent(tmp_path)

        turn = await agent.arun("Smooth lens, Model_I, 2 images.")
        assert isinstance(turn.output, DeferredToolRequests)

        real_run = agent._agent.run

        async def yield_before_resume(*args, **kwargs):
            # Let the second approval reach _agent.run too.
            await asyncio.sleep(0)
            return await real_run(*args, **kwargs)

        agent._agent.run = yield_before_resume

        results = await asyncio.gather(
            agent.approve(),
            agent.approve(),
            return_exceptions=True,
        )

        successful = [
            result for result in results
            if not isinstance(result, BaseException)
        ]

        assert len(successful) == 1, (
            f"Expected exactly one successful approval: {results!r}"
        )

        failures = [
            result for result in results
            if isinstance(result, BaseException)
        ]

        assert len(failures) == 1
        assert isinstance(failures[0], RuntimeError)
        assert "decision for this session is already in progress" in str(failures[0])

        assert isinstance(successful[0].output, SimReport)

        simulation_dirs = [
            path for path in tmp_path.iterdir()
            if path.is_dir()
        ]

        assert len(simulation_dirs) == 1, (
            f"Expected exactly one simulation execution, "
            f"found {len(simulation_dirs)}"
        )

    asyncio.run(run())


def test_concurrent_approvals_in_separate_sessions_are_independent(
    tmp_path: Path,
):
    """Approvals in different sessions must be allowed to run concurrently."""

    async def run():
        agent = _pending_plan_agent(tmp_path)
        other_session = agent.create_session()

        first = await agent.arun("Smooth lens, Model_I, 2 images.")
        second = await agent.arun(
            "Smooth lens, Model_I, 2 images.",
            session_id=other_session,
        )

        assert isinstance(first.output, DeferredToolRequests)
        assert isinstance(second.output, DeferredToolRequests)

        real_run = agent._agent.run
        entered = 0
        both_entered = asyncio.Event()

        async def wait_for_both(*args, **kwargs):
            nonlocal entered
            entered += 1

            if entered == 2:
                both_entered.set()

            await asyncio.wait_for(both_entered.wait(), timeout=5)
            return await real_run(*args, **kwargs)

        agent._agent.run = wait_for_both

        results = await asyncio.gather(
            agent.approve(),
            agent.approve(session_id=other_session),
        )

        assert all(isinstance(result.output, SimReport) for result in results)

        simulation_dirs = [
            path for path in tmp_path.iterdir()
            if path.is_dir()
        ]
        assert len(simulation_dirs) == 2

    asyncio.run(run())


@pytest.mark.parametrize(
    ("first_action", "second_action", "expected_runs"),
    [
        ("approve", "reject", 1),
        ("reject", "approve", 0),
    ],
)
def test_concurrent_approval_and_rejection_are_serialized(
    tmp_path: Path,
    first_action: str,
    second_action: str,
    expected_runs: int,
):
    """Only one decision may resume a pending plan at a time."""

    async def run():
        case_root = tmp_path / first_action
        case_root.mkdir()

        agent = _pending_plan_agent(case_root)
        turn = await agent.arun("Smooth lens, Model_I, 2 images.")
        assert isinstance(turn.output, DeferredToolRequests)

        real_run = agent._agent.run

        async def yield_before_resume(*args, **kwargs):
            await asyncio.sleep(0)
            return await real_run(*args, **kwargs)

        agent._agent.run = yield_before_resume

        results = await asyncio.gather(
            getattr(agent, first_action)(),
            getattr(agent, second_action)(),
            return_exceptions=True,
        )

        assert not isinstance(results[0], BaseException), repr(results[0])
        assert isinstance(results[1], RuntimeError)
        assert "decision for this session is already in progress" in str(results[1])

        simulation_dirs = [
            path for path in case_root.iterdir()
            if path.is_dir()
        ]
        assert len(simulation_dirs) == expected_runs

    asyncio.run(run())


def _propose_image_count(num_images: int) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart("run_simulation", {"config": {
        "substructure_type": "no_sub",
        "model_config_name": "Model_I",
        "num_images": num_images,
    }})])


def _stream_image_count(num_images: int) -> dict[int, DeltaToolCall]:
    return {
        0: DeltaToolCall(
            name="run_simulation",
            json_args=json.dumps({"config": {
                "substructure_type": "no_sub",
                "model_config_name": "Model_I",
                "num_images": num_images,
            }}),
            tool_call_id=f"stream-call-{num_images}",
        )
    }


def test_concurrent_arun_requests_in_same_session_do_not_overwrite_pending_plan(
    tmp_path: Path,
):
    async def run():
        first_entered, release_first = asyncio.Event(), asyncio.Event()
        model_calls = 0

        async def respond(messages, info):
            nonlocal model_calls
            model_calls += 1
            if model_calls == 1:
                first_entered.set()
                await asyncio.wait_for(release_first.wait(), timeout=5)
                return _propose_image_count(2)
            return _propose_image_count(3)

        agent = _agent(tmp_path, model=FunctionModel(respond))
        session_id = agent.create_session()
        first = asyncio.create_task(
            agent.arun("Request two images.", session_id=session_id)
        )
        second = None

        try:
            await asyncio.wait_for(first_entered.wait(), timeout=5)
            second = asyncio.create_task(
                agent.arun("Request three images.", session_id=session_id)
            )
            with pytest.raises(
                RuntimeError,
                match="request for this session is already in progress",
            ):
                await asyncio.wait_for(second, timeout=5)
        finally:
            release_first.set()
            tasks = [first] + ([second] if second is not None else [])
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=5,
            )

        first_result = results[0]
        assert not isinstance(first_result, BaseException)
        assert isinstance(first_result.output, DeferredToolRequests)
        assert isinstance(results[1], RuntimeError)
        assert model_calls == 1
        assert agent._pending[session_id].requests is first_result.output
        pending_plan = extract_plan(agent._pending[session_id].requests)
        assert pending_plan is not None
        assert pending_plan.num_images == 2

    asyncio.run(run())


def test_concurrent_arun_requests_in_separate_sessions_remain_independent(
    tmp_path: Path,
):
    async def run():
        both_entered, release = asyncio.Event(), asyncio.Event()
        model_calls = 0

        async def respond(messages, info):
            nonlocal model_calls
            model_calls += 1
            call_number = model_calls
            if model_calls == 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=5)
            await asyncio.wait_for(release.wait(), timeout=5)
            return _propose_image_count(1 + call_number)

        agent = _agent(tmp_path, model=FunctionModel(respond))
        first_session, second_session = agent.create_session(), agent.create_session()
        first = asyncio.create_task(
            agent.arun("Request for the first session.", session_id=first_session)
        )
        second = asyncio.create_task(
            agent.arun("Request for the second session.", session_id=second_session)
        )

        try:
            await asyncio.wait_for(both_entered.wait(), timeout=5)
            assert model_calls == 2
        finally:
            both_entered.set()
            release.set()
            results = await asyncio.wait_for(
                asyncio.gather(first, second, return_exceptions=True),
                timeout=5,
            )

        first_result, second_result = results
        assert isinstance(first_result.output, DeferredToolRequests)
        assert isinstance(second_result.output, DeferredToolRequests)
        assert agent._pending[first_session].requests is first_result.output
        assert agent._pending[second_session].requests is second_result.output
        first_plan = extract_plan(agent._pending[first_session].requests)
        second_plan = extract_plan(agent._pending[second_session].requests)
        assert first_plan is not None and second_plan is not None
        assert {first_plan.num_images, second_plan.num_images} == {2, 3}

    asyncio.run(run())


def test_arun_in_progress_state_is_released_after_model_failure(
    tmp_path: Path,
):
    async def run():
        agent = _pending_plan_agent(tmp_path)
        session_id = agent.create_session()
        _fail_first_run(agent)

        with pytest.raises(ConnectionError, match="simulated network error"):
            await agent.arun("Request two images.", session_id=session_id)
        assert session_id not in agent._in_progress

        result = await agent.arun("Retry the request.", session_id=session_id)
        assert isinstance(result.output, DeferredToolRequests)
        pending_plan = extract_plan(agent._pending[session_id].requests)
        assert pending_plan is not None and pending_plan.num_images == 2

    asyncio.run(run())


def test_arun_in_progress_state_is_released_after_cancellation(
    tmp_path: Path,
):
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        model_calls = 0

        async def respond(messages, info):
            nonlocal model_calls
            model_calls += 1
            if model_calls == 1:
                entered.set()
                await release.wait()
            return _propose_image_count(2)

        agent = _agent(tmp_path, model=FunctionModel(respond))
        session_id = agent.create_session()
        request = asyncio.create_task(
            agent.arun("Request two images.", session_id=session_id)
        )

        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(request, timeout=5)
        finally:
            release.set()
            if not request.done():
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)

        assert session_id not in agent._in_progress
        result = await agent.arun("Retry after cancellation.", session_id=session_id)
        assert isinstance(result.output, DeferredToolRequests)
        assert model_calls == 2

    asyncio.run(run())


def test_approve_during_arun_does_not_release_in_progress_request(
    tmp_path: Path,
):
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        model_calls = 0

        async def respond(messages, info):
            nonlocal model_calls
            model_calls += 1
            call_number = model_calls
            entered.set()
            if call_number == 1:
                await release.wait()
            return _propose_image_count(call_number + 1)

        agent = _agent(tmp_path, model=FunctionModel(respond))
        session_id = agent.create_session()
        first = asyncio.create_task(
            agent.arun("Request two images.", session_id=session_id)
        )
        second = None

        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            with pytest.raises(RuntimeError) as approval_error:
                await agent.approve(session_id=session_id)

            second = asyncio.create_task(
                agent.arun("Request three images.", session_id=session_id)
            )
            with pytest.raises(
                RuntimeError,
                match="request for this session is already in progress",
            ):
                await asyncio.wait_for(second, timeout=5)
            assert model_calls == 1
        finally:
            release.set()
            tasks = [first] + ([second] if second is not None else [])
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=5,
            )

        assert "request for this session is already in progress" in str(
            approval_error.value
        )
        assert not isinstance(results[0], BaseException)
        assert isinstance(results[0].output, DeferredToolRequests)
        assert isinstance(results[1], RuntimeError)
        assert model_calls == 1
        agent.clear_session(session_id)
        assert session_id not in agent._pending
        assert agent._session_store.get_history(session_id) == []

    asyncio.run(run())


def test_simultaneous_arun_requests_only_allow_one_model_call(
    tmp_path: Path,
):
    async def run():
        first_entered, release_first = asyncio.Event(), asyncio.Event()
        model_calls = 0

        async def respond(messages, info):
            nonlocal model_calls
            model_calls += 1
            call_number = model_calls
            if call_number == 1:
                first_entered.set()
                await release_first.wait()
            return _propose_image_count(call_number + 1)

        agent = _agent(tmp_path, model=FunctionModel(respond))
        session_id = agent.create_session()
        first = asyncio.create_task(
            agent.arun("Request two images.", session_id=session_id)
        )
        second = asyncio.create_task(
            agent.arun("Request three images.", session_id=session_id)
        )
        both = asyncio.gather(first, second, return_exceptions=True)

        try:
            await asyncio.wait_for(first_entered.wait(), timeout=5)
            second_result, = await asyncio.wait_for(
                asyncio.gather(second, return_exceptions=True),
                timeout=5,
            )
            assert isinstance(second_result, RuntimeError)
            assert "request for this session is already in progress" in str(
                second_result
            )
            assert model_calls == 1
        finally:
            release_first.set()
            results = await asyncio.wait_for(both, timeout=5)

        first_result, second_result = results
        assert not isinstance(first_result, BaseException)
        assert isinstance(first_result.output, DeferredToolRequests)
        assert isinstance(second_result, RuntimeError)
        assert model_calls == 1
        pending_plan = extract_plan(agent._pending[session_id].requests)
        assert pending_plan is not None and pending_plan.num_images == 2
        agent.clear_session(session_id)
        assert session_id not in agent._pending
        assert agent._session_store.get_history(session_id) == []

    asyncio.run(run())


def test_concurrent_arun_stream_requests_in_same_session_are_serialized(
    tmp_path: Path,
):
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        model_calls = 0

        async def stream_response(messages, info):
            nonlocal model_calls
            model_calls += 1
            call_number = model_calls
            if call_number == 1:
                entered.set()
                await release.wait()
            yield _stream_image_count(call_number + 1)

        agent = _agent(
            tmp_path,
            model=FunctionModel(stream_function=stream_response),
        )
        session_id = agent.create_session()
        first = asyncio.create_task(
            agent.arun_stream("Request two images.", session_id=session_id)
        )
        second = None

        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            second = asyncio.create_task(
                agent.arun_stream("Request three images.", session_id=session_id)
            )
            with pytest.raises(
                RuntimeError,
                match="request for this session is already in progress",
            ):
                await asyncio.wait_for(second, timeout=5)
            assert model_calls == 1
        finally:
            release.set()
            tasks = [first] + ([second] if second is not None else [])
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=5,
            )

        assert not isinstance(results[0], BaseException)
        assert isinstance(results[0].output, DeferredToolRequests)
        assert isinstance(results[1], RuntimeError)
        assert model_calls == 1
        agent.clear_session(session_id)
        assert session_id not in agent._pending
        assert agent._session_store.get_history(session_id) == []

    asyncio.run(run())


def test_arun_stream_releases_in_progress_state_after_model_failure(
    tmp_path: Path,
):
    async def run():
        entered = asyncio.Event()
        stream_calls = 0

        async def fail_stream(messages, info):
            nonlocal stream_calls
            stream_calls += 1
            entered.set()
            raise ConnectionError("simulated stream failure")
            yield _stream_image_count(2)

        agent = _agent(
            tmp_path,
            model=FunctionModel(
                function=lambda messages, info: _propose_image_count(2),
                stream_function=fail_stream,
            ),
        )
        session_id = agent.create_session()

        with pytest.raises(ConnectionError, match="simulated stream failure"):
            await agent.arun_stream("Request two images.", session_id=session_id)

        assert entered.is_set()
        assert stream_calls == 1

        result = await agent.arun("Retry after streaming failure.", session_id=session_id)
        assert isinstance(result.output, DeferredToolRequests)
        assert session_id in agent._pending

    asyncio.run(run())


def test_clear_session_refused_during_arun(tmp_path: Path):
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        model_calls = 0

        async def respond(messages, info):
            nonlocal model_calls
            model_calls += 1
            entered.set()
            await release.wait()
            return _propose_image_count(2)

        agent = _agent(tmp_path, model=FunctionModel(respond))
        session_id = agent.create_session()
        first = asyncio.create_task(
            agent.arun("Request two images.", session_id=session_id)
        )
        second = None

        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            with pytest.raises(
                RuntimeError,
                match="Cannot clear a session while a request or decision is in progress",
            ):
                agent.clear_session(session_id)

            second = asyncio.create_task(
                agent.arun("Request three images.", session_id=session_id)
            )
            with pytest.raises(
                RuntimeError,
                match="request for this session is already in progress",
            ):
                await asyncio.wait_for(second, timeout=5)
            assert model_calls == 1
        finally:
            release.set()
            tasks = [first] + ([second] if second is not None else [])
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=5,
            )

        assert not isinstance(results[0], BaseException)
        assert isinstance(results[0].output, DeferredToolRequests)
        assert isinstance(results[1], RuntimeError)

        agent.clear_session(session_id)
        assert session_id not in agent._pending
        assert agent._session_store.get_history(session_id) == []

    asyncio.run(run())


# --- Opt-in DatasetPlan tool and approval checkpoint (#423, milestone 3) ---- #


def _dataset_plan_payload(
    *,
    no_sub: int = 105,
    cdm: int = 5,
    vortex: int = 5,
    model_config_name: str = "Model_II",
    seed: int | None = 11,
) -> dict:
    return {
        "classes": [
            {"substructure_type": "no_sub", "num_images": no_sub},
            {"substructure_type": "cdm", "num_images": cdm},
            {"substructure_type": "vortex", "num_images": vortex},
        ],
        "model_config_name": model_config_name,
        "axion_mass": 1e-23,
        "z_source": 1.5,
        "max_chunk_size": 100,
        "seed": seed,
    }


def _dataset_returns(messages) -> list:
    return [
        p
        for m in messages
        for p in m.parts
        if getattr(p, "part_kind", "") == "tool-return"
        and getattr(p, "tool_name", "") == "run_dataset_plan"
    ]


def _make_dataset_plan_model(plan_payload: dict | None = None) -> FunctionModel:
    payload = plan_payload or _dataset_plan_payload()

    def respond(messages, info):
        if _dataset_returns(messages):
            return _report(info)
        return ModelResponse(parts=[ToolCallPart("run_dataset_plan", {"plan": payload})])

    return FunctionModel(respond)


def test_dataset_plan_tool_and_prompt_are_opt_in_only(tmp_path: Path):
    default_agent = _agent(tmp_path)
    assert list(default_agent._agent._function_toolset.tools.keys()) == ["run_simulation"]
    assert default_agent.config.custom_system_prompt == SIM_SYSTEM_PROMPT

    opted_in = _agent(tmp_path, enable_dataset_plan=True)
    assert sorted(opted_in._agent._function_toolset.tools.keys()) == [
        "run_dataset_plan",
        "run_simulation",
    ]
    assert DATASET_PLAN_PROMPT_ADDENDUM in (opted_in.config.custom_system_prompt or "")


def test_dataset_plan_approval_checkpoint_estimates_and_executes_chunks(tmp_path: Path):
    async def run():
        agent = _agent(
            tmp_path,
            model=_make_dataset_plan_model(),
            enable_dataset_plan=True,
        )
        turn = await agent.arun("Build a seeded Model_II dataset with 105 no_sub, 5 cdm, 5 vortex.")
        assert isinstance(turn.output, DeferredToolRequests)
        assert agent.last_dataset_manifest is None
        assert list(tmp_path.iterdir()) == []  # nothing runs before approval

        # Regular extract_plan stays SimConfig-only; extract_dataset_plan recovers DatasetPlan.
        assert extract_plan(turn.output) is None
        plan = extract_dataset_plan(turn.output)
        assert isinstance(plan, DatasetPlan)

        box = agent.format_pending_plan()
        assert box is not None
        assert box == format_approval_plan(
            turn.output, backend_name="mock", output_root=str(tmp_path)
        )
        assert box == format_dataset_plan(
            plan, backend_name="mock", output_root=str(tmp_path)
        )
        assert "PROPOSED DATASET PLAN" in box
        assert "no_sub -> no_sub: 105 images (2 chunks (1 x 100 + 1 x 5))" in box
        assert "cdm -> cdm: 5 images (1 chunk (1 x 5))" in box
        assert "vortex -> axion: 5 images (1 chunk (1 x 5))" in box
        assert "Total images:   115 (4 chunks)" in box
        assert "Estimated disk:" in box
        assert "Estimated time:" in box
        assert "mock backend" in box

        # format_plan() also accepts DatasetPlan directly.
        assert "PROPOSED DATASET PLAN" in format_plan(plan)

        final = await agent.approve()
        assert isinstance(final.output, SimReport)
        assert agent.last_output is None
        manifest = agent.last_dataset_manifest
        assert manifest is not None
        assert manifest.total_generated == 115
        assert manifest.per_class_generated == {"no_sub": 105, "cdm": 5, "axion": 5}
        assert manifest.seed == 11
        assert len(manifest.chunks) == 4
        assert (Path(manifest.output_dir) / "manifest.json").is_file()
        assert (Path(manifest.output_dir) / "no_sub_00104.npy").is_file()
        assert (Path(manifest.output_dir) / "axion_00004.npy").is_file()
        assert load_manifest(manifest.output_dir) == manifest

        agent.reset()
        assert agent.last_dataset_manifest is None

    asyncio.run(run())


def test_dataset_plan_reject_writes_nothing(tmp_path: Path):
    async def run():
        agent = _agent(
            tmp_path,
            model=_make_dataset_plan_model(),
            enable_dataset_plan=True,
        )
        turn = await agent.arun("Generate a 3-class dataset.")
        assert isinstance(turn.output, DeferredToolRequests)

        final = await agent.reject("Dataset is larger than needed.")
        assert isinstance(final.output, SimReport)
        assert agent.last_dataset_manifest is None
        assert list(tmp_path.iterdir()) == []

    asyncio.run(run())


def test_dataset_plan_approve_runs_only_shown_call_when_multiple_proposed(tmp_path: Path):
    first_payload = _dataset_plan_payload(no_sub=3, cdm=2, vortex=2, seed=1)
    second_payload = _dataset_plan_payload(no_sub=4, cdm=4, vortex=4, seed=2)
    seen: list = []

    def two_dataset_plans(messages, info):
        if not _dataset_returns(messages):
            return ModelResponse(
                parts=[
                    ToolCallPart("run_dataset_plan", {"plan": first_payload}),
                    ToolCallPart("run_dataset_plan", {"plan": second_payload}),
                ]
            )
        return _report(info)

    async def run():
        agent = _agent(
            tmp_path,
            model=_recording(two_dataset_plans, seen),
            enable_dataset_plan=True,
        )
        turn = await agent.arun("Generate dataset.")
        assert isinstance(turn.output, DeferredToolRequests)
        assert len(turn.output.approvals) == 2
        assert extract_dataset_plan(turn.output).seed == 1

        final = await agent.approve()
        assert isinstance(final.output, SimReport)
        assert len(_sim_dirs(tmp_path)) == 1
        assert agent.last_dataset_manifest is not None
        assert agent.last_dataset_manifest.seed == 1
        assert agent.last_dataset_manifest.total_generated == 7

        returns = _dataset_returns(seen[-1])
        denied = [r for r in returns if isinstance(r.content, str)]
        assert len(returns) == 2 and len(denied) == 1
        assert "single run_dataset_plan call" in denied[0].content

    asyncio.run(run())


def test_dataset_plan_retry_reuses_completed_tool_call(tmp_path: Path):
    failure_state = {"raised": False}

    def fail_after_plan_once(messages, info):
        returns = _dataset_returns(messages)
        if not returns:
            return ModelResponse(
                parts=[ToolCallPart("run_dataset_plan", {"plan": _dataset_plan_payload(no_sub=2, cdm=2, vortex=2)})]
            )
        if not failure_state["raised"]:
            failure_state["raised"] = True
            raise RuntimeError("Transient LLM failure after dataset plan completed")
        return _report(info)

    async def run():
        agent = _agent(
            tmp_path,
            model=FunctionModel(fail_after_plan_once),
            enable_dataset_plan=True,
        )
        await agent.arun("Generate small 3-class dataset.")

        with pytest.raises(RuntimeError, match="Transient LLM failure"):
            await agent.approve()
        assert len(_sim_dirs(tmp_path)) == 1

        final = await agent.approve()
        assert isinstance(final.output, SimReport)
        assert len(_sim_dirs(tmp_path)) == 1
        assert agent.last_dataset_manifest is not None
        assert agent.last_dataset_manifest.total_generated == 6

    asyncio.run(run())


def test_opted_in_agent_keeps_single_run_simulation_working(tmp_path: Path):
    async def run():
        agent = _agent(tmp_path, enable_dataset_plan=True)
        r1 = await agent.arun("Generate images.")
        assert isinstance(r1.output, SimClarification)
        r2 = await agent.arun("CDM, Euclid, 4 images.")
        assert isinstance(r2.output, DeferredToolRequests)
        assert extract_plan(r2.output) is not None
        assert extract_dataset_plan(r2.output) is None
        box = agent.format_pending_plan()
        assert box is not None and "PROPOSED SIMULATION PLAN" in box

        final = await agent.approve()
        assert isinstance(final.output, SimReport)
        assert agent.last_output is not None and agent.last_output.num_generated == 4
        assert agent.last_dataset_manifest is None

    asyncio.run(run())


def test_estimate_dataset_plan_resources_scales_with_model_and_backend():
    plan_i = DatasetPlan.model_validate(
        _dataset_plan_payload(
            no_sub=600, cdm=600, vortex=600, model_config_name="Model_I"
        )
    )
    est_mock = estimate_dataset_plan_resources(plan_i, backend_name="mock")
    est_real = estimate_dataset_plan_resources(plan_i, backend_name="deeplense")

    assert est_mock.total_images == 1800
    assert est_mock.total_chunks == 18
    assert est_mock.image_shape == (150, 150)
    assert est_mock.estimated_disk_bytes == est_real.estimated_disk_bytes
    assert "MB" in est_mock.estimated_disk_human
    assert est_mock.estimated_time_seconds[1] < est_real.estimated_time_seconds[0]
    assert "deeplense backend approx." in est_real.estimated_time_human

    plan_ii = DatasetPlan.model_validate(
        _dataset_plan_payload(
            no_sub=10, cdm=10, vortex=10, model_config_name="Model_II"
        )
    )
    est_ii = estimate_dataset_plan_resources(plan_ii, backend_name="deeplense")
    assert est_ii.estimated_time_seconds == pytest.approx((3.0, 18.0))


def test_format_dataset_plan_shows_per_class_cosmology_override():
    plan = DatasetPlan.model_validate(
        {
            "classes": [
                {"substructure_type": "no_sub", "num_images": 2},
                {
                    "substructure_type": "cdm",
                    "num_images": 2,
                    "cosmology": {"H0": 61.5, "Om0": 0.27, "Ob0": 0.045},
                },
            ],
            "model_config_name": "Model_I",
        }
    )
    box = format_dataset_plan(plan, backend_name="mock")
    assert "Defaults:       halo_mass=1.00e+12 M_sun, z_halo=0.5, z_source=1.0, H0=70.0, Om0=0.3, Ob0=0.05" in box
    assert (
        "- cdm -> cdm: 2 images (1 chunk (1 x 2)) "
        "[cosmology=(H0=61.5, Om0=0.27, Ob0=0.045)]"
    ) in box



# The approval box notes a vortex axion_mass outside the DeepLenseSim range
# [1e-24, 1e-22] eV, read from ValidationRanges (#728). Nothing is rejected.


@pytest.mark.parametrize(
    ("axion_mass", "note"),
    [
        (
            1e-26,
            "  Note:          axion_mass=1e-26 eV is below the DeepLenseSim range "
            "[1e-24, 1e-22] eV: most of the vortex falls outside the image.\n",
        ),
        (
            1e-21,
            "  Note:          axion_mass=1e-21 eV is above the DeepLenseSim range "
            "[1e-24, 1e-22] eV: the vortex renders the same as at 1e-22 eV.\n",
        ),
        (1e-24, None),
        (1e-23, None),
        (1e-22, None),
    ],
)
def test_format_plan_notes_vortex_axion_mass_outside_range(axion_mass, note):
    cfg = SimConfig(substructure_type=SubstructureType.VORTEX, axion_mass=axion_mass)
    box = format_plan(cfg)
    substructure = (
        f"  Substructure:  Axion vortex (axion_mass={axion_mass} eV, "
        "vortex_mass=3.00e+10 M_sun)\n"
    )
    if note is None:
        assert "Note:" not in box
        assert substructure + "  Configuration:" in box
    else:
        assert substructure + note + "  Configuration:" in box


def test_format_dataset_plan_notes_out_of_range_vortex_axion_override():
    plan = DatasetPlan.model_validate(
        {
            "axion_mass": 1e-23,
            "classes": [
                {"substructure_type": "no_sub", "num_images": 2},
                {"substructure_type": "vortex", "num_images": 2},
                {
                    "substructure_type": "vortex",
                    "num_images": 2,
                    "axion_mass": 1e-26,
                    "class_name": "axion_light",
                },
            ],
        }
    )
    lines = format_dataset_plan(plan, backend_name="mock").splitlines()
    notes = [i for i, line in enumerate(lines) if "Note:" in line]
    assert len(notes) == 1
    assert lines[notes[0] - 1].startswith("    - vortex -> axion_light:")
    assert lines[notes[0]] == (
        "      Note: axion_mass=1e-26 eV is below the DeepLenseSim range "
        "[1e-24, 1e-22] eV: most of the vortex falls outside the image."
    )


def test_format_dataset_plan_without_vortex_has_no_axion_note():
    plan = DatasetPlan.model_validate(
        {
            "axion_mass": 1e-26,
            "classes": [{"substructure_type": "cdm", "num_images": 2}],
        }
    )
    assert "Note:" not in format_dataset_plan(plan, backend_name="mock")


# DeepLenseSim's vortex length is only valid for z_halo=0.5, so the approval box
# notes a vortex at any other z_halo (#1045). Nothing is rejected.


def _z_halo_note(z_halo):
    return (
        f"z_halo={z_halo}: DeepLenseSim's vortex length is only valid for "
        "z_halo=0.5 and is not rescaled, so the vortex has the wrong angular size."
    )


def _note_lines(box):
    return [line for line in box.splitlines() if "Note:" in line]


@pytest.mark.parametrize(
    ("z_halo", "notes"),
    [(0.2, [f"  Note:          {_z_halo_note(0.2)}"]), (0.5, [])],
)
def test_format_plan_notes_vortex_z_halo(z_halo, notes):
    cfg = SimConfig(
        substructure_type=SubstructureType.VORTEX, axion_mass=1e-23, z_halo=z_halo
    )
    assert _note_lines(format_plan(cfg)) == notes


def test_format_plan_shows_both_vortex_notes():
    cfg = SimConfig(
        substructure_type=SubstructureType.VORTEX, axion_mass=1e-26, z_halo=0.2
    )
    axion_note, z_halo_note = _note_lines(format_plan(cfg))
    assert axion_note.startswith("  Note:          axion_mass=1e-26 eV is below")
    assert z_halo_note == f"  Note:          {_z_halo_note(0.2)}"


@pytest.mark.parametrize("kind", ["no_sub", "cdm"])
def test_plan_without_vortex_has_no_z_halo_note(kind):
    cfg = SimConfig(substructure_type=kind, z_halo=0.2)
    plan = DatasetPlan.model_validate(
        {"z_halo": 0.2, "classes": [{"substructure_type": kind, "num_images": 2}]}
    )
    assert "Note:" not in format_plan(cfg)
    assert "Note:" not in format_dataset_plan(plan, backend_name="mock")


@pytest.mark.parametrize(
    ("plan_z_halo", "class_z_halo", "noted_class", "noted_z_halo"),
    [
        pytest.param(0.5, 0.2, "axion_near", 0.2, id="class-override"),
        pytest.param(0.2, 0.5, "axion", 0.2, id="plan-default"),
    ],
)
def test_format_dataset_plan_notes_effective_vortex_z_halo(
    plan_z_halo, class_z_halo, noted_class, noted_z_halo
):
    plan = DatasetPlan.model_validate(
        {
            "axion_mass": 1e-23,
            "z_halo": plan_z_halo,
            "classes": [
                {"substructure_type": "no_sub", "num_images": 2},
                {"substructure_type": "vortex", "num_images": 2},
                {
                    "substructure_type": "vortex",
                    "num_images": 2,
                    "z_halo": class_z_halo,
                    "class_name": "axion_near",
                },
            ],
        }
    )
    box = format_dataset_plan(plan, backend_name="mock")
    note = f"      Note: {_z_halo_note(noted_z_halo)}"
    assert _note_lines(box) == [note]
    lines = box.splitlines()
    assert lines[lines.index(note) - 1].startswith(f"    - vortex -> {noted_class}:")


def test_format_dataset_plan_shows_both_vortex_notes():
    plan = DatasetPlan.model_validate(
        {
            "axion_mass": 1e-26,
            "z_halo": 0.2,
            "classes": [{"substructure_type": "vortex", "num_images": 2}],
        }
    )
    axion_note, z_halo_note = _note_lines(format_dataset_plan(plan, backend_name="mock"))
    assert axion_note.startswith("      Note: axion_mass=1e-26 eV is below")
    assert z_halo_note == f"      Note: {_z_halo_note(0.2)}"


# The single-run plan box names the backend that will run it (#655).


class _NamedBackend(MockBackend):
    """A mock backend reporting another name, to check the box shows it as-is."""

    name = "custom-backend"


def _pending_box(tmp_path: Path, **arun_kwargs) -> str:
    async def run():
        agent = _agent(tmp_path)
        await agent.arun("Generate some lensing images for me.")
        await agent.arun("CDM substructure, Euclid model, 4 images.", **arun_kwargs)
        return agent.format_pending_plan()

    return asyncio.run(run())


def test_single_run_plan_says_when_backend_is_mock(tmp_path: Path):
    box = _pending_box(tmp_path)
    assert "PROPOSED SIMULATION PLAN" in box
    assert "  Backend:       mock (synthetic test images, not DeepLenseSim)\n" in box


def test_single_run_plan_shows_backend_of_the_pending_plan(tmp_path: Path):
    # The agent's own backend is the mock; this plan was proposed with other deps.
    deps = SimDeps(backend=_NamedBackend(), output_root=str(tmp_path), make_preview=False)
    box = _pending_box(tmp_path, deps=deps)
    assert "  Backend:       custom-backend\n" in box
    assert "mock" not in box


def test_format_plan_without_backend_is_unchanged():
    cfg = SimConfig(substructure_type=SubstructureType.CDM)
    box = format_plan(cfg)
    assert "Backend" not in box
    assert box.splitlines()[-2].startswith("  Cosmology:")


def test_breaking_arun_stream_events_on_result_allows_immediate_reject(tmp_path: Path):
    from pydantic_ai import AgentRunResultEvent

    async def run():
        def respond(messages, info):
            return _report(info)

        async def stream_respond(messages, info):
            yield _stream_image_count(2)

        agent = _agent(
            tmp_path,
            model=FunctionModel(respond, stream_function=stream_respond),
        )
        sid = agent.create_session()
        stream = agent._arun_stream_events("Propose a plan.", session_id=sid)
        try:
            async for event in stream:
                if isinstance(event, AgentRunResultEvent):
                    break

            assert sid not in agent._in_progress
            res = await agent.reject("No thanks.", session_id=sid)
            assert isinstance(res.output, SimReport)
        finally:
            await stream.aclose()

    asyncio.run(run())


def test_sim_system_prompt_documents_model_ii_iii_source_redshift_limit():
    assert "z_source <= 1.0" in SIM_SYSTEM_PROMPT
    assert "Model_II" in SIM_SYSTEM_PROMPT
    assert "Model_III" in SIM_SYSTEM_PROMPT


def test_sim_system_prompt_documents_z_source_and_om0_render_limits():
    assert "z_source > 4.0" in SIM_SYSTEM_PROMPT
    assert "Om0 > 1.0" in SIM_SYSTEM_PROMPT
