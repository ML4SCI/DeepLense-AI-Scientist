# agents/_data_simulation.py
"""DataSimulationAgent — agent #1 of the DLens pipeline (see docs/WORKFLOW_DESIGN.md).

Wraps DeepLenseSim (API-wrapping, not code-generation) to turn a natural-language
request into a validated simulation run, with two human-in-the-loop gates built on
the framework's patterns:

* **Clarification** — a typed output (``SimClarification`` in the output union);
  the agent asks rather than guessing an ambiguous request.
* **Plan approval** — the ``run_simulation`` tool is ``requires_approval=True``,
  so a call returns ``DeferredToolRequests`` and the run resumes only after the
  human approves/rejects (``DeferredToolResults``).

It subclasses :class:`dlens.agents.DLensConversationalAgent` (session memory) and
adds the deferred-tool resume cycle that the base class does not expose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import Field
from pydantic_ai import DeferredToolRequests, DeferredToolResults, ToolDenied
from pydantic_ai.messages import ModelMessage, ToolCallPart

from dlens.agents._base import BaseAgentConfig, DLensConversationalAgent, OutputSchema
from dlens.config import build_model_from_env
from dlens.prompts._simulation import SIM_SYSTEM_PROMPT
from dlens.schemas import SimConfig, SimOutput
from dlens.tools._sim_backends import SimBackend, get_backend
from dlens.tools._simulation import SimDeps, register_simulation_tool


class SimClarification(OutputSchema):
    """Emitted when the request is too ambiguous to simulate safely (HITL gate 1)."""

    question: str = Field(description="The clarifying question to ask the user.")
    options: list[str] = Field(
        default_factory=list, description="Optional suggested answers to present."
    )


class SimReport(OutputSchema):
    """The agent's final structured answer after a run (or after it was declined)."""

    message: str = Field(description="Human-readable summary of the outcome.")
    run_id: Optional[str] = Field(default=None, description="Run id, if a run completed.")
    num_generated: Optional[int] = Field(default=None, description="Images generated, if any.")
    output_dir: Optional[str] = Field(default=None, description="Output directory, if any.")


# ``arun()`` keyword arguments that also apply when approve()/reject() resumes a
# held plan. The rest (``message_history``, ``deferred_tool_results`` and so on)
# would clash with the stored history or are specific to the first call.
_RESUMABLE_KWARGS = ("usage_limits", "model_settings")

# Sent to the model for a run_simulation call that approve() did not run because
# the human was not shown it. The model can propose it again on its own.
_NOT_SHOWN_REASON = (
    "Not run: this simulation was not shown to the human and was not approved, "
    "so do not report it as executed. If it is still needed, propose it again "
    "as a single run_simulation call with the same parameters; the human will "
    "review it before it runs."
)


@dataclass
class _PendingPlan:
    """A proposed plan waiting for approve()/reject(), with what resuming it needs."""

    requests: DeferredToolRequests
    history: list[ModelMessage]
    deps: SimDeps
    run_kwargs: dict[str, Any]
    # Only the call approved for execution can produce a cached simulation.
    cache_key: str | None = None


class DataSimulationAgent(DLensConversationalAgent):
    """Conversational, human-in-the-loop wrapper around the simulation tool."""

    OUTPUT_TYPES = [SimClarification, SimReport, DeferredToolRequests]

    def __init__(
        self,
        *,
        model: Any | None = None,
        config: BaseAgentConfig | None = None,
        backend: SimBackend | None = None,
        output_root: str = "simulations",
        make_preview: bool = True,
        debug: bool = False,
        retries: int = 2,
    ) -> None:
        if config is None:
            config = BaseAgentConfig(
                name="DataSimulationAgent",
                description=(
                    "Translates natural-language requests into validated DeepLenseSim "
                    "runs, with clarification and plan-approval human-in-the-loop gates."
                ),
                custom_system_prompt=SIM_SYSTEM_PROMPT,
                # Local-first, env-configurable (defaults to Ollama qwen3:8b).
                model=model or build_model_from_env(),
                debug=debug,
            )
        elif model is not None:
            config = config.model_copy(update={"model": model})

        super().__init__(
            config=config,
            deps_type=SimDeps,
            output_type=self.OUTPUT_TYPES,
            register_tools=register_simulation_tool,
            retries=retries,
        )

        self._deps = SimDeps(
            backend=backend or get_backend("auto"),
            output_root=output_root,
            make_preview=make_preview,
        )
        # Per-session stash of the pending approval: the request, the full history
        # to resume from, and the deps and run options of the arun() that led to it.
        self._pending: dict[str, _PendingPlan] = {}
        # A session can have only one request or approval decision in flight.
        self._in_progress: dict[str, Literal["arun", "decision"]] = {}
        # The deps of the most recent approved run, which last_output reads.
        self._last_deps: SimDeps = self._deps
        # A default session so callers can use the agent without juggling ids.
        self._session: str = self.create_session()

    # -- HITL conversation API --------------------------------------------- #

    def _prepare_turn(
        self, session_id: str | None, deps: Any, kwargs: dict[str, Any]
    ) -> tuple[str, SimDeps, dict[str, Any]]:
        sid = session_id or self._session
        if sid in self._pending:
            raise RuntimeError(
                "A plan is awaiting approval for this session; call approve() or "
                "reject() before sending a new message."
            )
        operation = self._in_progress.get(sid)
        if operation == "arun":
            raise RuntimeError("A request for this session is already in progress.")
        if operation == "decision":
            raise RuntimeError("A decision for this session is already in progress.")
        run_deps = deps if deps is not None else self._deps
        run_kwargs = {k: kwargs[k] for k in _RESUMABLE_KWARGS if k in kwargs}
        self._in_progress[sid] = "arun"
        return sid, run_deps, run_kwargs

    async def arun(self, query: str, *, session_id: str | None = None, deps: Any = None, **kwargs) -> Any:
        """Send a user message. Returns the raw pydantic-ai result; inspect
        ``result.output`` (``SimClarification`` | ``SimReport`` | ``DeferredToolRequests``).

        ``deps`` (a ``SimDeps``) replaces the agent's own deps for this message and
        for the plan it proposes, so approve() runs the simulation with them. The
        ``usage_limits`` and ``model_settings`` keyword arguments carry over to
        approve()/reject() in the same way."""
        sid, run_deps, run_kwargs = self._prepare_turn(session_id, deps, kwargs)
        try:
            result = await super().arun(query, session_id=sid, deps=run_deps, **kwargs)
            self._hold_if_deferred(sid, result, run_deps, run_kwargs)
            return result
        finally:
            self._in_progress.pop(sid, None)

    async def _arun_stream_events(
        self, query: str, *, session_id: str | None = None, deps: Any = None, **kwargs
    ):
        sid, run_deps, run_kwargs = self._prepare_turn(session_id, deps, kwargs)
        try:
            async for event in super()._arun_stream_events(
                query, session_id=sid, deps=run_deps, **kwargs
            ):
                if hasattr(event, "result"):
                    self._hold_if_deferred(sid, event.result, run_deps, run_kwargs)
                yield event
        finally:
            self._in_progress.pop(sid, None)

    async def approve(self, *, session_id: str | None = None) -> Any:
        """Approve the pending plan and resume; the simulation runs.

        Only the plan :func:`extract_plan` shows runs. Any other run the model
        proposed in the same turn is denied, and the model can propose it again
        for its own approval."""
        return await self._resume(session_id or self._session, approved=True)

    async def reject(
        self,
        reason: str = "The human declined the proposed plan.",
        *,
        session_id: str | None = None,
    ) -> Any:
        """Reject the pending plan and resume; no simulation runs."""
        return await self._resume(session_id or self._session, approved=False, reason=reason)

    async def _resume(self, session_id: str, *, approved: bool, reason: str = "") -> Any:
        # Acquire the per-session guard before the first await.
        operation = self._in_progress.get(session_id)
        if operation == "arun":
            raise RuntimeError("A request for this session is already in progress.")
        if operation == "decision":
            raise RuntimeError(
                "A decision for this session is already in progress."
            )

        self._in_progress[session_id] = "decision"
        try:
            return await self._resume_pending(
                session_id, approved=approved, reason=reason
            )
        finally:
            self._in_progress.pop(session_id, None)

    async def _resume_pending(
        self, session_id: str, *, approved: bool, reason: str = ""
    ) -> Any:
        if session_id not in self._pending:
            raise RuntimeError(
                "No plan is awaiting approval for this session; call arun() first."
            )
        # Peek, don't pop: if the run below raises (e.g. network error), the plan
        # stays pending so approve()/reject() can be retried.
        pending = self._pending[session_id]
        # Approve only the call extract_plan() shows. A model can propose several
        # runs in one turn (parallel tool calls); approving them all would run
        # plans the human never saw.
        shown = _plan_call(pending.requests)
        results = DeferredToolResults()
        for call in pending.requests.approvals:
            # Reuse a successfully completed tool call after a failed resume.
            if call.tool_call_id in pending.deps.completed_tool_calls:
                results.calls[call.tool_call_id] = (
                    pending.deps.completed_tool_calls[call.tool_call_id]
                )
            elif not approved:
                results.approvals[call.tool_call_id] = ToolDenied(reason)
            elif shown is not None and call.tool_call_id == shown.tool_call_id:
                results.approvals[call.tool_call_id] = True
                pending.cache_key = call.tool_call_id
            else:
                results.approvals[call.tool_call_id] = ToolDenied(_NOT_SHOWN_REASON)
        # Resume with the deps and options of the arun() that proposed the plan,
        # not the agent's own: the simulation runs here, not in arun() (#147).
        try:
            result = await self._agent.run(
                message_history=pending.history,
                deferred_tool_results=results,
                deps=pending.deps,
                **pending.run_kwargs,
            )
        finally:
            # A failure before the tool ran leaves no result to protect.
            if pending.cache_key not in pending.deps.completed_tool_calls:
                pending.cache_key = None

        # Clear cached results only after a successful resume.
        for call in pending.requests.approvals:
            pending.deps.completed_tool_calls.pop(call.tool_call_id, None)

        # The run succeeded, so this plan is answered. Drop it before
        # _hold_if_deferred, which may stash a new plan for this session.
        self._pending.pop(session_id, None)
        if approved:
            self._last_deps = pending.deps
        self._session_store.add_messages(session_id, result.new_messages())
        # The resumed run can propose another plan (a revision after a
        # rejection, or the next run after an approval). It needs approval
        # like the first one; without this, approve() found nothing pending
        # and the unanswered call blocked every later arun() (#118).
        # A revised plan keeps the same deps and options.
        self._hold_if_deferred(session_id, result, pending.deps, pending.run_kwargs)
        return result

    def _hold_if_deferred(
        self, session_id: str, result: Any, deps: SimDeps, run_kwargs: dict[str, Any]
    ) -> None:
        """Keep a proposed plan pending until approve() or reject() answers it."""
        if isinstance(result.output, DeferredToolRequests):
            self._pending[session_id] = _PendingPlan(
                result.output, result.all_messages(), deps, run_kwargs
            )

    def clear_session(self, session_id: str) -> None:
        """Discard this session's history and pending plan, keeping the last output."""
        if session_id in self._in_progress:
            raise RuntimeError(
                "Cannot clear a session while a request or decision is in progress."
            )

        super().clear_session(session_id)
        pending = self._pending.pop(session_id, None)
        if pending is not None:
            # Different deps can share the same cache and models can reuse call IDs.
            cache = pending.deps.completed_tool_calls
            protected = {
                other.cache_key
                for other in self._pending.values()
                if other.deps.completed_tool_calls is cache
            }
            for call in pending.requests.approvals:
                if call.tool_call_id not in protected:
                    cache.pop(call.tool_call_id, None)

    def reset(self) -> None:
        """Clear the default session, pending plan, and last output (handy in tests)."""
        self.clear_session(self._session)
        self._deps.last_output = None
        self._last_deps = self._deps
        self._session = self.create_session()

    @property
    def last_output(self) -> SimOutput | None:
        """The most recent authoritative simulation output, if any.

        Read from the deps of the most recent approved run: the agent's own, or
        the ones passed to the arun() that proposed that plan.
        """
        return self._last_deps.last_output


# --------------------------------------------------------------------------- #
# Plan helpers (for rendering the approval checkpoint)
# --------------------------------------------------------------------------- #


def _plan_call(requests: DeferredToolRequests) -> ToolCallPart | None:
    """The call a pending approval is about: the first ``run_simulation`` call.

    :func:`extract_plan` shows this call and ``approve()`` runs only this call,
    so what the human approves is what they were shown.
    """
    return next((c for c in requests.approvals if c.tool_name == "run_simulation"), None)


def extract_plan(requests: DeferredToolRequests) -> SimConfig | None:
    """Recover and validate the proposed SimConfig from a pending approval request."""
    call = _plan_call(requests)
    if call is None:
        return None
    args = call.args
    if isinstance(args, str):
        import json

        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    payload = args.get("config", args) if isinstance(args, dict) else args
    try:
        return SimConfig.model_validate(payload)
    except Exception:
        return None


def format_plan(cfg: SimConfig) -> str:
    """Human-readable plan box for the approval checkpoint."""
    sub = {
        "no_sub": "No substructure (smooth lens)",
        "cdm": "CDM subhalos (cold dark matter)",
        "vortex": f"Axion vortex (axion_mass={cfg.axion_mass} eV, vortex_mass={cfg.vortex_mass:.2e} M_sun)",
    }[cfg.substructure_type.value]
    model = {
        "Model_I": "Model_I (150x150 px, Gaussian PSF)",
        "Model_II": "Model_II (64x64 px, Euclid instrument)",
        "Model_III": "Model_III (64x64 px, HST instrument)",
    }[cfg.model_config_name.value]
    bar = "=" * 52
    return (
        f"{bar}\n  PROPOSED SIMULATION PLAN (awaiting your approval)\n{bar}\n"
        f"  Substructure:  {sub}\n"
        f"  Configuration: {model}\n"
        f"  Num images:    {cfg.num_images}\n"
        f"  Halo mass:     {cfg.halo_mass:.2e} M_sun\n"
        f"  z_halo:        {cfg.z_halo}\n"
        f"  z_source:      {cfg.z_source}\n"
        f"  Cosmology:     H0={cfg.cosmology.H0}, Om0={cfg.cosmology.Om0}, Ob0={cfg.cosmology.Ob0}\n"
        f"{bar}"
    )
