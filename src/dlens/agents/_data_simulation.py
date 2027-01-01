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

import contextlib
from dataclasses import dataclass
from typing import Any, Optional

from pydantic import Field
from pydantic_ai import (
    AgentRunResultEvent,
    DeferredToolRequests,
    DeferredToolResults,
    ToolDenied,
)
from pydantic_ai.messages import ModelMessage, ToolCallPart

from dlens.agents._base import BaseAgentConfig, DLensConversationalAgent, OutputSchema
from dlens.config import build_model_from_env
from dlens.prompts._simulation import DATASET_PLAN_PROMPT_ADDENDUM, SIM_SYSTEM_PROMPT
from dlens.schemas import DatasetManifest, DatasetPlan, SimConfig, SimOutput
from dlens.tools._dataset_plan import estimate_dataset_plan_resources
from dlens.tools._param_validator import ValidationRanges
from dlens.tools._sim_backends import SimBackend, get_backend
from dlens.tools._simulation import SimDeps, own_tool_results, register_simulation_tool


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
_NOT_SHOWN_DATASET_REASON = (
    "Not run: this dataset plan was not shown to the human and was not approved, "
    "so do not report it as executed. If it is still needed, propose it again "
    "as a single run_dataset_plan call with the same parameters; the human will "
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
    # That call's result once it ran. A retry reuses it from here: the shared
    # cache is keyed by tool-call ID, and another session's call can reuse the ID.
    completed: dict[str, Any] | None = None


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
        enable_dataset_plan: bool = False,
    ) -> None:
        if config is None:
            system_prompt = (
                f"{SIM_SYSTEM_PROMPT}\n\n{DATASET_PLAN_PROMPT_ADDENDUM}"
                if enable_dataset_plan
                else SIM_SYSTEM_PROMPT
            )
            config = BaseAgentConfig(
                name="DataSimulationAgent",
                description=(
                    "Translates natural-language requests into validated DeepLenseSim "
                    "runs, with clarification and plan-approval human-in-the-loop gates."
                ),
                custom_system_prompt=system_prompt,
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
            register_tools=lambda agent: register_simulation_tool(
                agent, enable_dataset_plan=enable_dataset_plan
            ),
            retries=retries,
        )
        self._enable_dataset_plan = enable_dataset_plan

        self._deps = SimDeps(
            backend=backend or get_backend("auto"),
            output_root=output_root,
            make_preview=make_preview,
        )
        # Per-session stash of the pending approval: the request, the full history
        # to resume from, and the deps and run options of the arun() that led to it.
        self._pending: dict[str, _PendingPlan] = {}
        # The deps of the most recent approved run, which last_output reads.
        self._last_deps: SimDeps = self._deps
        # A default session so callers can use the agent without juggling ids.
        self._session: str = self.create_session()

    # -- HITL conversation API --------------------------------------------- #

    def _prepare_turn(
        self, session_id: str | None, deps: Any, kwargs: dict[str, Any]
    ) -> tuple[str, SimDeps, dict[str, Any], object]:
        sid = session_id or self._session
        if sid in self._pending:
            raise RuntimeError(
                "A plan is awaiting approval for this session; call approve() or "
                "reject() before sending a new message."
            )
        run_deps = deps if deps is not None else self._deps
        run_kwargs = {k: kwargs[k] for k in _RESUMABLE_KWARGS if k in kwargs}
        token = self._acquire_session_guard(sid, operation="arun")
        assert token is not None
        return sid, run_deps, run_kwargs, token

    async def arun(self, query: str, *, session_id: str | None = None, deps: Any = None, **kwargs) -> Any:
        """Send a user message. Returns the raw pydantic-ai result; inspect
        ``result.output`` (``SimClarification`` | ``SimReport`` | ``DeferredToolRequests``).

        ``deps`` (a ``SimDeps``) replaces the agent's own deps for this message and
        for the plan it proposes, so approve() runs the simulation with them. The
        ``usage_limits`` and ``model_settings`` keyword arguments carry over to
        approve()/reject() in the same way."""
        sid, run_deps, run_kwargs, token = self._prepare_turn(session_id, deps, kwargs)
        try:
            result = await self._arun_unguarded(
                query, session_id=sid, deps=run_deps, **kwargs
            )
            self._hold_if_deferred(sid, result, run_deps, run_kwargs)
            return result
        finally:
            self._release_session_guard(sid, token)

    async def _arun_stream_events(
        self, query: str, *, session_id: str | None = None, deps: Any = None, **kwargs
    ):
        sid, run_deps, run_kwargs, token = self._prepare_turn(session_id, deps, kwargs)
        try:
            async with contextlib.aclosing(
                self._stream_events_unguarded(
                    query, session_id=sid, deps=run_deps, **kwargs
                )
            ) as events:
                async for event in events:
                    if isinstance(event, AgentRunResultEvent):
                        self._hold_if_deferred(sid, event.result, run_deps, run_kwargs)
                        self._release_session_guard(sid, token)
                    yield event
        finally:
            self._release_session_guard(sid, token)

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
        token = self._acquire_session_guard(session_id, operation="decision")
        try:
            return await self._resume_pending(
                session_id, approved=approved, reason=reason
            )
        finally:
            self._release_session_guard(session_id, token)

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
            # Reuse this plan's completed tool call after a failed resume.
            if pending.completed is not None and call.tool_call_id == pending.cache_key:
                results.calls[call.tool_call_id] = pending.completed
            elif not approved:
                results.approvals[call.tool_call_id] = ToolDenied(reason)
            elif shown is not None and call.tool_call_id == shown.tool_call_id:
                results.approvals[call.tool_call_id] = True
                pending.cache_key = call.tool_call_id
            else:
                denied_msg = (
                    _NOT_SHOWN_DATASET_REASON
                    if call.tool_name == "run_dataset_plan"
                    else _NOT_SHOWN_REASON
                )
                results.approvals[call.tool_call_id] = ToolDenied(denied_msg)
        # Resume with the deps and options of the arun() that proposed the plan,
        # not the agent's own: the simulation runs here, not in arun() (#147).
        own_results: dict[str, dict[str, Any]] = {}
        token = own_tool_results.set(own_results)
        try:
            result = await self._agent.run(
                message_history=pending.history,
                deferred_tool_results=results,
                deps=pending.deps,
                **pending.run_kwargs,
            )
        finally:
            own_tool_results.reset(token)
            if pending.completed is None and pending.cache_key is not None:
                # Keep the result this resume's own tool call wrote. The shared
                # cache can't tell: another session's call can reuse the ID and
                # write it, even while this run waits on the model.
                pending.completed = own_results.get(pending.cache_key)
            # A failure before the tool ran leaves no result to protect.
            if pending.completed is None:
                pending.cache_key = None

        # Clear this plan's cached result only after a successful resume. Other
        # entries under its call IDs belong to other sessions' plans.
        cache = pending.deps.completed_tool_calls
        if pending.cache_key is not None and cache.get(pending.cache_key) is pending.completed:
            cache.pop(pending.cache_key)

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
        self._deps.last_dataset_manifest = None
        self._last_deps = self._deps
        self._session = self.create_session()

    @property
    def last_output(self) -> SimOutput | None:
        """The most recent authoritative simulation output, if any.

        Read from the deps of the most recent approved run: the agent's own, or
        the ones passed to the arun() that proposed that plan.
        """
        return self._last_deps.last_output

    @property
    def last_dataset_manifest(self) -> DatasetManifest | None:
        """The most recent authoritative dataset-plan manifest, if any."""
        return self._last_deps.last_dataset_manifest

    def format_pending_plan(self, session_id: str | None = None) -> str | None:
        """Format the session's awaiting plan (run or dataset plan), if any."""
        pending = self._pending.get(session_id or self._session)
        if pending is None:
            return None
        return format_approval_plan(
            pending.requests,
            backend_name=pending.deps.backend.name,
            output_root=pending.deps.output_root,
        )


# --------------------------------------------------------------------------- #
# Plan helpers (for rendering the approval checkpoint)
# --------------------------------------------------------------------------- #


def _plan_call(requests: DeferredToolRequests) -> ToolCallPart | None:
    """The call a pending approval is about: the first simulation or dataset-plan call.

    ``extract_plan`` / ``extract_dataset_plan`` show this call and ``approve()``
    runs only this call, so what the human approves is what they were shown.
    """
    return next(
        (
            c
            for c in requests.approvals
            if c.tool_name in ("run_simulation", "run_dataset_plan")
        ),
        None,
    )


def _decode_call_args(call: ToolCallPart) -> dict[str, Any] | None:
    args = call.args
    if isinstance(args, str):
        import json

        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    return args if isinstance(args, dict) else None


def extract_plan(requests: DeferredToolRequests) -> SimConfig | None:
    """Recover and validate the proposed SimConfig from a pending approval request."""
    call = _plan_call(requests)
    if call is None or call.tool_name != "run_simulation":
        return None
    args = _decode_call_args(call)
    payload = args.get("config", args) if args is not None else call.args
    try:
        return SimConfig.model_validate(payload)
    except Exception:
        return None


def extract_dataset_plan(requests: DeferredToolRequests) -> DatasetPlan | None:
    """Recover and validate a proposed DatasetPlan from a pending approval request."""
    call = _plan_call(requests)
    if call is None or call.tool_name != "run_dataset_plan":
        return None
    args = _decode_call_args(call)
    payload = args.get("plan", args) if args is not None else call.args
    try:
        return DatasetPlan.model_validate(payload)
    except Exception:
        return None


def _format_chunk_breakdown(num_images: int, max_chunk_size: int) -> str:
    n_full, rem = divmod(num_images, max_chunk_size)
    parts: list[str] = []
    if n_full:
        parts.append(f"{n_full} x {max_chunk_size}")
    if rem:
        parts.append(f"1 x {rem}")
    n_chunks = n_full + (1 if rem else 0)
    unit = "chunk" if n_chunks == 1 else "chunks"
    return f"{n_chunks} {unit} ({' + '.join(parts)})"


def _axion_mass_note(axion_mass: float) -> str | None:
    """Say when a vortex axion_mass is outside the DeepLenseSim range (#728).

    Returns ``None`` inside the range, bounds included. Nothing is rejected.
    """
    r = ValidationRanges()
    lo, hi = r.axion_mass_min, r.axion_mass_max
    if axion_mass < lo:
        return (
            f"axion_mass={axion_mass:g} eV is below the DeepLenseSim range "
            f"[{lo:g}, {hi:g}] eV: most of the vortex falls outside the image."
        )
    if axion_mass > hi:
        return (
            f"axion_mass={axion_mass:g} eV is above the DeepLenseSim range "
            f"[{lo:g}, {hi:g}] eV: the vortex renders the same as at {hi:g} eV."
        )
    return None


def _vortex_z_halo_note(z_halo: float) -> str | None:
    """Say when DeepLenseSim's vortex length does not fit ``z_halo`` (#1045).

    Its formula is only valid at 0.5. Returns ``None`` there. Nothing is rejected.
    """
    if z_halo == 0.5:
        return None
    return (
        f"z_halo={z_halo}: DeepLenseSim's vortex length is only valid for "
        "z_halo=0.5 and is not rescaled, so the vortex has the wrong angular size."
    )


def _axion_mass_range_notes(axion_mass_range: tuple[float, float]) -> list[str]:
    """Say when either end of ``axion_mass_range`` leaves the DeepLenseSim range (#728, #1109)."""
    r = ValidationRanges()
    lo, hi = axion_mass_range
    span = f"[{r.axion_mass_min:g}, {r.axion_mass_max:g}] eV"
    notes: list[str] = []
    if lo < r.axion_mass_min:
        notes.append(
            f"axion_mass_range starts at {lo:g} eV, below the DeepLenseSim range {span}: "
            f"images with a mass below {r.axion_mass_min:g} eV have most of the vortex "
            "outside the image."
        )
    if hi > r.axion_mass_max:
        notes.append(
            f"axion_mass_range ends at {hi:g} eV, above the DeepLenseSim range {span}: "
            f"images with a mass above {r.axion_mass_max:g} eV render the same as at "
            f"{r.axion_mass_max:g} eV."
        )
    return notes


def _vortex_notes(
    axion_mass: float | None,
    axion_mass_range: tuple[float, float] | None,
    z_halo: float,
) -> list[str]:
    """The approval-box notes for a vortex with a fixed mass or a mass range."""
    if axion_mass is not None:
        notes = [_axion_mass_note(axion_mass)]
    elif axion_mass_range is not None:
        notes = list(_axion_mass_range_notes(axion_mass_range))
    else:
        return []
    notes.append(_vortex_z_halo_note(z_halo))
    return [note for note in notes if note is not None]


def _axion_mass_range_label(axion_mass_range: tuple[float, float]) -> str:
    lo, hi = axion_mass_range
    return f"axion_mass=log-uniform [{lo:g}, {hi:g}] eV per image"


def format_dataset_plan(
    plan: DatasetPlan,
    *,
    backend_name: str = "auto",
    output_root: str | None = None,
) -> str:
    """Human-readable multi-class dataset plan box for the approval checkpoint."""
    est = estimate_dataset_plan_resources(plan, backend_name=backend_name)
    model_labels = {
        "Model_I": "Model_I (150x150 px, Gaussian PSF)",
        "Model_II": "Model_II (64x64 px, Euclid instrument)",
        "Model_III": "Model_III (64x64 px, HST instrument)",
    }
    lines = [
        "=" * 64,
        "  PROPOSED DATASET PLAN (awaiting your approval)",
        "=" * 64,
        f"  Configuration:  {model_labels[plan.model_config_name.value]}",
        f"  Backend:        {backend_name}",
    ]
    if output_root is not None:
        lines.append(f"  Output root:    {output_root}")
    lines.extend(
        [
            f"  Seed:           {plan.seed if plan.seed is not None else 'unseeded'}",
            f"  Max chunk size: {plan.max_chunk_size}",
            (
                f"  Defaults:       halo_mass={plan.halo_mass:.2e} M_sun, "
                f"z_halo={plan.z_halo}, z_source={plan.z_source}, "
                f"H0={plan.cosmology.H0}, Om0={plan.cosmology.Om0}, Ob0={plan.cosmology.Ob0}"
            ),
            "  Classes:",
        ]
    )
    for spec in plan.classes:
        disk_name = plan.disk_name_for(spec)
        breakdown = _format_chunk_breakdown(spec.num_images, plan.max_chunk_size)
        extras: list[str] = []
        eff_axion, eff_range = plan.resolve_axion_mass(spec)
        is_vortex = spec.substructure_type.value == "vortex"
        if is_vortex and (eff_axion is not None or eff_range is not None):
            eff_vortex = plan.vortex_mass if spec.vortex_mass is None else spec.vortex_mass
            mass_label = (
                f"axion_mass={eff_axion:g} eV"
                if eff_axion is not None
                else _axion_mass_range_label(eff_range)
            )
            extras.append(f"{mass_label}, vortex_mass={eff_vortex:.2e}")
        if spec.halo_mass is not None:
            extras.append(f"halo_mass={spec.halo_mass:.2e}")
        if spec.z_halo is not None or spec.z_source is not None:
            zh = plan.z_halo if spec.z_halo is None else spec.z_halo
            zs = plan.z_source if spec.z_source is None else spec.z_source
            extras.append(f"z=({zh}->{zs})")
        if spec.cosmology is not None:
            c = spec.cosmology
            extras.append(f"cosmology=(H0={c.H0}, Om0={c.Om0}, Ob0={c.Ob0})")
        extra_str = f" [{'; '.join(extras)}]" if extras else ""
        lines.append(
            f"    - {spec.substructure_type.value} -> {disk_name}: "
            f"{spec.num_images} images ({breakdown}){extra_str}"
        )
        if is_vortex:
            eff_z_halo = plan.z_halo if spec.z_halo is None else spec.z_halo
            for note in _vortex_notes(eff_axion, eff_range, eff_z_halo):
                lines.append(f"      Note: {note}")
    lines.extend(
        [
            f"  Total images:   {est.total_images:,} ({est.total_chunks} chunks)",
            f"  Estimated disk: {est.estimated_disk_human}",
            f"  Estimated time: {est.estimated_time_human}",
            "=" * 64,
        ]
    )
    return "\n".join(lines)


def format_approval_plan(
    requests: DeferredToolRequests,
    *,
    backend_name: str = "auto",
    output_root: str | None = None,
) -> str | None:
    """Format whichever approval-gated plan (``SimConfig`` or ``DatasetPlan``) is first."""
    cfg = extract_plan(requests)
    if cfg is not None:
        return format_plan(cfg, backend=backend_name)
    dataset_plan = extract_dataset_plan(requests)
    if dataset_plan is not None:
        return format_dataset_plan(
            dataset_plan, backend_name=backend_name, output_root=output_root
        )
    return None


def format_plan(cfg: SimConfig | DatasetPlan, *, backend: str | None = None) -> str:
    """Human-readable plan box for the approval checkpoint.

    ``backend`` is the name of the backend that will run the plan. When it is
    given, the box shows it, and says so plainly when the images will be
    synthetic mock images. When it is ``None``, no backend line is shown.
    """
    if isinstance(cfg, DatasetPlan):
        return format_dataset_plan(cfg)
    mass_label = (
        _axion_mass_range_label(cfg.axion_mass_range)
        if cfg.axion_mass_range is not None
        else f"axion_mass={cfg.axion_mass} eV"
    )
    sub = {
        "no_sub": "No substructure (smooth lens)",
        "cdm": "CDM subhalos (cold dark matter)",
        "vortex": f"Axion vortex ({mass_label}, vortex_mass={cfg.vortex_mass:.2e} M_sun)",
    }[cfg.substructure_type.value]
    model = {
        "Model_I": "Model_I (150x150 px, Gaussian PSF)",
        "Model_II": "Model_II (64x64 px, Euclid instrument)",
        "Model_III": "Model_III (64x64 px, HST instrument)",
    }[cfg.model_config_name.value]
    note_lines = ""
    if cfg.substructure_type.value == "vortex":
        for note in _vortex_notes(cfg.axion_mass, cfg.axion_mass_range, cfg.z_halo):
            note_lines += f"  Note:          {note}\n"
    backend_line = ""
    if backend is not None:
        shown = "mock (synthetic test images, not DeepLenseSim)" if backend == "mock" else backend
        backend_line = f"  Backend:       {shown}\n"
    bar = "=" * 52
    return (
        f"{bar}\n  PROPOSED SIMULATION PLAN (awaiting your approval)\n{bar}\n"
        f"  Substructure:  {sub}\n"
        f"{note_lines}"
        f"  Configuration: {model}\n"
        f"  Num images:    {cfg.num_images}\n"
        f"  Halo mass:     {cfg.halo_mass:.2e} M_sun\n"
        f"  z_halo:        {cfg.z_halo}\n"
        f"  z_source:      {cfg.z_source}\n"
        f"  Cosmology:     H0={cfg.cosmology.H0}, Om0={cfg.cosmology.Om0}, Ob0={cfg.cosmology.Ob0}\n"
        f"{backend_line}"
        f"{bar}"
    )
