# schemas/_experiment.py
"""Experiment-state contract threaded through the pipeline.

``ExperimentRun`` accumulates the typed output of every stage (simulation, model
design, train, infer, analysis) plus the planner's decision; ``ExperimentState``
holds the hypothesis and the run history. This is the data model the Experiment
Planner will consume — only the *types* live here; no planning logic.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from dlens.schemas._downstream import AnalysisResult, InferResult, TrainResult
from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig
from dlens.schemas._simulation import SimConfig, SimOutput


class PlannerAction(str, Enum):
    """Where the planner routes control next (loop targets per WORKFLOW_DESIGN)."""

    SIMULATE = "simulate"          # loop back to agent 1 (Simulation)
    DESIGN_MODEL = "design_model"  # loop back to agent 2 (Model Design)
    TRAIN = "train"                # loop back to agent 3 (Training)
    REPORT = "report"             # proceed to the Report agent
    STOP = "stop"                  # terminate


class PlannerDecision(BaseModel):
    """A planner decision: next stage + rationale + parameter overrides."""

    model_config = ConfigDict(extra="forbid")

    action: PlannerAction = Field(description="Next stage to route to.")
    rationale: str = Field(description="Why this decision was made.")
    updated_params: dict[str, Any] = Field(
        default_factory=dict, description="Parameter overrides for the next stage."
    )
    source: SkipJsonSchema[Literal["planner", "loop_guard", "random_search", "tree_search"]] = Field(
        default="planner",
        description="Component that generated the effective decision.",
    )
    planner_decision: SkipJsonSchema[Optional[PlannerDecision]] = Field(
        default=None, description="Original planner decision preserved when overridden."
    )

    @model_validator(mode="before")
    @classmethod
    def infer_legacy_source(cls, data: Any) -> Any:
        if isinstance(data, dict) and "source" not in data:
            rationale = data.get("rationale")
            source = (
                "loop_guard"
                if isinstance(rationale, str) and rationale.startswith("[loop guard]")
                else "planner"
            )
            return {**data, "source": source}
        return data


class ExperimentRun(BaseModel):
    """One iteration of the experiment loop (accumulated in ExperimentState.runs)."""

    iteration: int = Field(description="0-based iteration index.")
    sim_config: Optional[SimConfig] = None
    sim_output: Optional[SimOutput] = None
    architecture: Optional[ArchitectureSpec] = None
    training_config: Optional[TrainingConfig] = None
    train_result: Optional[TrainResult] = None
    infer_result: Optional[InferResult] = None
    analysis_result: Optional[AnalysisResult] = None
    planner_decision: Optional[PlannerDecision] = None
    reused_from_iteration: Optional[int] = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Earlier iteration with the same setup whose result this run reuses "
                    "instead of training again.",
    )
    shadow_planner_decision: Optional[PlannerDecision] = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Unapplied recommendation from an opt-in shadow planner call.",
    )
    shadow_guard_kind: Optional[
        Literal["gap_closed", "patience", "iteration_budget"]
    ] = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Pre-planner guard kind for an eligible shadow planner attempt.",
    )
    shadow_planner_error: Optional[str] = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Bounded failure category when a shadow planner call fails.",
    )


class ExperimentState(BaseModel):
    """Shared state threaded through the pipeline, accumulating run history."""

    hypothesis: str = Field(description="Original problem statement / hypothesis.")
    current_iteration: int = Field(default=0, description="Current iteration index.")
    max_iterations: int = Field(default=3, ge=1, description="Iteration budget (guardrail).")
    runs: list[ExperimentRun] = Field(default_factory=list, description="Full run history.")
