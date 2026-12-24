# agents/_experiment_planner.py
"""ExperimentPlanner — agent #6 of the DLens pipeline (see docs/WORKFLOW_DESIGN.md).

The reasoning core of the loop. Given the experiment history (``ExperimentState``),
it returns a typed ``PlannerDecision``: whether to redesign the model, adjust
hyperparameters, regenerate data, or stop and report — with the parameter changes
to apply next. A thin LLM agent with structured output; no tools.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
import json
import math
from typing import Any

from dlens.agents._base import BaseAgentConfig, DLensBaseAgent
from dlens.agents._experiment_loop import compact_state
from dlens.config import build_model_from_env
from dlens.prompts._planner import (
    PLANNER_DIAGNOSTIC_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
)
from dlens.schemas._experiment import ExperimentRun, ExperimentState, PlannerDecision

_TREND_TOL = 1e-3
_MAX_TREND_RUNS = 5
_MAX_INTERVENTIONS = 3
_ARCH_DIFF_FIELDS = ("name", "family", "depths", "widths", "physics_informed")
_TRAIN_DIFF_FIELDS = (
    "loss",
    "optimizer",
    "learning_rate",
    "batch_size",
    "epochs",
    "weight_decay",
    "lr_scheduler",
    "dropout",
    "augment",
    "early_stop_patience",
)


def _finite_float(value: Any) -> float | None:
    """Return a finite float rounded for compact display, or ``None`` if unavailable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return round(numeric, 6)


def _sanitize_json_value(value: Any) -> Any:
    """Replace non-finite floats with ``None`` recursively so JSON serialization stays strict."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


def _normalize_config_value(value: Any) -> Any:
    """Normalize enum and numeric config values for diffing and strict JSON output.

    Floats keep their full value: learning rates and weight decays are often far
    below the 6 decimals ``_finite_float`` rounds metrics to.
    """
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_normalize_config_value(v) for v in value]
    return value


def _run_val_accuracy(run: ExperimentRun) -> tuple[float | None, str | None]:
    """Read validation accuracy from the canonical analysis source when present."""
    if run.analysis_result is not None:
        return _finite_float(run.analysis_result.accuracy), "analysis_result"
    if run.infer_result is not None:
        return _finite_float(run.infer_result.accuracy), "infer_result"
    return None, None


def _run_train_accuracy(run: ExperimentRun) -> float | None:
    if run.train_result is None:
        return None
    return _finite_float(run.train_result.metrics.get("train_accuracy"))


def _run_loss(run: ExperimentRun) -> float | None:
    if run.train_result is None:
        return None
    return _finite_float(run.train_result.metrics.get("final_loss"))


def _run_holdout_accuracy(run: ExperimentRun) -> float | None:
    if run.train_result is None:
        return None
    return _finite_float(run.train_result.metrics.get("holdout_accuracy"))


def _sanitize_per_class_f1(
    per_class: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, float | None] | None:
    if not per_class:
        return None
    return {
        cls_name: _finite_float(metrics.get("f1"))
        for cls_name, metrics in per_class.items()
    }


def _build_current_state_section(runs: list[ExperimentRun]) -> dict[str, Any]:
    if not runs:
        return {
            "status": "no_runs",
            "latest_iteration": None,
            "train_accuracy": None,
            "val_accuracy": None,
            "val_accuracy_source": None,
            "signed_gap": None,
            "abs_gap": None,
            "final_loss": None,
            "holdout_accuracy": None,
            "macro_auc": None,
            "per_class_f1": None,
        }

    latest = runs[-1]
    train_acc = _run_train_accuracy(latest)
    val_acc, val_source = _run_val_accuracy(latest)
    signed_gap = round(train_acc - val_acc, 6) if (train_acc is not None and val_acc is not None) else None
    abs_gap = round(abs(signed_gap), 6) if signed_gap is not None else None
    final_loss = _run_loss(latest)
    holdout_acc = _run_holdout_accuracy(latest)
    macro_auc = (
        _finite_float(latest.analysis_result.macro_auc)
        if latest.analysis_result is not None
        else None
    )
    per_class_f1 = (
        _sanitize_per_class_f1(latest.analysis_result.per_class)
        if latest.analysis_result is not None
        else None
    )
    status = "ok" if (train_acc is not None and val_acc is not None) else "incomplete_metrics"
    return {
        "status": status,
        "latest_iteration": latest.iteration,
        "train_accuracy": train_acc,
        "val_accuracy": val_acc,
        "val_accuracy_source": val_source,
        "signed_gap": signed_gap,
        "abs_gap": abs_gap,
        "final_loss": final_loss,
        "holdout_accuracy": holdout_acc,
        "macro_auc": macro_auc,
        "per_class_f1": per_class_f1,
    }


def _summarize_metric_series(
    points: list[tuple[int, float]],
    *,
    higher_is_better: bool | None,
) -> dict[str, Any]:
    if len(points) < 2:
        return {"status": "insufficient_finite_values", "finite_points": len(points)}

    prev_iter, prev_val = points[-2]
    curr_iter, curr_val = points[-1]
    latest_delta = round(curr_val - prev_val, 6)

    if higher_is_better is True:
        if latest_delta > _TREND_TOL:
            direction = "improving"
        elif latest_delta < -_TREND_TOL:
            direction = "regressing"
        else:
            direction = "stagnating"
    elif higher_is_better is False:
        if latest_delta < -_TREND_TOL:
            direction = "improving"
        elif latest_delta > _TREND_TOL:
            direction = "regressing"
        else:
            direction = "stagnating"
    else:
        if latest_delta < -_TREND_TOL:
            direction = "decreasing"
        elif latest_delta > _TREND_TOL:
            direction = "increasing"
        else:
            direction = "stable"

    entry: dict[str, Any] = {
        "from_iteration": prev_iter,
        "to_iteration": curr_iter,
        "previous_value": prev_val,
        "latest_value": curr_val,
        "latest_delta": latest_delta,
        "direction": direction,
    }
    if len(points) > 2:
        first_iter, first_val = points[0]
        entry["net_from_iteration"] = first_iter
        entry["net_delta"] = round(curr_val - first_val, 6)
    return entry


def _build_per_class_metric_trends(
    runs: list[ExperimentRun],
) -> dict[str, dict[str, dict[str, Any]]]:
    metric_names = ("precision", "recall", "f1")
    metric_points: dict[str, dict[str, list[tuple[int, float]]]] = {}

    recent_runs = runs[-_MAX_TREND_RUNS:]

    for run in recent_runs:
        if run.analysis_result is None:
            continue

        per_class = run.analysis_result.per_class
        for class_name, metrics in per_class.items():
            class_points = metric_points.setdefault(
                class_name,
                {metric: [] for metric in metric_names},
            )

            for metric_name in metric_names:
                value = _finite_float(metrics.get(metric_name))
                if value is not None:
                    class_points[metric_name].append((run.iteration, value))

    per_class_trends = {
        class_name: {
            metric_name: _summarize_metric_series(
                points,
                higher_is_better=True,
            )
            for metric_name, points in metrics.items()
        }
        for class_name, metrics in metric_points.items()
    }

    return per_class_trends


def _build_metric_trends_section(runs: list[ExperimentRun]) -> dict[str, Any]:
    if len(runs) < 2:
        return {
            "status": "insufficient_history",
            "num_runs": len(runs),
        }

    recent_runs = runs[-_MAX_TREND_RUNS:]
    train_pts: list[tuple[int, float]] = []
    val_pts: list[tuple[int, float]] = []
    loss_pts: list[tuple[int, float]] = []
    signed_gap_pts: list[tuple[int, float]] = []
    abs_gap_pts: list[tuple[int, float]] = []

    for run in recent_runs:
        t_acc = _run_train_accuracy(run)
        v_acc, _ = _run_val_accuracy(run)
        loss = _run_loss(run)
        if t_acc is not None:
            train_pts.append((run.iteration, t_acc))
        if v_acc is not None:
            val_pts.append((run.iteration, v_acc))
        if loss is not None:
            loss_pts.append((run.iteration, loss))
        if t_acc is not None and v_acc is not None:
            sgap = round(t_acc - v_acc, 6)
            signed_gap_pts.append((run.iteration, sgap))
            abs_gap_pts.append((run.iteration, round(abs(sgap), 6)))

    abs_gap_summary = _summarize_metric_series(abs_gap_pts, higher_is_better=False)
    if abs_gap_summary.get("direction") == "improving":
        abs_gap_summary["direction"] = "closing"
    elif abs_gap_summary.get("direction") == "regressing":
        abs_gap_summary["direction"] = "widening"
    elif abs_gap_summary.get("direction") == "stagnating":
        abs_gap_summary["direction"] = "stable"

    return {
        "status": "ok",
        "num_runs": len(runs),
        "window_runs": len(recent_runs),
        "train_accuracy": _summarize_metric_series(train_pts, higher_is_better=True),
        "val_accuracy": _summarize_metric_series(val_pts, higher_is_better=True),
        "final_loss": _summarize_metric_series(loss_pts, higher_is_better=False),
        "signed_gap": _summarize_metric_series(signed_gap_pts, higher_is_better=None),
        "abs_gap": abs_gap_summary,
        "per_class": _build_per_class_metric_trends(recent_runs),
    }


def _config_snapshot(run: ExperimentRun) -> dict[str, Any]:
    snap: dict[str, Any] = {}
    if run.architecture is not None:
        for field in _ARCH_DIFF_FIELDS:
            snap[f"architecture.{field}"] = _normalize_config_value(
                getattr(run.architecture, field, None)
            )
    if run.training_config is not None:
        for field in _TRAIN_DIFF_FIELDS:
            snap[f"training.{field}"] = _normalize_config_value(
                getattr(run.training_config, field, None)
            )
    return snap


def _build_interventions_section(runs: list[ExperimentRun]) -> dict[str, Any]:
    if len(runs) < 2:
        return {
            "total_transitions": 0,
            "transitions": [],
        }

    transitions: list[dict[str, Any]] = []
    start_idx = max(1, len(runs) - _MAX_INTERVENTIONS)
    for idx in range(start_idx, len(runs)):
        prev_run = runs[idx - 1]
        curr_run = runs[idx]
        prev_cfg = _config_snapshot(prev_run)
        curr_cfg = _config_snapshot(curr_run)
        changed_params: dict[str, dict[str, Any]] = {}
        for key in sorted(set(prev_cfg) | set(curr_cfg)):
            if prev_cfg.get(key) != curr_cfg.get(key):
                changed_params[key] = {
                    "from": prev_cfg.get(key),
                    "to": curr_cfg.get(key),
                }

        prev_val, _ = _run_val_accuracy(prev_run)
        curr_val, _ = _run_val_accuracy(curr_run)
        prev_train = _run_train_accuracy(prev_run)
        curr_train = _run_train_accuracy(curr_run)
        prev_loss = _run_loss(prev_run)
        curr_loss = _run_loss(curr_run)

        val_delta = (
            round(curr_val - prev_val, 6) if (prev_val is not None and curr_val is not None) else None
        )
        train_delta = (
            round(curr_train - prev_train, 6)
            if (prev_train is not None and curr_train is not None)
            else None
        )
        loss_delta = (
            round(curr_loss - prev_loss, 6)
            if (prev_loss is not None and curr_loss is not None)
            else None
        )

        if changed_params:
            change_desc = "; ".join(
                f"{k} changed from {v['from']} to {v['to']}"
                for k, v in changed_params.items()
            )
        else:
            change_desc = "no tracked configuration values changed"

        obs_parts = [
            f"From iteration {prev_run.iteration} to {curr_run.iteration}: "
            f"{change_desc}."
        ]

        if curr_val is not None:
            delta_str = f" (delta {val_delta:+.4f})" if val_delta is not None else ""
            obs_parts.append(
                f"Subsequent observed val_accuracy was {curr_val:.4f}{delta_str}."
            )
        else:
            obs_parts.append("Subsequent observed val_accuracy was unavailable.")

        observation = " ".join(obs_parts)

        transitions.append(
            {
                "from_iteration": prev_run.iteration,
                "to_iteration": curr_run.iteration,
                "changed_params": changed_params,
                "observed_outcomes": {
                    "val_accuracy": curr_val,
                    "val_accuracy_delta": val_delta,
                    "train_accuracy": curr_train,
                    "train_accuracy_delta": train_delta,
                    "final_loss": curr_loss,
                    "final_loss_delta": loss_delta,
                    "macro_auc": (
                        _finite_float(curr_run.analysis_result.macro_auc)
                        if curr_run.analysis_result is not None
                        else None
                    ),
                },
                "observation": observation,
            }
        )

    return {
        "total_transitions": len(runs) - 1,
        "shown_transitions": len(transitions),
        "transitions": transitions,
        "caveat": (
            "Observed post-change metrics, not causal proof; not all recorded "
            "config fields are supported by every training backend."
        ),
    }


def _build_loop_context_section(loop_context: Mapping[str, Any] | None) -> dict[str, Any]:
    if loop_context is None:
        return {"available": False}

    return {
        "available": True,
        "gap_threshold": _finite_float(loop_context.get("gap_threshold")),
        "val_floor": _finite_float(loop_context.get("val_floor")),
        "patience": loop_context.get("patience"),
        "no_improve": loop_context.get("no_improve"),
        "min_val_delta": _finite_float(loop_context.get("min_val_delta")),
        "max_val_regression": _finite_float(loop_context.get("max_val_regression")),
    }


def build_diagnostic_summary(
    state: ExperimentState,
    *,
    loop_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact, JSON-safe diagnostic summary for ``ExperimentPlanner``."""
    runs = list(state.runs)
    return {
        "current_state": _build_current_state_section(runs),
        "metric_trends": _build_metric_trends_section(runs),
        "previous_interventions": _build_interventions_section(runs),
        "loop_context": _build_loop_context_section(loop_context),
    }


class ExperimentPlanner(DLensBaseAgent):
    """Decides the next action in the experiment loop from the run history."""

    def __init__(
        self,
        *,
        model: Any | None = None,
        config: BaseAgentConfig | None = None,
        debug: bool = False,
        retries: int = 2,
        include_diagnostics: bool = False,
    ) -> None:
        self.include_diagnostics = include_diagnostics
        self._uses_default_prompt = config is None
        self._retries = retries
        self._counterpart: ExperimentPlanner | None = None
        if config is None:
            system_prompt = (
                PLANNER_DIAGNOSTIC_SYSTEM_PROMPT
                if include_diagnostics
                else PLANNER_SYSTEM_PROMPT
            )
            config = BaseAgentConfig(
                name="ExperimentPlanner",
                description=(
                    "Reviews the experiment history and decides whether to redesign the "
                    "model, adjust hyperparameters, regenerate data, or stop and report."
                ),
                custom_system_prompt=system_prompt,
                model=model or build_model_from_env(),
                debug=debug,
            )
        elif model is not None:
            config = config.model_copy(update={"model": model})

        super().__init__(config=config, output_type=PlannerDecision, retries=retries)

    def _planner_for(self, use_diagnostics: bool) -> ExperimentPlanner:
        """Return a planner whose system prompt matches ``use_diagnostics``.

        The prompt is fixed when a planner is built, so a strategy or per-call switch
        that differs from this planner's own setting runs on a second planner built
        with the other prompt. A custom config keeps its own prompt either way.
        """
        if use_diagnostics == self.include_diagnostics or not self._uses_default_prompt:
            return self
        if self._counterpart is None:
            self._counterpart = ExperimentPlanner(
                model=self.config.model,
                debug=self.config.debug,
                retries=self._retries,
                include_diagnostics=use_diagnostics,
            )
        return self._counterpart

    async def decide(
        self,
        state: ExperimentState,
        *,
        loop_context: Mapping[str, Any] | None = None,
        include_diagnostics: bool | None = None,
    ):
        """Run the planner on a COMPACT view of the experiment state.

        Prediction arrays (predictions / probabilities / true_labels) and
        ``sim_output`` are excluded — they are far too large for the model context;
        the planner reasons from the aggregate metrics (train metrics, val
        accuracy/AUC, confusion, per-class). When diagnostics are enabled via
        ``include_diagnostics=True`` (on the planner or this call), an additive
        ``diagnostic_summary`` field is attached alongside the history.
        """
        use_diagnostics = (
            self.include_diagnostics
            if include_diagnostics is None
            else include_diagnostics
        )
        planner = self._planner_for(use_diagnostics)
        if not use_diagnostics:
            return await planner.arun(json.dumps(compact_state(state)))

        payload: dict[str, Any] = _sanitize_json_value(compact_state(state))
        payload["diagnostic_summary"] = build_diagnostic_summary(
            state,
            loop_context=loop_context,
        )
        return await planner.arun(json.dumps(payload, allow_nan=False))


class ReActPlannerStrategy:
    """The default PlannerStrategy: a ReAct-style LLM planner (one observation ->
    one reasoned decision per iteration). Swappable — e.g. an agentic tree search
    can implement the same ``decide(state)`` protocol."""

    name = "react"

    def __init__(
        self,
        planner: ExperimentPlanner | None = None,
        *,
        include_diagnostics: bool | None = None,
    ) -> None:
        if planner is None:
            diag = bool(include_diagnostics)
            self.planner = ExperimentPlanner(include_diagnostics=diag)
            self.include_diagnostics = diag
        else:
            self.planner = planner
            self.include_diagnostics = (
                planner.include_diagnostics
                if include_diagnostics is None
                else include_diagnostics
            )

    async def decide(self, state: ExperimentState) -> PlannerDecision:
        return (
            await self.planner.decide(
                state,
                include_diagnostics=self.include_diagnostics,
            )
        ).output

    async def decide_with_context(
        self,
        state: ExperimentState,
        loop_context: Mapping[str, Any] | None = None,
    ) -> PlannerDecision:
        if not self.include_diagnostics:
            return await self.decide(state)
        return (
            await self.planner.decide(
                state,
                loop_context=loop_context,
                include_diagnostics=True,
            )
        ).output
