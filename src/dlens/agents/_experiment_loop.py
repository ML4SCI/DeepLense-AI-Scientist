# agents/_experiment_loop.py
"""ExperimentLoop — the closed feedback loop of the AI-Scientist pipeline (prototype).

ReAct-style: each iteration OBSERVEs the latest run's metrics (train vs val accuracy,
AUC, confusion, per-class), REASONs with the planner strategy (one concrete, typed
change), then ACTs — applies the change to the architecture / training config and
re-runs train -> infer -> analysis on the real backends. Inference is never a
decision point; it only scores the trained model.

The planning strategy is deliberately swappable (``PlannerStrategy`` protocol): the
default is a ReAct LLM planner; an agentic tree search could implement the same
protocol later — that design space is intentionally left open.

Stop conditions (code-side guards, besides the planner's own report/stop):
  * absolute train/val accuracy gap (``abs(train - val)``) closes below
    ``gap_threshold`` **and** the model still works (see below) — a small gap
    alone is not convergence
  * val accuracy stops improving for ``patience`` consecutive iterations
  * ``max_iterations`` budget reached
  * the planner proposes params that fail validation (e.g. ``dropout`` >= 1)
  * the planner asks for an architecture name that is not a known preset

A closed gap only counts as convergence if validation accuracy is acceptable.
An intervention can close the gap by *destroying* the model — e.g. early
stopping fires while the network is still on its initial plateau, leaving train
and val both at chance level with a tiny gap between them. That is a failed
intervention, not a converged experiment, so the loop keeps iterating and lets
the planner react to the collapse instead of reporting success.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional, Protocol, runtime_checkable

from pydantic import ValidationError
from pydantic_ai.exceptions import ModelAPIError

from dlens.agents._architecture_search import _has_default_size, _structure_key
from dlens.schemas._downstream import DatasetRef
from dlens.schemas._experiment import (
    ExperimentRun,
    ExperimentState,
    PlannerAction,
    PlannerDecision,
)
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools._analysis import compute_analysis
from dlens.tools._hashing import verify_sha256
from dlens.tools._inference import InferBackend
from dlens.tools._torch_backends import _BLOCKS_BY_NAME
from dlens.tools._training import TrainBackend, TrainingDivergedError

_TERMINAL = {PlannerAction.REPORT, PlannerAction.STOP}
_MAX_SHADOW_ERROR_LEN = 64
# Typed knobs the planner may change (validated on application).
_ARCH_KEYS = ("name", "family", "physics_informed")
_CFG_KEYS = (
    "loss", "optimizer", "learning_rate", "batch_size", "epochs", "weight_decay",
    "lr_scheduler", "dropout", "augment", "early_stop_patience",
)


def _validate_threshold(
    name: str,
    value: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if lower is not None and value < lower:
        raise ValueError(f"{name} must be >= {lower}, got {value!r}")
    if upper is not None and value > upper:
        raise ValueError(f"{name} must be <= {upper}, got {value!r}")


def _safe_shadow_error(exc: Exception) -> str:
    """Return a bounded exception class name or a fixed fallback."""
    name = type(exc).__name__
    if isinstance(name, str) and name.isidentifier() and len(name) <= _MAX_SHADOW_ERROR_LEN:
        return name
    return "PlannerError"


class ExperimentLoopError(RuntimeError):
    """The experiment loop failed after at least one completed run.

    Raised ``from`` the original error, with the completed runs in ``state``, so
    callers still fail loudly but can save what finished.
    """

    def __init__(self, message: str, *, state: ExperimentState) -> None:
        super().__init__(message)
        self.state = state


class PlannerCallError(ExperimentLoopError):
    """The planner's model API call failed."""


class RunFailedError(ExperimentLoopError):
    """Training, the checksum check or inference failed."""


@runtime_checkable
class PlannerStrategy(Protocol):
    """Strategy interface: read the experiment history, return the next decision."""

    name: str

    async def decide(self, state: ExperimentState) -> PlannerDecision:
        ...


class ExperimentLoop:
    """design-delta -> train -> infer -> analysis -> plan, until stop."""

    def __init__(
        self,
        *,
        strategy: PlannerStrategy,
        train_backend: TrainBackend,
        infer_backend: InferBackend,
    ) -> None:
        self.strategy = strategy
        self.train_backend = train_backend
        self.infer_backend = infer_backend

    async def _decide(
        self,
        state: ExperimentState,
        *,
        gap_threshold: float,
        val_floor: float,
        patience: int,
        no_improve: int,
        min_val_delta: float,
        max_val_regression: float,
    ) -> PlannerDecision:
        """Dispatch one planner turn, reusing the loop's diagnostic context rules."""
        decide_with_context = getattr(self.strategy, "decide_with_context", None)
        if callable(decide_with_context) and bool(
            getattr(self.strategy, "include_diagnostics", False)
        ):
            loop_context = {
                "gap_threshold": gap_threshold,
                "val_floor": val_floor,
                "patience": patience,
                "no_improve": no_improve,
                "min_val_delta": min_val_delta,
                "max_val_regression": max_val_regression,
            }
            return await decide_with_context(state, loop_context)
        return await self.strategy.decide(state)

    async def run(
        self,
        *,
        hypothesis: str,
        train_ref: DatasetRef,
        val_ref: DatasetRef,
        architecture: ArchitectureSpec,
        training_config: TrainingConfig,
        max_iterations: int = 4,
        gap_threshold: float = 0.06,
        min_val_delta: float = 0.005,
        patience: int = 2,
        min_val_accuracy: Optional[float] = None,
        min_val_above_chance: float = 0.05,
        max_val_regression: float = 0.10,
        shadow_planner: bool = False,
    ) -> ExperimentState:
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
        ):
            raise ValueError(
                f"max_iterations must be an integer >= 1, got {max_iterations!r}"
            )
        if (
            isinstance(patience, bool)
            or not isinstance(patience, int)
            or patience < 1
        ):
            raise ValueError(f"patience must be an integer >= 1, got {patience!r}")
        _validate_threshold("gap_threshold", gap_threshold)
        _validate_threshold("min_val_delta", min_val_delta, lower=0.0)
        _validate_threshold("min_val_above_chance", min_val_above_chance, lower=0.0)
        _validate_threshold("max_val_regression", max_val_regression, lower=0.0)
        if min_val_accuracy is not None:
            _validate_threshold(
                "min_val_accuracy", min_val_accuracy, lower=0.0, upper=1.0
            )
        state = ExperimentState(hypothesis=hypothesis, max_iterations=max_iterations)
        arch, cfg = architecture, training_config
        best_val, no_improve = -1.0, 0
        peak_val = -1.0

        # Convergence floor for validation accuracy. Default: chance level for the
        # class count plus a margin — a classifier within `min_val_above_chance` of
        # random guessing has collapsed, not converged. Chance is the only
        # task-independent reference point available here, which is why it (and not
        # some absolute accuracy target) sets the floor; pass `min_val_accuracy` to
        # impose a stricter, task-specific bound.
        chance = 1.0 / max(val_ref.num_classes, 2)
        val_floor = (
            min_val_accuracy if min_val_accuracy is not None else chance + min_val_above_chance
        )

        for i in range(max_iterations):
            state.current_iteration = i
            print(f"\n=== iteration {i}: arch={arch.name} dropout={cfg.dropout} "
                  f"augment={cfg.augment} wd={cfg.weight_decay} epochs={cfg.epochs} "
                  f"es_patience={cfg.early_stop_patience} ===", flush=True)

            # Going back to an earlier setup (say, undoing a change that didn't help)
            # reuses its result. Training is seeded, so another run would only repeat
            # it, or, on a GPU, give that setup a second try at a better score.
            earlier = _measured_run(state.runs, arch, cfg)
            stage = "training"
            try:
                if earlier is not None:
                    print(f"    same setup as iteration {earlier.iteration}; reusing its "
                          "result instead of retraining", flush=True)
                    tr, ir = earlier.train_result, earlier.infer_result
                else:
                    tr = self.train_backend.train(train_ref, arch, cfg)
                    stage = "checksum check"
                    verify_sha256(tr.weights_path, tr.weights_sha256)
                    stage = "inference"
                    ir = self.infer_backend.infer(tr.weights_path, val_ref)
            except TrainingDivergedError as exc:
                if not state.runs:
                    raise
                prev_run = state.runs[-1]
                prev_decision = prev_run.planner_decision
                params = prev_decision.updated_params if prev_decision is not None else {}
                print(f"    [guard] training diverged — {exc}", flush=True)
                prev_run.planner_decision = PlannerDecision(
                    action=PlannerAction.REPORT,
                    rationale=f"[loop guard] training diverged on the config from planner "
                              f"decision {params} ({exc}).",
                    source="loop_guard",
                    planner_decision=prev_decision,
                )
                break
            except Exception as exc:
                if not state.runs:
                    raise
                # Class name only, as for a failed planner call.
                failure = f"{stage} failed ({type(exc).__name__})"
                print(f"    [guard] {failure}", flush=True)
                prev_run = state.runs[-1]
                prev_run.planner_decision = PlannerDecision(
                    action=PlannerAction.REPORT,
                    rationale=f"[loop guard] {failure}",
                    source="loop_guard",
                    planner_decision=prev_run.planner_decision,
                )
                raise RunFailedError(failure, state=state) from exc
            ar = (earlier.analysis_result if earlier is not None
                  else compute_analysis(ir, val_ref.class_names))
            run = ExperimentRun(
                iteration=i, architecture=arch, training_config=cfg,
                train_result=tr, infer_result=ir, analysis_result=ar,
                reused_from_iteration=earlier.iteration if earlier is not None else None,
            )
            state.runs.append(run)

            train_acc = float(tr.metrics.get("train_accuracy", float("nan")))
            val_acc = float(ar.accuracy)
            gap = train_acc - val_acc
            auc = f"{ar.macro_auc:.4f}" if ar.macro_auc is not None else "n/a"
            print(f"    train={train_acc:.4f}  val={val_acc:.4f}  gap={gap:.4f}  auc={auc}",
                  flush=True)

            # --- code-side stop guards (recorded as loop-guard decisions) ---
            # Every gain counts for regression, even if it does not reset patience.
            peak_val = max(peak_val, val_acc)
            if val_acc > best_val + min_val_delta:
                best_val, no_improve = val_acc, 0
            else:
                no_improve += 1

            # A closed gap is only convergence if the model still works: reject a
            # collapse (val at/near chance) or a large regression against the best
            # val accuracy seen so far — both mean the intervention did harm.
            collapsed = val_acc < val_floor
            # Allow subtraction roundoff when the drop is exactly at the limit.
            regressed = peak_val >= 0.0 and (peak_val - val_acc) > max_val_regression + 1e-9
            # Allow for four-decimal training accuracy and subtraction roundoff.
            gap_closed = abs(gap) <= gap_threshold + 5e-5 + 1e-9

            guard: Optional[str] = None
            guard_kind: Optional[Literal["gap_closed", "patience", "iteration_budget"]] = None
            if gap_closed and not (collapsed or regressed):
                guard = (
                    f"absolute train/val gap {abs(gap):.3f} <= threshold "
                    f"{gap_threshold} — gap closed."
                )
                guard_kind = "gap_closed"
            elif gap_closed:
                why = (
                    f"val {val_acc:.4f} below floor {val_floor:.3f} (chance {chance:.3f})"
                    if collapsed
                    else f"val {val_acc:.4f} regressed {peak_val - val_acc:.4f} from best "
                         f"{peak_val:.4f} (limit {max_val_regression})"
                )
                print(f"    [guard] absolute gap {abs(gap):.3f} <= {gap_threshold} "
                      f"but {why} — "
                      "failed intervention, not convergence; continuing.", flush=True)
                if no_improve >= patience:
                    guard = f"val accuracy has not improved for {patience} iterations."
                    guard_kind = "patience"
            elif no_improve >= patience:
                guard = f"val accuracy has not improved for {patience} iterations."
                guard_kind = "patience"
            if i == max_iterations - 1 and guard is None:
                guard = "iteration budget reached."
                guard_kind = "iteration_budget"

            if guard is not None:
                if shadow_planner and getattr(self.strategy, "decision_source", None) is None:
                    try:
                        shadow_state = state.model_copy(deep=True)
                        run.shadow_guard_kind = guard_kind
                        shadow_decision = await self._decide(
                            shadow_state,
                            gap_threshold=gap_threshold,
                            val_floor=val_floor,
                            patience=patience,
                            no_improve=no_improve,
                            min_val_delta=min_val_delta,
                            max_val_regression=max_val_regression,
                        )
                        if shadow_decision.source != "planner":
                            shadow_decision = shadow_decision.model_copy(
                                update={"source": "planner"}
                            )
                        run.shadow_planner_decision = shadow_decision
                    except Exception as exc:
                        run.shadow_guard_kind = guard_kind
                        run.shadow_planner_error = _safe_shadow_error(exc)
                run.planner_decision = PlannerDecision(
                    action=PlannerAction.REPORT,
                    rationale=f"[loop guard] {guard}",
                    source="loop_guard",
                )
                break

            # --- REASON: one concrete change from the strategy ---
            try:
                decision = await self._decide(
                    state,
                    gap_threshold=gap_threshold,
                    val_floor=val_floor,
                    patience=patience,
                    no_improve=no_improve,
                    min_val_delta=min_val_delta,
                    max_val_regression=max_val_regression,
                )
            except ModelAPIError as exc:
                # Class name only: error bodies can carry request details.
                failure = f"planner call failed ({_safe_shadow_error(exc)})"
                print(f"    [guard] {failure}", flush=True)
                run.planner_decision = PlannerDecision(
                    action=PlannerAction.REPORT,
                    rationale=f"[loop guard] {failure}",
                    source="loop_guard",
                )
                raise PlannerCallError(failure, state=state) from exc
            # Attribute decisions to the strategy, never to a model-supplied source.
            declared = getattr(self.strategy, "decision_source", None)
            source = declared if declared in ("random_search", "tree_search") else "planner"
            if decision.source != source:
                decision = decision.model_copy(update={"source": source})
            run.planner_decision = decision
            print(f"    planner[{self.strategy.name}]: {decision.action.value} "
                  f"{decision.updated_params}\n    reasoning: {decision.rationale[:300]}",
                  flush=True)
            if decision.action in _TERMINAL:
                break

            # --- ACT: apply the typed deltas (re-validated) ---
            prev_arch, prev_cfg = arch, cfg
            try:
                arch, cfg = _apply(decision.updated_params, arch, cfg)
            except ValidationError as exc:
                # The planner proposed out-of-range values (updated_params is untyped).
                # End like a guard stop so the completed runs are not lost.
                problems = "; ".join(
                    f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                    for err in exc.errors()
                )
                print(f"    [guard] planner proposed invalid params — {problems}", flush=True)
                run.planner_decision = PlannerDecision(
                    action=PlannerAction.REPORT,
                    rationale=f"[loop guard] planner proposed invalid params "
                              f"{decision.updated_params} ({problems}).",
                    source="loop_guard",
                    planner_decision=decision,
                )
                break

            # A decision that changes neither the training config nor the built
            # model (unknown keys, values already set, no params, or a new `name`
            # on a searched spec whose explicit depths/widths win) would retrain a
            # bit-identical run and record a change that never happened.
            if cfg == prev_cfg and _structure_key(arch) == _structure_key(prev_arch):
                why = _no_effect_reason(decision.updated_params, arch, prev_arch, prev_cfg)
                print(f"    [guard] decision leaves the training config and the built "
                      f"architecture unchanged ({why}) — not retraining.", flush=True)
                run.planner_decision = PlannerDecision(
                    action=PlannerAction.REPORT,
                    rationale=f"[loop guard] planner decision {decision.updated_params} "
                              f"leaves the training config and the built architecture "
                              f"unchanged ({why}), so retraining would reproduce the "
                              f"previous run.",
                    source="loop_guard",
                    planner_decision=decision,
                )
                break

            # A new `name` that is not a preset — or a `family` change that
            # newly enters `build_model`'s preset fallback — would train
            # resnet18's blocks and record them under the requested name.
            if _is_unknown_preset(arch) and (
                arch.name != prev_arch.name or not _is_unknown_preset(prev_arch)
            ):
                why = (f"unknown preset {arch.name!r} (known: "
                       f"{', '.join(_BLOCKS_BY_NAME)})")
                print(f"    [guard] {why} — not training.", flush=True)
                run.planner_decision = PlannerDecision(
                    action=PlannerAction.REPORT,
                    rationale=f"[loop guard] planner decision {decision.updated_params} "
                              f"asks for an {why}; build_model would fall back to "
                              f"resnet18's blocks and the run would be recorded under "
                              f"the wrong name.",
                    source="loop_guard",
                    planner_decision=decision,
                )
                break

            # The other families have no presets: without `depths`, build_model
            # builds the same default size whatever the name says, so a switch
            # to, say, `vit_large` would train vit_tiny's model under that name.
            # cnn/resnet are left to the guard above.
            if (
                arch.family not in (ArchFamily.CNN, ArchFamily.RESNET)
                and _has_default_size(arch)
                and (
                    arch.name != prev_arch.name
                    or arch.family != prev_arch.family
                    or not _has_default_size(prev_arch)
                )
            ):
                why = (f"{arch.family.value} architecture {arch.name!r} without "
                       f"depths and widths")
                print(f"    [guard] {why} — not training.", flush=True)
                run.planner_decision = PlannerDecision(
                    action=PlannerAction.REPORT,
                    rationale=f"[loop guard] planner decision {decision.updated_params} "
                              f"asks for {why}; the {arch.family.value} family has "
                              f"no preset sizes, so build_model would build its default "
                              f"size and the run would be recorded under the wrong name.",
                    source="loop_guard",
                    planner_decision=decision,
                )
                break

        return state


def compact_state(state: ExperimentState) -> dict[str, Any]:
    """Return a compact, JSON-serializable view of ``state``.

    Prediction arrays (``predictions``, ``probabilities``, ``true_labels``) and
    ``sim_output`` are excluded — they are far too large for the model context;
    both the planner and report agents reason from the aggregate metrics and
    configurations.
    """
    return state.model_dump(
        mode="json",
        exclude={
            "runs": {
                "__all__": {
                    "infer_result": {"predictions", "probabilities", "true_labels"},
                    "train_result": {"weights_sha256"},
                    "sim_output": True,
                    "shadow_planner_decision": True,
                    "shadow_guard_kind": True,
                    "shadow_planner_error": True,
                }
            }
        },
    )


def best_run_by_val_accuracy(state: ExperimentState) -> Optional[ExperimentRun]:
    """The iteration with the highest measured validation accuracy.

    Returns ``None`` if there are no runs or no run has a usable validation
    accuracy. A run is usable only when it has an inference result and an
    analysis result with finite measured accuracy; ``0.0`` is a valid accuracy.

    Runners should report this rather than ``state.runs[-1]``: the last iteration
    may be a failed intervention, which must not be presented as the outcome of
    the tuning loop. Ties keep the earliest iteration (simpler config wins).
    """
    best = None
    best_acc = float("-inf")
    for run in state.runs:
        if run.infer_result is None or run.analysis_result is None:
            continue
        acc = run.analysis_result.accuracy
        if not math.isfinite(acc):
            continue
        if best is None or acc > best_acc:
            best = run
            best_acc = acc
    return best


def _measured_run(
    runs: list[ExperimentRun], arch: ArchitectureSpec, cfg: TrainingConfig
) -> Optional[ExperimentRun]:
    """The run that already trained this config on the same built model, if any."""
    key = _structure_key(arch)
    for run in runs:
        if run.training_config == cfg and _structure_key(run.architecture) == key:
            return run
    return None


def _apply(
    params: dict, arch: ArchitectureSpec, cfg: TrainingConfig
) -> tuple[ArchitectureSpec, TrainingConfig]:
    """Apply planner deltas with full re-validation; unknown keys are ignored.

    Accepts both flat params ({"dropout": 0.3}) and the grouped form the LLM may
    emit ({"training": {"dropout": 0.3}, "architecture": {"name": ...}}).
    """
    arch_updates, cfg_updates, _ = _split_params(params)
    if arch_updates:
        data = arch.model_dump()
        if "family" in arch_updates:
            try:
                next_family = ArchFamily(arch_updates["family"])
            except ValueError:
                next_family = arch_updates["family"]
            # Stale depths/widths from another family bypass presets and guards.
            if next_family != arch.family:
                data["depths"] = None
                data["widths"] = None
        arch = ArchitectureSpec(**{**data, **arch_updates})
    if cfg_updates:
        cfg = TrainingConfig(**{**cfg.model_dump(), **cfg_updates})
        # The schema allows "mse" for other callers, but the loop only trains
        # classifiers and the torch backend rejects any other loss mid-loop.
        if "loss" in cfg_updates and cfg.loss != "cross_entropy":
            raise ValidationError.from_exception_data(
                "TrainingConfig",
                [{
                    "type": "literal_error",
                    "loc": ("loss",),
                    "input": cfg.loss,
                    "ctx": {"expected": "'cross_entropy' (the loop only trains classifiers)"},
                }],
            )
    return arch, cfg


def _split_params(params: dict) -> tuple[dict, dict, list[str]]:
    """Sort planner params into architecture updates, config updates and ignored keys.

    Grouped values are read first and flat keys override them. Ignored keys are
    reported with their group prefix (e.g. ``training.lr``).
    """
    flat = dict(params or {})
    arch_updates: dict = {}
    cfg_updates: dict = {}
    ignored: list[str] = []
    for group_key, sink, allowed in (
        ("architecture", arch_updates, _ARCH_KEYS),
        ("training", cfg_updates, _CFG_KEYS),
    ):
        if group_key not in flat:
            continue
        group = flat.pop(group_key)
        if not isinstance(group, dict):
            ignored.append(group_key)
            continue
        for key, value in group.items():
            if key in allowed:
                sink[key] = value
            else:
                ignored.append(f"{group_key}.{key}")
    for key, value in flat.items():
        if key in _ARCH_KEYS:
            arch_updates[key] = value
        elif key in _CFG_KEYS:
            cfg_updates[key] = value
        else:
            ignored.append(key)
    return arch_updates, cfg_updates, ignored


def _is_unknown_preset(arch: ArchitectureSpec) -> bool:
    """True if ``build_model`` would look up ``arch.name`` as a preset and not find it."""
    return (
        arch.family in (ArchFamily.CNN, ArchFamily.RESNET)
        and arch.depths is None
        and arch.name.lower() not in _BLOCKS_BY_NAME
    )


def _no_effect_reason(
    params: dict, arch: ArchitectureSpec, prev_arch: ArchitectureSpec, prev_cfg: TrainingConfig
) -> str:
    """Say why applying ``params`` changed neither the config nor the built model."""
    arch_updates, cfg_updates, ignored = _split_params(params)
    reasons: list[str] = []
    if not arch_updates and not cfg_updates and not ignored:
        reasons.append("no params given")
    if ignored:
        reasons.append(f"ignored unknown params: {', '.join(ignored)}")
    already = [f"{k}={getattr(prev_cfg, k)!r}" for k in cfg_updates]
    already += [f"{k}={getattr(prev_arch, k)!r}" for k in arch_updates
                if getattr(arch, k) == getattr(prev_arch, k)]
    if already:
        reasons.append(f"already set: {', '.join(already)}")
    labels = [f"{k}={getattr(arch, k)!r}" for k in arch_updates
              if getattr(arch, k) != getattr(prev_arch, k)]
    if labels:
        note = (
            "; explicit depths/widths take precedence over the name"
            if "name" in arch_updates and arch.depths is not None
            else ""
        )
        reasons.append(f"only labels changed: {', '.join(labels)}{note}")
    return "; ".join(reasons)
