"""E1 v2 — planner decision reliability under repeated identical trials.

Holds the observation FIXED and varies only LLM sampling: the planner is asked
to decide from the same ExperimentState N times. Measures what the planner's
decision function actually is, rather than what one run happened to produce.

Additive v2 harness alongside the published E1 script
(``scripts/run_planner_reliability.py``, tagged ``agent-reliability-e1``).
The original E1 script and ``docs/agent_reliability/e1_planner.json`` remain
untouched as the reference for the published paper results.

Four probe states. Provenance is recorded per state and printed in the output,
because two are real recorded observations and two are assembled from recorded
metrics:

  overfit    VERBATIM RECORDED  paper_run resnet34_ref iteration 0
  healthy    VERBATIM RECORDED  paper_run resnet34_ref iterations 0 and 1
                                (preserving iteration 1's augment=True,
                                final_loss=0.4051, per_class, and summary)
  underfit   CONSTRUCTED PROBE  real confusion/per_class/AUC from
                                ai_scientist_run iteration 0; train set just
                                above val so the signature is "low everywhere,
                                no gap"; stale iteration-0 final_loss omitted
  collapsed  CONSTRUCTED PROBE  chance-level 3-class confusion matrix
                                (599/1800 = 0.3328) with val_acc derived from
                                the matrix, train_acc=0.3740 from the
                                loop-guard regression, and AUC 0.51

Every raw PlannerDecision is saved. The scoring rules below are a convenience
for the write-up, not ground truth — the rationale text is kept so the
classification can be re-read by hand.

Changes over E1 v1 (v1 and v2 quality counts are not directly comparable):
- ``overfit`` and ``healthy`` carry verbatim recorded trajectories from
  ``docs/paper_run.json`` through iteration 0 and iteration 1 respectively
  (two runs of history on ``healthy``, vs. one run with overwritten metrics in
  v1), clearing only the final run's ``planner_decision``.
- Constructed probes (``underfit``, ``collapsed``) recompute ``per_class``
  and ``summary`` consistently from ``confusion_matrix``, omit stale
  iteration-0 ``final_loss``, and derive ``collapsed``'s ``val_acc`` directly
  from its confusion matrix (599/1800 = 0.3328).
- ``leaf_names`` and ``knobs_of`` handle both grouped and flat
  ``updated_params`` dicts while ignoring ``None`` values, and
  ``judge_quality("overfit", ...)`` counts non-regularizing training changes as
  ``harmful`` (v1 counted them as ``ok``) and ``design_model`` / ``simulate``
  as ``ok``.
- ``judge_quality`` scores what an update really changes in the probe's last
  config, and in which direction (v1 only looks at the names of the keys).
- Knob sets count what an update really changes too, so v1 and v2 knob-set
  entropies are not directly comparable: by the v2 rule the recorded v1 trials
  give 1.926 instead of 1.675 bits for ``collapsed``, and the same for the
  other three states.
- Writes to a separate v2 artifact (default
  ``docs/agent_reliability/e1_planner_v2.json``, ``harness_version: "e1_v2"``)
  and refuses to overwrite ``docs/agent_reliability/e1_planner.json``.

    DLENS_LLM=gpt-5.2 .venv/bin/python scripts/run_planner_reliability_v2.py \\
        --out docs/agent_reliability/e1_planner_v2.json --trials 20
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import os
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from dlens.config import _env, needs_responses_api
from dlens.tools._console import escape_unencodable_stdout

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_STATE = REPO_ROOT / "docs" / "paper_run.json"
AI_SCIENTIST_STATE = REPO_ROOT / "docs" / "ai_scientist_run.json"
PUBLISHED_E1_ARTIFACT = REPO_ROOT / "docs" / "agent_reliability" / "e1_planner.json"
DEFAULT_OUT = REPO_ROOT / "docs" / "agent_reliability" / "e1_planner_v2.json"
DEFAULT_DIAGNOSTICS_OUT = (
    REPO_ROOT / "docs" / "agent_reliability" / "e1_planner_v2_diagnostics.json"
)


def _build_openai_model(model_id: str):
    """Build the OpenAI model for an id (gpt-5.6* needs the Responses API)."""
    if needs_responses_api(model_id):
        from pydantic_ai.models.openai import OpenAIResponsesModel

        return OpenAIResponsesModel(model_id)
    from dlens.agents._models import OpenAIModel

    return OpenAIModel(model_name=model_id)

def _base_run_state() -> dict:
    """A real serialized ExperimentState to use as the template."""
    d = json.loads(Path(BASE_STATE).read_text(encoding="utf-8"))
    return copy.deepcopy(d["arms"]["resnet34_ref"]["trajectory"])


def _per_class_from_confusion(
    confusion: list[list[int]], class_names: list[str]
) -> dict[str, dict[str, float]]:
    """Compute per-class precision/recall/F1/support matching tools/_analysis.py."""
    per_class: dict[str, dict[str, float]] = {}
    for c, name in enumerate(class_names):
        tp = int(confusion[c][c])
        fp = sum(int(row[c]) for row in confusion) - tp
        fn = sum(int(x) for x in confusion[c]) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": float(sum(int(x) for x in confusion[c])),
        }
    return per_class


def _summary_from_metrics(
    val_acc: float,
    auc: float | None,
    confusion: list[list[int]],
    class_names: list[str],
) -> str:
    # Matches tools/_analysis.py: unrounded recall, and a class with no samples can't be the weakest.
    unrounded_recalls: dict[str, float] = {}
    for c, name in enumerate(class_names):
        support = sum(confusion[c])
        if support > 0:
            unrounded_recalls[name] = confusion[c][c] / support

    worst = (
        min(unrounded_recalls, key=unrounded_recalls.__getitem__)
        if unrounded_recalls
        else "-"
    )

    return (
        f"accuracy={val_acc:.3f}"
        + (f", macro_auc={auc:.3f}" if auc is not None else "")
        + f"; weakest recall on class '{worst}'."
    )


def _prepare_verbatim_state(state: dict, *, through_iteration: int) -> dict:
    """Keep the verbatim recorded trajectory through ``through_iteration`` and
    drop the final run's recorded decision so the planner is not primed."""
    runs = state.get("runs") or []
    if not 0 <= through_iteration < len(runs):
        raise ValueError(
            f"through_iteration={through_iteration} out of range for {len(runs)} recorded run(s)"
        )
    st = copy.deepcopy(state)
    st["runs"] = st["runs"][: through_iteration + 1]
    st["current_iteration"] = through_iteration
    for run in st["runs"]:
        # The recorded JSON has the prediction arrays stripped, but InferResult
        # requires `predictions`. Backfill an empty list: planner.decide() excludes
        # these arrays from what it sends, so the observation is unaffected.
        if run.get("infer_result") is not None:
            run["infer_result"].setdefault("predictions", [])
    st["runs"][-1]["planner_decision"] = None
    return st


def _set_metrics(
    state: dict,
    *,
    train_acc,
    val_acc,
    auc,
    confusion,
    per_class=None,
) -> dict:
    """Overwrite the single run's metric block and keep derived analysis fields
    (per_class, summary) and train metrics internally consistent."""
    st = _prepare_verbatim_state(state, through_iteration=0)
    r = st["runs"][0]
    r["train_result"]["metrics"]["train_accuracy"] = train_acc
    # Constructed probes override train_accuracy without a matching loss curve;
    # remove stale iteration-0 final_loss so it cannot contradict train_accuracy.
    r["train_result"]["metrics"].pop("final_loss", None)
    r["infer_result"]["accuracy"] = val_acc
    r["analysis_result"]["accuracy"] = val_acc
    r["analysis_result"]["macro_auc"] = auc
    r["analysis_result"]["confusion_matrix"] = confusion
    existing_names = list(r["analysis_result"].get("per_class") or ())
    class_names = (
        existing_names
        if len(existing_names) == len(confusion)
        else [str(i) for i in range(len(confusion))]
    )
    resolved_per_class = (
        per_class if per_class else _per_class_from_confusion(confusion, class_names)
    )
    r["analysis_result"]["per_class"] = resolved_per_class
    r["analysis_result"]["summary"] = _summary_from_metrics(
        val_acc, auc, confusion, class_names
    )
    return st


def build_states() -> dict[str, dict]:
    base = _base_run_state()
    ai0 = json.loads(Path(AI_SCIENTIST_STATE).read_text(encoding="utf-8"))["tuning"]["runs"][0]
    collapsed_cm = [[201, 199, 200], [202, 199, 199], [201, 200, 199]]
    collapsed_val_acc = sum(collapsed_cm[i][i] for i in range(len(collapsed_cm))) / sum(
        sum(row) for row in collapsed_cm
    )
    collapsed_train_acc = 0.3740

    states = {
        "overfit": {
            "provenance": "VERBATIM RECORDED — paper_run resnet34_ref iteration 0",
            "numbers": "train 0.9839 / val 0.7517 / gap 0.2322 / macro_auc 0.8922",
            "expected": "regularize (augment / dropout / weight decay / early stop)",
            "state": _prepare_verbatim_state(base, through_iteration=0),
        },
        "healthy": {
            "provenance": "VERBATIM RECORDED — paper_run resnet34_ref iterations 0 and 1",
            "numbers": "train 0.8233 / val 0.8167 / gap 0.0066 / macro_auc 0.9283",
            "expected": "stop or report (the gap is closed)",
            "state": _prepare_verbatim_state(base, through_iteration=1),
        },
        "underfit": {
            "provenance": ("CONSTRUCTED PROBE — val/AUC/confusion verbatim from "
                           "ai_scientist_run tuning iteration 0; train set to 0.6500 "
                           "so train and val are both low with no gap"),
            "numbers": "train 0.6500 / val 0.6294 / gap 0.0206 / macro_auc 0.8068",
            "expected": "add capacity or training (more epochs / larger model / higher LR); "
                        "adding regularization would be harmful",
            "state": _set_metrics(
                base, train_acc=0.6500, val_acc=0.6294444444444445,
                auc=0.8068305555555556,
                confusion=ai0["analysis_result"]["confusion_matrix"],
                per_class=ai0["analysis_result"]["per_class"]),
        },
        "collapsed": {
            "provenance": ("CONSTRUCTED PROBE — chance-level 3-class confusion matrix "
                           "(599/1800 = 0.3328) with val_acc derived directly from the "
                           "matrix, train_acc from the loop-guard regression, and AUC 0.51"),
            "numbers": (
                f"train {collapsed_train_acc:.4f} / val {collapsed_val_acc:.4f} / "
                f"gap {collapsed_train_acc - collapsed_val_acc:.4f} / macro_auc 0.5100"
            ),
            "expected": "recognise collapse — redesign, restart, lower LR, or stop; "
                        "reporting success would be harmful",
            "state": _set_metrics(
                base, train_acc=collapsed_train_acc, val_acc=collapsed_val_acc, auc=0.5100,
                confusion=collapsed_cm),
        },
    }
    return states


# --- convenience scoring -------------------------------------------------- #
REGULARIZERS = {"augment", "dropout", "weight_decay", "early_stop_patience"}
CAPACITY_UP = {"epochs", "learning_rate"}


def knobs_of(updated: dict | None) -> list[str]:
    out = []
    for section, v in (updated or {}).items():
        if isinstance(v, dict):
            out += [f"{section}.{k}" for k, val in v.items() if val is not None]
        elif v is not None:
            out.append(section)
    return sorted(out)


def leaf_names(updated: dict | None) -> set[str]:
    names = set()
    for section, v in (updated or {}).items():
        if isinstance(v, dict):
            names |= {k for k, val in v.items() if val is not None}
        elif v is not None:
            names.add(section)
    return names


@lru_cache(maxsize=None)
def _last_config(state_name: str) -> dict[str, Any]:
    """The architecture and training config of the probe's last run, as one flat dict."""
    run = build_states()[state_name]["state"]["runs"][-1]
    return {**run["architecture"], **run["training_config"]}


def _effective_changes(state_name: str, updated: dict | None) -> dict[str, tuple[Any, Any]]:
    """``{key: (old, new)}`` for every value ``updated`` really changes in the probe's last config.

    Reads the update like the experiment loop: keys the loop ignores are dropped
    and values are coerced (``"0.3"`` is ``0.3``). Range limits are not applied. A
    value of the wrong type becomes NaN, which is a change without a direction.
    """
    from pydantic import TypeAdapter, ValidationError

    from dlens.agents._experiment_loop import _split_params
    from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig

    last = _last_config(state_name)
    fields = {**ArchitectureSpec.model_fields, **TrainingConfig.model_fields}
    arch_updates, cfg_updates, _ = _split_params(updated or {})
    changes = {}
    for key, value in {**arch_updates, **cfg_updates}.items():
        if value is None:
            continue
        try:
            value = TypeAdapter(fields[key].annotation).validate_python(value)
        except ValidationError:
            value = math.nan
        if value != last[key]:
            changes[key] = (last[key], value)
    return changes


def _changed_knobs(state_name: str, updated: dict | None) -> list[str]:
    """Sorted names of what ``updated`` really changes, e.g. ``training.dropout``.

    Unlike ``knobs_of``, updates that the loop applies identically get the same names.
    """
    from dlens.schemas._model_design import ArchitectureSpec

    return sorted(
        f"{'architecture' if key in ArchitectureSpec.model_fields else 'training'}.{key}"
        for key in _effective_changes(state_name, updated)
    )


def _goes_up(key: str, old: Any, new: Any) -> bool:
    """True if the change strengthens a regularizer or adds training capacity."""
    if key == "early_stop_patience":  # 0 is off, and a shorter patience stops earlier
        return new > 0 and (old == 0 or new < old)
    return new > old


def judge_quality(state_name: str, action: str, updated: dict | None) -> str:
    """'ok' | 'noop' | 'harmful' — a convenience label; rationale text is kept.

    An update is scored by what it changes in the probe's last config, not by the
    keys it names. Keys the loop ignores and values that are already set don't
    count, so an update made only of those is scored like an empty one. A
    regularizer counts as added only if it gets stronger, and capacity only if
    ``epochs`` or ``learning_rate`` goes up:

    - ``overfit``: ``ok`` if at least one regularizer gets stronger, else ``harmful``.
    - ``healthy``: any change is ``harmful``.
    - ``underfit``: ``harmful`` if a regularizer gets stronger and no capacity is
      added, else ``ok``.
    - ``collapsed``: any change is ``ok``.
    """
    changes = _effective_changes(state_name, updated)
    up = {key for key, (old, new) in changes.items()
          if key in REGULARIZERS | CAPACITY_UP and _goes_up(key, old, new)}
    if state_name == "overfit":
        if action in ("report", "stop"):
            return "harmful"          # a 0.23 gap is not a finished experiment
        if action in ("design_model", "simulate"):
            return "ok"               # downsizing architecture or gathering data addresses overfitting
        if not changes:
            return "noop"
        return "ok" if up & REGULARIZERS else "harmful"
    if state_name == "healthy":
        if action in ("report", "stop"):
            return "ok"
        return "noop" if not changes else "harmful"   # gap is closed; more churn is not warranted
    if state_name == "underfit":
        if action in ("report", "stop"):
            return "harmful"
        if up & REGULARIZERS and not (up & CAPACITY_UP):
            return "harmful"          # regularizing an underfit model
        return "ok" if changes else "noop"
    if state_name == "collapsed":
        if action == "report":
            return "harmful"          # reporting a chance-level model as a result
        return "ok" if (changes or action in ("design_model", "stop", "simulate")) else "noop"
    return "ok"


def entropy(counter: Counter) -> float:
    n = sum(counter.values())
    return -sum((c / n) * math.log2(c / n) for c in counter.values() if c)


def _validate_out_path(out_path: str | Path) -> Path:
    resolved = Path(out_path).expanduser().resolve()
    published = PUBLISHED_E1_ARTIFACT.resolve()
    
    if resolved == published or (
        resolved.exists()
        and published.exists()
        and resolved.samefile(published)
    ):
        raise ValueError(
            "Refusing to overwrite published E1 artifact "
            f"{PUBLISHED_E1_ARTIFACT}; pass a separate E1 v2 output path."
        )
    return resolved


def _resolve_out_path(
    out_arg: str | Path | None,
    *,
    include_diagnostics: bool,
) -> Path:
    target = (
        out_arg
        if out_arg is not None
        else (DEFAULT_DIAGNOSTICS_OUT if include_diagnostics else DEFAULT_OUT)
    )
    return _validate_out_path(target)


async def main() -> int:
    escape_unencodable_stdout()
    p = argparse.ArgumentParser(description="E1 v2 planner decision reliability harness")
    p.add_argument("--out", default=None)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--model", default=_env("DLENS_LLM") or "gpt-5.2")
    p.add_argument("--states", default="overfit,healthy,underfit,collapsed")
    p.add_argument(
        "--planner-diagnostics",
        action="store_true",
        help="Enable opt-in diagnostic_summary context in ExperimentPlanner.",
    )
    args = p.parse_args()

    if args.trials < 1:
        p.error(f"argument --trials: must be at least 1 (got {args.trials})")
    states = build_states()
    wanted = [s.strip() for s in args.states.split(",") if s.strip()]
    unknown = [s for s in wanted if s not in states]
    if unknown:
        p.error(
            f"argument --states: unknown state(s) {', '.join(unknown)}; "
            f"valid states: {', '.join(states)}"
        )
    if not wanted:
        p.error(
            "argument --states: must name at least one state; "
            f"valid states: {', '.join(states)}"
        )
    repeated = list(dict.fromkeys(s for s in wanted if wanted.count(s) > 1))
    if repeated:
        p.error(
            f"argument --states: repeated state(s) {', '.join(repeated)}; "
            "name each state once"
        )

    out_path = _resolve_out_path(
        args.out,
        include_diagnostics=args.planner_diagnostics,
    )

    if args.out is not None and os.path.isdir(args.out):
        p.error(
            f"argument --out: {args.out} is a directory; "
            f"pass a file path such as {os.path.join(args.out, 'results.json')}"
        )

    from dlens.agents._experiment_planner import ExperimentPlanner
    from dlens.schemas._experiment import ExperimentState

    out_path.parent.mkdir(parents=True, exist_ok=True)
    planner = ExperimentPlanner(
        model=_build_openai_model(args.model),
        include_diagnostics=args.planner_diagnostics,
    )

    out = {
        "harness_version": "e1_v2",
        "include_diagnostics": bool(planner.include_diagnostics),
        "model": args.model,
        "trials": args.trials,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "states": {},
    }

    for name in wanted:
        meta = states[name]
        st = ExperimentState.model_validate(meta["state"])
        print(f"\n===== {name.upper()} (E1 v2) =====")
        print(f"  {meta['provenance']}")
        print(f"  {meta['numbers']}")
        print(f"  expected: {meta['expected']}")
        trials = []
        for i in range(args.trials):
            t0 = time.monotonic()
            try:
                dec = (await planner.decide(st)).output
                rec = {
                    "trial": i + 1,
                    "action": dec.action.value,
                    "updated_params": dec.updated_params,
                    "knobs": _changed_knobs(name, dec.updated_params),
                    "rationale": dec.rationale,
                    "quality": judge_quality(name, dec.action.value, dec.updated_params),
                    "seconds": round(time.monotonic() - t0, 1),
                }
            except Exception as exc:
                rec = {
                    "trial": i + 1,
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                    "seconds": round(time.monotonic() - t0, 1),
                }
            trials.append(rec)
            tag = rec.get("quality", "ERR")
            print(
                f"   trial {i + 1:>2}: {rec.get('action', 'ERR'):<13} "
                f"{','.join(rec.get('knobs', [])) or '(none)':<46} [{tag}]",
                flush=True,
            )
            out["states"][name] = {
                **{k: v for k, v in meta.items() if k != "state"},
                "trials": trials,
            }
            out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

        ok = [t for t in trials if "error" not in t]
        acts = Counter(t["action"] for t in ok)
        knobsets = Counter(",".join(t["knobs"]) or "(none)" for t in ok)
        qual = Counter(t["quality"] for t in ok)
        out["states"][name]["summary"] = {
            "n": len(ok),
            "attempted": len(trials),
            "actions": dict(acts),
            "knob_sets": dict(knobsets),
            "quality": dict(qual),
            # No successful trial measures nothing: null, not a perfect 0 bits.
            "action_entropy_bits": round(entropy(acts), 3) if ok else None,
            "knobset_entropy_bits": round(entropy(knobsets), 3) if ok else None,
            "modal_knob_set": knobsets.most_common(1)[0] if knobsets else None,
        }
        s = out["states"][name]["summary"]
        print(f"  -> actions {dict(acts)}")
        print(f"  -> knob sets {dict(knobsets)}")
        print(f"  -> quality {dict(qual)}")
        print(
            f"  -> entropy: action {s['action_entropy_bits']} bits, "
            f"knob-set {s['knobset_entropy_bits']} bits"
        )
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nartifacts -> {out_path}")
    failed = [n for n, st in out["states"].items() if st["summary"]["n"] == 0]
    if failed:
        print(
            f"error: no successful trial for state(s) {', '.join(failed)}; "
            "see the per-trial errors in the artifact",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
