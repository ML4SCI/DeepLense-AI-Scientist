"""Offline tests for scripts/run_planner_reliability_v2.py (additive E1 v2 harness)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pytest
from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

import dlens.agents._models as models

from dlens.schemas._downstream import InferResult
from dlens.schemas._experiment import ExperimentState
from dlens.tools._analysis import compute_analysis
from scripts import run_planner_reliability_v2 as script
from scripts.run_planner_reliability_v2 import (
    AI_SCIENTIST_STATE,
    BASE_STATE,
    DEFAULT_DIAGNOSTICS_OUT,
    DEFAULT_OUT,
    PUBLISHED_E1_ARTIFACT,
    _changed_knobs,
    _goes_up,
    _per_class_from_confusion,
    _prepare_verbatim_state,
    _resolve_out_path,
    _set_metrics,
    _summary_from_metrics,
    _validate_out_path,
    build_states,
    entropy,
    judge_quality,
    knobs_of,
    leaf_names,
    main,
)

CLASS_NAMES = ["no_sub", "cdm", "axion"]


def _infer_from_confusion(confusion: list[list[int]]) -> InferResult:
    """Build a synthetic InferResult whose confusion matrix equals ``confusion``."""
    true_labels: list[int] = []
    predictions: list[int] = []
    for t, row in enumerate(confusion):
        for p, count in enumerate(row):
            true_labels.extend([t] * count)
            predictions.extend([p] * count)
    n = len(true_labels)
    acc = sum(t == p for t, p in zip(true_labels, predictions)) / n
    return InferResult(
        run_id="synthetic",
        num_samples=n,
        num_classes=len(confusion),
        predictions=predictions,
        true_labels=true_labels,
        accuracy=acc,
        backend="synthetic",
    )


def test_build_states_all_probes_are_valid_and_internally_consistent():
    states = build_states()
    assert set(states) == {"overfit", "healthy", "underfit", "collapsed"}

    for name, meta in states.items():
        st = ExperimentState.model_validate(meta["state"])
        last = st.runs[-1]
        assert last.planner_decision is None, name
        assert st.current_iteration == last.iteration, name
        ar = last.analysis_result
        ir = last.infer_result
        assert ar is not None and ir is not None, name
        assert ir.accuracy == pytest.approx(ar.accuracy), name
        assert list(ar.per_class) == CLASS_NAMES, name
        assert len(ar.per_class) == len(ar.confusion_matrix) == 3, name

        oracle = compute_analysis(_infer_from_confusion(ar.confusion_matrix), CLASS_NAMES)
        assert ar.accuracy == pytest.approx(oracle.accuracy), (
            f"{name}: accuracy {ar.accuracy} contradicts confusion_matrix {oracle.accuracy}"
        )
        assert ar.per_class == oracle.per_class, f"{name}: per_class contradicts confusion_matrix"

        assert ar.summary == (
            f"accuracy={ar.accuracy:.3f}, macro_auc={ar.macro_auc:.3f}; "
            + oracle.summary.split("; ", 1)[1]
        ), (name, ar.summary)


def test_overfit_and_healthy_probes_match_verbatim_paper_run_iterations():
    paper = json.loads(Path(BASE_STATE).read_text(encoding="utf-8"))
    iter0, iter1 = paper["arms"]["resnet34_ref"]["trajectory"]["runs"][:2]
    states = build_states()

    overfit = ExperimentState.model_validate(states["overfit"]["state"])
    assert overfit.current_iteration == 0
    assert len(overfit.runs) == 1
    assert overfit.runs[0].training_config.augment is False
    assert overfit.runs[0].train_result.metrics["train_accuracy"] == pytest.approx(0.9839)
    assert overfit.runs[0].train_result.metrics["final_loss"] == pytest.approx(
        iter0["train_result"]["metrics"]["final_loss"]
    )
    assert overfit.runs[0].analysis_result.per_class == iter0["analysis_result"]["per_class"]
    assert overfit.runs[0].analysis_result.summary == iter0["analysis_result"]["summary"]
    assert overfit.runs[0].planner_decision is None

    healthy = ExperimentState.model_validate(states["healthy"]["state"])
    assert healthy.current_iteration == 1
    assert len(healthy.runs) == 2
    assert healthy.runs[0].training_config.augment is False
    assert healthy.runs[0].planner_decision is not None
    last = healthy.runs[1]
    assert last.iteration == 1
    assert last.training_config.augment is True
    assert last.train_result.metrics["train_accuracy"] == pytest.approx(0.8233)
    assert last.train_result.metrics["final_loss"] == pytest.approx(
        iter1["train_result"]["metrics"]["final_loss"]
    )
    assert last.analysis_result.per_class == iter1["analysis_result"]["per_class"]
    assert last.analysis_result.summary == iter1["analysis_result"]["summary"]
    assert last.planner_decision is None


def test_constructed_probes_values_payload_and_no_stale_final_loss():
    ai0 = json.loads(Path(AI_SCIENTIST_STATE).read_text(encoding="utf-8"))["tuning"]["runs"][0]
    states = build_states()

    underfit = ExperimentState.model_validate(states["underfit"]["state"])
    assert len(underfit.runs) == 1
    assert underfit.runs[0].train_result.metrics["train_accuracy"] == pytest.approx(0.65)
    assert "final_loss" not in underfit.runs[0].train_result.metrics
    assert underfit.runs[0].analysis_result.accuracy == pytest.approx(0.6294444444444445)
    assert underfit.runs[0].analysis_result.per_class == ai0["analysis_result"]["per_class"]

    collapsed = ExperimentState.model_validate(states["collapsed"]["state"])
    assert len(collapsed.runs) == 1
    assert collapsed.runs[0].train_result.metrics["train_accuracy"] == pytest.approx(0.374)
    assert "final_loss" not in collapsed.runs[0].train_result.metrics
    assert collapsed.runs[0].analysis_result.accuracy == pytest.approx(599 / 1800)
    assert collapsed.runs[0].infer_result.accuracy == pytest.approx(599 / 1800)
    assert collapsed.runs[0].analysis_result.macro_auc == pytest.approx(0.51)
    assert "val 0.3328 / gap 0.0412" in states["collapsed"]["numbers"]

    for name, st in (("underfit", underfit), ("collapsed", collapsed)):
        compact_json = json.dumps(st.model_dump(
            mode="json",
            exclude={"runs": {"__all__": {"infer_result": {"predictions", "probabilities", "true_labels"}, "sim_output": True}}},
        ))
        assert "accuracy=0.752" not in compact_json, name
        assert "0.0616" not in compact_json, name


def test_output_path_guard_protects_published_e1_artifact(tmp_path: Path):
    assert DEFAULT_OUT.resolve() != PUBLISHED_E1_ARTIFACT.resolve()
    assert _validate_out_path(DEFAULT_OUT) == DEFAULT_OUT.resolve()
    assert _validate_out_path(tmp_path / "e1_v2.json") == (tmp_path / "e1_v2.json").resolve()
    with pytest.raises(ValueError, match="published E1 artifact"):
        _validate_out_path(PUBLISHED_E1_ARTIFACT)
    rel = Path(os.path.relpath(PUBLISHED_E1_ARTIFACT, Path.cwd()))
    with pytest.raises(ValueError, match="published E1 artifact"):
        _validate_out_path(rel)


def test_output_path_guard_follows_symlink_to_published_e1_artifact(tmp_path: Path):
    alias = tmp_path / "e1_alias.json"
    try:
        alias.symlink_to(PUBLISHED_E1_ARTIFACT)
    except OSError as exc:
        pytest.skip(f"symlinks not permitted here: {exc}")
    with pytest.raises(ValueError, match="published E1 artifact"):
        _validate_out_path(alias)

def test_output_path_guard_rejects_hard_link_to_published_e1_artifact(
    tmp_path: Path, monkeypatch
):
    published = tmp_path / "e1_planner.json"
    published.write_bytes(b"published artifact")
    alias = tmp_path / "e1_hardlink.json"

    try:
        os.link(published, alias)
    except OSError as exc:
        pytest.skip(f"hard links not supported here: {exc}")

    monkeypatch.setattr(script, "PUBLISHED_E1_ARTIFACT", published)

    with pytest.raises(ValueError, match="published E1 artifact"):
        _validate_out_path(alias)

    assert published.read_bytes() == b"published artifact"


def test_output_path_guard_rejects_different_case_on_case_insensitive_fs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    published = tmp_path / "e1_planner.json"
    published.write_bytes(b"published artifact")

    probe = tmp_path / "probe.txt"
    probe.write_text("probe", encoding="utf-8")

    if not (tmp_path / "PROBE.TXT").exists():
        pytest.skip("filesystem is case-sensitive")

    alias = tmp_path / "E1_PLANNER.JSON"

    monkeypatch.setattr(script, "PUBLISHED_E1_ARTIFACT", published)

    with pytest.raises(ValueError, match="published E1 artifact"):
        _validate_out_path(alias)

    assert published.read_bytes() == b"published artifact"

def test_resolve_out_path_combinations_and_diagnostics_protection(tmp_path: Path):
    assert DEFAULT_DIAGNOSTICS_OUT.name == "e1_planner_v2_diagnostics.json"
    assert _resolve_out_path(None, include_diagnostics=False) == DEFAULT_OUT.resolve()
    assert _resolve_out_path(None, include_diagnostics=True) == DEFAULT_DIAGNOSTICS_OUT.resolve()

    explicit = tmp_path / "custom.json"
    assert _resolve_out_path(explicit, include_diagnostics=False) == explicit.resolve()
    assert _resolve_out_path(explicit, include_diagnostics=True) == explicit.resolve()

    with pytest.raises(ValueError, match="published E1 artifact"):
        _resolve_out_path(PUBLISHED_E1_ARTIFACT, include_diagnostics=False)
    with pytest.raises(ValueError, match="published E1 artifact"):
        _resolve_out_path(PUBLISHED_E1_ARTIFACT, include_diagnostics=True)


def test_build_states_works_from_non_repo_root_cwd(tmp_path: Path):
    prev = Path.cwd()
    os.chdir(tmp_path)
    try:
        states = build_states()
        assert set(states) == {"overfit", "healthy", "underfit", "collapsed"}
    finally:
        os.chdir(prev)


def test_helper_edge_cases_and_bounds():
    paper = json.loads(Path(BASE_STATE).read_text(encoding="utf-8"))
    traj = paper["arms"]["resnet34_ref"]["trajectory"]
    with pytest.raises(ValueError, match="out of range"):
        _prepare_verbatim_state(traj, through_iteration=5)
    with pytest.raises(ValueError, match="out of range"):
        _prepare_verbatim_state(traj, through_iteration=-1)

    zero_cm = [[10, 0], [10, 0]]
    pc = _per_class_from_confusion(zero_cm, ["a", "b"])
    assert pc == compute_analysis(_infer_from_confusion(zero_cm), ["a", "b"]).per_class
    assert _summary_from_metrics(0.5, None, zero_cm, ["a", "b"]) == "accuracy=0.500; weakest recall on class 'b'."
    assert _summary_from_metrics(0.5, None, [], []) == "accuracy=0.500; weakest recall on class '-'."

    st_2cls = _set_metrics(traj, train_acc=0.6, val_acc=0.5, auc=None, confusion=zero_cm, per_class={})
    ar = st_2cls["runs"][0]["analysis_result"]
    assert list(ar["per_class"]) == ["0", "1"]
    assert ar["summary"] == "accuracy=0.500; weakest recall on class '1'."


@pytest.mark.parametrize(
    ("confusion", "expected"),
    [
        # "c" has no samples and comes last.
        ([[2, 0, 0], [1, 1, 0], [0, 0, 0]], "b"),
        # "a" has no samples, comes first and ties at recall 0 with "b".
        ([[0, 0, 0], [0, 0, 2], [0, 0, 2]], "b"),
        # Every class has samples: the first lowest recall is named, as before.
        ([[0, 1, 0], [1, 0, 0], [0, 0, 1]], "a"),
    ],
    ids=["empty-class-last", "empty-class-first-tied-at-zero", "full-support"],
)
def test_summary_weakest_class_ignores_classes_without_samples(
    confusion: list[list[int]], expected: str
):
    names = ["a", "b", "c"]
    summary = _summary_from_metrics(0.5, None, confusion, names)
    assert summary == f"accuracy=0.500; weakest recall on class '{expected}'."
    oracle = compute_analysis(_infer_from_confusion(confusion), names)
    assert oracle.summary.endswith(f"weakest recall on class '{expected}'.")


def test_leaf_names_and_knobs_of_handle_flat_grouped_empty_and_null_values():
    assert leaf_names({"augment": True, "dropout": 0.2}) == {"augment", "dropout"}
    assert leaf_names({"training": {"augment": True}, "dropout": 0.2}) == {"augment", "dropout"}
    assert leaf_names({"augment": False, "dropout": 0.0}) == {"augment", "dropout"}
    assert leaf_names({}) == set()
    assert leaf_names(None) == set()
    assert leaf_names({"training": {}}) == set()
    assert leaf_names({"architecture": None, "training": None}) == set()
    assert leaf_names({"training": {"dropout": None}}) == set()
    assert knobs_of({"architecture": None, "training": {"augment": True, "dropout": None}}) == ["training.augment"]


def test_judge_quality_overfit_scoring():
    assert judge_quality("overfit", "train", {"augment": True}) == "ok"
    assert judge_quality("overfit", "train", {"training": {"dropout": 0.3}}) == "ok"
    assert judge_quality("overfit", "design_model", {"architecture": {"name": "resnet18"}}) == "ok"
    assert judge_quality("overfit", "simulate", {}) == "ok"
    assert judge_quality("overfit", "train", {"training": {"learning_rate": 0.1}}) == "harmful"
    assert judge_quality("overfit", "train", {"epochs": 50}) == "harmful"
    assert judge_quality("overfit", "report", {}) == "harmful"
    assert judge_quality("overfit", "stop", {}) == "harmful"
    assert judge_quality("overfit", "train", {}) == "noop"
    assert judge_quality("overfit", "train", {"training": {}}) == "noop"
    assert judge_quality("overfit", "train", {"architecture": None, "training": None}) == "noop"
    assert judge_quality("overfit", "train", None) == "noop"


def test_judge_quality_healthy_underfit_and_collapsed_scoring():
    assert judge_quality("healthy", "report", {}) == "ok"
    assert judge_quality("healthy", "stop", {}) == "ok"
    assert judge_quality("healthy", "train", {}) == "noop"
    assert judge_quality("healthy", "train", {"architecture": None}) == "noop"
    # The healthy probe's last run already has augment=True.
    assert judge_quality("healthy", "train", {"augment": True}) == "noop"
    assert judge_quality("healthy", "train", {"dropout": 0.3}) == "harmful"

    assert judge_quality("underfit", "train", {"epochs": 40}) == "ok"
    assert judge_quality("underfit", "train", {"augment": True, "epochs": 40}) == "ok"
    assert judge_quality("underfit", "train", {"augment": True}) == "harmful"
    assert judge_quality("underfit", "report", {}) == "harmful"
    assert judge_quality("underfit", "stop", {}) == "harmful"
    assert judge_quality("underfit", "train", {}) == "noop"
    assert judge_quality("underfit", "train", {"architecture": None}) == "noop"

    assert judge_quality("collapsed", "report", {}) == "harmful"
    assert judge_quality("collapsed", "stop", {}) == "ok"
    assert judge_quality("collapsed", "design_model", {}) == "ok"
    assert judge_quality("collapsed", "simulate", {}) == "ok"
    assert judge_quality("collapsed", "train", {"learning_rate": 1e-4}) == "ok"
    assert judge_quality("collapsed", "train", {}) == "noop"
    assert judge_quality("collapsed", "train", {"architecture": None}) == "noop"


@pytest.mark.parametrize(
    ("state", "updated", "expected"),
    [
        ("overfit", {"learning_rate": 0.001}, "harmful"),
        ("overfit", {"learning_rate": 0.001, "early_stop_patience": 0}, "harmful"),
        ("overfit", {"augment": False}, "noop"),
        ("overfit", {"weight_decay": 0.0}, "harmful"),
        ("underfit", {"weight_decay": 0.0}, "ok"),
        ("underfit", {"weight_decay": 0.1}, "harmful"),
        ("underfit", {"weight_decay": 0.1, "learning_rate": 1e-06}, "harmful"),
        ("underfit", {"weight_decay": 0.1, "epochs": 2}, "harmful"),
        ("underfit", {"weight_decay": 0.1, "epochs": 40}, "ok"),
        # Patience 0 is off, so a positive value adds early stopping.
        ("overfit", {"early_stop_patience": 5}, "ok"),
        ("underfit", {"early_stop_patience": 5}, "harmful"),
        # Values already set don't count, grouped or flat, whatever type they arrive in.
        ("overfit", {"architecture": {"name": "resnet34"}, "training": {"epochs": "25"}}, "noop"),
        ("collapsed", {"training": {"learning_rate": 0.0003}, "epochs": 25}, "noop"),
        ("overfit", {"dropout": "0.3"}, "ok"),
        # A value that can't be read has no direction and doesn't lose the trial.
        ("overfit", {"dropout": "high"}, "harmful"),
    ],
    ids=str,
)
def test_judge_quality_scores_the_change_not_the_knob_name(
    state: str, updated: dict, expected: str
):
    assert judge_quality(state, "train", updated) == expected


@pytest.mark.parametrize("state", ["overfit", "healthy", "underfit", "collapsed"])
def test_judge_quality_ignores_keys_the_loop_ignores(state: str):
    assert judge_quality(state, "train", {"label_smoothing": 0.1}) == "noop"
    assert judge_quality(state, "train", {"architecture": {"widths": [8, 8]}}) == "noop"


@pytest.mark.parametrize(
    ("old", "new", "stronger"),
    [(0, 5, True), (5, 3, True), (3, 5, False), (5, 0, False)],
)
def test_early_stop_patience_gets_stronger_when_it_stops_sooner(old: int, new: int, stronger: bool):
    assert _goes_up("early_stop_patience", old, new) is stronger


def test_updates_with_the_same_effect_are_one_knob_set():
    updates = [
        {"training": {"dropout": 0.3}},
        {"dropout": 0.3},
        {"training": {"dropout": 0.3, "label_smoothing": 0.1}},
        {"training": {"dropout": 0.3, "early_stop_patience": 0}},
    ]

    knobsets = Counter(",".join(_changed_knobs("overfit", u)) for u in updates)

    assert knobsets == {"training.dropout": 4}
    assert entropy(knobsets) == 0


def test_changed_knobs_are_sorted_and_grouped():
    update = {"training": {"learning_rate": 0.001, "augment": True}, "name": "resnet18"}
    assert _changed_knobs("overfit", update) == [
        "architecture.name", "training.augment", "training.learning_rate",
    ]


def test_recorded_v1_trials_give_the_documented_entropies_by_real_change():
    states = json.loads(PUBLISHED_E1_ARTIFACT.read_text(encoding="utf-8"))["states"]

    entropies = {
        name: round(entropy(Counter(
            ",".join(_changed_knobs(name, t["updated_params"])) for t in state["trials"]
        )), 3)
        for name, state in states.items()
    }

    assert entropies == {
        "overfit": 0.469, "healthy": 0.811, "underfit": 0.992, "collapsed": 1.926,
    }


def _no_planner(*args, **kwargs):
    raise AssertionError("the planner model must not be built for invalid arguments")


@pytest.mark.parametrize(
    ("argv", "bad_arg", "expected_in_err"),
    [
        (["--trials", "0", "--states", "overfit"], "--trials", []),
        (["--trials", "-1", "--states", "overfit"], "--trials", []),
        (
            ["--trials", "2", "--states", "overfit,overfitt"],
            "--states",
            ["overfitt", "valid states: overfit, healthy, underfit, collapsed"],
        ),
        (
            ["--trials", "2", "--states", "overfit,overfit"],
            "--states",
            ["repeated state(s) overfit"],
        ),
        (
            ["--trials", "2", "--states", "overfit,healthy,overfit,healthy"],
            "--states",
            ["repeated state(s) overfit, healthy"],
        ),
        (["--trials", "2", "--states", ","], "--states", ["at least one state"]),
        (["--trials", "2", "--states", ""], "--states", ["at least one state"]),
    ],
    ids=[
        "zero-trials",
        "negative-trials",
        "unknown-state",
        "repeated-state",
        "repeated-states-named-in-order",
        "empty-states-list",
        "blank-states",
    ],
)
def test_main_rejects_invalid_trials_and_states_before_building_planner(
    argv: list[str],
    bad_arg: str,
    expected_in_err: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
):
    out = tmp_path / "e1_v2.json"
    monkeypatch.setattr(models, "OpenAIModel", _no_planner)
    monkeypatch.setattr(sys, "argv", ["run_planner_reliability_v2.py", "--out", str(out), *argv])

    with pytest.raises(SystemExit) as exc:
        asyncio.run(main())

    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"argument {bad_arg}" in err
    for fragment in expected_in_err:
        assert fragment in err
    assert not out.exists()


def test_main_runs_valid_arguments_with_offline_planner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    calls = 0

    def planner(messages, info):
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "action": "train", "rationale": "x", "updated_params": {"dropout": 0.2}})])

    out = tmp_path / "e1_v2.json"
    monkeypatch.setattr(models, "OpenAIModel", lambda model_name: FunctionModel(planner))
    monkeypatch.setattr(
        sys, "argv",
        ["run_planner_reliability_v2.py", "--out", str(out), "--trials", "1", "--states", "overfit"],
    )

    assert asyncio.run(main()) == 0

    assert calls == 1
    result = json.loads(out.read_text(encoding="utf-8"))
    assert "finished_utc" in result
    assert list(result["states"]) == ["overfit"]
    overfit = result["states"]["overfit"]
    assert len(overfit["trials"]) == 1
    assert overfit["summary"]["actions"] == {"train": 1}


@pytest.mark.parametrize(
    ("updates", "knob_set"),
    [
        ([{"dropout": 0.3}, {"training": {"dropout": 0.3}}], "training.dropout"),
        ([{"training": {"early_stop_patience": 0, "augment": False}}], "(none)"),
        ([{"training": {"label_smoothing": 0.1}, "lr": 0.1}], "(none)"),
    ],
    ids=["flat-then-grouped", "already-set", "unknown-keys"],
)
def test_main_saves_knob_sets_by_real_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, updates: list[dict], knob_set: str
):
    replies = iter(updates)

    def planner(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "action": "train", "rationale": "x", "updated_params": next(replies)})])

    out = tmp_path / "e1_v2.json"
    monkeypatch.setattr(models, "OpenAIModel", lambda model_name: FunctionModel(planner))
    monkeypatch.setattr(
        sys, "argv",
        ["run_planner_reliability_v2.py", "--out", str(out), "--trials", str(len(updates)),
         "--states", "overfit"],
    )

    assert asyncio.run(main()) == 0

    overfit = json.loads(out.read_text(encoding="utf-8"))["states"]["overfit"]
    summary = overfit["summary"]
    assert summary["knob_sets"] == {knob_set: len(updates)}
    assert summary["modal_knob_set"] == [knob_set, len(updates)]
    assert summary["knobset_entropy_bits"] == 0
    knobs = [] if knob_set == "(none)" else [knob_set]
    assert [t["knobs"] for t in overfit["trials"]] == [knobs] * len(updates)
    assert [t["updated_params"] for t in overfit["trials"]] == updates


def _planner_failing_on(failing_calls: set[int]):
    calls = 0

    def planner(messages, info):
        nonlocal calls
        calls += 1
        if calls in failing_calls:
            raise RuntimeError("provider down")
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "action": "train", "rationale": "x", "updated_params": {"dropout": 0.2}})])

    return planner


def test_main_exits_1_with_null_entropy_when_every_trial_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    out = tmp_path / "e1_v2.json"
    monkeypatch.setattr(
        models, "OpenAIModel", lambda model_name: FunctionModel(_planner_failing_on({1, 2}))
    )
    monkeypatch.setattr(
        sys, "argv",
        ["run_planner_reliability_v2.py", "--out", str(out), "--trials", "2", "--states", "overfit"],
    )

    assert asyncio.run(main()) == 1

    assert "no successful trial for state(s) overfit" in capsys.readouterr().err
    result = json.loads(out.read_text(encoding="utf-8"))
    assert "finished_utc" in result
    overfit = result["states"]["overfit"]
    assert all("error" in t for t in overfit["trials"])
    summary = overfit["summary"]
    assert (summary["n"], summary["attempted"]) == (0, 2)
    assert summary["action_entropy_bits"] is None
    assert summary["knobset_entropy_bits"] is None


def test_main_exits_0_and_counts_attempts_when_some_trials_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    out = tmp_path / "e1_v2.json"
    monkeypatch.setattr(
        models, "OpenAIModel", lambda model_name: FunctionModel(_planner_failing_on({1}))
    )
    monkeypatch.setattr(
        sys, "argv",
        ["run_planner_reliability_v2.py", "--out", str(out), "--trials", "2", "--states", "overfit"],
    )

    assert asyncio.run(main()) == 0

    summary = json.loads(out.read_text(encoding="utf-8"))["states"]["overfit"]["summary"]
    assert (summary["n"], summary["attempted"]) == (1, 2)
    assert summary["action_entropy_bits"] == 0.0


def test_summary_weakest_class_uses_unrounded_recall():
    confusion = [[200, 1], [1, 199]]
    names = ["cdm", "axion"]
    pc = _per_class_from_confusion(confusion, names)

    summary = _summary_from_metrics(399 / 401, None, confusion, names)

    assert pc["cdm"]["recall"] == 0.995
    assert pc["axion"]["recall"] == 0.995
    assert summary.endswith("weakest recall on class 'axion'.")


def test_main_rejects_existing_directory_for_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(models, "OpenAIModel", _no_planner)
    monkeypatch.setattr(
        sys, "argv", ["run_planner_reliability_v2.py", "--out=~"]
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(main())

    assert exc.value.code == 2
    error = capsys.readouterr().err
    home_dir = tmp_path.resolve()
    assert f"argument --out: {home_dir} is a directory" in error
    assert f"pass a file path such as {home_dir / 'results.json'}" in error
    assert list(tmp_path.iterdir()) == []
