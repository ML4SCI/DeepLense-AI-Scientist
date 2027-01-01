import pytest
from pydantic import ValidationError

from dlens.schemas._experiment import (
    ExperimentRun,
    ExperimentState,
    PlannerAction,
    PlannerDecision,
)


def _decision(**overrides) -> dict:
    data = {
        "action": PlannerAction.TRAIN,
        "rationale": "Adjust dropout.",
        "updated_params": {"dropout": 0.2},
    }
    data.update(overrides)
    return data


def test_planner_decision_json_schema_contains_only_planner_output_fields():
    schema = PlannerDecision.model_json_schema()

    assert set(schema["properties"]) == {
        "action",
        "rationale",
        "updated_params",
    }


def test_planner_decision_defaults_and_validates_source():
    decision = PlannerDecision(**_decision())
    assert decision.source == "planner"
    assert decision.planner_decision is None

    assert PlannerDecision(**_decision(source="planner")).source == "planner"
    assert PlannerDecision(**_decision(source="loop_guard")).source == "loop_guard"
    with pytest.raises(ValidationError):
        PlannerDecision(**_decision(source="unknown"))


def test_legacy_decision_source_is_inferred_only_when_missing():
    guard = PlannerDecision(**_decision(rationale="[loop guard] gap closed"))
    planner = PlannerDecision(**_decision(rationale="Planner chose to continue"))
    explicit_planner = PlannerDecision(
        **_decision(source="planner", rationale="[loop guard] legacy text")
    )
    explicit_guard = PlannerDecision(
        **_decision(source="loop_guard", rationale="No prefix required")
    )

    assert guard.source == "loop_guard"
    assert planner.source == "planner"
    assert explicit_planner.source == "planner"
    assert explicit_guard.source == "loop_guard"
    with pytest.raises(ValidationError):
        PlannerDecision(
            **_decision(source=None, rationale="[loop guard] explicit null")
        )


def test_nested_planner_decision_round_trips_as_json():
    original = PlannerDecision(**_decision())
    effective = PlannerDecision(
        action=PlannerAction.REPORT,
        rationale="[loop guard] parameters rejected",
        source="loop_guard",
        planner_decision=original,
    )

    payload = effective.model_dump(mode="json")
    nested = payload["planner_decision"]
    assert nested == {
        "action": "train",
        "rationale": "Adjust dropout.",
        "updated_params": {"dropout": 0.2},
        "source": "planner",
        "planner_decision": None,
    }
    restored = PlannerDecision.model_validate(payload)
    assert restored.planner_decision == original
    assert restored.action == PlannerAction.REPORT
    assert restored.rationale == "[loop guard] parameters rejected"


def test_experiment_run_serialization_includes_provenance():
    decision = PlannerDecision(**_decision())
    payload = ExperimentRun(iteration=0, planner_decision=decision).model_dump(
        mode="json"
    )

    assert payload["planner_decision"]["source"] == "planner"
    assert payload["planner_decision"]["planner_decision"] is None
    assert payload["planner_decision"]["action"] == "train"
    assert payload["planner_decision"]["rationale"] == "Adjust dropout."
    assert payload["planner_decision"]["updated_params"] == {"dropout": 0.2}


def test_shadow_fields_absent_by_default_and_legacy_json_loads():
    legacy_run = {
        "iteration": 0,
        "planner_decision": {
            "action": "report",
            "rationale": "[loop guard] gap closed",
            "updated_params": {},
        },
    }
    run = ExperimentRun.model_validate(legacy_run)
    assert run.shadow_planner_decision is None
    assert run.shadow_guard_kind is None
    assert run.shadow_planner_error is None
    assert run.planner_decision.source == "loop_guard"

    dumped_run = run.model_dump(mode="json")
    for key in ("shadow_planner_decision", "shadow_guard_kind", "shadow_planner_error"):
        assert key not in dumped_run

    state = ExperimentState.model_validate(
        {"hypothesis": "h", "max_iterations": 2, "runs": [legacy_run]}
    )
    runner_dump = state.model_dump(
        mode="json",
        exclude={
            "runs": {
                "__all__": {
                    "infer_result": {"predictions", "probabilities", "true_labels"}
                }
            }
        },
    )
    for key in ("shadow_planner_decision", "shadow_guard_kind", "shadow_planner_error"):
        assert key not in runner_dump["runs"][0]


@pytest.mark.parametrize("guard_kind", ["gap_closed", "patience", "iteration_budget"])
def test_shadow_decision_round_trips_separately_from_guard_decision(guard_kind):
    guard = PlannerDecision(
        action=PlannerAction.REPORT,
        rationale="[loop guard] stop",
        source="loop_guard",
    )
    shadow = PlannerDecision(**_decision(source="planner"))
    run = ExperimentRun(
        iteration=0,
        planner_decision=guard,
        shadow_planner_decision=shadow,
        shadow_guard_kind=guard_kind,
    )

    payload = run.model_dump(mode="json")
    assert payload["planner_decision"]["source"] == "loop_guard"
    assert payload["planner_decision"]["planner_decision"] is None
    assert payload["shadow_guard_kind"] == guard_kind
    assert payload["shadow_planner_decision"] == shadow.model_dump(mode="json")
    assert "shadow_planner_error" not in payload

    restored = ExperimentRun.model_validate(payload)
    assert restored.planner_decision == guard
    assert restored.shadow_planner_decision == shadow
    assert restored.shadow_guard_kind == guard_kind
    assert restored.shadow_planner_error is None


def test_shadow_error_round_trips_and_invalid_guard_kind_rejected():
    run = ExperimentRun(
        iteration=0,
        shadow_guard_kind="patience",
        shadow_planner_error="RuntimeError",
    )
    payload = run.model_dump(mode="json")
    assert payload["shadow_guard_kind"] == "patience"
    assert payload["shadow_planner_error"] == "RuntimeError"
    assert "shadow_planner_decision" not in payload

    restored = ExperimentRun.model_validate(payload)
    assert restored.shadow_guard_kind == "patience"
    assert restored.shadow_planner_error == "RuntimeError"
    assert restored.shadow_planner_decision is None

    with pytest.raises(ValidationError):
        ExperimentRun(iteration=0, shadow_guard_kind="collapsed")


def test_planner_decision_rejects_unknown_field():
    # A misspelled ``updated_params`` must be refused and named, not dropped (#1009).
    with pytest.raises(ValidationError, match="updated_param\\b"):
        PlannerDecision.model_validate({
            "action": "train",
            "rationale": "lower lr",
            "updated_param": {"learning_rate": 1e-4},
        })
