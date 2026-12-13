import pytest
from pydantic import ValidationError

from dlens.schemas._experiment import (
    ExperimentRun,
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
