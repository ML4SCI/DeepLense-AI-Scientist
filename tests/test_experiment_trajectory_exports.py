from types import SimpleNamespace

import pytest

from scripts.finish_broader_search import trajectory_json as broader_trajectory_json
from scripts.run_multi_seed import trajectory_json as multi_seed_trajectory_json
from dlens.schemas._experiment import PlannerAction, PlannerDecision


def _state(decision, reused_from_iteration=None):
    run = SimpleNamespace(
        iteration=0,
        reused_from_iteration=reused_from_iteration,
        architecture=SimpleNamespace(model_dump=lambda **kwargs: {"name": "test"}),
        training_config=SimpleNamespace(model_dump=lambda **kwargs: {"epochs": 2}),
        train_result=SimpleNamespace(
            metrics={"train_accuracy": 0.9},
            weights_path="weights.pt",
        ),
        infer_result=SimpleNamespace(accuracy=0.8),
        analysis_result=SimpleNamespace(
            macro_auc=0.7, confusion_matrix=[[1, 0], [0, 1]]
        ),
        planner_decision=decision,
    )
    return SimpleNamespace(runs=[run])


@pytest.mark.parametrize(
    ("exporter", "rationale_field"),
    [
        (multi_seed_trajectory_json, "planner_reasoning"),
        (broader_trajectory_json, "planner_rationale"),
    ],
)
def test_trajectory_export_preserves_fields_and_adds_provenance(
    exporter, rationale_field
):
    original = PlannerDecision(
        action=PlannerAction.TRAIN,
        rationale="Increase dropout.",
        updated_params={"dropout": 0.3},
    )
    decisions = [
        (original, "planner", None),
        (
            PlannerDecision(
                action=PlannerAction.REPORT,
                rationale="[loop guard] gap closed",
                source="loop_guard",
            ),
            "loop_guard",
            None,
        ),
        (
            PlannerDecision(
                action=PlannerAction.REPORT,
                rationale="[loop guard] invalid parameters",
                source="loop_guard",
                planner_decision=original,
            ),
            "loop_guard",
            original.model_dump(mode="json"),
        ),
    ]

    for decision, source, nested in decisions:
        row = exporter(_state(decision))[0]
        assert row["planner_source"] == source
        assert row["planner_decision"] == nested
        assert row["planner_action"] == decision.action.value
        assert row[rationale_field] == decision.rationale
        assert row["planner_updated_params"] == decision.updated_params


@pytest.mark.parametrize(
    ("exporter", "rationale_field"),
    [
        (multi_seed_trajectory_json, "planner_reasoning"),
        (broader_trajectory_json, "planner_rationale"),
    ],
)
def test_trajectory_export_handles_missing_decision(exporter, rationale_field):
    row = exporter(_state(None))[0]

    assert row["planner_action"] is None
    assert row[rationale_field] is None
    assert row["planner_updated_params"] is None
    assert row["planner_source"] is None
    assert row["planner_decision"] is None


@pytest.mark.parametrize("exporter", [multi_seed_trajectory_json, broader_trajectory_json])
def test_trajectory_export_marks_only_a_reused_run(exporter):
    assert "reused_from_iteration" not in exporter(_state(None))[0]
    assert exporter(_state(None, reused_from_iteration=0))[0]["reused_from_iteration"] == 0
