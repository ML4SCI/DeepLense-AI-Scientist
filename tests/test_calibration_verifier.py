"""Offline tests for opt-in calibration claim verification."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import replace

import numpy as np
import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from dlens.agents._report import ReportAgent
from dlens.schemas._downstream import (
    AnalysisResult,
    ArchitectureSpec,
    InferResult,
    ProvenanceRecord,
    TrainingConfig,
    TrainResult,
)
from dlens.schemas._experiment import ExperimentRun, ExperimentState
from dlens.schemas._report import ReportDocument
from dlens.tools import _calibration_verifier as verifier
from dlens.tools._calibration import (
    build_calibration_report,
    compute_ece,
    compute_multiclass_brier,
    load_probabilities_artifact,
)
from dlens.tools._calibration_verifier import (
    BRIER,
    ECE,
    CalibrationClaim,
    CalibrationEvidence,
    build_calibration_evidence,
    claims_from_calibration_report,
    load_calibration_evidence,
    verify_calibration_claims,
)

UNIFORM = "fixed_uniform_0_to_1_inclusive_upper"
PROBS = [[0.9, 0.1], [0.62, 0.38], [0.3, 0.7], [0.45, 0.55], [0.81, 0.19]]
LABELS = [0, 1, 1, 0, 0]
PERFECT = {"probabilities": [[1.0, 0.0], [0.0, 1.0]], "true_labels": [0, 1]}


def _run(accuracy=0.6, **infer):
    fields = {
        "run_id": "i",
        "num_samples": len(infer.get("probabilities") or PROBS),
        "num_classes": 2,
        "predictions": [],
        "probabilities": PROBS,
        "true_labels": LABELS,
        **infer,
    }
    return ExperimentRun(
        iteration=0,
        infer_result=InferResult(**fields),
        analysis_result=AnalysisResult(
            accuracy=accuracy, confusion_matrix=[], per_class={}, summary="s"
        ),
    )


def _state(*runs):
    return ExperimentState(hypothesis="h", max_iterations=3, runs=list(runs))


def _state_evidence(tmp_path, **overrides):
    return build_calibration_evidence(_state(_run(**overrides)))


def _write_artifact(tmp_path, **overrides):
    payload = {
        "schema_version": 1,
        "run_metadata": {"inference_backend": "torch"},
        "dataset": {"class_names": ["a", "b"]},
        "probabilities": PROBS,
        "true_labels": LABELS,
        **overrides,
    }
    path = tmp_path / "x_probabilities.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _artifact_evidence(tmp_path, **overrides):
    return load_calibration_evidence(_write_artifact(tmp_path, **overrides))


@pytest.fixture(params=[_state_evidence, _artifact_evidence], ids=["state", "artifact"])
def evidence_for(request, tmp_path):
    """Builds evidence from the same data through either source."""
    return lambda **overrides: request.param(tmp_path, **overrides)


def _ece(reported, num_bins=10, metric_type=ECE, binning=UNIFORM):
    return CalibrationClaim(metric_type, reported, num_bins, binning)


def _brier(reported):
    return CalibrationClaim(BRIER, reported)


def _verify(claim, evidence, **kwargs):
    (result,) = verify_calibration_claims([claim], evidence, **kwargs)
    return result


def _assert_unverifiable(result, reason):
    assert result.status == "unverifiable"
    assert result.recomputed is None
    assert reason in result.reason


# --------------------------------------------------------------------------- #
# Both evidence sources
# --------------------------------------------------------------------------- #


def test_matching_ece_claim_is_verified(evidence_for):
    expected = compute_ece(PROBS, LABELS)
    result = _verify(_ece(round(expected, 4)), evidence_for())
    assert result.status == "verified"
    assert result.reported == round(expected, 4)
    assert result.recomputed == expected
    assert result.tolerance == 5e-5
    assert (result.metric_type, result.num_bins, result.binning) == (ECE, 10, UNIFORM)
    assert result.reason is None


def test_matching_brier_claim_is_verified(evidence_for):
    expected = compute_multiclass_brier(PROBS, LABELS)
    result = _verify(_brier(round(expected, 4)), evidence_for())
    assert result.status == "verified"
    assert result.recomputed == expected
    assert (result.metric_type, result.num_bins, result.binning) == (BRIER, None, None)


@pytest.mark.parametrize("claim", [_ece(0.9), _brier(1.9)])
def test_wrong_value_is_a_mismatch(evidence_for, claim):
    result = _verify(claim, evidence_for())
    assert result.status == "mismatch"
    assert result.reported == claim.reported
    assert math.isfinite(result.recomputed)
    assert result.reason is None


def test_ece_is_recomputed_with_the_claimed_bin_count(evidence_for):
    ten, two = compute_ece(PROBS, LABELS), compute_ece(PROBS, LABELS, num_bins=2)
    assert abs(ten - two) > 0.01
    right, wrong = verify_calibration_claims(
        [_ece(two, num_bins=2), _ece(ten, num_bins=2)], evidence_for()
    )
    assert (right.status, wrong.status) == ("verified", "mismatch")
    assert right.num_bins == wrong.num_bins == 2
    assert wrong.recomputed == two


@pytest.mark.parametrize(
    "claim, reason",
    [
        (_ece(0.1, metric_type="classwise_ece"), "unsupported metric definition"),
        (_ece(0.1, None, "classwise_ece", None), "unsupported metric definition"),
        (_ece(0.1, metric_type=None), "unsupported metric definition None"),
        (_ece(0.1, binning="adaptive"), "incompatible ECE binning 'adaptive'"),
        (_ece(0.1, binning=None), "incompatible ECE binning None"),
        (_ece(0.1, num_bins=0), "num_bins must be a positive integer"),
        (_ece(0.1, num_bins=None), "num_bins must be a positive integer"),
    ],
)
def test_unsupported_ece_definition_is_unverifiable(evidence_for, claim, reason):
    result = _verify(claim, evidence_for())
    _assert_unverifiable(result, reason)
    # The claim's own definition is kept, never replaced by the supported one.
    assert (result.metric_type, result.num_bins, result.binning) == (
        claim.metric_type,
        claim.num_bins,
        claim.binning,
    )


@pytest.mark.parametrize("claim", [_ece(0.1), _brier(0.1)])
@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"probabilities": None}, "probabilities"),
        ({"true_labels": None}, "labels"),
        ({"probabilities": [[0.9, 0.9]] * 5}, "sums to"),
        ({"probabilities": [[0.2, 0.3, 0.5]] * 5}, "expected 2"),
        ({"true_labels": [0, 1]}, "does not match num_samples"),
        ({"true_labels": [0, 1, 1, 0, 7]}, "outside [0, 2)"),
        ({"true_labels": [0, 1, 1, 0, 10**30]}, "int"),
    ],
)
def test_bad_evidence_is_unverifiable(evidence_for, claim, overrides, reason):
    _assert_unverifiable(_verify(claim, evidence_for(**overrides)), reason)


@pytest.mark.parametrize("make_claim", [_ece, _brier])
@pytest.mark.parametrize(
    "reported, status", [(5e-5, "verified"), (5.1e-5, "mismatch")]
)
def test_default_tolerance_boundary(evidence_for, make_claim, reported, status):
    # Perfect one-hot predictions, so both metrics are exactly 0.
    assert _verify(make_claim(reported), evidence_for(**PERFECT)).status == status


def test_custom_tolerance_is_used_and_recorded(evidence_for):
    result = _verify(_brier(0.1), evidence_for(**PERFECT), tolerance=0.125)
    assert (result.status, result.tolerance) == ("verified", 0.125)


def test_both_sources_give_equal_results(tmp_path):
    claims = [
        _ece(compute_ece(PROBS, LABELS)),
        _brier(1.9),
        _ece(0.1, metric_type="classwise_ece"),
    ]
    from_state = verify_calibration_claims(claims, _state_evidence(tmp_path))
    from_artifact = verify_calibration_claims(claims, _artifact_evidence(tmp_path))
    assert from_state == from_artifact
    assert [r.status for r in from_state] == ["verified", "mismatch", "unverifiable"]


@pytest.mark.parametrize(
    "tolerance",
    [
        -1e-6,
        -1,
        math.nan,
        math.inf,
        True,
        False,
        pytest.param(10**400, id="10**400"),
    ],
)
def test_unusable_tolerance_is_rejected(tmp_path, tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        _verify(_ece(0.1), _state_evidence(tmp_path), tolerance=tolerance)


@pytest.mark.parametrize(
    "reported, reason",
    [
        (None, "the report left this field empty"),
        (math.nan, "not a finite number"),
        (math.inf, "not a finite number"),
        ("0.1", "not a finite number"),
        (True, "not a finite number"),
        pytest.param(10**400, "not a finite number", id="10**400"),
    ],
)
def test_unusable_reported_value_is_unverifiable(tmp_path, reported, reason):
    _assert_unverifiable(_verify(_ece(reported), _state_evidence(tmp_path)), reason)


# --------------------------------------------------------------------------- #
# ExperimentState only
# --------------------------------------------------------------------------- #


def test_state_evidence_comes_from_the_best_run_not_the_last():
    state = _state(_run(0.9, **PERFECT), _run(0.4))
    result = _verify(_brier(0.0), build_calibration_evidence(state))
    assert result.status == "verified"


def test_best_run_without_probabilities_does_not_fall_back_to_another_run():
    state = _state(_run(0.9, probabilities=None), _run(0.4))
    result = _verify(_ece(0.1), build_calibration_evidence(state))
    _assert_unverifiable(result, "the best run records no probabilities")


def test_state_without_a_usable_run_is_unverifiable():
    result = _verify(_ece(0.1), build_calibration_evidence(_state()))
    _assert_unverifiable(result, "no run has a usable validation accuracy")


def test_partial_probabilities_are_unverifiable(tmp_path):
    result = _verify(_ece(0.1), _state_evidence(tmp_path, num_samples=9))
    _assert_unverifiable(result, "5 probability rows for 9 samples")


def test_backend_is_recorded_only_when_the_state_names_one(tmp_path):
    named = _state_evidence(tmp_path, backend="torch")
    assert _verify(_ece(0.1), named).backend == "torch"
    assert _verify(_ece(0.1), _state_evidence(tmp_path)).backend is None
    assert _verify(_ece(0.1), _artifact_evidence(tmp_path)).backend is None


# --------------------------------------------------------------------------- #
# Saved artifact only
# --------------------------------------------------------------------------- #


def test_calibration_report_is_verified_against_its_artifact(tmp_path):
    path = _write_artifact(tmp_path)
    report = build_calibration_report(
        load_probabilities_artifact(path), bootstrap_replicates=0, num_bins=5
    )
    report = json.loads(json.dumps(report))
    evidence = load_calibration_evidence(path)

    results = verify_calibration_claims(claims_from_calibration_report(report), evidence)
    assert [(r.metric_type, r.status) for r in results] == [
        (ECE, "verified"),
        (BRIER, "verified"),
    ]
    assert results[0].num_bins == 5

    report["summary"]["ece"] += 0.01
    report["summary"]["brier_formula"] = "something else"
    results = verify_calibration_claims(claims_from_calibration_report(report), evidence)
    assert [r.status for r in results] == ["mismatch", "unverifiable"]


def test_report_without_a_summary_is_unverifiable(tmp_path):
    results = verify_calibration_claims(
        claims_from_calibration_report({}), _artifact_evidence(tmp_path)
    )
    assert [r.status for r in results] == ["unverifiable"] * 2


@pytest.mark.parametrize(
    "content, reason",
    [
        (None, "No such file"),
        ("{not json", "Invalid JSON"),
        ('{"schema_version": 9}', "Unsupported schema_version"),
    ],
)
def test_unusable_artifact_file_is_unverifiable(tmp_path, content, reason):
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    _assert_unverifiable(_verify(_ece(0.1), load_calibration_evidence(path)), reason)


def test_non_list_labels_in_artifact_are_unverifiable(tmp_path):
    result = _verify(_ece(0.1), _artifact_evidence(tmp_path, true_labels=5))
    _assert_unverifiable(result, "the probability artifact is not usable")


# --------------------------------------------------------------------------- #
# Report and evidence must belong together
# --------------------------------------------------------------------------- #

RUN = {"training_run_id": "train_a", "checkpoint_sha256": "a" * 64, "seed": 0}
OTHER_RUN = {"training_run_id": "train_b", "checkpoint_sha256": "b" * 64, "seed": 1}
OTHER_PROBS = [[0.6, 0.4], [0.2, 0.8], [0.9, 0.1], [0.3, 0.7], [0.55, 0.45]]


def _run_state_evidence(tmp_path, run_metadata, **infer):
    if "inference_run_id" in run_metadata:
        infer.setdefault("run_id", run_metadata["inference_run_id"])
    run = _run(**infer)
    provenance = ProvenanceRecord(
        python_version="3",
        device="cpu",
        backend="torch",
        seed=run_metadata.get("seed"),
        architecture=ArchitectureSpec(name="cnn", family="cnn", input_shape=(8, 8)),
        training_config=TrainingConfig(loss="cross_entropy"),
    )
    run.train_result = TrainResult(
        run_id=run_metadata["training_run_id"],
        weights_path="w.pt",
        backend="torch",
        num_classes=2,
        weights_sha256=run_metadata.get("checkpoint_sha256"),
        provenance=provenance,
    )
    return build_calibration_evidence(_state(run))


def _run_artifact_evidence(tmp_path, run_metadata, **overrides):
    return _artifact_evidence(tmp_path, run_metadata=run_metadata, **overrides)


@pytest.fixture(
    params=[_run_state_evidence, _run_artifact_evidence], ids=["state", "artifact"]
)
def run_evidence(request, tmp_path):
    """Builds evidence that carries run provenance through either source."""
    return lambda metadata, **kw: request.param(tmp_path, metadata, **kw)


def _report_claims(tmp_path, **overrides):
    """Claims from the report built from an artifact with these fields."""
    artifact = load_probabilities_artifact(_write_artifact(tmp_path, **overrides))
    report = build_calibration_report(artifact, bootstrap_replicates=0)
    return claims_from_calibration_report(json.loads(json.dumps(report)))


@pytest.mark.parametrize("key", list(RUN))
# Unchecked, the same probabilities would be verified and the others a mismatch.
@pytest.mark.parametrize("probabilities", [PROBS, OTHER_PROBS], ids=["same", "other"])
def test_evidence_from_another_run_is_unverifiable(
    tmp_path, run_evidence, key, probabilities
):
    claims = _report_claims(tmp_path, run_metadata=RUN)
    evidence = run_evidence({**RUN, key: OTHER_RUN[key]}, probabilities=probabilities)
    results = verify_calibration_claims(claims, evidence)
    assert len(results) == 2
    for result in results:
        _assert_unverifiable(result, f"different {key} values")
        assert result.num_samples == 5


@pytest.mark.parametrize("probabilities", [PROBS, OTHER_PROBS], ids=["same", "other"])
def test_evidence_from_another_split_is_unverifiable(tmp_path, probabilities):
    claims = _report_claims(
        tmp_path,
        run_metadata=RUN,
        dataset={"class_names": ["a", "b"], "split": " Validation "},
    )
    evidence = _run_artifact_evidence(
        tmp_path,
        RUN,
        probabilities=probabilities,
        dataset={"class_names": ["a", "b"], "split": "test"},
    )
    for result in verify_calibration_claims(claims, evidence):
        _assert_unverifiable(result, "different split values: ' Validation ' and 'test'")


@pytest.mark.parametrize("probabilities", [PROBS, OTHER_PROBS], ids=["same", "other"])
def test_evidence_from_another_inference_run_is_unverifiable(
    tmp_path, run_evidence, probabilities
):
    claims = _report_claims(tmp_path, run_metadata={**RUN, "inference_run_id": "old"})
    evidence = run_evidence({**RUN, "inference_run_id": "new"}, probabilities=probabilities)
    for result in verify_calibration_claims(claims, evidence):
        _assert_unverifiable(result, "different inference_run_id values: 'old' and 'new'")


@pytest.mark.parametrize("report_split", ["val", "validation", " Validation "])
@pytest.mark.parametrize("evidence_split", ["val", "validation", " Validation "])
def test_validation_split_aliases_match(tmp_path, report_split, evidence_split):
    claims = _report_claims(
        tmp_path,
        run_metadata=RUN,
        dataset={"class_names": ["a", "b"], "split": report_split},
    )
    evidence = _run_artifact_evidence(
        tmp_path, RUN, dataset={"class_names": ["a", "b"], "split": evidence_split}
    )
    assert [r.status for r in verify_calibration_claims(claims, evidence)] == ["verified"] * 2


@pytest.mark.parametrize("report_split, evidence_split", [(None, "val"), ("val", None)])
def test_missing_split_is_not_a_conflict(tmp_path, report_split, evidence_split):
    claims = _report_claims(
        tmp_path,
        run_metadata=RUN,
        dataset={"class_names": ["a", "b"], "split": report_split},
    )
    evidence = _run_artifact_evidence(
        tmp_path, RUN, dataset={"class_names": ["a", "b"], "split": evidence_split}
    )
    assert [r.status for r in verify_calibration_claims(claims, evidence)] == ["verified"] * 2


SAMPLE_FILENAMES = ["a_0.npy", "b_1.npy", "b_2.npy", "a_3.npy", "a_4.npy"]
OTHER_FILENAMES = ["a_5.npy", "b_6.npy", "b_7.npy", "a_8.npy", "a_9.npy"]


@pytest.mark.parametrize("probabilities", [PROBS, OTHER_PROBS], ids=["same", "other"])
@pytest.mark.parametrize("filenames", [OTHER_FILENAMES, [*SAMPLE_FILENAMES[:-1], "a_9.npy"]])
def test_different_sample_filenames_are_unverifiable(tmp_path, probabilities, filenames):
    claims = _report_claims(
        tmp_path, run_metadata=RUN, schema_version=2, sample_filenames=SAMPLE_FILENAMES
    )
    evidence = _run_artifact_evidence(
        tmp_path, RUN, schema_version=2, probabilities=probabilities, sample_filenames=filenames
    )
    count = len(set(SAMPLE_FILENAMES) - set(filenames))
    for result in verify_calibration_claims(claims, evidence):
        _assert_unverifiable(result, "different sample_filenames")
        assert f"{count} only in the report" in result.reason
        assert f"{count} only in the evidence" in result.reason
        example = min(set(SAMPLE_FILENAMES) - set(filenames))
        assert example in result.reason
        assert all(name not in result.reason for name in set(SAMPLE_FILENAMES + filenames) - {example})


def test_sample_filenames_are_compared_without_order(tmp_path):
    claims = _report_claims(
        tmp_path, run_metadata=RUN, schema_version=2, sample_filenames=SAMPLE_FILENAMES
    )
    # Reorder complete rows, preserving each filename's label and probabilities.
    order = [4, 3, 2, 1, 0]
    filenames = [SAMPLE_FILENAMES[i] for i in order]
    evidence = _run_artifact_evidence(
        tmp_path, RUN, schema_version=2, sample_filenames=filenames,
        probabilities=[PROBS[i] for i in order], true_labels=[LABELS[i] for i in order],
    )
    assert all(claim.sample_filenames == SAMPLE_FILENAMES for claim in claims)
    assert evidence.sample_filenames == filenames
    assert [r.status for r in verify_calibration_claims(claims, evidence)] == ["verified"] * 2


@pytest.mark.parametrize(
    "report_names, evidence_names",
    [(None, SAMPLE_FILENAMES), (SAMPLE_FILENAMES, None), (None, None)],
)
def test_missing_sample_filenames_are_not_a_conflict(tmp_path, report_names, evidence_names):
    claims = _report_claims(tmp_path, run_metadata=RUN, sample_filenames=report_names)
    evidence = _run_artifact_evidence(tmp_path, RUN, sample_filenames=evidence_names)
    assert [r.status for r in verify_calibration_claims(claims, evidence)] == ["verified"] * 2


def test_live_evidence_without_sample_filenames_is_unchanged(tmp_path):
    claims = _report_claims(tmp_path, run_metadata=RUN, sample_filenames=SAMPLE_FILENAMES)
    evidence = _run_state_evidence(tmp_path, RUN)
    assert evidence.sample_filenames is None
    assert [r.status for r in verify_calibration_claims(claims, evidence)] == ["verified"] * 2


@pytest.mark.parametrize("malformed", ["a_0.npy", 123, {"a_0.npy": True}, [["a_0.npy"]], [1]])
@pytest.mark.parametrize("filenames", [SAMPLE_FILENAMES, None], ids=["named", "legacy"])
def test_malformed_report_sample_filenames_are_unverifiable(tmp_path, malformed, filenames):
    artifact = load_probabilities_artifact(_write_artifact(tmp_path, run_metadata=RUN))
    report = build_calibration_report(artifact, bootstrap_replicates=0)
    report["provenance"]["sample_filenames"] = malformed
    claims = claims_from_calibration_report(report)
    evidence = _run_artifact_evidence(tmp_path, RUN, sample_filenames=filenames)
    for result in verify_calibration_claims(claims, evidence):
        _assert_unverifiable(result, "sample_filenames must be a list of strings")


@pytest.mark.parametrize("report_id, evidence_id", [(None, "new"), ("old", None)])
def test_missing_inference_run_id_is_not_a_conflict(tmp_path, report_id, evidence_id):
    claims = _report_claims(tmp_path, run_metadata={**RUN, "inference_run_id": report_id})
    evidence = _run_artifact_evidence(tmp_path, {**RUN, "inference_run_id": evidence_id})
    assert [r.status for r in verify_calibration_claims(claims, evidence)] == ["verified"] * 2


def test_matching_inference_run_keeps_the_metric_comparison(tmp_path, run_evidence):
    metadata = {**RUN, "inference_run_id": "same"}
    ece, brier = _report_claims(
        tmp_path, run_metadata=metadata,
        dataset={"class_names": ["a", "b"], "split": "validation"},
    )
    wrong = replace(brier, reported=brier.reported + 0.01)
    results = verify_calibration_claims([ece, brier, wrong], run_evidence(metadata))
    assert [r.status for r in results] == ["verified", "verified", "mismatch"]


def test_different_sample_count_is_unverifiable(tmp_path, run_evidence):
    claims = _report_claims(
        tmp_path, run_metadata=RUN, probabilities=PROBS * 40, true_labels=LABELS * 40
    )
    evidence = run_evidence(RUN, probabilities=PROBS * 20, true_labels=LABELS * 20)
    for result in verify_calibration_claims(claims, evidence):
        _assert_unverifiable(
            result, "the report covers 200 samples, but the evidence contains 100"
        )
        assert result.num_samples == 100


def test_different_class_count_is_unverifiable(tmp_path, run_evidence):
    claims = _report_claims(
        tmp_path,
        run_metadata=RUN,
        dataset={"class_names": ["a", "b", "c"]},
        probabilities=[[*row, 0.0] for row in PROBS],
    )
    for result in verify_calibration_claims(claims, run_evidence(RUN)):
        _assert_unverifiable(
            result, "the report covers 3 classes, but the evidence contains 2"
        )


def test_matching_provenance_keeps_the_metric_comparison(tmp_path, run_evidence):
    ece, brier = _report_claims(tmp_path, run_metadata=RUN)
    wrong = replace(brier, reported=brier.reported + 0.01)
    results = verify_calibration_claims([ece, brier, wrong], run_evidence(RUN))
    assert [r.status for r in results] == ["verified", "verified", "mismatch"]


@pytest.mark.parametrize(
    "reported_run, evidence_run",
    [
        (None, None),
        ({}, {}),
        (RUN, {}),
        ({}, RUN),
        ({"training_run_id": "train_a", "seed": None}, RUN),
    ],
)
def test_missing_provenance_is_not_a_conflict(tmp_path, reported_run, evidence_run):
    claims = _report_claims(tmp_path, run_metadata=reported_run)
    evidence = _run_artifact_evidence(tmp_path, evidence_run)
    results = verify_calibration_claims(claims, evidence)
    assert [r.status for r in results] == ["verified"] * 2


def test_missing_field_does_not_hide_a_conflict_in_another(tmp_path, run_evidence):
    claims = _report_claims(tmp_path, run_metadata={"seed": 0})
    evidence = run_evidence({"training_run_id": "train_a", "seed": 1})
    for result in verify_calibration_claims(claims, evidence):
        _assert_unverifiable(result, "different seed values: 0 and 1")


def test_every_result_records_the_evidence_sample_count(evidence_for):
    claims = [_brier(compute_multiclass_brier(PROBS, LABELS)), _brier(1.9), _brier(None)]
    results = verify_calibration_claims(claims, evidence_for())
    assert [r.status for r in results] == ["verified", "mismatch", "unverifiable"]
    assert [r.num_samples for r in results] == [5, 5, 5]


def test_missing_evidence_has_no_sample_count(tmp_path, evidence_for):
    # Not taken from the count the report states.
    for claim in _report_claims(tmp_path):
        assert claim.num_samples == 5
        result = _verify(claim, evidence_for(probabilities=None))
        _assert_unverifiable(result, "probabilities")
        assert result.num_samples is None


@pytest.mark.parametrize(
    "probabilities, num_samples", [(None, None), (np.array([0.5]), 1)]
)
def test_malformed_hand_built_evidence_is_unverifiable(probabilities, num_samples):
    evidence = CalibrationEvidence(probabilities, np.array([0]))
    result = _verify(_brier(0.1), evidence)
    _assert_unverifiable(result, "2-D")
    assert result.num_samples == num_samples


def test_hand_built_evidence_may_use_plain_lists():
    claim = replace(_brier(compute_multiclass_brier(PROBS, LABELS)), num_samples=5)
    result = _verify(claim, CalibrationEvidence(PROBS, LABELS))
    assert (result.status, result.num_samples) == ("verified", 5)


# --------------------------------------------------------------------------- #
# Opt-in
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("method", ["write", "write_with_verification"])
def test_report_generation_does_not_verify_calibration(monkeypatch, method):
    def fail(*args, **kwargs):
        raise AssertionError("calibration verification must be requested explicitly")

    # Patched where it is defined and at the metric functions every path would use.
    for name in ("build_calibration_evidence", "verify_calibration_claims"):
        monkeypatch.setattr(verifier, name, fail)
    for name in ("compute_reliability_diagram", "compute_multiclass_brier"):
        monkeypatch.setattr(f"dlens.tools._calibration.{name}", fail)

    document = ReportDocument(
        reasoning="r", title="t", hypothesis="h", summary="s", conclusion="c"
    )

    def respond(messages, info):
        args = document.model_dump(mode="json")
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    agent = ReportAgent(model=FunctionModel(respond))
    result = asyncio.run(getattr(agent, method)(_state(_run())))
    report = result.output if method == "write" else result[0]
    assert report == document


@pytest.mark.parametrize(
    "claim_kwargs, evidence_seed, expected_field",
    [
        ({"run_metadata": {"seed": True}}, 1, "seed"),
        ({"run_metadata": {"seed": 1.0}}, 1, "seed"),
        ({"run_metadata": {"seed": 1}}, True, "seed"),
        ({"run_metadata": {"seed": 1}}, 1.0, "seed"),
        ({"run_metadata": {"seed": True}}, None, "seed"),
        ({"num_samples": True}, 1, "num_samples"),
        ({"num_samples": 3.0}, 1, "num_samples"),
        ({"num_classes": True}, 1, "num_classes"),
    ],
    ids=[
        "claim_seed_true",
        "claim_seed_float",
        "evidence_seed_true",
        "evidence_seed_float",
        "claim_seed_true_missing_evidence_seed",
        "num_samples_true",
        "num_samples_float",
        "num_classes_true",
    ],
)
def test_non_integer_metadata_fields_are_unverifiable(
    claim_kwargs, evidence_seed, expected_field
):
    evidence = CalibrationEvidence(
        probabilities=np.array([[1.0]]),
        true_labels=np.array([0]),
        run_metadata={"training_run_id": "r1", "checkpoint_sha256": "abcd", "seed": evidence_seed},
    )
    claim = CalibrationClaim(BRIER, 0.0, **claim_kwargs)
    _assert_unverifiable(_verify(claim, evidence), expected_field)

    matching = CalibrationClaim(
        BRIER, 0.0, num_samples=1, num_classes=1, run_metadata={"seed": 1}
    )
    matching_evidence = CalibrationEvidence(
        probabilities=np.array([[1.0]]),
        true_labels=np.array([0]),
        run_metadata={"training_run_id": "r1", "checkpoint_sha256": "abcd", "seed": 1},
    )
    assert _verify(matching, matching_evidence).status == "verified"


def test_ece_builds_reliability_diagram_once_and_skips_it_for_bad_binning(
    evidence_for, monkeypatch
):
    import dlens.tools._calibration as cal

    calls = 0
    orig = cal.compute_reliability_diagram

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(cal, "compute_reliability_diagram", counting)
    monkeypatch.setattr(verifier, "compute_reliability_diagram", counting)

    evidence = evidence_for()
    expected_ece = orig(PROBS, LABELS, num_bins=10)["ece"]
    calls = 0

    verified = _verify(_ece(expected_ece), evidence)
    assert verified.status == "verified"
    assert calls == 1

    calls = 0
    bad = _verify(_ece(expected_ece, binning="quantile"), evidence)
    _assert_unverifiable(bad, "incompatible ECE binning 'quantile'")
    assert calls == 0
