"""Offline tests for deterministic report verification (issue #617)."""

from __future__ import annotations

import asyncio
import math

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.run import AgentRunResult

from dlens.agents._report import ReportAgent
from dlens.schemas._downstream import AnalysisResult, InferResult
from dlens.schemas._experiment import ExperimentRun, ExperimentState
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec
from dlens.schemas._report import ReportDocument
from dlens.tools._report_verifier import (
    Mismatch,
    ReportEvidence,
    build_report_evidence,
    verify_report_document,
)

NO_RUN = "no run has a usable validation accuracy"
NO_ARCH = "the best run records no architecture name"
BOTH = ("best_accuracy", "final_architecture")


def _state(*runs: tuple[float | None, str | None]) -> ExperimentState:
    """One run per ``(val_accuracy, architecture_name)``; ``None`` omits that part."""
    state = ExperimentState(hypothesis="h", max_iterations=max(len(runs), 1))
    for i, (accuracy, name) in enumerate(runs):
        state.runs.append(
            ExperimentRun(
                iteration=i,
                architecture=None
                if name is None
                else ArchitectureSpec(
                    name=name, family=ArchFamily.RESNET, input_shape=(8, 8)
                ),
                infer_result=InferResult(
                    run_id=f"i{i}",
                    num_samples=4,
                    num_classes=2,
                    predictions=[0] * 4,
                    true_labels=[0] * 4,
                    accuracy=0.99,  # must never be used as evidence
                ),
                analysis_result=None
                if accuracy is None
                else AnalysisResult(
                    accuracy=accuracy,
                    confusion_matrix=[],
                    per_class={},
                    summary="s",
                ),
            )
        )
    return state


def _report(accuracy: float | None, architecture: str | None) -> ReportDocument:
    return ReportDocument(
        reasoning="r",
        title="t",
        hypothesis="h",
        summary="s",
        conclusion="c",
        best_accuracy=accuracy,
        final_architecture=architecture,
    )


EVIDENCE = ReportEvidence(best_accuracy=11 / 15, final_architecture="resnet18")


def _verify(accuracy, architecture, evidence=EVIDENCE, **kwargs):
    return verify_report_document(_report(accuracy, architecture), evidence, **kwargs)


def test_correct_report_verifies_both_fields():
    result = _verify(11 / 15, "resnet18")
    assert result.verified == BOTH
    assert result.mismatches == {}
    assert result.unverifiable == {}
    assert result.accuracy_tolerance == 5e-5


def test_both_fields_wrong_keep_expected_and_reported():
    result = _verify(0.99, "vit_huge")
    assert result.verified == ()
    assert result.mismatches == {
        "best_accuracy": Mismatch(expected=11 / 15, reported=0.99),
        "final_architecture": Mismatch(expected="resnet18", reported="vit_huge"),
    }
    assert result.unverifiable == {}


@pytest.mark.parametrize(
    "reported, verified", [(0.7333, True), (0.733, False), (0.7334, False)]
)
def test_default_tolerance_accepts_four_decimal_rounding_only(reported, verified):
    result = _verify(reported, "resnet18")
    assert ("best_accuracy" in result.verified) is verified
    assert ("best_accuracy" in result.mismatches) is not verified
    assert "final_architecture" in result.verified


@pytest.mark.parametrize(
    "reported, verified",
    [
        (0.5 + 0.0625, True),
        (0.5 + 0.125, True),
        (0.5 + 0.1875, False),
        (0.5 - 0.125, True),
    ],
)
def test_tolerance_boundary_is_inclusive(reported, verified):
    # Binary fractions, so the difference at the boundary is exact.
    evidence = ReportEvidence(best_accuracy=0.5, final_architecture="resnet18")
    result = _verify(reported, "resnet18", evidence, accuracy_tolerance=0.125)
    assert ("best_accuracy" in result.verified) is verified
    assert result.accuracy_tolerance == 0.125


@pytest.mark.parametrize("expected", [1 / 32, 117 / 160])
def test_default_tolerance_accepts_exact_half_step_rounding(expected):
    # Off by exactly 5e-5 on paper; float subtraction lands a few 1e-18 above it.
    evidence = ReportEvidence(best_accuracy=expected, final_architecture="resnet18")
    result = _verify(round(expected, 4), "resnet18", evidence)
    assert "best_accuracy" in result.verified


@pytest.mark.parametrize("reported, verified", [(5e-5, True), (5.1e-5, False)])
def test_default_tolerance_boundary(reported, verified):
    evidence = ReportEvidence(best_accuracy=0.0, final_architecture="resnet18")
    result = _verify(reported, "resnet18", evidence)
    assert ("best_accuracy" in result.verified) is verified
    assert ("best_accuracy" in result.mismatches) is not verified


@pytest.mark.parametrize(
    "tolerance",
    [
        -1e-6,
        math.nan,
        math.inf,
        True,
        False,
        pytest.param(10**400, id="10**400"),
    ],
)
def test_unusable_tolerance_is_rejected(tolerance):
    with pytest.raises(ValueError, match="accuracy_tolerance"):
        _verify(0.99, "resnet18", accuracy_tolerance=tolerance)


@pytest.mark.parametrize(
    "reported, reason",
    [
        (None, "the report left this field empty"),
        (math.nan, "the reported accuracy is not finite"),
        (math.inf, "the reported accuracy is not finite"),
    ],
)
def test_unusable_reported_accuracy_is_unverifiable(reported, reason):
    result = _verify(reported, "resnet18")
    assert result.unverifiable == {"best_accuracy": reason}
    assert result.verified == ("final_architecture",)
    assert result.mismatches == {}


@pytest.mark.parametrize(
    "reported",
    [True, pytest.param(10**400, id="10**400")],
)
def test_unvalidated_reported_accuracy_is_unverifiable(reported):
    report = ReportDocument.model_construct(
        reasoning="r",
        title="t",
        hypothesis="h",
        summary="s",
        conclusion="c",
        best_accuracy=reported,
        final_architecture="resnet18",
    )
    evidence = ReportEvidence(best_accuracy=1.0, final_architecture="resnet18")
    result = verify_report_document(report, evidence)
    assert result.unverifiable == {"best_accuracy": "the reported accuracy is not finite"}
    assert result.verified == ("final_architecture",)
    assert result.mismatches == {}


@pytest.mark.parametrize(
    "expected",
    [
        None,
        math.nan,
        math.inf,
        True,
        pytest.param(10**400, id="10**400"),
    ],
)
def test_unusable_expected_accuracy_is_unverifiable(expected):
    evidence = ReportEvidence(best_accuracy=expected, final_architecture="resnet18")
    result = _verify(0.7, "resnet18", evidence)
    assert result.unverifiable == {"best_accuracy": NO_RUN}
    assert result.verified == ("final_architecture",)


@pytest.mark.parametrize(
    "reported, verified",
    [
        ("resnet18", True),
        (" resnet18 \n", True),
        ("ResNet18", False),
        ("ResNet-18", False),
        ("resnet18 was beaten by vit", False),
    ],
)
def test_architecture_is_compared_exactly_after_strip(reported, verified):
    result = _verify(11 / 15, reported)
    assert ("final_architecture" in result.verified) is verified
    expected = (
        {}
        if verified
        else {"final_architecture": Mismatch(expected="resnet18", reported=reported)}
    )
    assert result.mismatches == expected


@pytest.mark.parametrize("reported", [None, "", "   "])
def test_empty_reported_architecture_is_unverifiable(reported):
    result = _verify(0.99, reported)
    assert result.unverifiable == {
        "final_architecture": "the report left this field empty"
    }
    assert list(result.mismatches) == ["best_accuracy"]
    assert result.verified == ()


def test_missing_evidence_is_reported_before_an_empty_report_field():
    result = _verify(None, None, build_report_evidence(_state()))
    assert result.unverifiable == {
        "best_accuracy": NO_RUN,
        "final_architecture": NO_RUN,
    }
    assert result.verified == ()
    assert result.mismatches == {}


def test_non_finite_expected_accuracy_gives_no_run_reason_for_both_fields():
    result = _verify(0.9, "resnet18", ReportEvidence(math.nan, None))
    assert result.unverifiable == {
        "best_accuracy": NO_RUN,
        "final_architecture": NO_RUN,
    }
    assert result.verified == ()
    assert result.mismatches == {}


@pytest.mark.parametrize("name", [None, "  "])
def test_best_run_without_architecture_name(name):
    result = _verify(0.5, "resnet18", build_report_evidence(_state((0.5, name))))
    assert result.verified == ("best_accuracy",)
    assert result.unverifiable == {"final_architecture": NO_ARCH}


@pytest.mark.parametrize("runs", [(), ((None, "resnet18"),), ((math.nan, "resnet18"),)])
def test_no_usable_run_yields_no_evidence(runs):
    assert build_report_evidence(_state(*runs)) == ReportEvidence(None, None)


def test_evidence_comes_from_the_best_run_not_the_last():
    state = _state((0.6, "resnet34"), (0.8, "resnet18"), (0.4, "vit"))
    assert build_report_evidence(state) == ReportEvidence(0.8, "resnet18")


def test_evidence_keeps_the_earliest_run_on_a_tie():
    state = _state((0.8, "resnet18"), (0.8, "resnet34"))
    assert build_report_evidence(state).final_architecture == "resnet18"


@pytest.mark.parametrize("name", ["", "  "])
def test_blank_expected_architecture_is_unverifiable(name):
    evidence = ReportEvidence(best_accuracy=0.5, final_architecture=name)
    result = _verify(0.5, "resnet18", evidence)
    assert result.unverifiable == {"final_architecture": NO_ARCH}
    assert result.mismatches == {}


# --------------------------------------------------------------------------- #
# ReportAgent integration
# --------------------------------------------------------------------------- #


def _agent(document: ReportDocument, calls: list[int]) -> ReportAgent:
    def respond(messages, info):
        calls.append(1)
        args = document.model_dump(mode="json")
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    return ReportAgent(model=FunctionModel(respond))


@pytest.mark.parametrize(
    "state, outcome",
    [
        (_state((11 / 15, "resnet18")), "mismatches"),
        (_state(), "unverifiable"),
    ],
)
def test_write_with_verification_returns_the_unchanged_report(state, outcome):
    document, calls = _report(0.99, "vit_huge"), []
    report, verification = asyncio.run(
        _agent(document, calls).write_with_verification(state)
    )
    assert report == document
    assert set(getattr(verification, outcome)) == set(BOTH)
    assert verification.verified == ()
    assert len(calls) == 1


def test_write_with_verification_verifies_a_correct_report():
    document = _report(11 / 15, "resnet18")
    state = _state((11 / 15, "resnet18"))
    report, verification = asyncio.run(
        _agent(document, []).write_with_verification(state)
    )
    assert report == document
    assert verification.verified == BOTH


def test_write_does_not_verify(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("write() must not verify")

    monkeypatch.setattr("dlens.agents._report.build_report_evidence", fail)
    monkeypatch.setattr("dlens.agents._report.verify_report_document", fail)
    document = _report(0.99, "vit_huge")
    result = asyncio.run(_agent(document, []).write(_state((0.5, "resnet18"))))
    assert isinstance(result, AgentRunResult)
    assert result.output == document
