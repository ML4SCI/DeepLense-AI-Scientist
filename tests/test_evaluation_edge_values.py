"""Boundary tests for the evaluation helpers (issue #870).

Each test pins one comparison at its edge value, where flipping ``<`` to
``<=`` (or ``>`` to ``>=``) would change the documented result but left the
whole suite green on ``main``. Where helpful, the value just past the edge
is checked too, so both sides of the boundary are pinned.
"""

from __future__ import annotations

import math

import pytest

from dlens.schemas._downstream import InferResult
from dlens.schemas._report import ReportDocument
from dlens.tools._analysis import compute_analysis
from dlens.tools._rank_validity import (
    evaluate_ranking,
    paired_bootstrap_ci,
    spearman_rho,
)
from dlens.tools._report_verifier import ReportEvidence, verify_report_document
from dlens.tools._saliency import annulus_mask, integrated_gradients

X = [0.1, 0.4, 0.2, 0.9, 0.5]
Y = [0.2, 0.5, 0.1, 0.8, 0.6]


# --------------------------------------------------------------------------- #
# _rank_validity.py
# --------------------------------------------------------------------------- #


def test_spearman_rho_of_exactly_two_items():
    # L108: len(x) < 2 -- two items are enough for a defined rho.
    assert spearman_rho([1.0, 2.0], [10.0, 20.0]) == 1.0
    assert spearman_rho([1.0, 2.0], [20.0, 10.0]) == -1.0
    # Just past the edge: fewer than two items is nan, per the docstring.
    assert math.isnan(spearman_rho([1.0], [10.0]))


def test_paired_bootstrap_ci_with_n_boot_1():
    # L143: n_boot < 1 -- a single replicate is a positive integer.
    result = paired_bootstrap_ci(X, Y, n_boot=1)
    assert result is not None
    assert result["n_boot"] == 1
    assert result["n_valid"] == 1
    assert result["lo"] == result["hi"]  # one replicate: both bounds are it
    with pytest.raises(ValueError, match="n_boot must be a positive integer"):
        paired_bootstrap_ci(X, Y, n_boot=0)


def test_paired_bootstrap_ci_with_min_n_1():
    # L149: min_n < 1 -- 1 is a positive integer, so no error and an interval.
    result = paired_bootstrap_ci(X, Y, min_n=1, n_boot=200)
    assert result is not None
    assert result["n_boot"] == 200
    assert result["lo"] <= result["hi"]
    with pytest.raises(ValueError, match="min_n must be a positive integer"):
        paired_bootstrap_ci(X, Y, min_n=0, n_boot=200)


def test_evaluate_ranking_of_exactly_two_candidates():
    # L360: n >= 2 -- two evaluated candidates get agreement statistics.
    result = evaluate_ranking([0.9, 0.1], [0.8, 0.2], k=1, n_candidates_total=2)
    agreement = result["agreement_on_evaluated"]
    assert agreement["kendall_tau_b"] == 1.0
    assert agreement["spearman_rho"] == 1.0
    assert agreement["tau_ci95"] is None  # fewer than 5 candidates: no interval
    assert not any("fewer than 2" in w for w in result["warnings"])
    # Just past the edge: one candidate has no agreement statistics.
    one = evaluate_ranking([0.9], [0.8], k=1, n_candidates_total=1)
    assert one["agreement_on_evaluated"] == {}
    assert any("fewer than 2" in w for w in one["warnings"])


# --------------------------------------------------------------------------- #
# _analysis.py
# --------------------------------------------------------------------------- #


def test_compute_analysis_with_one_class():
    # L83: k < 1 -- a single class is analysable, not an error.
    infer = InferResult(
        run_id="r",
        num_samples=3,
        num_classes=1,
        predictions=[0, 0, 0],
        true_labels=[0, 0, 0],
    )
    result = compute_analysis(infer, class_names=["no_sub"])
    assert result.accuracy == 1.0
    assert result.confusion_matrix == [[3]]
    assert result.per_class["no_sub"]["support"] == 3.0
    # Just past the edge: zero classes are rejected.
    empty = InferResult(
        run_id="r", num_samples=1, num_classes=0, predictions=[0], true_labels=[0]
    )
    with pytest.raises(ValueError, match="num_classes must be >= 1"):
        compute_analysis(empty)


# --------------------------------------------------------------------------- #
# _saliency.py
# --------------------------------------------------------------------------- #


def test_integrated_gradients_with_steps_1():
    # L118: steps < 1 -- one Riemann step is a positive integer.
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(9, 2)).eval()
    image = [list(map(float, range(i * 3, i * 3 + 3))) for i in range(3)]
    image = [[v / 8 for v in row] for row in image]
    attribution, info = integrated_gradients(model, image, 1, steps=1)
    assert attribution.shape == (3, 3)
    assert set(info) == {"score", "baseline_score", "completeness_gap"}
    # Just past the edge: zero steps are rejected.
    with pytest.raises(ValueError, match="steps must be a positive integer"):
        integrated_gradients(model, image, 1, steps=0)


def test_annulus_mask_includes_pixel_exactly_halfwidth_from_ring():
    # L236: ... <= halfwidth_px -- the centre pixel is exactly 1 px from the
    # radius-1 ring, so halfwidth 1 includes all 9 pixels.
    mask = annulus_mask((3, 3), radius_px=1.0, halfwidth_px=1.0)
    assert int(mask.sum()) == 9
    assert mask[1, 1]  # the pixel exactly halfwidth_px from the ring
    # Just past the edge: with halfwidth 0.9 the centre (1 px away) is out,
    # while the edge and corner pixels (within 0.9 of the ring) stay in.
    narrower = annulus_mask((3, 3), radius_px=1.0, halfwidth_px=0.9)
    assert not narrower[1, 1]
    assert int(narrower.sum()) == 8


# --------------------------------------------------------------------------- #
# _report_verifier.py
# --------------------------------------------------------------------------- #


def test_verify_report_document_with_zero_accuracy_tolerance():
    # L64: accuracy_tolerance >= 0 -- zero tolerance accepts an exact match.
    report = ReportDocument(
        reasoning="r",
        title="t",
        hypothesis="h",
        summary="s",
        conclusion="c",
        best_accuracy=0.75,
        final_architecture="resnet18",
    )
    evidence = ReportEvidence(best_accuracy=0.75, final_architecture="resnet18")
    result = verify_report_document(report, evidence, accuracy_tolerance=0.0)
    assert result.verified == ("best_accuracy", "final_architecture")
    assert result.accuracy_tolerance == 0.0
    # Just past the edge on the value side: a mismatch is not verified.
    off = ReportDocument(
        reasoning="r",
        title="t",
        hypothesis="h",
        summary="s",
        conclusion="c",
        best_accuracy=0.76,
        final_architecture="resnet18",
    )
    result = verify_report_document(off, evidence, accuracy_tolerance=0.0)
    assert result.verified == ("final_architecture",)
    assert "best_accuracy" in result.mismatches
    # And a negative tolerance is still rejected.
    with pytest.raises(ValueError, match="accuracy_tolerance must be"):
        verify_report_document(report, evidence, accuracy_tolerance=-0.1)
