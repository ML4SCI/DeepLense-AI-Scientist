"""Tests for the edge value at each boundary of the evaluation helpers.

One test per boundary. Each pins the documented result at the limit, and, where
it helps, the result just past the limit, so flipping the comparison at that
line fails a test. Offline, CPU only.
"""

from __future__ import annotations

import numpy as np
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
from dlens.tools._saliency import annulus_mask

# Ten pairs with no ties, so a bootstrap replicate is rarely constant.
X10 = [0.1, 0.9, 0.4, 0.7, 0.2, 0.8, 0.5, 0.3, 0.6, 0.0]
Y10 = [0.2, 0.8, 0.3, 0.9, 0.1, 0.6, 0.7, 0.5, 0.4, 0.0]


def test_spearman_rho_is_defined_for_exactly_two_items():
    # The docstring reserves nan for fewer than two items.
    assert spearman_rho([1.0, 2.0], [10.0, 20.0]) == pytest.approx(1.0)
    assert spearman_rho([1.0, 2.0], [20.0, 10.0]) == pytest.approx(-1.0)


def test_bootstrap_accepts_one_replicate():
    # One replicate is the lower limit and must give an interval.
    ci = paired_bootstrap_ci(X10, Y10, n_boot=1)
    assert ci["n_boot"] == ci["n_valid"] + ci["n_undefined"] == 1
    assert -1.0 <= ci["lo"] <= ci["hi"] <= 1.0
    with pytest.raises(ValueError, match="n_boot"):
        paired_bootstrap_ci(X10, Y10, n_boot=0)


def test_bootstrap_accepts_min_n_of_one():
    # Two pairs are below the default min_n of 5, so min_n=1 must be the reason an
    # interval is attempted. min_valid_frac=0 keeps the replicate guard out of the way.
    ci = paired_bootstrap_ci(
        [0.1, 0.4], [0.2, 0.5], n_boot=200, min_n=1, min_valid_frac=0.0
    )
    assert ci is not None and ci["n_boot"] == 200
    with pytest.raises(ValueError, match="min_n"):
        paired_bootstrap_ci(X10, Y10, min_n=0)


def test_evaluate_ranking_reports_agreement_for_exactly_two_candidates():
    # Two evaluated candidates is the lower limit for agreement.
    rep = evaluate_ranking([0.9, 0.1], [0.8, 0.2], k=1, n_candidates_total=2)
    agreement = rep["agreement_on_evaluated"]
    assert agreement["kendall_tau_b"] == pytest.approx(1.0)
    assert agreement["spearman_rho"] == pytest.approx(1.0)
    assert not any("fewer than 2" in w for w in rep["warnings"])

    # One candidate is below the limit and has no agreement statistics.
    rep = evaluate_ranking([1.0], [0.5], k=1, n_candidates_total=1)
    assert rep["agreement_on_evaluated"] == {}
    assert any("fewer than 2" in w for w in rep["warnings"])


def test_compute_analysis_accepts_one_class():
    infer = InferResult(
        run_id="r",
        num_samples=3,
        num_classes=1,
        predictions=[0, 0, 0],
        true_labels=[0, 0, 0],
    )
    result = compute_analysis(infer, class_names=["no_sub"])
    assert result.accuracy == pytest.approx(1.0)
    assert result.confusion_matrix == [[3]]

    zero = InferResult(
        run_id="r", num_samples=0, num_classes=0, predictions=[], true_labels=[]
    )
    with pytest.raises(ValueError, match="num_classes must be >= 1"):
        compute_analysis(zero)


def test_integrated_gradients_accepts_one_step():
    pytest.importorskip("torch")
    from torch import nn

    from dlens.tools._saliency import integrated_gradients

    model = nn.Sequential(nn.Flatten(), nn.Linear(9, 2)).eval()
    image = np.arange(9, dtype=np.float32).reshape(3, 3) / 8
    with pytest.raises(ValueError, match="steps"):
        integrated_gradients(model, image, 1, steps=0)
    attribution, _ = integrated_gradients(model, image, 1, steps=1)
    assert attribution.shape == image.shape
    assert np.isfinite(attribution).all()


def test_annulus_mask_includes_pixels_exactly_halfwidth_from_the_ring():
    # Radius 1, halfwidth 1: the centre pixel is exactly 1 px from the ring, so
    # the whole 3x3 image is inside.
    mask = annulus_mask((3, 3), radius_px=1, halfwidth_px=1)
    assert mask.sum() == 9

    # Radius 0: the centre and the four axial neighbours are at most halfwidth_px
    # away and inside; the four diagonals are sqrt(2) px away and outside.
    mask = annulus_mask((3, 3), radius_px=0, halfwidth_px=1)
    assert mask.sum() == 5
    assert mask[0, 1] and not mask[0, 0]


def test_report_verifier_accepts_zero_tolerance():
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

    # Zero is strict: any difference is a mismatch.
    reported = report.model_copy(update={"best_accuracy": 0.76})
    result = verify_report_document(reported, evidence, accuracy_tolerance=0.0)
    assert result.verified == ("final_architecture",)
