# tools/_analysis.py
"""Analysis tool for the Analysis Agent.

Pure, deterministic numpy evaluation of an ``InferResult`` against its ground-truth
labels — accuracy, confusion matrix, per-class precision/recall/F1/support, and a
macro one-vs-rest ROC AUC. Fully offline by construction (no model, no randomness),
so no separate mock backend is needed.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
from pydantic_ai import Agent, RunContext

from dlens.schemas._downstream import AnalysisResult, InferResult
from dlens.tools._calibration import _PROB_SUM_TOL


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks of ``values`` (1 = smallest) with ties sharing their average rank.

    The Mann-Whitney U statistic is only an unbiased AUC estimator when tied
    scores count 0.5 toward the win count, which corresponds to assigning the
    MEAN of the tied ordinal ranks to each tied element. Plain ordinal ranks
    (larger rank wins outright) bias one-vs-rest AUC whenever a positive and a
    negative sample score identically — e.g. argmax-degenerate or
    low-precision probability outputs — and the bias can cancel or compound
    across classes in the macro average.
    """
    values = np.asarray(values, dtype=np.float64)
    order = values.argsort(kind="mergesort")  # stable: deterministic on ties
    sorted_vals = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(1, values.size + 1)
    # Replace each tied group's ordinal ranks with their common average.
    i = 0
    while i < values.size:
        j = i
        while j + 1 < values.size and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return ranks


def _macro_auc(probs: np.ndarray, y: np.ndarray, k: int) -> Optional[float]:
    """Macro one-vs-rest ROC AUC via the rank (Mann-Whitney) statistic.

    Ties in the score column are given average ranks so that each tied
    positive/negative pair counts 0.5, matching the pairwise definition
    ``AUC = P(pos > neg) + 0.5 * P(pos == neg)``.
    """
    aucs: list[float] = []
    for c in range(k):
        pos = y == c
        n_pos, n_neg = int(pos.sum()), int((~pos).sum())
        if n_pos == 0 or n_neg == 0:
            continue
        ranks = _average_ranks(probs[:, c])
        aucs.append((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return float(np.mean(aucs)) if aucs else None


def _validate_infer_sample_count(infer: InferResult) -> None:
    """Reject a declared count that does not describe the prediction array."""
    prediction_count = len(infer.predictions)
    if infer.num_samples != prediction_count:
        raise ValueError(
            f"InferResult.num_samples ({infer.num_samples}) must match "
            f"InferResult.predictions length ({prediction_count})."
        )


def compute_analysis(infer: InferResult, class_names: Optional[list[str]] = None) -> AnalysisResult:
    """Evaluate predictions against ground truth into an :class:`AnalysisResult`."""
    if infer.true_labels is None:
        raise ValueError("AnalysisResult requires InferResult.true_labels to be set.")
    k = infer.num_classes
    if k < 1:
        raise ValueError(f"InferResult.num_classes must be >= 1, got {k}.")
    if class_names is not None:
        if len(class_names) != k:
            raise ValueError(
                f"class_names length ({len(class_names)}) must match InferResult.num_classes ({k})."
            )
        if len(set(class_names)) != len(class_names):
            raise ValueError(
                f"class_names must be distinct, got duplicates in {class_names!r}."
            )
    names = class_names if class_names is not None else [str(i) for i in range(k)]
    y = np.asarray(infer.true_labels)
    pred = np.asarray(infer.predictions)
    if y.ndim != 1 or pred.ndim != 1:
        raise ValueError(
            "InferResult.true_labels and InferResult.predictions must be 1-D sequences."
        )
    if y.size == 0 or pred.size == 0:
        raise ValueError("AnalysisResult requires at least one prediction and true label.")
    if y.size != pred.size:
        raise ValueError(
            f"InferResult.predictions length ({pred.size}) must match "
            f"InferResult.true_labels length ({y.size})."
        )
    _validate_infer_sample_count(infer)

    for values, field_name in ((y, "true_labels"), (pred, "predictions")):
        invalid = (values < 0) | (values >= k)
        if np.any(invalid):
            raise ValueError(
                f"InferResult.{field_name} contains class indices outside "
                f"[0, {k}): {values[invalid].tolist()}"
            )

    probs: Optional[np.ndarray] = None
    if infer.probabilities is not None:
        try:
            probs = np.asarray(infer.probabilities, dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"InferResult.probabilities must have shape ({y.size}, {k})."
            ) from exc
        if probs.shape != (y.size, k):
            raise ValueError(
                f"InferResult.probabilities shape {probs.shape} must match "
                f"({y.size}, {k})."
            )
        finite_mask = np.isfinite(probs)
        if not finite_mask.all():
            bad_row = int(np.flatnonzero(~finite_mask.all(axis=1))[0])
            warnings.warn(
                f"InferResult.probabilities contains non-finite values "
                f"(first bad row: {bad_row}); setting macro_auc to None.",
                RuntimeWarning,
                stacklevel=2,
            )
            probs = None

    if probs is not None:
        # Rows named probabilities must be probabilities: the calibration
        # validator rejects values outside [0, 1] and rows that do not sum
        # to ~1, but analysis accepted both, so a stale logits array (or
        # all-zero rows) still produced a normal-looking macro_auc summary.
        # Non-finite rows never reach here: they keep the warning path above.
        out_of_range = (probs < 0.0) | (probs > 1.0)
        if out_of_range.any():
            bad_row = int(np.flatnonzero(out_of_range.any(axis=1))[0])
            raise ValueError(
                f"InferResult.probabilities row {bad_row} contains values "
                "outside [0.0, 1.0]; probabilities must lie within [0.0, 1.0]."
            )
        row_sums = probs.sum(axis=1)
        bad_sum = ~np.isclose(row_sums, 1.0, rtol=0.0, atol=_PROB_SUM_TOL)
        if bad_sum.any():
            bad_row = int(np.flatnonzero(bad_sum)[0])
            raise ValueError(
                f"InferResult.probabilities row {bad_row} sums to "
                f"{row_sums[bad_row]:.6f}, expected ~1.0."
            )
        # Accuracy comes from predictions and macro AUC from probabilities, so
        # a prediction below its row's maximum means the two fields disagree
        # (rows out of order, or predictions from another run) and the summary
        # can claim total failure and perfect ranking at once. Ties are a
        # valid prediction. Mirrors the calibration validator.
        for idx in range(pred.size):
            pred_prob = float(probs[idx, int(pred[idx])])
            max_prob = float(probs[idx].max())
            if pred_prob < max_prob:
                raise ValueError(
                    f"InferResult.predictions[{idx}]={int(pred[idx])} "
                    f"({names[int(pred[idx])]!r}) has probability {pred_prob!r}, "
                    f"below the row maximum {max_prob!r}; "
                    "predictions must match the probability rows."
                )

    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1

    per_class: dict[str, dict[str, float]] = {}
    unrounded_recalls: dict[str, float] = {}
    for c in range(k):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        if tp + fn > 0:
            unrounded_recalls[names[c]] = recall
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[names[c]] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": float(int(cm[c, :].sum())),
        }

    accuracy = float((y == pred).mean())
    macro_auc = _macro_auc(probs, y, k) if probs is not None else None

    # Recall is undefined for a class with no samples, so it can't be the weakest.
    worst = (
        min(unrounded_recalls, key=unrounded_recalls.__getitem__)
        if unrounded_recalls
        else "-"
    )
    summary = (
        f"accuracy={accuracy:.3f}"
        + (f", macro_auc={macro_auc:.3f}" if macro_auc is not None else "")
        + f"; weakest recall on class '{worst}'."
    )
    return AnalysisResult(
        accuracy=accuracy,
        macro_auc=macro_auc,
        confusion_matrix=cm.tolist(),
        per_class=per_class,
        summary=summary,
    )


@dataclass
class AnalysisDeps:
    """Runtime dependencies for the analysis agent.

    The inference result is injected here rather than passed as a tool argument:
    for real datasets the prediction arrays are far too large to round-trip through
    the model context, and the numbers must not be LLM-transcribed anyway.
    """

    infer_result: InferResult
    class_names: Optional[list[str]] = None
    last_result: Optional[AnalysisResult] = None


def register_analysis_tool(agent: Agent) -> None:
    """Register the ``analyze_predictions`` tool onto ``agent``."""

    @agent.tool
    def analyze_predictions(ctx: RunContext[AnalysisDeps]) -> dict:
        """Compute accuracy, confusion matrix, per-class metrics and macro AUC for the
        inference result attached to this run. Takes no arguments."""
        result = compute_analysis(ctx.deps.infer_result, ctx.deps.class_names)
        ctx.deps.last_result = result
        return result.model_dump(mode="json")
