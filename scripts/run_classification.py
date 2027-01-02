"""REAL end-to-end classification pipeline on DeepLense data — no mocks.

Agents (LLM reasoning) run on the given OpenAI model; training/inference run
locally with torch (MPS/CPU):

    dataset -> ModelDesignAgent (recommends architecture + hyperparameters)
            -> TrainAgent   (real CNN training, torch)
            -> InferAgent   (real predictions on the held-out val split)
            -> AnalysisAgent (accuracy, macro AUC, confusion matrix, per-class P/R/F1)

Authoritative numbers are taken from each agent's deps-backed ``last_result``
(computed by the tools), never from LLM-transcribed text.

Usage:
    OPENAI_API_KEY=... uv run python scripts/run_classification.py \
        --data-root ~/data/model1 --classes no_sub,cdm,axion --model gpt-5.2

    # Optionally save per-sample validation probabilities beside the results JSON:
    OPENAI_API_KEY=... uv run python scripts/run_classification.py \
        --data-root ~/data/model1 --classes no_sub,cdm,axion --save-probabilities
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

from dlens.agents._analysis import AnalysisAgent
from dlens.agents._inference import InferAgent
from dlens.agents._model_design import ModelDesignAgent, ModelDesignReport
from dlens.agents._models import OpenAIModel
from dlens.config import needs_responses_api
from dlens.agents._train import TrainAgent
from dlens.schemas._downstream import AnalysisResult, DatasetRef, InferResult, TrainResult
from dlens.schemas._model_design import (
    ArchitectureSpec,
    DatasetCharacteristics,
    TaskType,
    TrainingConfig,
)
from dlens.tools._calibration import validate_probabilities_payload
from dlens.tools._console import escape_unencodable_stdout
from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend
from dlens.tools._training import _iter_class_files
from dlens.tools._training import build_dataset_ref as _ref
from dlens.tools._training import require_distinct_dirs

def _build_openai_model(model_id: str):
    """Build the OpenAI model for an id (gpt-5.6* needs the Responses API)."""
    if needs_responses_api(model_id):
        from pydantic_ai.models.openai import OpenAIResponsesModel

        return OpenAIResponsesModel(model_id)
    return OpenAIModel(model_name=model_id)

RULE = "-" * 68
_PROB_SUM_TOL = 1e-3


def _sample_filenames_for_dataset(dataset: DatasetRef, classes: Sequence[str]) -> list[str]:
    """Return per-sample basenames in exact inference discovery order."""
    return [
        os.path.basename(fp)
        for _, files in _iter_class_files(dataset.root, classes)
        for fp in files
    ]


def _probabilities_output_path(out_path: str | Path) -> Path:
    """Derive the sibling ``*_probabilities.json`` path from ``out_path``."""
    path = Path(out_path)
    suffix = path.suffix or ".json"
    return path.with_name(f"{path.stem}_probabilities{suffix}")


def _build_probabilities_payload(
    *,
    infer_result: InferResult | None,
    train_result: TrainResult,
    architecture: ArchitectureSpec,
    training_config: TrainingConfig,
    dataset: DatasetRef,
    classes: list[str],
    model_name: str,
    split: str = "validation",
    sample_filenames: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate and assemble the per-sample probability artifact payload."""
    if infer_result is None:
        raise ValueError(
            "Cannot save probabilities: inference did not populate InferAgent.last_result."
        )
    probs = infer_result.probabilities
    if probs is None:
        raise ValueError(
            "Cannot save probabilities: InferResult.probabilities is None."
        )

    num_samples = infer_result.num_samples
    num_classes = infer_result.num_classes
    if num_samples < 1:
        raise ValueError(
            f"Cannot save probabilities: num_samples must be positive, got {num_samples}."
        )
    if num_classes < 1:
        raise ValueError(
            f"Cannot save probabilities: num_classes must be positive, got {num_classes}."
        )
    if len(classes) != num_classes:
        raise ValueError(
            f"Cannot save probabilities: class count ({len(classes)}) does not match "
            f"InferResult.num_classes ({num_classes})."
        )
    if len(probs) != num_samples:
        raise ValueError(
            f"Cannot save probabilities: expected {num_samples} probability rows, "
            f"got {len(probs)}."
        )
    if len(infer_result.predictions) != num_samples:
        raise ValueError(
            f"Cannot save probabilities: expected {num_samples} predictions, "
            f"got {len(infer_result.predictions)}."
        )
    if infer_result.true_labels is None or len(infer_result.true_labels) != num_samples:
        got_labels = (
            "None" if infer_result.true_labels is None else len(infer_result.true_labels)
        )
        raise ValueError(
            f"Cannot save probabilities: expected {num_samples} true_labels, got {got_labels}."
        )

    validated_labels: list[int] = []
    for idx, t in enumerate(infer_result.true_labels):
        if isinstance(t, bool) or not isinstance(t, int):
            raise ValueError(
                f"Cannot save probabilities: true_labels[{idx}] must be an integer, got {t!r}."
            )
        if t < 0 or t >= num_classes:
            raise ValueError(
                f"Cannot save probabilities: true_labels[{idx}]={t} is outside [0, {num_classes})."
            )
        validated_labels.append(int(t))

    validated_probs: list[list[float]] = []
    for row_idx, row in enumerate(probs):
        if len(row) != num_classes:
            raise ValueError(
                f"Cannot save probabilities: row {row_idx} has {len(row)} values, "
                f"expected {num_classes}."
            )
        row_floats: list[float] = []
        for col_idx, val in enumerate(row):
            if isinstance(val, bool):
                raise ValueError(
                    f"Cannot save probabilities: non-numeric probability at ({row_idx}, {col_idx})."
                )
            fval = float(val)
            if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
                raise ValueError(
                    f"Cannot save probabilities: invalid probability {val!r} at "
                    f"({row_idx}, {col_idx}); expected finite value in [0, 1]."
                )
            row_floats.append(fval)
        row_sum = sum(row_floats)
        if not math.isclose(row_sum, 1.0, rel_tol=0.0, abs_tol=_PROB_SUM_TOL):
            raise ValueError(
                f"Cannot save probabilities: row {row_idx} sums to {row_sum:.6f}, "
                "expected approximately 1.0."
            )
        validated_probs.append(row_floats)

    filenames = (
        list(sample_filenames)
        if sample_filenames is not None
        else _sample_filenames_for_dataset(dataset, classes)
    )
    if len(filenames) != num_samples:
        raise ValueError(
            f"Cannot save probabilities: expected {num_samples} sample_filenames, "
            f"got {len(filenames)}."
        )
    longer_prefixes = [
        tuple(
            os.path.normcase(f"{other}_")
            for other in classes
            if os.path.normcase(other).startswith(os.path.normcase(f"{cls_name}_"))
        )
        for cls_name in classes
    ]
    validated_filenames: list[str] = []
    for idx, name in enumerate(filenames):
        if (
            not isinstance(name, str)
            or not name.strip()
            or os.path.basename(name) != name
            or "/" in name
            or "\\" in name
        ):
            raise ValueError(
                f"Cannot save probabilities: invalid sample filename {name!r} at index {idx}."
            )
        label_idx = validated_labels[idx]
        expected_prefix = f"{classes[label_idx]}_"
        if not name.startswith(expected_prefix):
            raise ValueError(
                f"Cannot save probabilities: sample_filenames[{idx}]={name!r} does not "
                f"match true_labels[{idx}]={label_idx} (expected prefix {expected_prefix!r})."
            )
        if longer_prefixes[label_idx] and os.path.normcase(name).startswith(
            longer_prefixes[label_idx]
        ):
            raise ValueError(
                f"Cannot save probabilities: sample_filenames[{idx}]={name!r} matches a "
                f"longer class prefix and cannot belong to true_labels[{idx}]={label_idx} "
                f"({classes[label_idx]!r})."
            )
        validated_filenames.append(name)

    payload = {
        "schema_version": 2,
        "run_metadata": {
            "training_run_id": train_result.run_id,
            "inference_run_id": infer_result.run_id,
            "inference_backend": infer_result.backend,
            "model": model_name,
            "architecture": architecture.model_dump(mode="json"),
            "training_config": training_config.model_dump(mode="json"),
        },
        "dataset": {
            "split": split,
            "num_samples": num_samples,
            "num_classes": num_classes,
            "class_names": list(classes),
            "class_to_index": {name: idx for idx, name in enumerate(classes)},
            "image_shape": list(dataset.image_shape),
        },
        "sample_indices": list(range(num_samples)),
        "sample_filenames": validated_filenames,
        "probabilities": validated_probs,
        "predictions": [int(p) for p in infer_result.predictions],
        "true_labels": validated_labels,
    }
    validate_probabilities_payload(payload)
    return payload


def _save_probabilities_json(out_path: str | Path, payload: dict[str, Any]) -> Path:
    """Write validated probability artifact beside ``out_path``."""
    prob_path = _probabilities_output_path(out_path)
    prob_path.parent.mkdir(parents=True, exist_ok=True)
    with open(prob_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    return prob_path


_T = TypeVar("_T")


def _require_result(
    result: _T | None,
    agent_name: str,
    tool_name: str,
    stage_label: str,
) -> _T:
    """Ensure an agent populated its ``last_result`` by calling its required tool."""
    if result is None:
        raise RuntimeError(
            f"{agent_name} finished without calling {tool_name}, so there is no {stage_label} result."
        )
    return result
    

def _results_payload(
    dataset: dict[str, Any],
    design: ModelDesignReport,
    train_result: TrainResult | None,
    infer_result: InferResult | None,
    analysis_result: AnalysisResult | None,
) -> dict[str, Any]:
    """Assemble the results JSON from the stages that finished."""
    payload = {"dataset": dataset, "design": design.model_dump(mode="json")}
    if train_result is not None:
        payload["train"] = train_result.model_dump(mode="json")
    if infer_result is not None:
        payload["infer_summary"] = {
            "num_samples": infer_result.num_samples,
            "accuracy": infer_result.accuracy,
        }
    if analysis_result is not None:
        payload["analysis"] = analysis_result.model_dump(mode="json")
    return payload


def _save_partial(out: str, payload: dict[str, Any], exc: Exception) -> None:
    """Save what finished beside ``out``, so an earlier complete result is kept."""
    root, ext = os.path.splitext(out)
    path = (root if ext.lower() == ".json" else out) + ".partial.json"
    payload.update(completed=False, error_class=type(exc).__name__)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\npartial results -> {path}")


async def main() -> int:
    escape_unencodable_stdout()
    p = argparse.ArgumentParser(description="Real DeepLense classification pipeline")
    p.add_argument("--data-root", type=os.path.expanduser, required=True, help="Dir containing train/ and val/.")
    p.add_argument("--classes", default="no_sub,cdm,axion")
    p.add_argument("--model", default="gpt-5.2", help="OpenAI model for the agents' reasoning.")
    p.add_argument("--out-json", type=os.path.expanduser, default=None, help="Where to write the results JSON.")
    p.add_argument(
        "--save-probabilities",
        action="store_true",
        help="Save per-sample inference probabilities to a separate JSON file.",
    )
    args = p.parse_args()
    train_path = os.path.join(args.data_root, "train")
    val_path = os.path.join(args.data_root, "val")
    require_distinct_dirs(p, "train/", train_path, "val/", val_path)

    classes = [c.strip() for c in args.classes.split(",")]
    if not all(classes) or len(set(classes)) != len(classes):
        p.error("--classes must contain unique, nonempty class names")
    if not os.path.isdir(args.data_root):
        p.error(f"--data-root does not exist or is not a directory: {args.data_root}")

    out = args.out_json or os.path.join(args.data_root, "pipeline_results.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    if os.path.isdir(out):
        p.error(
            f"argument --out-json: {out} is a directory; "
            f"pass a file path such as {os.path.join(out, 'results.json')}"
        )

    train_ref = _ref(train_path, classes)
    val_ref = _ref(val_path, classes)
    llm = _build_openai_model(args.model)

    print(RULE)
    print(f"  dataset: {train_ref.num_samples} train / {val_ref.num_samples} val, "
          f"{len(classes)} classes {classes}, {train_ref.image_shape} px")
    print(f"  agents on: {args.model} | training: torch")
    print(RULE)

    # 1. Model design (gpt reasons over dataset characteristics)
    chars = DatasetCharacteristics(
        task=TaskType.CLASSIFICATION,
        image_shape=train_ref.image_shape,
        channels=1,
        num_classes=len(classes),
        num_samples=train_ref.num_samples,
    )
    t0 = time.monotonic()
    design = await ModelDesignAgent(model=llm).design(chars)
    arch = design.output.architecture
    cfg = design.output.training_config
    print(f"\n[1] ModelDesign ({time.monotonic()-t0:.0f}s): {arch.name} ({arch.family}), "
          f"lr={cfg.learning_rate}, batch={cfg.batch_size}, epochs={cfg.epochs}, loss={cfg.loss}")
    print(f"    reasoning: {design.output.reasoning[:200]}")

    dataset = {"train": train_ref.num_samples, "val": val_ref.num_samples,
               "classes": classes, "image_shape": list(train_ref.image_shape)}
    train_agent = infer_agent = analysis_agent = None
    try:
        # 2. Real training
        t0 = time.monotonic()
        train_agent = TrainAgent(
            model=llm, backend=TorchTrainBackend(output_root=os.path.join(args.data_root, "runs"))
        )
        await train_agent.train(train_ref, arch, cfg)
        tr = _require_result(train_agent.last_result, "TrainAgent", "train_model", "training")
        print(f"\n[2] Train ({time.monotonic()-t0:.0f}s): run={tr.run_id} backend={tr.backend} "
              f"metrics={tr.metrics}")

        # 3. Real inference on held-out val
        t0 = time.monotonic()
        infer_agent = InferAgent(model=llm, backend=TorchInferBackend())
        await infer_agent.infer(tr.weights_path, val_ref)
        ir = _require_result(infer_agent.last_result, "InferAgent", "run_inference", "inference")
        print(f"\n[3] Infer ({time.monotonic()-t0:.0f}s): {ir.num_samples} samples, "
              f"val accuracy={ir.accuracy:.4f}")

        # 4. Analysis
        t0 = time.monotonic()
        analysis_agent = AnalysisAgent(model=llm)
        report = await analysis_agent.analyze(ir, class_names=classes)
        ar = _require_result(analysis_agent.last_result, "AnalysisAgent", "analyze_predictions", "analysis")
        print(f"\n[4] Analysis ({time.monotonic()-t0:.0f}s): {ar.summary}")
        auc_str = f"{ar.macro_auc:.4f}" if ar.macro_auc is not None else "n/a"
        print(f"    accuracy={ar.accuracy:.4f}  macro_auc={auc_str}")
        print(f"    confusion={ar.confusion_matrix}")
        for name, m in ar.per_class.items():
            print(f"    {name:<8} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} n={int(m['support'])}")
        print(f"    agent message: {report.output.message}")
    except Exception as exc:
        partial = _results_payload(
            dataset,
            design.output,
            getattr(train_agent, "last_result", None),
            getattr(infer_agent, "last_result", None),
            getattr(analysis_agent, "last_result", None),
        )
        _save_partial(out, partial, exc)
        raise

    payload = _results_payload(dataset, design.output, tr, ir, ar)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nresults -> {out}")

    if args.save_probabilities:
        prob_payload = _build_probabilities_payload(
            infer_result=ir,
            train_result=tr,
            architecture=arch,
            training_config=cfg,
            dataset=val_ref,
            classes=classes,
            model_name=args.model,
            sample_filenames=_sample_filenames_for_dataset(val_ref, classes),
        )
        prob_out = _save_probabilities_json(out, prob_payload)
        print(f"probabilities -> {prob_out}")
    print(RULE)
    print("  PIPELINE COMPLETE (real data, real training, real metrics)")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
