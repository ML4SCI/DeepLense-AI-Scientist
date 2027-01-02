# tests/test_run_classification.py
"""Offline regression tests for scripts/run_classification.py (--save-probabilities)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic_ai.exceptions import ModelHTTPError

from dlens.agents._analysis import AnalysisReport
from dlens.agents._model_design import ModelDesignReport
from dlens.schemas._downstream import (
    AnalysisResult,
    DatasetRef,
    InferResult,
    TrainResult,
)
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from scripts import run_classification


def _sample_objects(
    tmp_path: Path,
    *,
    classes: list[str] | None = None,
    probabilities: list[list[float]] | None = None,
    predictions: list[int] | None = None,
    true_labels: list[int] | None = None,
    num_samples: int = 4,
):
    class_list = classes or ["no_sub", "cdm", "axion"]
    k = len(class_list)
    train_ref = DatasetRef(
        root=str(tmp_path / "train"),
        class_names=class_list,
        image_shape=(32, 32),
        num_samples=6,
    )
    val_dir = tmp_path / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(num_samples):
        cname = class_list[idx % k]
        (val_dir / f"{cname}_{idx:02d}.npy").write_bytes(b"")

    val_ref = DatasetRef(
        root=str(val_dir),
        class_names=class_list,
        image_shape=(32, 32),
        num_samples=num_samples,
    )
    arch = ArchitectureSpec(
        name="resnet18",
        family=ArchFamily.RESNET,
        input_shape=(32, 32),
        channels=1,
        num_classes=k,
    )
    cfg = TrainingConfig(
        loss="cross_entropy",
        optimizer="adamw",
        learning_rate=3e-4,
        batch_size=8,
        epochs=3,
        weight_decay=1e-4,
    )
    design_report = ModelDesignReport(
        reasoning="Offline stub design",
        message="Proposed resnet18",
        architecture=arch,
        training_config=cfg,
    )
    train_result = TrainResult(
        run_id="train123",
        weights_path=str(tmp_path / "model.pt"),
        backend="mock",
        num_classes=k,
        metrics={"train_accuracy": 0.90, "final_loss": 0.21},
        epochs_run=3,
    )
    default_probs = [
        [0.80, 0.15, 0.05],
        [0.70, 0.20, 0.10],
        [0.10, 0.75, 0.15],
        [0.70, 0.20, 0.10],
    ]
    infer_result = InferResult(
        run_id="infer456",
        num_samples=num_samples,
        num_classes=k,
        predictions=predictions if predictions is not None else [0, 0, 1, 0],
        probabilities=probabilities if probabilities is not None else default_probs,
        true_labels=true_labels,
        accuracy=0.75,
        backend="torch",
    )
    analysis_result = AnalysisResult(
        accuracy=0.75,
        macro_auc=0.88,
        confusion_matrix=[[1, 0, 0], [0, 1, 0], [1, 0, 1]],
        per_class={
            c: {"precision": 0.75, "recall": 0.75, "f1": 0.75, "support": 1.0}
            for c in class_list
        },
        summary="accuracy=0.750, macro_auc=0.880; weakest recall on class 'no_sub'.",
    )
    analysis_report = AnalysisReport(
        reasoning="Offline stub analysis",
        message="Analyzed predictions",
        result=analysis_result,
    )
    return {
        "classes": class_list,
        "train_ref": train_ref,
        "val_ref": val_ref,
        "arch": arch,
        "cfg": cfg,
        "design_report": design_report,
        "train_result": train_result,
        "infer_result": infer_result,
        "analysis_result": analysis_result,
        "analysis_report": analysis_report,
    }


def _patch_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    bundle: dict,
    *,
    infer_calls: list[int] | None = None,
    override_probs: object = ...,
    override_infer_result_none: bool = False,
    override_train_result_none: bool = False,
    override_analysis_result_none: bool = False,
    fail_after: str | None = None,
) -> None:
    design_report = bundle["design_report"]
    train_result = bundle["train_result"]
    infer_result: InferResult = bundle["infer_result"]
    if override_probs is not ...:
        infer_result = infer_result.model_copy(update={"probabilities": override_probs})
    analysis_result = bundle["analysis_result"]
    analysis_report = bundle["analysis_report"]

    def _maybe_fail(tool_name: str) -> None:
        if fail_after == tool_name:
            raise ModelHTTPError(status_code=503, model_name="stub-gpt")

    class _FakeModelDesignAgent:
        def __init__(self, *, model=None):
            self.model = model

        async def design(self, chars):
            return SimpleNamespace(output=design_report)

    class _FakeTrainAgent:
        def __init__(self, *, model=None, backend=None):
            self.last_result = None

        async def train(self, dataset, arch, cfg):
            self.last_result = None if override_train_result_none else train_result
            _maybe_fail("train_model")
            return SimpleNamespace(output=None)

    class _FakeInferAgent:
        def __init__(self, *, model=None, backend=None):
            self.last_result = None

        async def infer(self, weights_path, dataset):
            if infer_calls is not None:
                infer_calls.append(1)
            self.last_result = None if override_infer_result_none else infer_result
            _maybe_fail("run_inference")
            return SimpleNamespace(output=None)

    class _FakeAnalysisAgent:
        def __init__(self, *, model=None):
            self.last_result = None

        async def analyze(self, ir, class_names=None):
            self.last_result = None if override_analysis_result_none else analysis_result
            _maybe_fail("analyze_predictions")
            return SimpleNamespace(output=analysis_report)

    monkeypatch.setattr(run_classification, "OpenAIModel", lambda model_name="gpt-5.2": model_name)
    monkeypatch.setattr(run_classification, "TorchTrainBackend", lambda output_root="models": None)
    monkeypatch.setattr(run_classification, "TorchInferBackend", lambda: None)
    monkeypatch.setattr(
        run_classification,
        "_ref",
        lambda path, classes: bundle["train_ref"] if path.endswith("train") else bundle["val_ref"],
    )
    monkeypatch.setattr(run_classification, "ModelDesignAgent", _FakeModelDesignAgent)
    monkeypatch.setattr(run_classification, "TrainAgent", _FakeTrainAgent)
    monkeypatch.setattr(run_classification, "InferAgent", _FakeInferAgent)
    monkeypatch.setattr(run_classification, "AnalysisAgent", _FakeAnalysisAgent)


def test_run_classification_default_omits_probabilities_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    data_root = tmp_path / "data"
    data_root.mkdir()
    bundle = _sample_objects(tmp_path, true_labels=[0, 0, 1, 2])
    _patch_pipeline(monkeypatch, bundle)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_classification.py",
            "--data-root",
            str(data_root),
            "--classes",
            "no_sub,cdm,axion",
            "--model",
            "stub-gpt",
        ],
    )
    assert asyncio.run(run_classification.main()) == 0

    main_out = data_root / "pipeline_results.json"
    prob_out = data_root / "pipeline_results_probabilities.json"
    assert main_out.exists()
    assert not prob_out.exists()

    main_json = json.loads(main_out.read_text(encoding="utf-8"))
    assert list(main_json.keys()) == ["dataset", "design", "train", "infer_summary", "analysis"]
    assert main_json["infer_summary"] == {"num_samples": 4, "accuracy": 0.75}
    assert "probabilities" not in json.dumps(main_json)
    assert "true_labels" not in json.dumps(main_json)


def test_run_classification_save_probabilities_writes_complete_artifact_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    data_root = tmp_path / "data"
    data_root.mkdir()
    bundle = _sample_objects(tmp_path, true_labels=[0, 0, 1, 2])
    infer_calls: list[int] = []
    _patch_pipeline(monkeypatch, bundle, infer_calls=infer_calls)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_classification.py",
            "--data-root",
            str(data_root),
            "--classes",
            "no_sub,cdm,axion",
            "--model",
            "stub-gpt",
            "--save-probabilities",
        ],
    )
    assert asyncio.run(run_classification.main()) == 0

    assert len(infer_calls) == 1

    main_out = data_root / "pipeline_results.json"
    prob_out = data_root / "pipeline_results_probabilities.json"
    assert main_out.exists()
    assert prob_out.exists()

    main_json = json.loads(main_out.read_text(encoding="utf-8"))
    assert main_json["infer_summary"] == {"num_samples": 4, "accuracy": 0.75}

    prob_json = json.loads(prob_out.read_text(encoding="utf-8"))
    ir = bundle["infer_result"]
    assert prob_json["schema_version"] == 2
    assert prob_json["run_metadata"] == {
        "training_run_id": "train123",
        "inference_run_id": "infer456",
        "inference_backend": "torch",
        "model": "stub-gpt",
        "architecture": bundle["arch"].model_dump(mode="json"),
        "training_config": bundle["cfg"].model_dump(mode="json"),
    }
    assert prob_json["dataset"] == {
        "split": "validation",
        "num_samples": 4,
        "num_classes": 3,
        "class_names": ["no_sub", "cdm", "axion"],
        "class_to_index": {"no_sub": 0, "cdm": 1, "axion": 2},
        "image_shape": [32, 32],
    }
    assert prob_json["sample_indices"] == [0, 1, 2, 3]
    assert prob_json["sample_filenames"] == [
        "no_sub_00.npy",
        "no_sub_03.npy",
        "cdm_01.npy",
        "axion_02.npy",
    ]
    assert prob_json["probabilities"] == ir.probabilities
    assert prob_json["predictions"] == ir.predictions
    assert prob_json["true_labels"] == [0, 0, 1, 2]
    for fname, label in zip(prob_json["sample_filenames"], prob_json["true_labels"]):
        assert fname.startswith(f"{prob_json['dataset']['class_names'][label]}_")


def test_run_classification_custom_out_json_places_probabilities_beside_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    data_root = tmp_path / "data"
    data_root.mkdir()
    custom_out = tmp_path / "custom_dir" / "experiment.json"
    bundle = _sample_objects(tmp_path, true_labels=[0, 0, 1, 2])
    _patch_pipeline(monkeypatch, bundle)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_classification.py",
            "--data-root",
            str(data_root),
            "--out-json",
            str(custom_out),
            "--save-probabilities",
        ],
    )
    assert asyncio.run(run_classification.main()) == 0

    assert custom_out.exists()
    expected_prob_out = tmp_path / "custom_dir" / "experiment_probabilities.json"
    assert expected_prob_out.exists()
    assert not (data_root / "pipeline_results_probabilities.json").exists()


def test_run_classification_missing_probabilities_raises_and_writes_no_prob_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    data_root = tmp_path / "data"
    data_root.mkdir()
    bundle = _sample_objects(tmp_path, true_labels=[0, 0, 1, 2])
    _patch_pipeline(monkeypatch, bundle, override_probs=None)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_classification.py",
            "--data-root",
            str(data_root),
            "--save-probabilities",
        ],
    )
    with pytest.raises(ValueError, match="probabilities is None"):
        asyncio.run(run_classification.main())
    assert (data_root / "pipeline_results.json").exists()
    assert f"results -> {data_root / 'pipeline_results.json'}" in capsys.readouterr().out
    assert not (data_root / "pipeline_results_probabilities.json").exists()


@pytest.mark.parametrize(
    ("mutated_fields", "err_match"),
    [
        (
            {"probabilities": [[0.8, 0.1, 0.1], [0.2, 0.5, 0.3]]},
            "expected 4 probability rows, got 2",
        ),
        (
            {
                "probabilities": [
                    [0.8, 0.2],
                    [0.1, 0.8, 0.1],
                    [0.2, 0.5, 0.3],
                    [0.7, 0.2, 0.1],
                ]
            },
            "row 0 has 2 values, expected 3",
        ),
        (
            {
                "probabilities": [
                    [float("nan"), 0.5, 0.5],
                    [0.1, 0.8, 0.1],
                    [0.2, 0.5, 0.3],
                    [0.7, 0.2, 0.1],
                ]
            },
            "invalid probability",
        ),
        (
            {
                "probabilities": [
                    [-0.1, 0.6, 0.5],
                    [0.1, 0.8, 0.1],
                    [0.2, 0.5, 0.3],
                    [0.7, 0.2, 0.1],
                ]
            },
            "invalid probability",
        ),
        (
            {
                "probabilities": [
                    [0.5, 0.5, 0.5],
                    [0.1, 0.8, 0.1],
                    [0.2, 0.5, 0.3],
                    [0.7, 0.2, 0.1],
                ]
            },
            "sums to 1.500000",
        ),
        (
            {"predictions": [0, 1]},
            "expected 4 predictions, got 2",
        ),
        (
            {"true_labels": None},
            "expected 4 true_labels, got None",
        ),
        (
            {"true_labels": [0, 1]},
            "expected 4 true_labels, got 2",
        ),
        (
            {"num_classes": 2},
            "does not match InferResult.num_classes",
        ),
    ],
)
def test_build_probabilities_payload_rejects_invalid_data(
    tmp_path: Path,
    mutated_fields: dict,
    err_match: str,
):
    bundle = _sample_objects(tmp_path, true_labels=[0, 0, 1, 2])
    bad_ir = bundle["infer_result"].model_copy(update=mutated_fields)
    with pytest.raises(ValueError, match=err_match):
        run_classification._build_probabilities_payload(
            infer_result=bad_ir,
            train_result=bundle["train_result"],
            architecture=bundle["arch"],
            training_config=bundle["cfg"],
            dataset=bundle["val_ref"],
            classes=bundle["classes"],
            model_name="stub-gpt",
        )


def test_probabilities_output_path_derivation():
    assert run_classification._probabilities_output_path("pipeline_results.json") == Path(
        "pipeline_results_probabilities.json"
    )
    assert run_classification._probabilities_output_path("experiment.json") == Path(
        "experiment_probabilities.json"
    )
    assert run_classification._probabilities_output_path("/tmp/run/results.json") == Path(
        "/tmp/run/results_probabilities.json"
    )


def test_sample_filenames_respect_class_order_prefix_exclusion_and_glob_escaping(tmp_path: Path):
    val_dir = tmp_path / "val[1]"
    val_dir.mkdir()
    for fname in ("sub_b.npy", "sub_a.npy", "sub_halo_01.npy"):
        (val_dir / fname).write_bytes(b"")

    ref = DatasetRef(
        root=str(val_dir),
        class_names=["sub", "sub_halo"],
        image_shape=(8, 8),
        num_samples=3,
    )
    assert run_classification._sample_filenames_for_dataset(ref, ["sub", "sub_halo"]) == [
        "sub_a.npy",
        "sub_b.npy",
        "sub_halo_01.npy",
    ]


def test_build_probabilities_payload_rejects_sample_filename_mismatch_or_path(tmp_path: Path):
    bundle = _sample_objects(tmp_path, true_labels=[0, 0, 1, 2])
    with pytest.raises(ValueError, match="expected 4 sample_filenames, got 2"):
        run_classification._build_probabilities_payload(
            infer_result=bundle["infer_result"],
            train_result=bundle["train_result"],
            architecture=bundle["arch"],
            training_config=bundle["cfg"],
            dataset=bundle["val_ref"],
            classes=bundle["classes"],
            model_name="stub-gpt",
            sample_filenames=["a.npy", "b.npy"],
        )

    with pytest.raises(ValueError, match="invalid sample filename"):
        run_classification._build_probabilities_payload(
            infer_result=bundle["infer_result"],
            train_result=bundle["train_result"],
            architecture=bundle["arch"],
            training_config=bundle["cfg"],
            dataset=bundle["val_ref"],
            classes=bundle["classes"],
            model_name="stub-gpt",
            sample_filenames=["sub/a.npy", "b.npy", "c.npy", "d.npy"],
        )

    with pytest.raises(ValueError, match="does not match true_labels"):
        run_classification._build_probabilities_payload(
            infer_result=bundle["infer_result"],
            train_result=bundle["train_result"],
            architecture=bundle["arch"],
            training_config=bundle["cfg"],
            dataset=bundle["val_ref"],
            classes=bundle["classes"],
            model_name="stub-gpt",
            sample_filenames=["cdm_00.npy", "no_sub_03.npy", "cdm_01.npy", "axion_02.npy"],
        )


def test_build_probabilities_payload_rejects_longer_class_prefix(tmp_path: Path):
    classes = ["no_sub", "cdm", "cdm_extra"]
    bundle = _sample_objects(tmp_path, true_labels=[0, 1, 2, 2])
    dataset = bundle["val_ref"].model_copy(update={"class_names": classes})

    valid = run_classification._build_probabilities_payload(
        infer_result=bundle["infer_result"],
        train_result=bundle["train_result"],
        architecture=bundle["arch"],
        training_config=bundle["cfg"],
        dataset=dataset,
        classes=classes,
        model_name="stub-gpt",
        sample_filenames=["no_sub_00.npy", "cdm_01.npy", "cdm_extra_02.npy", "cdm_extra_03.npy"],
    )
    assert valid["sample_filenames"] == [
        "no_sub_00.npy",
        "cdm_01.npy",
        "cdm_extra_02.npy",
        "cdm_extra_03.npy",
    ]

    with pytest.raises(ValueError, match="longer class prefix"):
        run_classification._build_probabilities_payload(
            infer_result=bundle["infer_result"],
            train_result=bundle["train_result"],
            architecture=bundle["arch"],
            training_config=bundle["cfg"],
            dataset=dataset,
            classes=classes,
            model_name="stub-gpt",
            sample_filenames=[
                "no_sub_00.npy",
                "cdm_extra_01.npy",
                "cdm_extra_02.npy",
                "cdm_extra_03.npy",
            ],
        )


@pytest.mark.parametrize(
    ("bad_labels", "err_match"),
    [
        ([-1, 0, 1, 2], r"outside \[0, 3\)"),
        ([0, 0, 1, 3], r"outside \[0, 3\)"),
        ([True, 0, 1, 2], "must be an integer"),
    ],
)
def test_build_probabilities_payload_validates_labels_before_filename_check(
    tmp_path: Path,
    bad_labels: list,
    err_match: str,
):
    bundle = _sample_objects(tmp_path, true_labels=[0, 0, 1, 2])
    bad_ir = bundle["infer_result"].model_copy(update={"true_labels": bad_labels})
    with pytest.raises(ValueError, match=err_match):
        run_classification._build_probabilities_payload(
            infer_result=bad_ir,
            train_result=bundle["train_result"],
            architecture=bundle["arch"],
            training_config=bundle["cfg"],
            dataset=bundle["val_ref"],
            classes=bundle["classes"],
            model_name="stub-gpt",
        )


def test_save_probabilities_filename_mismatch_preserves_main_results_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    data_root = tmp_path / "data"
    data_root.mkdir()
    bundle = _sample_objects(tmp_path, true_labels=[0, 0, 1, 2])
    # Remove one .npy file so discovered count (3) mismatches InferResult.num_samples (4)
    (tmp_path / "val" / "axion_02.npy").unlink()
    _patch_pipeline(monkeypatch, bundle)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_classification.py",
            "--data-root",
            str(data_root),
            "--save-probabilities",
        ],
    )
    with pytest.raises(ValueError, match="expected 4 sample_filenames, got 3"):
        asyncio.run(run_classification.main())

    main_out = data_root / "pipeline_results.json"
    prob_out = data_root / "pipeline_results_probabilities.json"
    assert main_out.exists()
    assert f"results -> {main_out}" in capsys.readouterr().out
    assert not prob_out.exists()


@pytest.mark.parametrize(
    ("override_kwarg", "agent_name", "tool_name"),
    [
        ("override_train_result_none", "TrainAgent", "train_model"),
        ("override_infer_result_none", "InferAgent", "run_inference"),
        ("override_analysis_result_none", "AnalysisAgent", "analyze_predictions"),
    ],
)
def test_main_raises_when_agent_skips_tool(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    override_kwarg: str,
    agent_name: str,
    tool_name: str,
) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    bundle = _sample_objects(tmp_path, true_labels=[0, 0, 1, 2])
    _patch_pipeline(monkeypatch, bundle, **{override_kwarg: True})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_classification.py",
            "--data-root",
            str(data_root),
            "--classes",
            "no_sub,cdm,axion",
            "--model",
            "stub-gpt",
        ],
    )
    with pytest.raises(RuntimeError, match=f"{agent_name}.*{tool_name}"):
        asyncio.run(run_classification.main())
    assert not (data_root / "pipeline_results.json").exists()


@pytest.mark.parametrize(
    ("tool_name", "saved_stages"),
    [
        ("train_model", ["train"]),
        ("run_inference", ["train", "infer_summary"]),
        ("analyze_predictions", ["train", "infer_summary", "analysis"]),
    ],
)
def test_failed_model_call_saves_finished_stages_in_partial_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
    saved_stages: list[str],
) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    main_out = data_root / "pipeline_results.json"
    main_out.write_text('{"earlier": "complete run"}', encoding="utf-8")
    bundle = _sample_objects(tmp_path, true_labels=[0, 0, 1, 2])
    _patch_pipeline(monkeypatch, bundle, fail_after=tool_name)
    monkeypatch.setattr(
        sys, "argv", ["run_classification.py", "--data-root", str(data_root)]
    )

    with pytest.raises(ModelHTTPError):
        asyncio.run(run_classification.main())

    assert main_out.read_text(encoding="utf-8") == '{"earlier": "complete run"}'
    partial = json.loads(
        (data_root / "pipeline_results.partial.json").read_text(encoding="utf-8")
    )
    assert list(partial) == ["dataset", "design", *saved_stages, "completed", "error_class"]
    assert partial["completed"] is False
    assert partial["error_class"] == "ModelHTTPError"
    assert partial["train"] == bundle["train_result"].model_dump(mode="json")
    if "infer_summary" in saved_stages:
        assert partial["infer_summary"] == {"num_samples": 4, "accuracy": 0.75}
    if "analysis" in saved_stages:
        assert partial["analysis"] == bundle["analysis_result"].model_dump(mode="json")


def test_complete_run_writes_no_partial_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    bundle = _sample_objects(tmp_path, true_labels=[0, 0, 1, 2])
    _patch_pipeline(monkeypatch, bundle)
    monkeypatch.setattr(
        sys, "argv", ["run_classification.py", "--data-root", str(data_root)]
    )

    assert asyncio.run(run_classification.main()) == 0

    assert list(data_root.glob("*.partial.json")) == []
