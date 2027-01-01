"""Checkpoint SHA-256 for the train -> infer path (issue #606, milestone 3)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic_ai.models.function import FunctionModel

from dlens.agents._architecture_search import ArchitectureSearch
from dlens.agents._experiment_loop import ExperimentLoop, compact_state
from dlens.agents._experiment_planner import ExperimentPlanner, ReActPlannerStrategy
from dlens.agents._scripted_planner import make_scripted_planner_model
from dlens.agents._train import TrainReport
from dlens.schemas._downstream import DatasetRef, InferResult, TrainResult
from dlens.schemas._experiment import ExperimentRun, ExperimentState
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools._hashing import ChecksumMismatchError, sha256_file, verify_sha256
from dlens.tools._inference import CentroidInferBackend
from dlens.tools._training import CentroidTrainBackend, MockTrainBackend, TrainDeps


def _write_dataset(root: Path, classes=("a", "b"), n=4, shape=(8, 8)) -> DatasetRef:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for label, name in enumerate(classes):
        for i in range(n):
            img = np.full(shape, float(label * 3)) + rng.normal(0, 0.1, shape)
            np.save(root / f"{name}_{i:04d}.npy", img.astype(np.float32))
    return DatasetRef(
        root=str(root),
        class_names=list(classes),
        image_shape=shape,
        num_samples=n * len(classes),
    )


def _arch() -> ArchitectureSpec:
    return ArchitectureSpec(
        name="resnet18",
        family=ArchFamily.RESNET,
        input_shape=(8, 8),
        channels=1,
        num_classes=2,
    )


def _cfg(**kw) -> TrainingConfig:
    return TrainingConfig(
        **{"loss": "cross_entropy", "epochs": 1, "batch_size": 8, **kw}
    )


# --------------------------------------------------------------------------- #
# The shared helper
# --------------------------------------------------------------------------- #


def test_sha256_file_matches_hashlib_across_chunks(tmp_path: Path):
    data = np.random.default_rng(0).bytes((1 << 20) * 2 + 7)  # spans three 1 MiB reads
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    digest = sha256_file(path)
    assert digest == hashlib.sha256(data).hexdigest()
    assert digest == digest.lower() and len(digest) == 64


def test_verify_sha256_skips_when_nothing_recorded(tmp_path: Path):
    verify_sha256(tmp_path / "missing.bin", None)  # no digest, no read


def test_verify_sha256_accepts_matching_digest(tmp_path: Path):
    path = tmp_path / "w.bin"
    path.write_bytes(b"weights")
    verify_sha256(path, sha256_file(path))
    verify_sha256(path, sha256_file(path).upper())


def test_checksum_mismatch_names_file_and_both_digests(tmp_path: Path):
    path = tmp_path / "w.bin"
    path.write_bytes(b"weights")
    expected = "0" * 64
    with pytest.raises(ChecksumMismatchError) as exc_info:
        verify_sha256(path, expected)
    err = exc_info.value
    assert isinstance(err, ValueError)
    assert err.path == str(path) and err.expected == expected
    assert err.actual == sha256_file(path)
    assert str(path) in str(err) and expected in str(err) and err.actual in str(err)


def test_saliency_reexports_the_shared_helper():
    from dlens.tools import _saliency

    assert _saliency.file_sha256 is sha256_file


# --------------------------------------------------------------------------- #
# Recording the digest
# --------------------------------------------------------------------------- #


def test_centroid_backend_records_weights_sha256(tmp_path: Path):
    ref = _write_dataset(tmp_path / "train")
    tr = CentroidTrainBackend(output_root=str(tmp_path / "models")).train(
        ref, _arch(), _cfg()
    )
    assert tr.weights_sha256 == sha256_file(tr.weights_path)


def test_mock_backend_records_no_digest():
    ref = DatasetRef(root="/nonexistent", class_names=["a", "b"], image_shape=(8, 8))
    assert MockTrainBackend().train(ref, _arch(), _cfg()).weights_sha256 is None


def test_torch_backend_records_weights_sha256(tmp_path: Path):
    pytest.importorskip("torch")
    from dlens.tools._torch_backends import TorchTrainBackend

    ref = _write_dataset(tmp_path / "train", shape=(16, 16))
    arch = ArchitectureSpec(
        name="resnet18",
        family=ArchFamily.RESNET,
        input_shape=(16, 16),
        channels=1,
        num_classes=2,
    )
    tr = TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu").train(
        ref, arch, _cfg()
    )
    assert tr.weights_sha256 == sha256_file(tr.weights_path)


def test_train_result_without_digest_still_loads():
    legacy = {
        "run_id": "r",
        "weights_path": "w",
        "backend": "centroid",
        "num_classes": 2,
    }
    assert TrainResult.model_validate(legacy).weights_sha256 is None


# --------------------------------------------------------------------------- #
# What the LLMs see stays the same
# --------------------------------------------------------------------------- #


def test_digest_is_not_in_the_train_agent_output_schema():
    schema = json.dumps(TrainReport.model_json_schema())
    assert "weights_sha256" not in schema


def test_train_tool_output_leaves_the_digest_on_deps(tmp_path: Path):
    from pydantic_ai import Agent

    from dlens.tools._training import register_train_tool

    ref = _write_dataset(tmp_path / "train")
    deps = TrainDeps(
        backend=CentroidTrainBackend(output_root=str(tmp_path / "models")),
        dataset=ref,
        architecture=_arch(),
        training_config=_cfg(),
    )
    seen: list[dict] = []

    def model_fn(messages, info):
        from pydantic_ai.messages import (
            ModelResponse,
            TextPart,
            ToolCallPart,
            ToolReturnPart,
        )

        returns = [
            p
            for m in messages
            for p in getattr(m, "parts", [])
            if isinstance(p, ToolReturnPart)
        ]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("train_model", {})])
        seen.append(returns[-1].content)
        return ModelResponse(parts=[TextPart("done")])

    agent = Agent(FunctionModel(model_fn), deps_type=TrainDeps)
    register_train_tool(agent)
    agent.run_sync("train", deps=deps)

    assert seen and "weights_sha256" not in seen[0]
    assert deps.last_result is not None
    assert deps.last_result.weights_sha256 == sha256_file(deps.last_result.weights_path)


def test_compact_state_leaves_out_weights_sha256():
    tr = TrainResult(
        run_id="r",
        weights_path="w",
        backend="centroid",
        num_classes=2,
        weights_sha256="a" * 64,
    )
    state = ExperimentState(
        hypothesis="h",
        runs=[
            ExperimentRun(
                iteration=0,
                architecture=_arch(),
                training_config=_cfg(),
                train_result=tr,
            )
        ],
    )
    compact = compact_state(state)
    assert "weights_sha256" not in compact["runs"][0]["train_result"]
    assert compact["runs"][0]["train_result"]["weights_path"] == "w"
    # The full dump keeps it, so runners still record the digest.
    assert (
        state.model_dump(mode="json")["runs"][0]["train_result"]["weights_sha256"]
        == "a" * 64
    )


# --------------------------------------------------------------------------- #
# Checking before inference (InferBackend is unchanged)
# --------------------------------------------------------------------------- #


class _TwoArgInfer:
    """An inference backend with the plain ``infer(weights_path, dataset)`` signature."""

    name = "two-arg"

    def __init__(self):
        self._inner = CentroidInferBackend()
        self.calls = 0

    def infer(self, weights_path, dataset):
        self.calls += 1
        return self._inner.infer(weights_path, dataset)


class _TamperingTrain(CentroidTrainBackend):
    """Saves centroids, then changes the file after its digest was recorded."""

    def train(self, dataset, architecture, config):
        tr = super().train(dataset, architecture, config)
        with open(tr.weights_path, "ab") as fh:
            fh.write(b"\0")
        return tr


def _loop(train_backend, infer_backend) -> ExperimentLoop:
    strategy = ReActPlannerStrategy(
        ExperimentPlanner(model=make_scripted_planner_model([]))
    )
    return ExperimentLoop(
        strategy=strategy, train_backend=train_backend, infer_backend=infer_backend
    )


def _run_loop(loop: ExperimentLoop, ref: DatasetRef):
    return asyncio.run(
        loop.run(
            hypothesis="h",
            train_ref=ref,
            val_ref=ref,
            architecture=_arch(),
            training_config=_cfg(),
            max_iterations=1,
            gap_threshold=1.0,
        )
    )


def test_loop_passes_a_matching_checkpoint_to_a_plain_backend(tmp_path: Path):
    ref = _write_dataset(tmp_path / "data")
    infer = _TwoArgInfer()
    state = _run_loop(
        _loop(CentroidTrainBackend(output_root=str(tmp_path / "m")), infer), ref
    )
    assert infer.calls == 1
    tr = state.runs[0].train_result
    assert tr.weights_sha256 == sha256_file(tr.weights_path)


def test_loop_refuses_a_changed_checkpoint_before_inference(tmp_path: Path):
    ref = _write_dataset(tmp_path / "data")
    infer = _TwoArgInfer()
    loop = _loop(_TamperingTrain(output_root=str(tmp_path / "m")), infer)
    with pytest.raises(ChecksumMismatchError, match="centroids.npz"):
        _run_loop(loop, ref)
    assert infer.calls == 0


def test_loop_skips_the_check_when_no_digest_was_recorded(tmp_path: Path):
    from dlens.tools._inference import MockInferBackend

    ref = DatasetRef(
        root="/nonexistent", class_names=["a", "b"], image_shape=(8, 8), num_samples=8
    )
    state = _run_loop(_loop(MockTrainBackend(), MockInferBackend()), ref)
    assert state.runs[0].train_result.weights_sha256 is None


def _search(train_backend, infer_backend) -> ArchitectureSearch:
    return ArchitectureSearch(
        generator=object(),
        judge=object(),
        train_backend=train_backend,
        infer_backend=infer_backend,
        num_candidates=1,
        top_k=1,
    )


def _spec() -> ArchitectureSpec:
    return ArchitectureSpec(
        name="c",
        family=ArchFamily.CNN,
        input_shape=(8, 8),
        depths=[1, 1],
        widths=[8, 16],
    )


def test_search_refuses_a_changed_checkpoint_before_inference(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    ref = _write_dataset(tmp_path / "data")
    infer = _TwoArgInfer()
    search = _search(_TamperingTrain(output_root=str(tmp_path / "m")), infer)
    with pytest.raises(ChecksumMismatchError):
        asyncio.run(search._evaluate([_spec()], ref, ref, {}, tag="test"))
    assert infer.calls == 0


def test_search_infers_from_a_matching_checkpoint(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    ref = _write_dataset(tmp_path / "data")
    infer = _TwoArgInfer()
    search = _search(CentroidTrainBackend(output_root=str(tmp_path / "m")), infer)
    evals = asyncio.run(search._evaluate([_spec()], ref, ref, {}, tag="test"))
    assert infer.calls == 1 and len(evals) == 1


def test_infer_result_type_is_untouched():
    assert "weights_sha256" not in InferResult.model_fields
