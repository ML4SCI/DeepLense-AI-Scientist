"""Tree-based architecture search — fully offline (scripted LLMs + tiny training)."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior

from dlens.agents._architecture_search import (
    ArchitectureGenerator,
    ArchitectureJudge,
    ArchitectureSearch,
    CandidateEval,
    SearchCallError,
)
from dlens.agents._scripted_search import make_scripted_generator, make_scripted_judge
from dlens.prompts._arch_search import ARCH_GENERATOR_ITERATIVE_SUFFIX
from dlens.schemas._downstream import DatasetRef, InferResult, TrainResult
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec

pytest.importorskip("torch")


def _cand(name: str, family: str = "resnet", depths=None, widths=None) -> dict:
    return {
        "name": name, "family": family, "input_shape": (16, 16), "channels": 1,
        "num_classes": 2, "depths": depths or [1, 1], "widths": widths or [8, 16],
        "rationale": "tiny",
    }


def _dataset(tmp_path: Path, num_classes: int = 2) -> dict[str, DatasetRef]:
    rng = np.random.default_rng(0)
    names = ["a", "b", "c"][:num_classes]
    refs = {}
    for split in ("train", "val"):
        d = tmp_path / split
        d.mkdir()
        for label, c in enumerate(names):
            for i in range(6):
                base = np.zeros((16, 16)) if label == 0 else np.ones((16, 16)) * 3
                np.save(d / f"{c}_{i:04d}.npy", (base + rng.normal(0, 0.1, (16, 16))).astype(np.float32))
        refs[split] = DatasetRef(root=str(d), class_names=names, image_shape=(16, 16), num_samples=6 * num_classes)
    return refs


def test_spec_structure_validation():
    with pytest.raises(Exception):
        ArchitectureSpec(name="x", family=ArchFamily.CNN, input_shape=(8, 8), depths=[2], widths=[8, 16])
    with pytest.raises(Exception):
        ArchitectureSpec(name="x", family=ArchFamily.CNN, input_shape=(8, 8), depths=[2, 9], widths=[8, 16])
    spec = ArchitectureSpec(name="ok", family=ArchFamily.CNN, input_shape=(8, 8),
                            depths=[1, 2], widths=[8, 16])
    assert spec.is_buildable()
    # The buildable space was broadened on 2026-08-13: every declared family now
    # has a real builder, so nothing the generator can name is silently dropped.
    for fam in ArchFamily:
        assert ArchitectureSpec(
            name="x", family=fam, input_shape=(8, 8)
        ).is_buildable(), f"{fam.value} is declared but has no builder"


def test_build_model_families():
    import torch

    from dlens.tools._torch_backends import build_model

    cnn = ArchitectureSpec(name="c", family=ArchFamily.CNN, input_shape=(16, 16),
                           channels=1, num_classes=2, depths=[1, 1], widths=[8, 16])
    res = ArchitectureSpec(name="r", family=ArchFamily.RESNET, input_shape=(16, 16),
                           channels=1, num_classes=2, depths=[1, 1], widths=[8, 16])
    vit = ArchitectureSpec(name="v", family=ArchFamily.VIT, input_shape=(16, 16),
                           channels=1, num_classes=2, depths=[1, 1], widths=[8, 16])
    for spec in (cnn, res, vit):
        out = build_model(spec)(torch.randn(2, 1, 16, 16))
        assert tuple(out.shape) == (2, 2)
    # Per-family build/train coverage lives in tests/test_arch_families.py.


def test_search_offline(tmp_path: Path):
    from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend

    refs = _dataset(tmp_path)
    batch1 = [_cand("tiny_resnet"), _cand("tiny_cnn", family="cnn")]
    # Round 2 re-proposes tiny_resnet verbatim (must be dropped as a duplicate,
    # since seeded training would only reproduce the same numbers) plus one novel
    # architecture the search has not seen.
    batch2 = [_cand("tiny_resnet"), _cand("tiny_resnet_v2", widths=[16, 32])]
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch1, batch2])),
        judge=ArchitectureJudge(model=make_scripted_judge([1, 0])),
        train_backend=TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu"),
        infer_backend=TorchInferBackend(device="cpu"),
        num_candidates=2, top_k=2, rounds=2, candidate_epochs=1,
    )
    result = asyncio.run(search.search(
        task_description="tiny 2-class test", train_ref=refs["train"], val_ref=refs["val"],
    ))
    assert len(result.rounds) == 2
    assert len(result.rounds[0]) == 2                     # top-2 trained in round 1
    assert result.round_records[1].dropped_duplicate == ["tiny_resnet"]
    assert result.round_records[1].shortlist == ["tiny_resnet_v2"]
    assert result.winner.name in {"tiny_resnet", "tiny_cnn", "tiny_resnet_v2"}
    # winner chosen by REAL val accuracy across all evaluated candidates
    all_evals = [e for r in result.rounds for e in r] + [result.winner_eval]
    assert result.winner_eval.val_accuracy == max(e.val_accuracy for e in all_evals)
    assert result.timings["round1_generate_s"] >= 0 and "search_total_s" in result.timings


@pytest.mark.parametrize("num_classes", [2, 3])
def test_search_resolves_class_count_before_deduplication(tmp_path: Path, num_classes):
    from dlens.tools._torch_backends import (
        TorchInferBackend,
        TorchTrainBackend,
        build_model,
    )

    refs = _dataset(tmp_path, num_classes)
    # At these widths a third output changes the rounded size from 0.149M to 0.150M.
    implicit = _cand("implicit", family="cnn", widths=[128, 128])
    implicit.pop("num_classes")
    explicit = dict(implicit, name="explicit", num_classes=num_classes)
    batches = [
        [implicit, explicit],
        [dict(explicit, name="repeat"), dict(implicit, name="novel", widths=[8, 16])],
    ]
    judge = ArchitectureJudge(model=make_scripted_judge([0, 1]))
    judge.arun = Mock(wraps=judge.arun)
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator(batches)),
        judge=judge,
        train_backend=TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu"),
        infer_backend=TorchInferBackend(device="cpu"),
        num_candidates=2, top_k=2, rounds=2, candidate_epochs=1,
    )
    result = asyncio.run(search.search(
        task_description="class count", train_ref=refs["train"], val_ref=refs["val"],
    ))

    first, second = result.round_records
    assert first.dropped_duplicate == ["explicit"]
    assert first.shortlist == ["implicit"]
    assert second.dropped_duplicate == ["repeat"]
    assert second.shortlist == ["novel"]
    assert first.proposed[0].num_classes is None
    assert result.proposed[0].num_classes is None
    assert result.winner.num_classes == num_classes

    model = build_model(ArchitectureSpec(**explicit))
    expected = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
    assert first.evals[0].params_m == expected
    assert f"params={expected}M" in judge.arun.call_args_list[0].args[0]


@pytest.mark.parametrize("family", ["vit", "mlpmixer"])
def test_search_resolves_input_shape_before_deduplication_and_eval(tmp_path: Path, family: str):
    from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend

    refs = _dataset(tmp_path, num_classes=2)
    mismatched = _cand("mismatched", family=family, widths=[16, 16])
    mismatched["input_shape"] = [150, 150]
    matched = dict(mismatched, name="matched", input_shape=[16, 16])
    novel = _cand("novel", family=family, widths=[8, 8])
    novel["input_shape"] = [64, 64]

    batches = [
        [mismatched, matched],
        [dict(matched, name="repeat"), novel],
    ]
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator(batches)),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu"),
        infer_backend=TorchInferBackend(device="cpu"),
        num_candidates=2, top_k=2, rounds=2, candidate_epochs=1,
    )
    result = asyncio.run(search.search(
        task_description="input shape", train_ref=refs["train"], val_ref=refs["val"],
    ))

    first, second = result.round_records
    assert first.dropped_duplicate == ["matched"]
    assert first.shortlist == ["mismatched"]
    assert second.dropped_duplicate == ["repeat"]
    assert second.shortlist == ["novel"]
    assert first.proposed[0].input_shape == (150, 150)
    assert result.winner.input_shape == (16, 16)


def test_search_normalizes_mismatched_num_classes_and_channels_before_dedup(tmp_path: Path):
    from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend

    refs = _dataset(tmp_path, num_classes=3)
    mismatched = _cand("mismatched", family="cnn", widths=[8, 16])
    mismatched["num_classes"] = 2
    mismatched["channels"] = 3
    matched = dict(mismatched, name="matched", num_classes=3, channels=1)
    novel = _cand("novel", family="cnn", widths=[16, 16])
    novel["num_classes"] = 2
    novel["channels"] = 3

    batches = [
        [mismatched, matched],
        [dict(matched, name="repeat"), novel],
    ]
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator(batches)),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu"),
        infer_backend=TorchInferBackend(device="cpu"),
        num_candidates=2, top_k=2, rounds=2, candidate_epochs=1,
    )
    result = asyncio.run(search.search(
        task_description="3-class lensing", train_ref=refs["train"], val_ref=refs["val"],
    ))

    first, second = result.round_records
    assert first.dropped_duplicate == ["matched"]
    assert first.shortlist == ["mismatched"]
    assert second.dropped_duplicate == ["repeat"]
    assert second.shortlist == ["novel"]
    assert first.proposed[0].num_classes == 2
    assert first.proposed[0].channels == 3
    assert result.winner.num_classes == 3
    assert result.winner.channels == 1


def test_search_feeds_history_into_later_rounds(tmp_path: Path):
    """Round 2's generator prompt must carry round 1's measured results."""
    from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend

    refs = _dataset(tmp_path)
    seen_prompts: list[str] = []

    class Recording(ArchitectureGenerator):
        async def arun(self, prompt, *a, **kw):          # type: ignore[override]
            seen_prompts.append(prompt)
            return await super().arun(prompt, *a, **kw)

    search = ArchitectureSearch(
        generator=Recording(model=make_scripted_generator(
            [[_cand("r1_a"), _cand("r1_b", family="cnn")], [_cand("r2_a", widths=[16, 32])]]
        )),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=TorchTrainBackend(output_root=str(tmp_path / "m2"), device="cpu"),
        infer_backend=TorchInferBackend(device="cpu"),
        num_candidates=2, top_k=2, rounds=2, candidate_epochs=1,
    )
    asyncio.run(search.search(
        task_description="tiny 2-class test", train_ref=refs["train"], val_ref=refs["val"],
    ))
    assert len(seen_prompts) == 2
    assert "MEASURED RESULTS SO FAR" not in seen_prompts[0]   # round 1 is blind
    assert "MEASURED RESULTS SO FAR" in seen_prompts[1]       # round 2 is informed
    assert "r1_a" in seen_prompts[1] and "val_accuracy=" in seen_prompts[1]


class _MetricTrainBackend:
    name = "metric-test"

    def train(self, dataset, architecture, config):
        return TrainResult(
            run_id="train",
            weights_path="weights",
            backend=self.name,
            num_classes=2,
            metrics={"train_accuracy": 0.0},
            epochs_run=1,
        )


class _MetricInferBackend:
    name = "metric-test"

    def __init__(self, accuracies, probabilities=None):
        self._accuracies = iter(accuracies)
        self._probabilities = probabilities

    def infer(self, weights_path, dataset):
        accuracy = next(self._accuracies)
        correct = round(accuracy * 4)
        true = [0, 0, 1, 1]
        predictions = [true[i] if i < correct else (true[i] + 1) % 2 for i in range(4)]
        return InferResult(
            run_id="infer",
            num_samples=4,
            num_classes=2,
            predictions=predictions,
            probabilities=self._probabilities,
            true_labels=true,
            accuracy=accuracy,
            backend=self.name,
        )


class _MissingLabelsInferBackend:
    name = "metric-test"

    def infer(self, weights_path, dataset):
        return InferResult(
            run_id="infer", num_samples=4, num_classes=2,
            predictions=[0, 1, 0, 1], true_labels=None, accuracy=None,
            backend=self.name,
        )


def _metric_search(accuracies, probabilities=None):
    return ArchitectureSearch(
        generator=object(),
        judge=object(),
        train_backend=_MetricTrainBackend(),
        infer_backend=_MetricInferBackend(accuracies, probabilities),
        num_candidates=len(accuracies),
        top_k=len(accuracies),
    )


def _missing_labels_search():
    return ArchitectureSearch(
        generator=object(),
        judge=object(),
        train_backend=_MetricTrainBackend(),
        infer_backend=_MissingLabelsInferBackend(),
        num_candidates=1,
        top_k=1,
    )


def _metric_specs(names):
    return [
        ArchitectureSpec(
            name=name,
            family=ArchFamily.CNN,
            input_shape=(8, 8),
            depths=[1, 1],
            widths=[8, 16],
        )
        for name in names
    ]


def test_search_evaluation_preserves_zero_accuracy(monkeypatch):
    search = _metric_search([0.0])
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(8, 8), num_samples=4)

    evals = asyncio.run(search._evaluate(
        _metric_specs(["zero"]), dataset, dataset, {}, tag="test"
    ))

    assert evals[0].val_accuracy == 0.0
    assert math.isfinite(evals[0].val_accuracy)


def test_search_evaluation_rejects_missing_ground_truth(monkeypatch):
    search = _missing_labels_search()
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(8, 8), num_samples=4)

    with pytest.raises(ValueError, match="true_labels"):
        asyncio.run(search._evaluate(
            _metric_specs(["missing"]), dataset, dataset, {}, tag="test"
        ))


def test_search_evaluation_preserves_zero_macro_auc_and_logs_missing_auc(
    monkeypatch, capsys
):
    inverse_probabilities = [
        [0.1, 0.9], [0.2, 0.8], [0.9, 0.1], [0.8, 0.2]
    ]
    search = _metric_search([0.0], inverse_probabilities)
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(8, 8), num_samples=4)

    evals = asyncio.run(search._evaluate(
        _metric_specs(["zero"]), dataset, dataset, {}, tag="test"
    ))

    assert evals[0].macro_auc == 0.0
    assert "auc=0.0000" in capsys.readouterr().out

    no_auc_search = _metric_search([0.0])
    asyncio.run(no_auc_search._evaluate(
        _metric_specs(["zero"]), dataset, dataset, {}, tag="test"
    ))
    assert "auc=n/a" in capsys.readouterr().out


def test_best_positive_accuracy_beats_zero_and_is_order_independent():
    specs = _metric_specs(["zero", "positive"])
    evals = [
        CandidateEval(
            name="zero", params_m=0.1, train_accuracy=0.0, val_accuracy=0.0,
            gap=0.0, macro_auc=None, train_seconds=0.0,
        ),
        CandidateEval(
            name="positive", params_m=0.1, train_accuracy=0.25, val_accuracy=0.25,
            gap=0.0, macro_auc=None, train_seconds=0.0,
        ),
    ]

    winner, _ = ArchitectureSearch._best(specs, evals)
    reverse_winner, _ = ArchitectureSearch._best(specs[::-1], evals[::-1])

    assert winner.name == "positive"
    assert reverse_winner.name == "positive"


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_best_rejects_empty_mismatched_and_nonfinite_evaluations(score):
    specs = _metric_specs(["a", "b"])
    finite = CandidateEval(
        name="a", params_m=0.1, train_accuracy=0.0, val_accuracy=0.0,
        gap=0.0, macro_auc=None, train_seconds=0.0,
    )
    invalid = finite.model_copy(update={"name": "b", "val_accuracy": score})

    with pytest.raises(ValueError, match="at least one candidate"):
        ArchitectureSearch._best([], [])
    with pytest.raises(ValueError, match="same length"):
        ArchitectureSearch._best(specs, [finite])
    with pytest.raises(ValueError, match="finite"):
        ArchitectureSearch._best(specs, [invalid, invalid])

    winner, _ = ArchitectureSearch._best(specs, [finite, invalid])
    reverse_winner, _ = ArchitectureSearch._best(specs[::-1], [invalid, finite])
    assert winner.name == "a"
    assert reverse_winner.name == "a"


@pytest.mark.parametrize(
    ("names", "accuracies"),
    [(["zero", "positive"], [0.0, 0.25]), (["positive", "zero"], [0.25, 0.0])],
)
def test_evaluate_and_best_prefer_positive_over_zero_in_either_order(
    monkeypatch, names, accuracies
):
    search = _metric_search(accuracies)
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(8, 8), num_samples=4)
    specs = _metric_specs(names)

    evals = asyncio.run(search._evaluate(specs, dataset, dataset, {}, tag="test"))
    winner, winner_eval = ArchitectureSearch._best(specs, evals)

    assert winner.name == "positive"
    assert winner_eval.val_accuracy == 0.25


def test_best_keeps_first_candidate_for_equal_finite_scores():
    specs = _metric_specs(["first", "second"])
    evals = [
        CandidateEval(
            name="first", params_m=0.1, train_accuracy=0.25, val_accuracy=0.25,
            gap=0.0, macro_auc=None, train_seconds=0.0,
        ),
        CandidateEval(
            name="second", params_m=0.1, train_accuracy=0.25, val_accuracy=0.25,
            gap=0.0, macro_auc=None, train_seconds=0.0,
        ),
    ]

    winner, _ = ArchitectureSearch._best(specs, evals)

    assert winner.name == "first"


def test_search_keeps_global_winner_across_rounds(monkeypatch):
    batches = [[_cand("round1")], [_cand("round2", widths=[16, 32])]]
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator(batches)),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 0])),
        train_backend=_MetricTrainBackend(),
        infer_backend=_MetricInferBackend([]),
        num_candidates=1, top_k=1, rounds=2,
    )
    monkeypatch.setattr(
        "dlens.agents._architecture_search._params_m", lambda spec: 0.1
    )
    scores = iter([0.0, 0.25])

    async def evaluate(specs, train_ref, val_ref, timings, tag, **kwargs):
        score = next(scores)
        return [CandidateEval(
            name=specs[0].name, params_m=0.1, train_accuracy=score,
            val_accuracy=score, gap=0.0, macro_auc=None, train_seconds=0.0,
        )]

    search._evaluate = evaluate
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(8, 8), num_samples=4)
    result = asyncio.run(search.search(
        task_description="round winner test", train_ref=dataset, val_ref=dataset
    ))

    assert result.winner.name == "round2"
    assert result.winner_eval.val_accuracy == 0.25


@pytest.mark.parametrize("bad_top_k", [0, -1, -5, False, True, 2.5, 3.0, float("nan"), "2", None])
def test_search_rejects_non_positive_top_k(bad_top_k):
    with pytest.raises(ValueError, match="top_k"):
        ArchitectureSearch(
            generator=object(),
            judge=object(),
            train_backend=_MetricTrainBackend(),
            infer_backend=_MetricInferBackend([]),
            top_k=bad_top_k,
        )


@pytest.mark.parametrize("param", ["num_candidates", "candidate_epochs"])
@pytest.mark.parametrize("bad_value", [0, -1, False, True, 2.5, 3.0, float("nan"), "2", None])
def test_search_rejects_non_positive_search_params(param, bad_value):
    generator = Mock()
    judge = Mock()
    with pytest.raises(ValueError, match=param):
        ArchitectureSearch(
            generator=generator,
            judge=judge,
            train_backend=_MetricTrainBackend(),
            infer_backend=_MetricInferBackend([]),
            **{param: bad_value},
        )
    assert generator.mock_calls == []
    assert judge.mock_calls == []


def test_search_rejects_candidate_epochs_above_the_training_config_limit():
    # TrainingConfig(epochs=1001) used to fail only in _evaluate, after the
    # generator and judge had been called.
    generator = Mock()
    judge = Mock()
    with pytest.raises(ValueError, match=r"^candidate_epochs must be <= 1000 .*got 1001$"):
        ArchitectureSearch(
            generator=generator,
            judge=judge,
            train_backend=_MetricTrainBackend(),
            infer_backend=_MetricInferBackend([]),
            candidate_epochs=1001,
        )
    assert generator.mock_calls == []
    assert judge.mock_calls == []


def test_search_accepts_candidate_epochs_at_the_training_config_limit():
    search = ArchitectureSearch(
        generator=object(),
        judge=object(),
        train_backend=_MetricTrainBackend(),
        infer_backend=_MetricInferBackend([]),
        candidate_epochs=1000,
    )
    assert search.candidate_epochs == 1000


@pytest.mark.parametrize("bad_rounds", [0, -1, -3, False, True, 2.5, 3.0, float("nan"), "2", None])
def test_search_rejects_invalid_rounds(bad_rounds):
    with pytest.raises(ValueError, match=f"^rounds must be an integer >= 1, got {bad_rounds!r}$"):
        ArchitectureSearch(
            generator=object(),
            judge=object(),
            train_backend=_MetricTrainBackend(),
            infer_backend=_MetricInferBackend([]),
            rounds=bad_rounds,
        )


@pytest.mark.parametrize("valid_rounds", [1, 2, 5])
def test_search_accepts_positive_rounds(valid_rounds):
    search = ArchitectureSearch(
        generator=object(),
        judge=object(),
        train_backend=_MetricTrainBackend(),
        infer_backend=_MetricInferBackend([]),
        rounds=valid_rounds,
    )
    assert search.rounds == valid_rounds


def test_search_top_k_larger_than_candidates_shortlists_all(monkeypatch):
    batch = [_cand("a"), _cand("b", family="cnn")]
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([1, 0])),
        train_backend=_MetricTrainBackend(),
        infer_backend=_MetricInferBackend([0.25, 0.5]),
        num_candidates=2,
        top_k=10,
        rounds=1,
    )
    monkeypatch.setattr(
        "dlens.agents._architecture_search._params_m", lambda spec: 0.1
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(8, 8), num_samples=4)

    result = asyncio.run(search.search(
        task_description="top_k > len(candidates)", train_ref=dataset, val_ref=dataset
    ))

    assert result.round_records[0].shortlist == ["b", "a"]
    assert len(result.rounds[0]) == 2
    assert result.winner.name == "a"


def _preset_cand(name: str, family: str = "resnet") -> dict:
    return {
        "name": name, "family": family, "input_shape": (16, 16), "channels": 1,
        "num_classes": 2, "depths": None, "widths": None, "rationale": "preset",
    }


def test_search_dedup_distinguishes_presets_and_catches_equivalent_structures(monkeypatch):
    # 1. Preset resnet18 vs resnet34 (both depths=None, widths=None) build distinct models
    #    and must NOT collide; explicit resnet18 ([2,2,2,2]/[64,128,256,512]) matches preset resnet18.
    # 2. ViT and MLPMixer depend only on (sum(depths), widths[-1]), so different partitions
    #    with identical effective structure must be deduplicated across rounds and within a round.
    batch1 = [
        _preset_cand("resnet18", "resnet"),
        _preset_cand("resnet34", "resnet"),
        _cand("resnet18_explicit", "resnet", [2, 2, 2, 2], [64, 128, 256, 512]),
        _cand("vit_a", "vit", [2, 2, 2, 2], [192, 192, 192, 192]),
        _cand("vit_a_same_round_dup", "vit", [4, 4], [96, 192]),
        _cand("mixer_a", "mlpmixer", [4, 4], [256, 256]),
    ]
    batch2 = [
        _cand("vit_b_equiv", "vit", [3, 5], [64, 192]),
        _cand("mixer_b_equiv", "mlpmixer", [3, 3, 2], [128, 192, 256]),
        _cand("mixer_distinct", "mlpmixer", [4, 4], [128, 128]),
    ]
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch1, batch2])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2, 3])),
        train_backend=_MetricTrainBackend(),
        infer_backend=_MetricInferBackend([0.5] * 10),
        num_candidates=6, top_k=4, rounds=2, candidate_epochs=1,
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)

    result = asyncio.run(search.search(task_description="dedup", train_ref=dataset, val_ref=dataset))
    r1, r2 = result.round_records
    assert r1.dropped_duplicate == ["resnet18_explicit", "vit_a_same_round_dup"]
    assert r1.shortlist == ["resnet18", "resnet34", "vit_a", "mixer_a"]
    assert r2.dropped_duplicate == ["vit_b_equiv", "mixer_b_equiv"]
    assert r2.shortlist == ["mixer_distinct"]


def test_structure_key_matches_build_model_across_all_families():
    from dlens.agents._architecture_search import _structure_key
    from dlens.tools._torch_backends import build_model

    def make(name, family, depths=None, widths=None, input_shape=(16, 16), channels=1, num_classes=2):
        return ArchitectureSpec(
            name=name, family=family, input_shape=input_shape,
            channels=channels, num_classes=num_classes, depths=depths, widths=widths,
        )

    def nparams(spec):
        return sum(p.numel() for p in build_model(spec).parameters())

    # Pairs that build identical models must share the same key (and exact parameter count).
    equivalent_pairs = [
        (make("resnet18", ArchFamily.RESNET), make("r18_exp", ArchFamily.RESNET, [2, 2, 2, 2], [64, 128, 256, 512])),
        (make("ResNet34", ArchFamily.RESNET), make("resnet34", ArchFamily.RESNET)),
        (make("resnet50", ArchFamily.RESNET), make("resnet18", ArchFamily.RESNET)),  # unknown preset falls back
        (make("cnn_def", ArchFamily.CNN), make("cnn_exp", ArchFamily.CNN, [2, 2, 2, 2], [64, 128, 256, 512])),
        (make("vit_def", ArchFamily.VIT), make("vit_exp", ArchFamily.VIT, [2, 2], [64, 128])),
        (make("vit_def", ArchFamily.VIT), make("vit_part", ArchFamily.VIT, [1, 3], [32, 128])),
        (make("mix_def", ArchFamily.MLPMIXER), make("mix_exp", ArchFamily.MLPMIXER, [2, 2], [64, 128])),
        (make("mix_def", ArchFamily.MLPMIXER), make("mix_part", ArchFamily.MLPMIXER, [1, 3], [32, 128])),
        (make("hyb_def", ArchFamily.HYBRID), make("hyb_exp", ArchFamily.HYBRID, [2, 2], [64, 128])),
        (make("eq_def", ArchFamily.EQUIVARIANT), make("eq_exp", ArchFamily.EQUIVARIANT, [2, 2], [64, 128])),
    ]
    for a, b in equivalent_pairs:
        assert _structure_key(a) == _structure_key(b), (a.name, b.name)
        assert nparams(a) == nparams(b), (a.name, b.name)

    # Pairs that build distinct models must produce distinct keys.
    distinct_pairs = [
        (make("resnet18", ArchFamily.RESNET), make("resnet34", ArchFamily.RESNET)),
        (make("cnn_def", ArchFamily.CNN), make("resnet18", ArchFamily.RESNET)),
        (make("vit_def", ArchFamily.VIT), make("mix_def", ArchFamily.MLPMIXER)),
        (make("hyb_a", ArchFamily.HYBRID, [2, 2], [64, 128]), make("hyb_b", ArchFamily.HYBRID, [1, 3], [64, 128])),
        (make("hyb_a", ArchFamily.HYBRID, [2, 2], [64, 128]), make("hyb_c", ArchFamily.HYBRID, [2, 2], [32, 128])),
        (make("eq_a", ArchFamily.EQUIVARIANT, [2, 2], [64, 128]), make("eq_b", ArchFamily.EQUIVARIANT, [1, 3], [64, 128])),
        (make("eq_a", ArchFamily.EQUIVARIANT, [2, 2], [64, 128]), make("cnn_a", ArchFamily.CNN, [2, 2], [64, 128])),
        # Different channels, num_classes, and ViT/MLPMixer patch geometry from input_shape stay distinct.
        (make("c1", ArchFamily.CNN, [1, 1], [8, 16], channels=1), make("c3", ArchFamily.CNN, [1, 1], [8, 16], channels=3)),
        (make("k2", ArchFamily.CNN, [1, 1], [8, 16], num_classes=2), make("k3", ArchFamily.CNN, [1, 1], [8, 16], num_classes=3)),
        (make("v150", ArchFamily.VIT, [2, 2], [64, 128], input_shape=(150, 150)),
         make("v160", ArchFamily.VIT, [2, 2], [64, 128], input_shape=(160, 160))),
    ]
    for a, b in distinct_pairs:
        assert _structure_key(a) != _structure_key(b), (a.name, b.name)


def test_search_deduplicates_repeated_judge_ranking_indices(monkeypatch):
    # Non-ascending judge ranking with duplicates, out-of-bounds indices, and omitted indices
    # must preserve first-occurrence order and fill top_k with distinct candidates.
    batch = [
        _cand("c0", "cnn", [1, 1], [8, 16]),
        _cand("c1", "cnn", [1, 2], [8, 16]),
        _cand("c2", "cnn", [2, 1], [8, 16]),
        _cand("c3", "cnn", [2, 2], [8, 16]),
    ]
    trained: list[str] = []

    class RecordingTrain(_MetricTrainBackend):
        def train(self, dataset, architecture, config):
            trained.append(architecture.name)
            return super().train(dataset, architecture, config)

    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([2, -1, 2, 99, 1, 1])),
        train_backend=RecordingTrain(),
        infer_backend=_MetricInferBackend([0.5, 0.75, 0.25]),
        num_candidates=4, top_k=3, rounds=1, candidate_epochs=1,
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)

    result = asyncio.run(search.search(task_description="judge-dup", train_ref=dataset, val_ref=dataset))
    assert result.round_records[0].judge_ranking == [2, 1]
    assert result.round_records[0].shortlist == ["c2", "c1", "c0"]
    assert trained == ["c2", "c1", "c0"]
    assert result.winner.name == "c1"

    # All out-of-bounds ranking falls back cleanly to [0, 1, 2, 3].
    trained.clear()
    fallback_search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([-5, 99])),
        train_backend=RecordingTrain(),
        infer_backend=_MetricInferBackend([0.5, 0.75]),
        num_candidates=4, top_k=2, rounds=1, candidate_epochs=1,
    )
    fallback_res = asyncio.run(fallback_search.search(task_description="oob", train_ref=dataset, val_ref=dataset))
    assert fallback_res.round_records[0].judge_ranking == []
    assert trained == ["c0", "c1"]


def _five_cnn_candidates():
    return [
        _cand(f"c{i}", "cnn", depths, [8, 16])
        for i, depths in enumerate([[1, 1], [1, 2], [2, 1], [2, 2], [3, 1]])
    ]


def test_search_record_lists_only_the_candidates_the_judge_ranked(monkeypatch):
    # #908: the judge ranks 2 of 4. The shortlist still fills from the filled list,
    # but the record keeps the judge's own order, so judge_ranks() leaves the
    # other two unranked instead of giving them ranks 3 and 4.
    from dlens.tools._rank_validity import judge_ranks

    batch = _five_cnn_candidates()[:4]
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([2, 0])),
        train_backend=_MetricTrainBackend(),
        infer_backend=_MetricInferBackend([0.5, 0.75]),
        num_candidates=4, top_k=2, rounds=1, candidate_epochs=1,
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)

    result = asyncio.run(search.search(task_description="partial", train_ref=dataset, val_ref=dataset))
    assert result.round_records[0].judge_ranking == [2, 0]
    assert result.judge_ranking == [2, 0]
    assert result.round_records[0].shortlist == ["c2", "c0"]
    assert judge_ranks(result.model_dump(mode="json")) == {
        "c0": 2, "c1": None, "c2": 1, "c3": None,
    }


def test_search_exploration_with_a_partial_judge_ranking_is_unchanged(monkeypatch):
    # #908: exploration still samples from the filled list, so a candidate the
    # judge left out (c4, appended last) can still be explored.
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([_five_cnn_candidates()])),
        judge=ArchitectureJudge(model=make_scripted_judge([3, 1])),
        train_backend=_MetricTrainBackend(),
        infer_backend=_MetricInferBackend([0.5, 0.75]),
        num_candidates=5, top_k=1, rounds=1, candidate_epochs=1,
        explore_k=1, explore_seed=0,
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)

    result = asyncio.run(search.search(task_description="partial-explore", train_ref=dataset, val_ref=dataset))
    record = result.round_records[0]
    assert record.judge_ranking == [3, 1]
    assert record.shortlist == ["c3"]
    assert record.explored == ["c4"]
    assert [ev.source for ev in record.evals] == ["judge", "explore"]
    assert result.winner.name == "c4"


def test_search_does_not_ban_untrained_judge_rejected_candidates(monkeypatch):
    # Round 1: cand_b (vit [2,2]/[64,128]) is rejected by the judge (top_k=1) and never trained.
    # Round 2: re-proposing cand_b via an equivalent partition is allowed and trained
    #          (while an equivalent intra-round duplicate is still dropped via round_seen,
    #          and already-trained cand_a is dropped via evaluated).
    # Round 3: once cand_b has been evaluated in Round 2, re-proposing it in Round 3 is dropped.
    batch1 = [
        _cand("cand_a", "cnn", [1, 1], [8, 16]),
        _cand("cand_b", "vit", [2, 2], [64, 128]),
    ]
    batch2 = [
        _cand("cand_a", "cnn", [1, 1], [8, 16]),
        _cand("cand_b_revisited", "vit", [1, 3], [32, 128]),
        _cand("cand_b_intra_round_dup", "vit", [3, 1], [16, 128]),
    ]
    batch3 = [
        _cand("cand_b_already_trained", "vit", [2, 2], [64, 128]),
        _cand("cand_c_novel", "cnn", [2, 2], [8, 16]),
    ]
    trained: list[str] = []

    class RecordingTrain(_MetricTrainBackend):
        def train(self, dataset, architecture, config):
            trained.append(architecture.name)
            return super().train(dataset, architecture, config)

    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch1, batch2, batch3])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=RecordingTrain(),
        infer_backend=_MetricInferBackend([0.5, 0.75, 0.5]),
        num_candidates=3, top_k=1, rounds=3, candidate_epochs=1,
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)

    result = asyncio.run(search.search(task_description="revisit", train_ref=dataset, val_ref=dataset))
    r1, r2, r3 = result.round_records
    assert r1.dropped_duplicate == []
    assert r1.shortlist == ["cand_a"]
    assert r2.dropped_duplicate == ["cand_a", "cand_b_intra_round_dup"]
    assert r2.shortlist == ["cand_b_revisited"]
    assert r3.dropped_duplicate == ["cand_b_already_trained"]
    assert r3.shortlist == ["cand_c_novel"]
    assert trained == ["cand_a", "cand_b_revisited", "cand_c_novel"]
    assert result.winner.name == "cand_b_revisited"
    assert result.winner_eval.val_accuracy == 0.75


def _clock_for_rounds(round_durations: list[tuple[float, float, list[float]]]):
    from types import SimpleNamespace


    now = 0.0
    ticks: list[float] = []
    for gen_s, judge_s, cand_durations in round_durations:
        ticks.extend([now, now + gen_s])
        now += gen_s
        ticks.extend([now, now + judge_s])
        now += judge_s
        ticks.append(now)
        for dt in cand_durations:
            ticks.extend([now, now + dt])
            now += dt
        ticks.append(now)
    it = iter(ticks)
    return SimpleNamespace(monotonic=lambda: next(it))


def _run_timed_search(
    monkeypatch,
    round_specs: list[list[dict]],
    round_durations: list[tuple[float, float, list[float]]],
):
    from dlens.tools._inference import MockInferBackend
    from dlens.tools._training import MockTrainBackend

    k = max(len(batch) for batch in round_specs)
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator(round_specs)),
        judge=ArchitectureJudge(model=make_scripted_judge(list(range(k)))),
        train_backend=MockTrainBackend(),
        infer_backend=MockInferBackend(),
        num_candidates=k,
        top_k=k,
        rounds=len(round_specs),
        candidate_epochs=1,
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    monkeypatch.setattr(
        "dlens.agents._architecture_search.time", _clock_for_rounds(round_durations)
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=8)
    return asyncio.run(
        search.search(task_description="timing test", train_ref=dataset, val_ref=dataset)
    )


def test_search_timings_preserve_duplicate_candidate_names(monkeypatch):
    batch = [
        _cand("same", "cnn", [1, 1], [8, 8]),
        _cand("same", "cnn", [1, 1], [8, 16]),
    ]
    result = _run_timed_search(monkeypatch, [batch], [(1.0, 1.0, [3.0, 4.0])])

    assert [ev.train_seconds for ev in result.round_records[0].evals] == [3.0, 4.0]
    assert result.round_records[0].train_s == 7.0
    assert result.timings == {
        "round1_generate_s": 1.0,
        "round1_judge_s": 1.0,
        "round1_c0_same_s": 3.0,
        "round1_c1_same_s": 4.0,
        "search_total_s": 9.0,
    }


def test_search_timings_do_not_collide_with_phase_keys(monkeypatch):
    batch = [
        _cand("judge", "cnn", [1, 1], [8, 8]),
        _cand("generate", "cnn", [1, 1], [8, 16]),
    ]
    result = _run_timed_search(monkeypatch, [batch], [(1.0, 1.0, [3.0, 4.0])])

    assert result.timings == {
        "round1_generate_s": 1.0,
        "round1_judge_s": 1.0,
        "round1_c0_judge_s": 3.0,
        "round1_c1_generate_s": 4.0,
        "search_total_s": 9.0,
    }


def test_search_timings_unique_names_control(monkeypatch):
    batch = [
        _cand("alpha", "cnn", [1, 1], [8, 8]),
        _cand("beta", "cnn", [1, 1], [8, 16]),
    ]
    result = _run_timed_search(monkeypatch, [batch], [(1.0, 1.0, [3.0, 4.0])])

    assert result.timings == {
        "round1_generate_s": 1.0,
        "round1_judge_s": 1.0,
        "round1_c0_alpha_s": 3.0,
        "round1_c1_beta_s": 4.0,
        "search_total_s": 9.0,
    }


def test_search_timings_multi_round_with_repeated_names(monkeypatch):
    batch1 = [
        _cand("same", "cnn", [1, 1], [8, 8]),
        _cand("same", "cnn", [1, 1], [8, 12]),
    ]
    batch2 = [
        _cand("same", "cnn", [1, 1], [8, 16]),
        _cand("judge", "cnn", [1, 1], [8, 20]),
        _cand("generate", "cnn", [1, 1], [8, 24]),
    ]
    result = _run_timed_search(
        monkeypatch,
        [batch1, batch2],
        [(1.0, 1.0, [3.0, 4.0]), (2.0, 1.5, [2.5, 3.5, 4.5])],
    )

    assert result.timings == {
        "round1_generate_s": 1.0,
        "round1_judge_s": 1.0,
        "round1_c0_same_s": 3.0,
        "round1_c1_same_s": 4.0,
        "round2_generate_s": 2.0,
        "round2_judge_s": 1.5,
        "round2_c0_same_s": 2.5,
        "round2_c1_judge_s": 3.5,
        "round2_c2_generate_s": 4.5,
        "search_total_s": 23.0,
    }


def test_search_default_matches_baseline_arch_search_result(monkeypatch):
    import json

    from dlens.agents._architecture_search import ArchSearchResult
    from dlens.tools._inference import MockInferBackend
    from dlens.tools._training import MockTrainBackend

    batch = [
        _cand("c0", "cnn", [1, 1], [8, 8]),
        _cand("c1", "cnn", [1, 1], [8, 16]),
        _cand("c2", "cnn", [1, 2], [8, 16]),
    ]
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([2, 0, 1])),
        train_backend=MockTrainBackend(),
        infer_backend=MockInferBackend(),
        num_candidates=3,
        top_k=2,
        rounds=1,
        candidate_epochs=1,
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    monkeypatch.setattr(
        "dlens.agents._architecture_search.time", _clock_for_rounds([(1.0, 1.0, [2.0, 3.0])])
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=8)

    result = asyncio.run(
        search.search(task_description="default baseline", train_ref=dataset, val_ref=dataset)
    )

    assert result.round_records[0].explored is None
    assert all(ev.source is None for ev in result.round_records[0].evals)
    assert all(ev.timed_out is None for ev in result.round_records[0].evals)
    assert all(ev.epochs_completed is None for ev in result.round_records[0].evals)
    assert result.winner_eval.source is None
    assert result.winner_eval.timed_out is None
    assert result.winner_eval.epochs_completed is None

    expected_eval_0 = {
        "name": "c2",
        "params_m": 0.1,
        "train_accuracy": result.rounds[0][0].train_accuracy,
        "val_accuracy": result.rounds[0][0].val_accuracy,
        "gap": result.rounds[0][0].gap,
        "macro_auc": result.rounds[0][0].macro_auc,
        "train_seconds": 2.0,
    }
    expected_eval_1 = {
        "name": "c0",
        "params_m": 0.1,
        "train_accuracy": result.rounds[0][1].train_accuracy,
        "val_accuracy": result.rounds[0][1].val_accuracy,
        "gap": result.rounds[0][1].gap,
        "macro_auc": result.rounds[0][1].macro_auc,
        "train_seconds": 3.0,
    }
    expected_dump = {
        "proposed": [ArchitectureSpec.model_validate(c).model_dump(mode="json") for c in batch],
        "dropped_unbuildable": [],
        "judge_ranking": [2, 0, 1],
        "judge_reasoning": "scripted ranking",
        "rounds": [[expected_eval_0, expected_eval_1]],
        "round_records": [
            {
                "round_index": 1,
                "proposed": [
                    ArchitectureSpec.model_validate(c).model_dump(mode="json") for c in batch
                ],
                "dropped_unbuildable": [],
                "dropped_duplicate": [],
                "judge_ranking": [2, 0, 1],
                "judge_reasoning": "scripted ranking",
                "shortlist": ["c2", "c0"],
                "evals": [expected_eval_0, expected_eval_1],
                "round_winner": result.round_records[0].round_winner,
                "generate_s": 1.0,
                "judge_s": 1.0,
                "train_s": 5.0,
            }
        ],
        "winner": result.winner.model_dump(mode="json"),
        "winner_eval": dict(
            expected_eval_0
            if result.winner.name == expected_eval_0["name"]
            else expected_eval_1
        ),
        "timings": {
            "round1_generate_s": 1.0,
            "round1_judge_s": 1.0,
            "round1_c0_c2_s": 2.0,
            "round1_c1_c0_s": 3.0,
            "search_total_s": 7.0,
        },
    }

    for dumped in (
        result.model_dump(mode="json"),
        json.loads(result.model_dump_json()),
    ):
        assert dumped == expected_dump
        assert "recheck_evals" not in dumped
        assert "explored" not in dumped["round_records"][0]
        assert "probe_times_s" not in dumped["round_records"][0]
        assert "rung_evals" not in dumped["round_records"][0]
        assert all(
            "source" not in ev
            and "timed_out" not in ev
            and "over_budget" not in ev
            and "epochs_completed" not in ev
            for ev in dumped["round_records"][0]["evals"]
        )
        assert "source" not in dumped["winner_eval"]
        assert "timed_out" not in dumped["winner_eval"]
        assert "over_budget" not in dumped["winner_eval"]
        assert "epochs_completed" not in dumped["winner_eval"]
    assert "recheck_evals" not in result.model_dump()
    assert "explored" not in result.round_records[0].model_dump()
    assert "probe_times_s" not in result.round_records[0].model_dump()
    assert "rung_evals" not in result.round_records[0].model_dump()
    assert ArchSearchResult.model_validate(result.model_dump(mode="json")) == result


def test_search_exploration_recovers_candidate_outside_shortlist(monkeypatch):
    import random

    from dlens.tools._rank_validity import judge_ranks

    batch = [
        _cand("c0", "cnn", [1, 1], [8, 8]),
        _cand("c1", "cnn", [1, 1], [8, 16]),
        _cand("c2", "cnn", [1, 2], [8, 16]),
        _cand("c3", "cnn", [2, 2], [8, 16]),
    ]
    # Judge puts c0, c1 at top_k=2 and leaves [c2, c3] unshortlisted; c2/c3 score higher.
    scores_by_name = {"c0": 0.25, "c1": 0.25, "c2": 0.75, "c3": 0.75}

    class NamedInfer:
        name = "named-metric"

        def infer(self, weights_path, dataset):
            acc = scores_by_name[Path(weights_path).parent.name]
            preds = [0, 0, 1, 1] if acc == 0.75 else [0, 1, 1, 1]
            if acc == 0.25:
                preds = [1, 1, 1, 0]
            return InferResult(
                run_id="infer", num_samples=4, num_classes=2,
                predictions=preds, true_labels=[0, 0, 1, 1],
                accuracy=acc, backend=self.name,
            )

    class NamedTrain:
        name = "named-train"

        def train(self, dataset, architecture, config):
            return TrainResult(
                run_id=architecture.name,
                weights_path=f"/tmp/{architecture.name}/best.pt",
                num_classes=dataset.num_classes,
                epochs_completed=1,
                metrics={"train_accuracy": 0.5},
                backend=self.name,
            )

    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)

    random.seed(12345)
    before_state = random.getstate()

    def run_once():
        search = ArchitectureSearch(
            generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
            judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2, 3])),
            train_backend=NamedTrain(),
            infer_backend=NamedInfer(),
            num_candidates=4,
            top_k=2,
            rounds=1,
            candidate_epochs=1,
            explore_k=1,
            explore_seed=7,
        )
        return asyncio.run(search.search(task_description="explore", train_ref=dataset, val_ref=dataset))

    res1 = run_once()
    res2 = run_once()
    assert random.getstate() == before_state

    rec1, rec2 = res1.round_records[0], res2.round_records[0]
    assert rec1.shortlist == ["c0", "c1"]
    assert rec1.explored is not None and len(rec1.explored) == 1
    assert rec1.explored == rec2.explored
    assert rec1.explored[0] in {"c2", "c3"}
    assert [ev.source for ev in rec1.evals] == ["judge", "judge", "explore"]
    assert res1.winner.name == rec1.explored[0]
    assert res1.winner_eval.source == "explore"
    assert res1.winner_eval.val_accuracy == 1.0
    assert judge_ranks(res1.model_dump(mode="json")) == {"c0": 1, "c1": 2, "c2": 3, "c3": 4}


def test_search_exploration_records_history_and_deduplicates_across_rounds(monkeypatch):
    seen_prompts: list[str] = []

    class RecordingGenerator:
        def __init__(self, inner):
            self._inner = inner

        async def arun(self, prompt: str):
            seen_prompts.append(prompt)
            return await self._inner.arun(prompt)

    batch1 = [
        _cand("picked", "cnn", [1, 1], [8, 8]),
        _cand("explored_cand", "cnn", [1, 1], [8, 16]),
    ]
    batch2 = [
        _cand("explored_cand", "cnn", [1, 1], [8, 16]),
        _cand("round2_new", "cnn", [1, 2], [8, 16]),
    ]
    inner_gen = ArchitectureGenerator(model=make_scripted_generator([batch1, batch2]))
    search = ArchitectureSearch(
        generator=RecordingGenerator(inner_gen),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=_MetricTrainBackend(),
        infer_backend=_MetricInferBackend([0.5, 0.75, 0.5]),
        num_candidates=2,
        top_k=1,
        rounds=2,
        candidate_epochs=1,
        explore_k=1,
        explore_seed=0,
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)

    result = asyncio.run(search.search(task_description="multi", train_ref=dataset, val_ref=dataset))

    r1, r2 = result.round_records
    assert r1.shortlist == ["picked"]
    assert r1.explored == ["explored_cand"]
    assert "explored_cand" in seen_prompts[1]
    assert r2.dropped_duplicate == ["explored_cand"]
    assert r2.shortlist == ["round2_new"]
    assert r2.explored == []
    assert [ev.source for ev in r2.evals] == ["judge"]
    assert result.winner.name == "explored_cand"


@pytest.mark.parametrize("bad_explore_k", [-1, -3, False, True, 2.5, 3.0, float("nan"), "2", None])
def test_search_rejects_invalid_explore_k(bad_explore_k):
    with pytest.raises(ValueError, match="explore_k"):
        ArchitectureSearch(
            generator=object(),
            judge=object(),
            train_backend=_MetricTrainBackend(),
            infer_backend=_MetricInferBackend([]),
            explore_k=bad_explore_k,
        )


def test_search_rejects_bool_explore_seed():
    with pytest.raises(ValueError, match="explore_seed"):
        ArchitectureSearch(
            generator=object(),
            judge=object(),
            train_backend=_MetricTrainBackend(),
            infer_backend=_MetricInferBackend([]),
            explore_seed=True,
        )


def test_search_exploration_caps_when_explore_k_exceeds_remaining(monkeypatch):
    batch = [
        _cand("c0", "cnn", [1, 1], [8, 8]),
        _cand("c1", "cnn", [1, 1], [8, 16]),
        _cand("c2", "cnn", [1, 2], [8, 16]),
    ]
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2])),
        train_backend=_MetricTrainBackend(),
        infer_backend=_MetricInferBackend([0.5, 0.25, 0.75]),
        num_candidates=3,
        top_k=1,
        rounds=1,
        candidate_epochs=1,
        explore_k=5,
        explore_seed=0,
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)

    result = asyncio.run(search.search(task_description="cap", train_ref=dataset, val_ref=dataset))
    rec = result.round_records[0]
    assert rec.shortlist == ["c0"]
    assert sorted(rec.explored) == ["c1", "c2"]
    assert [ev.source for ev in rec.evals] == ["judge", "explore", "explore"]
    assert result.winner.name == rec.explored[1]
    assert result.winner_eval.val_accuracy == 0.75


@pytest.mark.parametrize("bad_cap", [0, 0.0, -1.5, float("nan"), float("inf"), False, True])
def test_search_rejects_invalid_time_cap_s(bad_cap):
    with pytest.raises(ValueError, match="time_cap_s"):
        ArchitectureSearch(
            generator=object(),
            judge=object(),
            train_backend=_MetricTrainBackend(),
            infer_backend=_MetricInferBackend([]),
            time_cap_s=bad_cap,
        )


def test_search_rejects_non_bool_probe_cost():
    with pytest.raises(ValueError, match="probe_cost"):
        ArchitectureSearch(
            generator=object(),
            judge=object(),
            train_backend=_MetricTrainBackend(),
            infer_backend=_MetricInferBackend([]),
            probe_cost=1,  # type: ignore[arg-type]
        )


class _TimedMockTrainBackend:
    name = "timed-mock"

    def __init__(self, timings_by_name: dict[str, tuple[float, bool]], clock_ref: list[float]) -> None:
        self._timings_by_name = timings_by_name
        self._clock = clock_ref
        self.calls: list[tuple[str, int, float | None]] = []

    def train(self, dataset, architecture, config, *, deadline=None):
        duration, cap_hit = self._timings_by_name[architecture.name]
        self.calls.append((architecture.name, config.epochs, deadline))
        self._clock[0] += duration
        metrics = {"train_accuracy": 0.6}
        epochs_run = 1 if cap_hit else config.epochs
        if cap_hit:
            metrics["timed_out"] = 1.0
        return TrainResult(
            run_id=architecture.name,
            weights_path=f"/tmp/{architecture.name}/best.pt",
            backend=self.name,
            num_classes=dataset.num_classes,
            metrics=metrics,
            epochs_run=epochs_run,
        )


class _NamedValInferBackend:
    name = "named-val"

    def __init__(self, acc_by_name: dict[str, float]) -> None:
        self._acc_by_name = acc_by_name

    def infer(self, weights_path, dataset):
        name = Path(weights_path).parent.name
        acc = self._acc_by_name[name]
        preds = [0, 0, 1, 1] if acc == 1.0 else ([0, 1, 1, 0] if acc == 0.5 else [1, 1, 0, 0])
        return InferResult(
            run_id="infer",
            num_samples=4,
            num_classes=2,
            predictions=preds,
            true_labels=[0, 0, 1, 1],
            accuracy=acc,
            backend=self.name,
        )


def test_search_time_cap_excludes_capped_candidate_and_annotates_history(monkeypatch):
    from types import SimpleNamespace


    seen_gen_prompts: list[str] = []

    class RecordingGen(ArchitectureGenerator):
        async def arun(self, prompt, *a, **kw):  # type: ignore[override]
            seen_gen_prompts.append(prompt)
            return await super().arun(prompt, *a, **kw)

    clock = [0.0]
    monkeypatch.setattr("dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch1 = [_cand("slow_high", "equivariant"), _cand("fast_ok", "cnn", [1, 1], [8, 16])]
    batch2 = [_cand("slow_high", "equivariant"), _cand("fast_r2", "cnn", [1, 2], [8, 16])]
    backend = _TimedMockTrainBackend(
        {"slow_high": (8.0, True), "fast_ok": (1.0, False), "fast_r2": (1.0, False)},
        clock,
    )
    infer = _NamedValInferBackend({"slow_high": 1.0, "fast_ok": 0.5, "fast_r2": 0.5})
    search = ArchitectureSearch(
        generator=RecordingGen(model=make_scripted_generator([batch1, batch2])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=backend,
        infer_backend=infer,
        num_candidates=2,
        top_k=2,
        rounds=2,
        candidate_epochs=4,
        time_cap_s=5.0,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)
    result = asyncio.run(search.search(task_description="cap test", train_ref=dataset, val_ref=dataset))

    r1, r2 = result.round_records
    assert r1.evals[0].timed_out is True and r1.evals[0].epochs_completed == 1
    assert r1.evals[1].timed_out is False and r1.evals[1].epochs_completed == 4
    assert r1.round_winner == "fast_ok"
    assert result.winner.name == "fast_ok"
    assert result.winner_eval.timed_out is False
    assert "[TIMED OUT after 1/4 epochs" in seen_gen_prompts[1]
    assert "fast_ok" in seen_gen_prompts[1] and "[TIMED OUT" not in seen_gen_prompts[1].split("fast_ok")[1].splitlines()[0]
    assert r2.dropped_duplicate == ["slow_high"]
    assert all(call[2] is not None for call in backend.calls)


def test_search_time_cap_preserves_incumbent_when_later_round_all_timed_out(monkeypatch):
    from types import SimpleNamespace


    clock = [0.0]
    monkeypatch.setattr("dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch1 = [_cand("r1_winner", "cnn")]
    batch2 = [_cand("r2_slow_a", "equivariant"), _cand("r2_slow_b", "equivariant", [1, 2], [8, 16])]
    backend = _TimedMockTrainBackend(
        {"r1_winner": (1.0, False), "r2_slow_a": (9.0, True), "r2_slow_b": (9.0, True)},
        clock,
    )
    infer = _NamedValInferBackend({"r1_winner": 0.5, "r2_slow_a": 1.0, "r2_slow_b": 1.0})
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch1, batch2])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=backend,
        infer_backend=infer,
        num_candidates=2,
        top_k=2,
        rounds=2,
        candidate_epochs=4,
        time_cap_s=5.0,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)
    result = asyncio.run(search.search(task_description="all capped r2", train_ref=dataset, val_ref=dataset))

    r1, r2 = result.round_records
    assert r1.round_winner == "r1_winner"
    assert r2.round_winner == ""
    assert all(ev.timed_out is True for ev in r2.evals)
    assert result.winner.name == "r1_winner"
    assert result.winner_eval.timed_out is False


def test_search_time_cap_raises_when_no_round_finishes_any_candidate(monkeypatch):
    from types import SimpleNamespace


    clock = [0.0]
    monkeypatch.setattr("dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch1 = [_cand("slow1", "equivariant")]
    batch2 = [_cand("slow2", "equivariant", [1, 2], [8, 16])]
    backend = _TimedMockTrainBackend({"slow1": (10.0, True), "slow2": (10.0, True)}, clock)
    infer = _NamedValInferBackend({"slow1": 1.0, "slow2": 1.0})
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch1, batch2])),
        judge=ArchitectureJudge(model=make_scripted_judge([0])),
        train_backend=backend,
        infer_backend=infer,
        num_candidates=1,
        top_k=1,
        rounds=2,
        candidate_epochs=4,
        time_cap_s=2.0,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)
    with pytest.raises(RuntimeError, match="no evaluable candidate"):
        asyncio.run(search.search(task_description="all timed out", train_ref=dataset, val_ref=dataset))


def test_search_probe_cost_shows_epoch_time_to_judge_only_when_enabled(monkeypatch):
    from types import SimpleNamespace


    def _run_probe(probe_cost: bool):
        import random

        clock = [0.0]
        seen_judge_prompts: list[str] = []

        class RecordingJudge(ArchitectureJudge):
            async def arun(self, prompt, *a, **kw):  # type: ignore[override]
                seen_judge_prompts.append(prompt)
                return await super().arun(prompt, *a, **kw)

        monkeypatch.setattr(
            "dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0])
        )
        monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
        # Slow candidate appears first in proposal order to catch fastest-first reordering (Mutant 9).
        batch = [_cand("slow_first", "equivariant", [1, 2], [8, 16]), _cand("fast_net", "cnn")]
        backend = _TimedMockTrainBackend({"fast_net": (0.125, False), "slow_first": (2.5, False)}, clock)
        infer = _NamedValInferBackend({"fast_net": 0.5, "slow_first": 0.5})
        search = ArchitectureSearch(
            generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
            judge=RecordingJudge(model=make_scripted_judge([0, 1])),
            train_backend=backend,
            infer_backend=infer,
            num_candidates=2,
            top_k=1,
            rounds=1,
            candidate_epochs=4,
            probe_cost=probe_cost,
        )
        dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)
        rng_before = random.getstate()
        res = asyncio.run(search.search(task_description="probe", train_ref=dataset, val_ref=dataset))
        assert random.getstate() == rng_before  # Mutant 8: probe/search must not touch global RNG
        return res, seen_judge_prompts[0], backend.calls

    res_off, prompt_off, calls_off = _run_probe(False)
    assert "round1_probe_s" not in res_off.timings
    assert res_off.round_records[0].probe_times_s is None
    assert "probe_call_s=" not in prompt_off
    assert len(calls_off) == 1  # top_k=1 only
    assert calls_off[0][2] is None  # Mutant 4: time_cap_s=None must not pass deadline

    res_on, prompt_on, calls_on = _run_probe(True)
    assert res_on.timings["round1_probe_s"] == 2.6
    assert res_on.round_records[0].probe_times_s == [2.5, 0.125]
    assert "1-epoch training call" in prompt_on
    assert "probe_call_s=2.500s" in prompt_on
    assert "probe_call_s=0.125s" in prompt_on
    # Mutant 9: candidate indices and proposal order stay unchanged after probing.
    assert prompt_on.index("[0] name=slow_first") < prompt_on.index("[1] name=fast_net")
    assert res_on.round_records[0].shortlist == ["slow_first"]
    assert [c[1] for c in calls_on] == [1, 1, 4]  # 2x 1-epoch probes + 1 full candidate eval
    assert all(c[2] is None for c in calls_on)


def test_search_distinguishes_timed_out_vs_over_budget_and_checks_exact_deadlines(monkeypatch):
    """Mutants 4, 5, 6, 7: exact deadline = t0 + time_cap_s; backend flag vs elapsed budget."""
    from types import SimpleNamespace


    seen_gen_prompts: list[str] = []

    class RecordingGen(ArchitectureGenerator):
        async def arun(self, prompt, *a, **kw):  # type: ignore[override]
            seen_gen_prompts.append(prompt)
            return await super().arun(prompt, *a, **kw)

    class _DetailedMockTrainBackend:
        name = "detailed-mock"

        def __init__(self, spec_plan: dict[str, tuple[float, bool]], clock_ref: list[float]) -> None:
            self._plan = spec_plan
            self._clock = clock_ref
            self.calls: list[tuple[str, int, float | None, float]] = []

        def train(self, dataset, architecture, config, *, deadline=None):
            t_start = self._clock[0]
            duration, flag_timed_out = self._plan[architecture.name]
            self.calls.append((architecture.name, config.epochs, deadline, t_start))
            self._clock[0] += duration
            metrics = {"train_accuracy": 0.6}
            if flag_timed_out:
                metrics["timed_out"] = 1.0
            return TrainResult(
                run_id=architecture.name,
                weights_path=f"/tmp/{architecture.name}/best.pt",
                backend=self.name,
                num_classes=dataset.num_classes,
                metrics=metrics,
                epochs_run=1 if flag_timed_out else config.epochs,
            )

    clock = [100.0]
    monkeypatch.setattr("dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    # - cut_fast: elapsed 1.0 < cap 5.0, backend sets timed_out=1.0 -> timed_out=True, over_budget=False (Mutant 6)
    # - slow_complete: elapsed 8.0 > cap 5.0, backend finishes all epochs -> timed_out=False, over_budget=True (Mutant 7)
    #   and MUST remain eligible to win since it was not cut short (Review #1).
    # - fast_r2: elapsed 1.0, finishes within cap.
    batch1 = [_cand("cut_fast", "equivariant"), _cand("slow_complete", "cnn", [1, 1], [8, 16])]
    batch2 = [_cand("fast_r2", "cnn", [1, 2], [8, 16])]
    backend = _DetailedMockTrainBackend(
        {"cut_fast": (1.0, True), "slow_complete": (8.0, False), "fast_r2": (1.0, False)},
        clock,
    )
    infer = _NamedValInferBackend({"cut_fast": 1.0, "slow_complete": 1.0, "fast_r2": 0.5})
    orig_infer = infer.infer

    def slow_infer(weights_path, dataset_arg):
        # Advance the monotonic clock during inference to prove inference time
        # does not count toward training over_budget.
        clock[0] += 10.0
        return orig_infer(weights_path, dataset_arg)

    infer.infer = slow_infer  # type: ignore[method-assign]
    search = ArchitectureSearch(
        generator=RecordingGen(model=make_scripted_generator([batch1, batch2])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=backend,
        infer_backend=infer,
        num_candidates=2,
        top_k=2,
        rounds=2,
        candidate_epochs=4,
        time_cap_s=5.0,
        probe_cost=True,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)
    result = asyncio.run(search.search(task_description="budget vs timeout", train_ref=dataset, val_ref=dataset))

    r1, r2 = result.round_records
    assert r1.evals[0].timed_out is True and r1.evals[0].over_budget is False
    assert r1.evals[1].timed_out is False and r1.evals[1].over_budget is True
    assert r2.evals[0].over_budget is False  # 1.0s train <= 5.0s cap despite +10.0s infer time
    # slow_complete finished all epochs slowly, so it still wins over cut_fast.
    assert r1.round_winner == "slow_complete"
    assert result.winner.name == "slow_complete"
    assert result.winner_eval.timed_out is False
    assert result.winner_eval.over_budget is True
    assert "[TIMED OUT after 1/4 epochs" in seen_gen_prompts[1]
    assert "[OVER BUDGET:" in seen_gen_prompts[1]
    # Mutant 5: every deadline equals exact t_start + time_cap_s (not doubled).
    for _name, _ep, deadline, t_start in backend.calls:
        assert deadline == pytest.approx(t_start + 5.0)


def test_search_probe_writes_checkpoints_to_temp_dir_only(tmp_path: Path, monkeypatch):
    """Review #4: probe checkpoints go into a temporary directory, leaving output_root clean."""
    from dlens.tools._torch_backends import TorchTrainBackend

    run_dir = tmp_path / "run_output"
    probe_roots: list[str] = []
    orig_train = TorchTrainBackend.train

    def spy_train(self_b, ds, spec, cfg, *, deadline=None):
        probe_roots.append(self_b._output_root)
        return TrainResult(
            run_id="fake",
            weights_path=str(Path(self_b._output_root) / "model.pt"),
            backend="torch",
            num_classes=ds.num_classes,
            metrics={"train_accuracy": 0.5},
            epochs_run=cfg.epochs,
        )

    del orig_train
    monkeypatch.setattr(TorchTrainBackend, "train", spy_train)
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    backend = TorchTrainBackend(output_root=str(run_dir), device="cpu")
    batch = [_cand("c_a", "cnn"), _cand("c_b", "cnn", [1, 2], [8, 16])]
    infer = _NamedValInferBackend({"run_output": 0.5})
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=backend,
        infer_backend=infer,
        num_candidates=2,
        top_k=1,
        rounds=1,
        candidate_epochs=2,
        probe_cost=True,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)
    asyncio.run(search.search(task_description="tmp probe dir", train_ref=dataset, val_ref=dataset))

    # First 2 calls are probes -> redirected away from run_dir; 3rd call is real eval -> run_dir.
    assert len(probe_roots) == 3
    assert probe_roots[0] != str(run_dir)
    assert probe_roots[1] != str(run_dir)
    assert probe_roots[2] == str(run_dir)
    assert backend._output_root == str(run_dir)
    assert not Path(probe_roots[0]).exists()  # TemporaryDirectory cleaned up automatically


def test_search_time_cap_does_not_pass_deadline_when_backend_omits_kwarg(monkeypatch):
    """Mutant 4: _train_with_cap omits deadline when time_cap_s=None and for simple backends."""

    class _NoDeadlineBackend:
        name = "no-deadline"

        def __init__(self) -> None:
            self.called = False

        def train(self, dataset, architecture, config):
            self.called = True
            return TrainResult(
                run_id=architecture.name,
                weights_path=f"/tmp/{architecture.name}/best.pt",
                backend=self.name,
                num_classes=dataset.num_classes,
                metrics={"train_accuracy": 0.5},
                epochs_run=config.epochs,
            )

    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    backend = _NoDeadlineBackend()
    batch = [_cand("plain", "cnn")]
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0])),
        train_backend=backend,
        infer_backend=_NamedValInferBackend({"plain": 0.5}),
        num_candidates=1,
        top_k=1,
        rounds=1,
        candidate_epochs=2,
        time_cap_s=5.0,
        probe_cost=True,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)
    result = asyncio.run(search.search(task_description="no deadline kwarg", train_ref=dataset, val_ref=dataset))
    assert backend.called is True
    assert result.winner.name == "plain"


def test_search_probe_handles_duplicate_candidate_names(monkeypatch):
    """Review #1: structurally distinct candidates sharing a name keep separate probe times."""
    from types import SimpleNamespace


    clock = [0.0]
    seen_judge_prompts: list[str] = []

    class RecordingJudge(ArchitectureJudge):
        async def arun(self, prompt, *a, **kw):  # type: ignore[override]
            seen_judge_prompts.append(prompt)
            return await super().arun(prompt, *a, **kw)

    class _IndexedMockTrainBackend:
        name = "indexed-mock"

        def __init__(self, durations: list[float]) -> None:
            self._durations = iter(durations)

        def train(self, dataset, architecture, config):
            clock[0] += next(self._durations, 1.0)
            return TrainResult(
                run_id=architecture.name,
                weights_path=f"/tmp/{architecture.name}/best.pt",
                backend=self.name,
                num_classes=dataset.num_classes,
                metrics={"train_accuracy": 0.6},
                epochs_run=config.epochs,
            )

    monkeypatch.setattr(
        "dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch = [
        _cand("small_cnn", "cnn", [1, 1], [8, 16]),
        _cand("small_cnn", "cnn", [1, 2], [8, 16]),
    ]
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=RecordingJudge(model=make_scripted_judge([0, 1])),
        train_backend=_IndexedMockTrainBackend([1.0, 10.0, 1.0]),
        infer_backend=_NamedValInferBackend({"small_cnn": 1.0}),
        num_candidates=2,
        top_k=1,
        rounds=1,
        candidate_epochs=4,
        probe_cost=True,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)
    res = asyncio.run(search.search(task_description="dup names", train_ref=dataset, val_ref=dataset))

    assert res.round_records[0].probe_times_s == [1.0, 10.0]
    assert res.timings["round1_probe_s"] == 11.0
    assert "[0] name=small_cnn" in seen_judge_prompts[0]
    assert "probe_call_s=1.000s" in seen_judge_prompts[0]
    assert "[1] name=small_cnn" in seen_judge_prompts[0]
    assert "probe_call_s=10.000s" in seen_judge_prompts[0]


# ---------------------------------------------------------------------------
# Milestone 3: Successive halving (strategy="halving")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"strategy": "unknown"}, "strategy"),
        ({"strategy": "halving", "halving_eta": 1}, "halving_eta must be an integer >= 2"),
        ({"strategy": "halving", "halving_eta": True}, "halving_eta must be an integer >= 2"),
        ({"strategy": "halving", "halving_rungs": []}, "halving_rungs must not be empty"),
        ({"strategy": "halving", "halving_rungs": "1,2"}, "halving_rungs must be a sequence"),
        ({"strategy": "halving", "halving_rungs": [0, 2]}, "entries must be integers >= 1"),
        ({"strategy": "halving", "halving_rungs": [1, 1001]}, "entries must be <= 1000"),
        ({"strategy": "halving", "halving_rungs": [True, 2]}, "entries must be integers >= 1"),
        ({"halving_rungs": [4, 2]}, "strictly increasing"),
        ({"halving_rungs": [2, 2]}, "strictly increasing"),
    ],
)
def test_search_rejects_invalid_halving_options(kwargs, match):
    backend = _TimedMockTrainBackend({}, [0.0])
    infer = _NamedValInferBackend({})
    with pytest.raises(ValueError, match=match):
        ArchitectureSearch(
            generator=ArchitectureGenerator(model=make_scripted_generator([])),
            judge=ArchitectureJudge(model=make_scripted_judge([])),
            train_backend=backend,
            infer_backend=infer,
            **kwargs,
        )


def test_search_resolve_halving_rungs():
    backend = _TimedMockTrainBackend({}, [0.0])
    infer = _NamedValInferBackend({})

    def make(**kw):
        return ArchitectureSearch(
            generator=ArchitectureGenerator(model=make_scripted_generator([])),
            judge=ArchitectureJudge(model=make_scripted_judge([])),
            train_backend=backend,
            infer_backend=infer,
            strategy="halving",
            **kw,
        )

    assert make(candidate_epochs=1)._resolve_halving_rungs() == (1,)
    assert make(candidate_epochs=4, halving_eta=2)._resolve_halving_rungs() == (1, 2, 4)
    assert make(candidate_epochs=9, halving_eta=3)._resolve_halving_rungs() == (1, 3, 9)
    assert make(candidate_epochs=4, halving_rungs=[2, 6])._resolve_halving_rungs() == (2, 6)


class _EpochCurveBackend:
    name = "epoch-curve"

    def __init__(
        self,
        clock_ref: list[float] | None = None,
        durations: dict[tuple[str, int], tuple[float, bool]] | None = None,
    ) -> None:
        self._clock = clock_ref
        self._durations = durations or {}
        self.calls: list[tuple[str, int, float | None]] = []

    def train(self, dataset, architecture, config, *, deadline=None):
        duration, cap_hit = self._durations.get((architecture.name, config.epochs), (0.5, False))
        self.calls.append((architecture.name, config.epochs, deadline))
        if self._clock is not None:
            self._clock[0] += duration
        metrics = {"train_accuracy": 0.7}
        epochs_run = max(1, config.epochs - 1) if cap_hit else config.epochs
        if cap_hit:
            metrics["timed_out"] = 1.0
        return TrainResult(
            run_id=f"{architecture.name}_{config.epochs}",
            weights_path=f"/tmp/{architecture.name}/{config.epochs}.pt",
            backend=self.name,
            num_classes=dataset.num_classes,
            metrics=metrics,
            epochs_run=epochs_run,
        )


class _EpochScoreInferBackend:
    name = "epoch-infer"

    def __init__(self, curve_scores: dict[tuple[str, int], float]) -> None:
        self._scores = curve_scores

    def infer(self, weights_path, dataset):
        p = Path(weights_path)
        name = p.parent.name
        epochs = int(p.stem)
        acc = self._scores[(name, epochs)]
        n = 20
        true_labels = [0] * 10 + [1] * 10
        correct = round(acc * n)
        preds = [true_labels[i] if i < correct else 1 - true_labels[i] for i in range(n)]
        return InferResult(
            run_id=f"infer_{name}_{epochs}",
            num_samples=n,
            num_classes=2,
            predictions=preds,
            true_labels=true_labels,
            accuracy=correct / n,
            backend=self.name,
        )


def test_search_halving_promotes_slow_converger_and_records_rungs(monkeypatch):
    """Slow-starting candidate trails at 1 epoch, survives top-2 cut, and wins at 4 epochs."""
    seen_gen_prompts: list[str] = []

    class RecordingGen(ArchitectureGenerator):
        async def arun(self, prompt, *a, **kw):  # type: ignore[override]
            seen_gen_prompts.append(prompt)
            return await super().arun(prompt, *a, **kw)

    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch1 = [
        _cand("fast_plateau", "cnn", [1, 1], [8, 16]),
        _cand("slow_star", "vit", [1, 1], [16, 16]),
        _cand("mid_drop", "cnn", [1, 2], [8, 16]),
        _cand("low_drop", "cnn", [2, 1], [8, 16]),
    ]
    batch2 = [_cand("r2_only", "cnn", [2, 2], [8, 16])]
    scores = {
        ("fast_plateau", 1): 0.80,
        ("fast_plateau", 2): 0.80,
        ("slow_star", 1): 0.70,
        ("slow_star", 2): 0.85,
        ("slow_star", 4): 0.95,
        ("mid_drop", 1): 0.50,
        ("low_drop", 1): 0.40,
        ("r2_only", 1): 0.60,
        ("r2_only", 2): 0.60,
        ("r2_only", 4): 0.60,
    }
    backend = _EpochCurveBackend()
    search = ArchitectureSearch(
        generator=RecordingGen(model=make_scripted_generator([batch1, batch2])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2, 3])),
        train_backend=backend,
        infer_backend=_EpochScoreInferBackend(scores),
        num_candidates=4,
        top_k=4,
        rounds=2,
        candidate_epochs=4,
        strategy="halving",
        halving_eta=2,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res = asyncio.run(search.search(task_description="halving", train_ref=dataset, val_ref=dataset))

    r1 = res.round_records[0]
    assert [(name, ep) for name, ep, _ in backend.calls[:7]] == [
        ("fast_plateau", 1),
        ("slow_star", 1),
        ("mid_drop", 1),
        ("low_drop", 1),
        ("fast_plateau", 2),
        ("slow_star", 2),
        ("slow_star", 4),
    ]
    assert r1.rung_evals is not None and [len(r) for r in r1.rung_evals] == [4, 2, 1]
    assert [ev.val_accuracy for ev in r1.evals] == [0.80, 0.95, 0.50, 0.40]
    assert [ev.epochs_completed for ev in r1.evals] == [2, 4, 1, 1]
    assert r1.round_winner == "slow_star"
    assert res.winner.name == "slow_star"
    assert res.winner_eval.epochs_completed == 4
    assert "[epochs=1/4]" in seen_gen_prompts[1]
    assert "[epochs=4/4]" in seen_gen_prompts[1]


def test_search_halving_finalist_beats_eliminated_rung1_spike(monkeypatch):
    """Only candidates reaching the final rung compete for round_winner."""
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch = [_cand("winner_at_r1", "cnn", [1, 1], [8, 16]), _cand("eliminated", "cnn", [1, 2], [8, 16])]
    scores = {
        ("winner_at_r1", 1): 0.80,
        ("winner_at_r1", 4): 0.60,
        ("eliminated", 1): 0.70,
    }
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=_EpochCurveBackend(),
        infer_backend=_EpochScoreInferBackend(scores),
        num_candidates=2,
        top_k=2,
        rounds=1,
        strategy="halving",
        halving_rungs=[1, 4],
        halving_eta=2,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res = asyncio.run(search.search(task_description="finalist rule", train_ref=dataset, val_ref=dataset))

    assert res.round_records[0].round_winner == "winner_at_r1"
    assert res.winner.name == "winner_at_r1"
    assert res.winner_eval.val_accuracy == 0.60


def test_search_halving_uses_ceil_for_eta3_and_pairs_with_explore(monkeypatch):
    """halving_eta=3 promotes ceil(4/3)=2 survivors; explored candidate can win via halving."""
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch = [
        _cand("j0", "cnn", [1, 1], [8, 16]),
        _cand("j1", "cnn", [1, 2], [8, 16]),
        _cand("j2", "cnn", [2, 1], [8, 16]),
        _cand("exp_gem", "vit", [1, 1], [16, 16]),
    ]
    scores = {
        ("j0", 1): 0.80,
        ("j0", 4): 0.80,
        ("j1", 1): 0.50,
        ("j2", 1): 0.40,
        ("exp_gem", 1): 0.70,
        ("exp_gem", 4): 0.95,
    }
    backend = _EpochCurveBackend()
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2, 3])),
        train_backend=backend,
        infer_backend=_EpochScoreInferBackend(scores),
        num_candidates=4,
        top_k=3,
        rounds=1,
        explore_k=1,
        explore_seed=42,
        strategy="halving",
        halving_rungs=[1, 4],
        halving_eta=3,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res = asyncio.run(search.search(task_description="eta3 explore", train_ref=dataset, val_ref=dataset))

    r1 = res.round_records[0]
    assert len(backend.calls) == 6  # 4 at rung1 + ceil(4/3)=2 at rung2
    assert r1.shortlist == ["j0", "j1", "j2"]
    assert r1.explored == ["exp_gem"]
    assert [ev.source for ev in r1.evals] == ["judge", "judge", "judge", "explore"]
    assert r1.rung_evals is not None and [ev.source for ev in r1.rung_evals[1]] == ["judge", "explore"]
    assert res.winner.name == "exp_gem"
    assert res.winner_eval.source == "explore"


def test_search_halving_respects_time_cap_and_preserves_incumbent(monkeypatch):
    """Timed-out candidate cannot advance or win; all-timed-out intermediate rung stops cleanly."""
    from types import SimpleNamespace


    clock = [0.0]
    monkeypatch.setattr("dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch1 = [_cand("r1_fast", "cnn", [1, 1], [8, 16])]
    batch2_three = [
        _cand("r2_cut", "equivariant", [1, 1], [8, 16]),
        _cand("r2_slow_ok", "cnn", [1, 2], [8, 16]),
        _cand("r2_dropped", "cnn", [2, 1], [8, 16]),
    ]
    batch3 = [_cand("r3_all_cut", "vit", [1, 1], [16, 16])]
    durations = {
        ("r1_fast", 1): (1.0, False),
        ("r1_fast", 4): (1.0, False),
        ("r2_cut", 1): (1.0, False),
        ("r2_cut", 4): (1.0, True),       # cut short at rung 2 -> must not win
        ("r2_slow_ok", 1): (1.0, False),
        ("r2_slow_ok", 4): (8.0, False),  # over budget (>5s) but completed -> wins R2!
        ("r2_dropped", 1): (1.0, False),
        ("r3_all_cut", 1): (1.0, True),   # timed out at rung 1 -> never runs rung 2!
    }
    scores = {
        ("r1_fast", 1): 0.60,
        ("r1_fast", 4): 0.60,
        ("r2_cut", 1): 0.90,
        ("r2_cut", 4): 0.95,
        ("r2_slow_ok", 1): 0.70,
        ("r2_slow_ok", 4): 0.80,
        ("r2_dropped", 1): 0.40,
        ("r3_all_cut", 1): 1.00,
    }
    backend = _EpochCurveBackend(clock_ref=clock, durations=durations)
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch1, batch2_three, batch3])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2])),
        train_backend=backend,
        infer_backend=_EpochScoreInferBackend(scores),
        num_candidates=3,
        top_k=3,
        rounds=3,
        time_cap_s=5.0,
        strategy="halving",
        halving_rungs=[1, 4],
        halving_eta=2,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res = asyncio.run(search.search(task_description="halving time_cap", train_ref=dataset, val_ref=dataset))

    r1, r2, r3 = res.round_records
    assert r1.round_winner == "r1_fast"
    assert r2.round_winner == "r2_slow_ok"
    assert r2.evals[0].timed_out is True and r2.evals[1].over_budget is True
    assert r3.round_winner == ""  # all timed out at rung 1 -> R2 incumbent kept
    assert r3.rung_evals is not None and len(r3.rung_evals) == 1  # stopped before rung 2
    assert res.winner.name == "r2_slow_ok"
    assert not any(name == "r3_all_cut" and ep == 4 for name, ep, _ in backend.calls)


def _unsized(name: str, family: str = "resnet") -> dict:
    cand = _cand(name, family)
    del cand["depths"], cand["widths"]
    return cand


def _search_one_round(batch: list[dict]):
    backend = _EpochCurveBackend()
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge(list(range(len(batch))))),
        train_backend=backend,
        infer_backend=_EpochScoreInferBackend({(c["name"], 1): 0.6 for c in batch}),
        num_candidates=len(batch), top_k=len(batch), rounds=1, candidate_epochs=1,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    result = asyncio.run(search.search(
        task_description="missing depths", train_ref=dataset, val_ref=dataset,
    ))
    return result, [name for name, _, _ in backend.calls]


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("resnet50", "resnet"),
        ("cnn_small", "cnn"),
        ("vit_large", "vit"),
        ("resnet18", "vit"),  # a preset name means nothing outside cnn/resnet
        ("mixer_large", "mlpmixer"),
        ("hybrid_large", "hybrid"),
        ("c4_large", "equivariant"),
    ],
)
def test_search_drops_candidates_that_would_get_a_default_size(name, family):
    result, trained = _search_one_round([_unsized(name, family), _cand("sized")])
    record = result.round_records[0]
    assert record.dropped_unbuildable == [name]
    assert result.dropped_unbuildable == [name]
    assert [c.name for c in record.proposed] == [name, "sized"]  # kept for audit
    assert trained == ["sized"]
    assert result.winner.name == "sized"


def test_search_keeps_presets_without_depths():
    # resnet50 would build resnet18's blocks and push the real one out as a duplicate.
    result, trained = _search_one_round(
        [_unsized("resnet50"), _unsized("resnet18"), _unsized("ResNet34")]
    )
    record = result.round_records[0]
    assert record.dropped_unbuildable == ["resnet50"]
    assert record.dropped_duplicate == []
    assert trained == ["resnet18", "ResNet34"]


def test_default_size_candidate_does_not_push_out_a_sized_one():
    result, trained = _search_one_round(
        [_unsized("vit_large", "vit"), _cand("vit_small", "vit", [2, 2], [64, 128])]
    )
    record = result.round_records[0]
    assert record.dropped_unbuildable == ["vit_large"]
    assert record.dropped_duplicate == []
    assert trained == ["vit_small"]


def test_search_rejects_halving_options_when_strategy_is_fixed():
    backend = _TimedMockTrainBackend({}, [0.0])
    infer = _NamedValInferBackend({})
    for kwargs in ({"halving_rungs": [1, 2]}, {"halving_eta": 3}):
        with pytest.raises(ValueError, match="require strategy='halving'"):
            ArchitectureSearch(
                generator=ArchitectureGenerator(model=make_scripted_generator([])),
                judge=ArchitectureJudge(model=make_scripted_judge([])),
                train_backend=backend,
                infer_backend=infer,
                **kwargs,
            )


def test_search_halving_breaks_ties_in_pool_order(monkeypatch):
    """Equal validation scores promote in pool order (judge picks first)."""
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch = [
        _cand("tie_j0", "cnn", [1, 1], [8, 16]),
        _cand("tie_j1", "cnn", [1, 2], [8, 16]),
        _cand("tie_j2", "cnn", [2, 1], [8, 16]),
        _cand("tie_exp", "vit", [1, 1], [16, 16]),
    ]
    scores = {
        ("tie_j0", 1): 0.70,
        ("tie_j0", 4): 0.70,
        ("tie_j1", 1): 0.70,
        ("tie_j1", 4): 0.70,
        ("tie_j2", 1): 0.70,
        ("tie_exp", 1): 0.70,
    }
    backend = _EpochCurveBackend()
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2, 3])),
        train_backend=backend,
        infer_backend=_EpochScoreInferBackend(scores),
        num_candidates=4,
        top_k=3,
        rounds=1,
        explore_k=1,
        explore_seed=0,
        strategy="halving",
        halving_rungs=[1, 4],
        halving_eta=2,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res = asyncio.run(search.search(task_description="tie order", train_ref=dataset, val_ref=dataset))

    r1 = res.round_records[0]
    assert r1.rung_evals is not None
    assert [ev.name for ev in r1.rung_evals[1]] == ["tie_j0", "tie_j1"]
    assert res.winner.name == "tie_j0"


# ---------------------------------------------------------------------------
# Milestone 4: Full-budget recheck (recheck_top_n / recheck_epochs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"recheck_top_n": -1, "recheck_epochs": 4}, "recheck_top_n"),
        ({"recheck_top_n": True, "recheck_epochs": 4}, "recheck_top_n"),
        ({"recheck_epochs": 0, "recheck_top_n": 1}, "recheck_epochs"),
        ({"recheck_epochs": 1001, "recheck_top_n": 1}, "recheck_epochs must be <= 1000"),
        ({"recheck_epochs": True, "recheck_top_n": 1}, "recheck_epochs"),
        ({"recheck_epochs": 8}, "recheck_top_n > 0"),
        ({"recheck_top_n": 1}, "recheck_epochs is required"),
        ({"recheck_top_n": 1, "candidate_epochs": 4, "recheck_epochs": 2}, "search final budget"),
        (
            {
                "strategy": "halving",
                "candidate_epochs": 4,
                "halving_rungs": [4, 8, 16],
                "recheck_top_n": 1,
                "recheck_epochs": 8,
            },
            "search final budget",
        ),
    ],
)
def test_search_rejects_invalid_recheck_options(kwargs, match):
    backend = _TimedMockTrainBackend({}, [0.0])
    infer = _NamedValInferBackend({})
    with pytest.raises(ValueError, match=match):
        ArchitectureSearch(
            generator=ArchitectureGenerator(model=make_scripted_generator([])),
            judge=ArchitectureJudge(model=make_scripted_judge([])),
            train_backend=backend,
            infer_backend=infer,
            **kwargs,
        )


def test_search_accepts_max_epochs_boundary_for_halving_and_recheck():
    backend = _TimedMockTrainBackend({}, [0.0])
    infer = _NamedValInferBackend({})
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([])),
        judge=ArchitectureJudge(model=make_scripted_judge([])),
        train_backend=backend,
        infer_backend=infer,
        strategy="halving",
        candidate_epochs=1000,
        halving_rungs=[1, 1000],
        recheck_top_n=1,
        recheck_epochs=1000,
    )
    assert search.candidate_epochs == 1000
    assert search.halving_rungs == (1, 1000)
    assert search.recheck_epochs == 1000


def test_search_recheck_flips_winner_at_full_budget(monkeypatch):
    """Short-budget runner-up can overtake short-budget winner at recheck_epochs."""
    from types import SimpleNamespace

    from dlens.agents._architecture_search import ArchSearchResult

    clock = [0.0]
    monkeypatch.setattr("dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch = [
        _cand("fast_cnn", "cnn", [1, 1], [8, 16]),
        _cand("slow_vit", "vit", [1, 1], [16, 16]),
        _cand("weak_net", "cnn", [1, 2], [8, 16]),
    ]
    durations = {
        ("fast_cnn", 2): (1.0, False),
        ("slow_vit", 2): (1.0, False),
        ("weak_net", 2): (1.0, False),
        ("fast_cnn", 8): (2.0, False),
        ("slow_vit", 8): (3.0, False),
        ("weak_net", 8): (2.0, False),
    }
    scores = {
        ("fast_cnn", 2): 0.85,
        ("fast_cnn", 8): 0.85,
        ("slow_vit", 2): 0.75,
        ("slow_vit", 8): 0.95,
        ("weak_net", 2): 0.50,
        ("weak_net", 8): 0.99,  # proves lowest proxy candidate is not selected for recheck
    }
    backend = _EpochCurveBackend(clock_ref=clock, durations=durations)
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2])),
        train_backend=backend,
        infer_backend=_EpochScoreInferBackend(scores),
        num_candidates=3,
        top_k=3,
        rounds=1,
        candidate_epochs=2,
        recheck_top_n=2,
        recheck_epochs=8,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res = asyncio.run(search.search(task_description="recheck flip", train_ref=dataset, val_ref=dataset))

    assert res.round_records[0].round_winner == "fast_cnn"
    assert res.round_records[0].evals[1].val_accuracy == 0.75
    assert res.recheck_evals is not None
    assert [(ev.name, ev.val_accuracy, ev.epochs_completed) for ev in res.recheck_evals] == [
        ("fast_cnn", 0.85, 8),
        ("slow_vit", 0.95, 8),
    ]
    assert res.winner.name == "slow_vit"
    assert res.winner_eval.val_accuracy == 0.95
    assert res.winner_eval.epochs_completed == 8
    assert res.timings["recheck_c0_fast_cnn_s"] == 2.0
    assert res.timings["recheck_c1_slow_vit_s"] == 3.0
    assert res.timings["search_total_s"] == 8.0
    assert [(n, ep) for n, ep, _ in backend.calls[-2:]] == [("fast_cnn", 8), ("slow_vit", 8)]
    dumped = res.model_dump(mode="json")
    assert "recheck_failed" not in dumped
    assert res.recheck_failed == []
    assert ArchSearchResult.model_validate(dumped) == res

    # recheck_top_n > eligible pool size clamps cleanly when recheck_epochs == candidate_epochs.
    clamped_res = asyncio.run(
        ArchitectureSearch(
            generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
            judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2])),
            train_backend=_EpochCurveBackend(clock_ref=clock),
            infer_backend=_EpochScoreInferBackend(scores),
            num_candidates=3,
            top_k=2,
            rounds=1,
            candidate_epochs=2,
            recheck_top_n=10,
            recheck_epochs=2,
        ).search(task_description="clamped recheck top n", train_ref=dataset, val_ref=dataset)
    )
    assert clamped_res.recheck_evals is not None and len(clamped_res.recheck_evals) == 2
    assert clamped_res.winner_eval.epochs_completed == 2


def test_search_recheck_pairs_with_explore_and_excludes_timed_out_history(monkeypatch):
    """Recheck preserves explore source, honors timed_out exclusion, and keeps over_budget."""
    from types import SimpleNamespace


    clock = [0.0]
    monkeypatch.setattr("dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch = [
        _cand("timed_out_proxy", "equivariant", [1, 1], [8, 16]),
        _cand("judge_ok", "cnn", [1, 1], [8, 16]),
        _cand("explore_vit", "vit", [1, 1], [16, 16]),
    ]
    durations = {
        ("timed_out_proxy", 2): (1.0, True),
        ("judge_ok", 2): (6.0, False),  # over_budget at search but completed -> stays eligible
        ("judge_ok", 6): (2.0, False),
        ("explore_vit", 2): (1.0, False),
        ("explore_vit", 6): (2.0, False),
    }
    scores = {
        ("timed_out_proxy", 2): 1.00,
        ("judge_ok", 2): 0.80,
        ("judge_ok", 6): 0.80,
        ("explore_vit", 2): 0.70,
        ("explore_vit", 6): 0.95,
    }
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2])),
        train_backend=_EpochCurveBackend(clock_ref=clock, durations=durations),
        infer_backend=_EpochScoreInferBackend(scores),
        num_candidates=3,
        top_k=2,
        rounds=1,
        candidate_epochs=2,
        explore_k=1,
        explore_seed=7,
        time_cap_s=5.0,
        recheck_top_n=3,
        recheck_epochs=6,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res = asyncio.run(search.search(task_description="recheck explore", train_ref=dataset, val_ref=dataset))

    assert res.recheck_evals is not None
    assert [ev.name for ev in res.recheck_evals] == ["judge_ok", "explore_vit"]
    assert [ev.source for ev in res.recheck_evals] == ["judge", "explore"]
    assert res.winner.name == "explore_vit"
    assert res.winner_eval.source == "explore"


def test_search_recheck_all_timed_out_preserves_search_winner(monkeypatch):
    """If every recheck run exceeds deadline, the uncapped search winner is kept."""
    from types import SimpleNamespace


    clock = [0.0]
    monkeypatch.setattr("dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch = [_cand("ok_short", "cnn", [1, 1], [8, 16]), _cand("runner_up", "cnn", [1, 2], [8, 16])]
    durations = {
        ("ok_short", 2): (1.0, False),
        ("runner_up", 2): (1.0, False),
        ("ok_short", 8): (1.0, True),
        ("runner_up", 8): (1.0, True),
    }
    scores = {
        ("ok_short", 2): 0.80,
        ("runner_up", 2): 0.70,
        ("ok_short", 8): 0.90,
        ("runner_up", 8): 0.95,
    }
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=_EpochCurveBackend(clock_ref=clock, durations=durations),
        infer_backend=_EpochScoreInferBackend(scores),
        num_candidates=2,
        top_k=2,
        rounds=1,
        candidate_epochs=2,
        time_cap_s=5.0,
        recheck_top_n=2,
        recheck_epochs=8,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res = asyncio.run(search.search(task_description="recheck cap fallback", train_ref=dataset, val_ref=dataset))

    assert res.recheck_evals is not None and all(ev.timed_out is True for ev in res.recheck_evals)
    assert res.winner.name == "ok_short"
    assert res.winner_eval.val_accuracy == 0.80
    assert res.winner_eval.timed_out is False


def test_search_recheck_with_halving_prefers_higher_rung_finalists(monkeypatch):
    """When paired with halving, recheck ranks higher-rung survivors ahead of pruned candidates."""
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    batch = [
        _cand("finalist_a", "cnn", [1, 1], [8, 16]),
        _cand("finalist_b", "vit", [1, 1], [16, 16]),
        _cand("pruned_c", "cnn", [1, 2], [8, 16]),
    ]
    scores = {
        ("finalist_a", 1): 0.90,
        ("finalist_a", 4): 0.85,
        ("finalist_a", 8): 0.85,
        ("finalist_b", 1): 0.80,
        ("finalist_b", 4): 0.70,  # dipped at rung 2 below pruned_c's rung-1 0.75
        ("finalist_b", 8): 0.95,
        ("pruned_c", 1): 0.75,    # pruned at rung 1
    }
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2])),
        train_backend=_EpochCurveBackend(),
        infer_backend=_EpochScoreInferBackend(scores),
        num_candidates=3,
        top_k=3,
        rounds=1,
        strategy="halving",
        halving_rungs=[1, 4],
        halving_eta=2,
        recheck_top_n=2,
        recheck_epochs=8,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res = asyncio.run(search.search(task_description="halving recheck", train_ref=dataset, val_ref=dataset))

    assert res.recheck_evals is not None
    assert [ev.name for ev in res.recheck_evals] == ["finalist_a", "finalist_b"]
    assert res.winner.name == "finalist_b"
    assert res.winner_eval.val_accuracy == 0.95


def test_search_recheck_scales_time_cap_by_epoch_budget(monkeypatch):
    """Recheck scales time_cap_s by recheck_epochs / search_final_budget (fixed and halving)."""
    from types import SimpleNamespace

    clock = [0.0]
    monkeypatch.setattr("dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    class _DeadlineRecordingBackend(_EpochCurveBackend):
        def __init__(self, clock_ref, durations) -> None:
            super().__init__(clock_ref=clock_ref, durations=durations)
            self.deadlines: list[tuple[str, int, float | None, float]] = []

        def train(self, dataset, architecture, config, *, deadline=None):
            t_start = self._clock[0]
            self.deadlines.append((architecture.name, config.epochs, deadline, t_start))
            return super().train(dataset, architecture, config, deadline=deadline)

    # Case 1 (fixed): candidate_epochs=4, time_cap_s=2.5, recheck_epochs=16 -> recheck cap = 10.0s.
    # slow_vit runs 8.0s during recheck (<= 10.0s scaled cap, > 2.5s unscaled cap) and wins.
    batch = [_cand("fast_cnn", "cnn", [1, 1], [8, 16]), _cand("slow_vit", "vit", [1, 1], [16, 16])]
    durations_fixed = {
        ("fast_cnn", 4): (1.0, False),
        ("slow_vit", 4): (2.0, False),
        ("fast_cnn", 16): (3.0, False),
        ("slow_vit", 16): (8.0, False),
    }
    scores_fixed = {
        ("fast_cnn", 4): 0.80,
        ("slow_vit", 4): 0.70,
        ("fast_cnn", 16): 0.80,
        ("slow_vit", 16): 0.95,
    }
    b_fixed = _DeadlineRecordingBackend(clock, durations_fixed)
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res_fixed = asyncio.run(
        ArchitectureSearch(
            generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
            judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
            train_backend=b_fixed,
            infer_backend=_EpochScoreInferBackend(scores_fixed),
            num_candidates=2,
            top_k=2,
            rounds=1,
            candidate_epochs=4,
            time_cap_s=2.5,
            recheck_top_n=2,
            recheck_epochs=16,
        ).search(task_description="scaled cap fixed", train_ref=dataset, val_ref=dataset)
    )
    assert res_fixed.winner.name == "slow_vit"
    assert res_fixed.winner_eval.over_budget is False
    for _name, _ep, dl, t_start in b_fixed.deadlines[-2:]:
        assert dl == pytest.approx(t_start + 10.0)

    # Case 2 (halving): candidate_epochs=4, halving_rungs=[4, 8, 16], time_cap_s=4.0, recheck_epochs=32
    # -> scaled by 32 / 16 = 2x -> 8.0s (NOT 32 / 4 = 8x -> 32.0s).
    durations_halving = {
        ("fast_cnn", 4): (1.0, False),
        ("fast_cnn", 8): (2.0, False),
        ("fast_cnn", 16): (3.0, False),
        ("fast_cnn", 32): (6.0, False),
        ("slow_vit", 4): (1.0, False),
        ("slow_vit", 8): (2.0, False),
        ("slow_vit", 16): (3.5, False),
    }
    scores_halving = {
        ("fast_cnn", 4): 0.80,
        ("fast_cnn", 8): 0.80,
        ("fast_cnn", 16): 0.85,
        ("fast_cnn", 32): 0.90,
        ("slow_vit", 4): 0.70,
        ("slow_vit", 8): 0.70,
        ("slow_vit", 16): 0.75,
    }
    b_halving = _DeadlineRecordingBackend(clock, durations_halving)
    res_halving = asyncio.run(
        ArchitectureSearch(
            generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
            judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
            train_backend=b_halving,
            infer_backend=_EpochScoreInferBackend(scores_halving),
            num_candidates=2,
            top_k=2,
            rounds=1,
            candidate_epochs=4,
            strategy="halving",
            halving_rungs=[4, 8, 16],
            halving_eta=2,
            time_cap_s=4.0,
            recheck_top_n=1,
            recheck_epochs=32,
        ).search(task_description="scaled cap halving", train_ref=dataset, val_ref=dataset)
    )
    assert res_halving.winner.name == "fast_cnn"
    for _name, ep, dl, t_start in b_halving.deadlines[:-1]:
        assert ep in (4, 8, 16)
        assert dl == pytest.approx(t_start + 4.0)
    _name, ep, dl, t_start = b_halving.deadlines[-1]
    assert ep == 32 and dl == pytest.approx(t_start + 8.0)


def test_search_recheck_drops_failing_candidate_and_preserves_explore_source(monkeypatch):
    """One failing candidate during recheck is recorded without losing the other or explore source."""
    from dlens.agents._architecture_search import ArchSearchResult
    from dlens.tools._training import TrainingDivergedError

    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    batch = [
        _cand("judge_fragile", "cnn", [1, 1], [8, 16]),
        _cand("judge_other", "cnn", [1, 2], [8, 16]),
        _cand("explore_solid", "vit", [1, 1], [16, 16]),
    ]

    class _RecheckFailingBackend(_EpochCurveBackend):
        def train(self, dataset, architecture, config, *, deadline=None):
            if architecture.name == "judge_fragile" and config.epochs > 2:
                raise TrainingDivergedError("diverged at recheck epoch 8")
            return super().train(dataset, architecture, config, deadline=deadline)

    scores = {
        ("judge_fragile", 2): 0.90,
        ("judge_other", 2): 0.40,
        ("explore_solid", 2): 0.70,
        ("explore_solid", 8): 0.95,
    }
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2])),
        train_backend=_RecheckFailingBackend(),
        infer_backend=_EpochScoreInferBackend(scores),
        num_candidates=3,
        top_k=2,
        rounds=1,
        candidate_epochs=2,
        explore_k=1,
        explore_seed=7,
        recheck_top_n=2,
        recheck_epochs=8,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res = asyncio.run(search.search(task_description="partial recheck failure", train_ref=dataset, val_ref=dataset))

    assert res.recheck_evals is not None
    assert [(ev.name, ev.source, ev.epochs_completed) for ev in res.recheck_evals] == [
        ("explore_solid", "explore", 8)
    ]
    assert [(f.name, f.stage, f.error) for f in res.recheck_failed] == [
        ("judge_fragile", "evaluate", "TrainingDivergedError")
    ]
    assert res.winner.name == "explore_solid"
    assert res.winner_eval.source == "explore"
    assert res.winner_eval.val_accuracy == 0.95
    dumped = res.model_dump(mode="json")
    assert len(dumped["recheck_failed"]) == 1
    assert ArchSearchResult.model_validate(dumped) == res


def test_search_recheck_all_failed_preserves_search_winner(monkeypatch, capsys):
    """If every recheck candidate raises, the search winner is kept and all failures are recorded."""
    from dlens.agents._architecture_search import ArchSearchResult

    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    batch = [_cand("c1", "cnn", [1, 1], [8, 16]), _cand("c2", "cnn", [1, 2], [8, 16])]

    class _AllRecheckFailBackend(_EpochCurveBackend):
        def train(self, dataset, architecture, config, *, deadline=None):
            if config.epochs > 2:
                raise MemoryError(f"out of memory during recheck for {architecture.name}")
            return super().train(dataset, architecture, config, deadline=deadline)

    scores = {("c1", 2): 0.85, ("c2", 2): 0.60}
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=_AllRecheckFailBackend(),
        infer_backend=_EpochScoreInferBackend(scores),
        num_candidates=2,
        top_k=2,
        rounds=1,
        candidate_epochs=2,
        recheck_top_n=2,
        recheck_epochs=8,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res = asyncio.run(search.search(task_description="all recheck failed", train_ref=dataset, val_ref=dataset))

    out = capsys.readouterr().out
    assert "recheck: all candidates failed; keeping search winner c1" in out
    assert res.recheck_evals == []
    assert [(f.name, f.stage, f.error) for f in res.recheck_failed] == [
        ("c1", "evaluate", "MemoryError"),
        ("c2", "evaluate", "MemoryError"),
    ]
    assert res.winner.name == "c1"
    assert res.winner_eval.val_accuracy == 0.85
    assert res.winner_eval.epochs_completed is None
    assert ArchSearchResult.model_validate(res.model_dump(mode="json")) == res


def test_search_recheck_mixed_failure_and_timeout_preserves_search_winner(monkeypatch, capsys):
    """If one recheck candidate fails and the other times out, the search winner is kept."""
    from types import SimpleNamespace

    clock = [0.0]
    monkeypatch.setattr("dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    batch = [_cand("c1", "cnn", [1, 1], [8, 16]), _cand("c2", "cnn", [1, 2], [8, 16])]
    durations = {
        ("c1", 2): (1.0, False),
        ("c2", 2): (1.0, False),
        ("c2", 8): (1.0, True),
    }

    class _MixedRecheckBackend(_EpochCurveBackend):
        def train(self, dataset, architecture, config, *, deadline=None):
            if architecture.name == "c1" and config.epochs > 2:
                raise RuntimeError("c1 failed at recheck")
            return super().train(dataset, architecture, config, deadline=deadline)

    scores = {("c1", 2): 0.85, ("c2", 2): 0.70, ("c2", 8): 0.95}
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=_MixedRecheckBackend(clock_ref=clock, durations=durations),
        infer_backend=_EpochScoreInferBackend(scores),
        num_candidates=2,
        top_k=2,
        rounds=1,
        candidate_epochs=2,
        time_cap_s=5.0,
        recheck_top_n=2,
        recheck_epochs=8,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    res = asyncio.run(search.search(task_description="mixed recheck", train_ref=dataset, val_ref=dataset))

    out = capsys.readouterr().out
    assert "recheck: all candidates failed or timed out; keeping search winner c1" in out
    assert res.recheck_evals is not None and len(res.recheck_evals) == 1
    assert res.recheck_evals[0].name == "c2" and res.recheck_evals[0].timed_out is True
    assert [(f.name, f.error) for f in res.recheck_failed] == [("c1", "RuntimeError")]
    assert res.winner.name == "c1"
    assert res.winner_eval.val_accuracy == 0.85


def test_search_recheck_checksum_mismatch_still_propagates(monkeypatch):
    """ChecksumMismatchError during full-budget recheck must not be swallowed."""
    from dlens.tools._hashing import ChecksumMismatchError

    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    calls = {"n": 0}

    def verify_sha256(path, expected):
        calls["n"] += 1
        if calls["n"] > 1:
            raise ChecksumMismatchError(path, "expected-digest", "actual-digest")

    monkeypatch.setattr("dlens.agents._architecture_search.verify_sha256", verify_sha256)
    batch = [_cand("clean", "cnn", [1, 1], [8, 16])]
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator([batch])),
        judge=ArchitectureJudge(model=make_scripted_judge([0])),
        train_backend=_EpochCurveBackend(),
        infer_backend=_EpochScoreInferBackend({("clean", 2): 0.9, ("clean", 4): 0.95}),
        num_candidates=1,
        top_k=1,
        rounds=1,
        candidate_epochs=2,
        recheck_top_n=1,
        recheck_epochs=4,
    )
    dataset = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=20)

    with pytest.raises(ChecksumMismatchError):
        asyncio.run(search.search(task_description="recheck checksum", train_ref=dataset, val_ref=dataset))


class _FailingTrainBackend:
    """Train backend that raises a chosen error for named candidates."""

    name = "failing-test"

    def __init__(
        self,
        errors: dict[str, Exception],
        *,
        clock: list[float] | None = None,
        durations: dict[str, float] | None = None,
    ) -> None:
        self._errors = errors
        self._clock = clock
        self._durations = durations or {}
        self.trained: list[str] = []

    def train(self, dataset, architecture, config):
        if self._clock is not None:
            self._clock[0] += self._durations.get(architecture.name, 0.0)
        err = self._errors.get(architecture.name)
        if err is not None:
            raise err
        self.trained.append(architecture.name)
        return TrainResult(
            run_id=architecture.name,
            weights_path=str(Path("/tmp") / architecture.name / "best.pt"),
            backend=self.name,
            num_classes=dataset.num_classes,
            metrics={"train_accuracy": 0.5},
            epochs_run=config.epochs,
        )


def _failing_search(
    batches, errors, accuracies, *, ranking=None, rounds=1, clock=None, durations=None, **kwargs
):
    backend = _FailingTrainBackend(errors, clock=clock, durations=durations)
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(model=make_scripted_generator(batches)),
        judge=ArchitectureJudge(model=make_scripted_judge(ranking or [0, 1])),
        train_backend=backend,
        infer_backend=_NamedValInferBackend(accuracies),
        num_candidates=2,
        top_k=kwargs.pop("top_k", 2),
        rounds=rounds,
        candidate_epochs=1,
        **kwargs,
    )
    return search, backend


_DATASET = DatasetRef(root="unused", class_names=["a", "b"], image_shape=(16, 16), num_samples=4)


def _run(search):
    return asyncio.run(search.search(
        task_description="failure tolerance test", train_ref=_DATASET, val_ref=_DATASET,
    ))


def test_search_keeps_the_round_when_one_candidate_raises(monkeypatch):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, backend = _failing_search(
        [[_cand("boom"), _cand("survivor", "cnn")]],
        {"boom": RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")},
        {"survivor": 1.0},
    )

    result = _run(search)

    assert backend.trained == ["survivor"]
    assert result.winner.name == "survivor"
    record = result.round_records[0]
    assert [ev.name for ev in record.evals] == ["survivor"]
    assert len(record.failed) == 1
    failure = record.failed[0]
    assert failure.name == "boom"
    assert failure.stage == "evaluate"
    assert failure.error == "RuntimeError"
    assert "CUDA out of memory" in failure.message
    assert record.round_winner == "survivor"


def test_search_tolerates_a_diverged_candidate(monkeypatch):
    from dlens.tools._training import TrainingDivergedError

    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, backend = _failing_search(
        [[_cand("diverged"), _cand("stable", "cnn")]],
        {"diverged": TrainingDivergedError("diverged at epoch 2/4 (loss=nan)")},
        {"stable": 1.0},
    )

    result = _run(search)

    assert backend.trained == ["stable"]
    assert result.winner.name == "stable"
    assert [f.error for f in result.round_records[0].failed] == ["TrainingDivergedError"]
    assert "loss=nan" in result.round_records[0].failed[0].message


def test_search_keeps_finished_rounds_when_a_later_round_fails_entirely(monkeypatch):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, backend = _failing_search(
        [
            [_cand("r1_a"), _cand("r1_b", "cnn")],
            [_cand("r2_a", "vit", [1, 1], [16, 32]), _cand("r2_b", "mlpmixer", [1, 1], [16, 32])],
        ],
        {"r2_a": RuntimeError("boom a"), "r2_b": ValueError("boom b")},
        {"r1_a": 1.0, "r1_b": 0.5},
        rounds=2,
    )

    result = _run(search)

    assert backend.trained == ["r1_a", "r1_b"]
    assert result.winner.name == "r1_a"
    assert result.winner_eval.val_accuracy == 1.0
    assert len(result.round_records) == 2
    second = result.round_records[1]
    assert second.evals == []
    assert second.round_winner == ""
    assert [(f.name, f.error) for f in second.failed] == [
        ("r2_a", "RuntimeError"), ("r2_b", "ValueError")
    ]
    assert len(result.rounds) == 2


def _default_size(name: str, family: str = "resnet") -> dict:
    return {**_cand(name, family), "depths": None, "widths": None}


@pytest.mark.parametrize(
    ("second_round", "unbuildable", "duplicate"),
    [
        pytest.param(
            [_cand("r2_a"), _cand("r2_b", "cnn")],
            [],
            ["r2_a", "r2_b"],
            id="duplicates",
        ),
        pytest.param(
            [_default_size("resnet50"), _default_size("r2_vit", "vit")],
            ["resnet50", "r2_vit"],
            [],
            id="unbuildable",
        ),
        pytest.param(
            [_cand("r2_a"), _default_size("resnet50")],
            ["resnet50"],
            ["r2_a"],
            id="mixed",
        ),
    ],
)
def test_search_records_the_round_that_stops_it_early(
    monkeypatch, second_round, unbuildable, duplicate
):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, backend = _failing_search(
        [[_cand("r1_a"), _cand("r1_b", "cnn")], second_round],
        {},
        {"r1_a": 1.0, "r1_b": 0.5},
        rounds=3,
    )

    result = _run(search)

    assert backend.trained == ["r1_a", "r1_b"]
    assert result.winner.name == "r1_a"
    assert [r.round_index for r in result.round_records] == [1, 2]
    assert "round3_generate_s" not in result.timings
    stopped = result.round_records[1]
    assert [c.name for c in stopped.proposed] == [c["name"] for c in second_round]
    assert stopped.dropped_unbuildable == unbuildable
    assert stopped.dropped_duplicate == duplicate
    assert stopped.judge_ranking == []
    assert stopped.shortlist == []
    assert stopped.evals == []
    assert stopped.failed == []
    assert stopped.round_winner == ""
    assert len(result.rounds) == 2 and result.rounds[1] == []
    assert [c.name for r in result.round_records for c in r.proposed] == [
        c.name for c in result.proposed
    ]


def test_search_keeps_the_incumbent_when_every_candidate_fails_to_build(monkeypatch):
    def params_m(spec):
        if spec.name.startswith("r2_"):
            raise RuntimeError(f"cannot build {spec.name}")
        return 0.1

    monkeypatch.setattr("dlens.agents._architecture_search._params_m", params_m)
    search, backend = _failing_search(
        [
            [_cand("r1_a")],
            [_cand("r2_a", "vit", [1, 1], [16, 32])],
            [_cand("r3_a", "cnn", [1, 2], [8, 16])],
        ],
        {},
        {"r1_a": 0.5, "r3_a": 1.0},
        top_k=1,
        rounds=3,
    )

    result = _run(search)

    assert backend.trained == ["r1_a", "r3_a"]
    assert result.winner.name == "r3_a"
    assert len(result.round_records) == 3
    second = result.round_records[1]
    assert second.round_winner == "" and second.evals == [] and second.judge_ranking == []
    assert [(f.name, f.stage) for f in second.failed] == [("r2_a", "build")]


def test_search_raises_chained_from_the_last_error_when_nothing_succeeds(monkeypatch):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    last = RuntimeError("second candidate blew up")
    search, _ = _failing_search(
        [[_cand("first"), _cand("second", "cnn")]],
        {"first": RuntimeError("first candidate blew up"), "second": last},
        {},
    )

    with pytest.raises(RuntimeError, match="produced no evaluable candidate") as excinfo:
        _run(search)

    assert excinfo.value.__cause__ is last


def test_default_search_dump_has_no_failed_field(monkeypatch):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, _ = _failing_search([[_cand("clean")]], {}, {"clean": 1.0}, top_k=1)

    dump = _run(search).model_dump()

    assert all("failed" not in record for record in dump["round_records"])


def test_search_drops_a_candidate_whose_model_cannot_be_built(monkeypatch):
    def params_m(spec):
        if spec.name == "unbuildable":
            raise RuntimeError("shape mismatch while building")
        return 0.1

    monkeypatch.setattr("dlens.agents._architecture_search._params_m", params_m)
    search, backend = _failing_search(
        [[_cand("unbuildable"), _cand("fine", "cnn")]], {}, {"fine": 1.0}
    )

    result = _run(search)

    assert backend.trained == ["fine"]
    record = result.round_records[0]
    assert [(f.name, f.stage) for f in record.failed] == [("unbuildable", "build")]
    assert record.shortlist == ["fine"]


def test_search_raises_when_the_weights_checksum_does_not_match(monkeypatch):
    from dlens.tools._hashing import ChecksumMismatchError

    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)

    def verify_sha256(path, expected):
        raise ChecksumMismatchError(path, "expected-digest", "actual-digest")

    monkeypatch.setattr(
        "dlens.agents._architecture_search.verify_sha256", verify_sha256
    )
    search, _ = _failing_search([[_cand("first"), _cand("second", "cnn")]], {}, {})

    with pytest.raises(ChecksumMismatchError):
        _run(search)


def test_probe_drops_a_candidate_that_raises_and_keeps_the_listing_aligned(monkeypatch):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    seen: list[str] = []

    class RecordingJudge(ArchitectureJudge):
        async def arun(self, prompt, *a, **kw):  # type: ignore[override]
            seen.append(prompt)
            return await super().arun(prompt, *a, **kw)

    backend = _FailingTrainBackend({"probe_boom": RuntimeError("probe blew up")})
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(
            model=make_scripted_generator([[_cand("probe_boom"), _cand("probe_ok", "cnn")]])
        ),
        judge=RecordingJudge(model=make_scripted_judge([0, 1])),
        train_backend=backend,
        infer_backend=_NamedValInferBackend({"probe_ok": 1.0}),
        num_candidates=2, top_k=2, rounds=1, candidate_epochs=1, probe_cost=True,
    )

    result = _run(search)

    record = result.round_records[0]
    assert [(f.name, f.stage) for f in record.failed] == [("probe_boom", "probe")]
    assert record.probe_times_s is not None and len(record.probe_times_s) == 1
    assert "name=probe_boom" not in seen[0]
    assert "[0] name=probe_ok" in seen[0]
    assert result.winner.name == "probe_ok"


def test_failed_probe_time_is_included_in_round_probe_total(monkeypatch):
    from types import SimpleNamespace

    clock = [0.0]
    monkeypatch.setattr(
        "dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, _ = _failing_search(
        [[_cand("probe_bad"), _cand("probe_ok", "cnn")]],
        {"probe_bad": RuntimeError("probe training failed")},
        {"probe_ok": 1.0},
        clock=clock,
        durations={"probe_bad": 7.0, "probe_ok": 10.0},
        probe_cost=True,
    )

    result = _run(search)

    record = result.round_records[0]
    assert result.timings["round1_probe_s"] == 17.0
    assert record.probe_times_s == [10.0]
    assert [(f.name, f.stage) for f in record.failed] == [("probe_bad", "probe")]
    assert result.timings["search_total_s"] == 27.0


def test_all_failed_probes_still_count_toward_round_probe_total(monkeypatch):
    from types import SimpleNamespace

    clock = [0.0]
    monkeypatch.setattr(
        "dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, _ = _failing_search(
        [
            [_cand("r1_a"), _cand("r1_b", "cnn")],
            [
                _cand("r2_a", "resnet", [1, 2], [16, 32]),
                _cand("r2_b", "cnn", [2, 2], [8, 16]),
            ],
        ],
        {
            "r1_a": RuntimeError("first probe training failed"),
            "r1_b": ValueError("second probe training failed"),
        },
        {"r2_a": 1.0, "r2_b": 0.5},
        clock=clock,
        durations={"r1_a": 7.0, "r1_b": 3.0, "r2_a": 1.0, "r2_b": 1.0},
        rounds=2,
        probe_cost=True,
    )

    result = _run(search)

    first = result.round_records[0]
    assert result.timings["round1_probe_s"] == 10.0
    assert first.probe_times_s == []
    assert [(f.name, f.stage) for f in first.failed] == [
        ("r1_a", "probe"),
        ("r1_b", "probe"),
    ]
    assert result.winner.name == "r2_a"


def test_failed_evaluation_time_is_included_in_search_total(monkeypatch):
    from types import SimpleNamespace

    clock = [0.0]
    monkeypatch.setattr(
        "dlens.agents._architecture_search.time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, _ = _failing_search(
        [[_cand("eval_bad"), _cand("eval_ok", "cnn")]],
        {"eval_bad": RuntimeError("evaluation failed")},
        {"eval_ok": 1.0},
        clock=clock,
        durations={"eval_bad": 7.0, "eval_ok": 10.0},
    )

    result = _run(search)

    assert result.timings["round1_c0_eval_bad_s"] == 7.0
    assert result.timings["round1_c1_eval_ok_s"] == 10.0
    assert result.timings["search_total_s"] == 17.0
    record = result.round_records[0]
    assert [(f.name, f.stage) for f in record.failed] == [("eval_bad", "evaluate")]


def test_halving_drops_a_candidate_that_raises_at_a_rung(monkeypatch):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    backend = _FailingTrainBackend({"h_boom": RuntimeError("rung blew up")})
    search = ArchitectureSearch(
        generator=ArchitectureGenerator(
            model=make_scripted_generator([[_cand("h_boom"), _cand("h_ok", "cnn")]])
        ),
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1])),
        train_backend=backend,
        infer_backend=_NamedValInferBackend({"h_ok": 1.0}),
        num_candidates=2, top_k=2, rounds=1, candidate_epochs=4,
        strategy="halving", halving_rungs=[1, 2],
    )

    result = _run(search)

    assert backend.trained == ["h_ok", "h_ok"]
    assert result.winner.name == "h_ok"
    record = result.round_records[0]
    assert [(f.name, f.stage) for f in record.failed] == [("h_boom", "evaluate")]
    assert [ev.name for ev in record.evals] == ["h_ok"]
    assert [[ev.name for ev in rung] for rung in record.rung_evals or []] == [["h_ok"], ["h_ok"]]


class _RecordingPromptGenerator:
    """Wraps a generator agent and captures the prompts passed to each round."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.prompts: list[str] = []

    async def arun(self, prompt: str):
        self.prompts.append(prompt)
        return await self.inner.arun(prompt)


class _RungFailureTrainBackend:
    """Records (name, epochs) and raises or times out on configured (name, epochs) pairs."""

    def __init__(
        self,
        fail_on: dict[tuple[str, int], Exception] | None = None,
        time_out_on: set[tuple[str, int]] | None = None,
    ) -> None:
        self.fail_on = fail_on or {}
        self.time_out_on = time_out_on or set()
        self.calls: list[tuple[str, int]] = []

    def train(self, train_ref, arch, cfg, **kwargs):
        self.calls.append((arch.name, cfg.epochs))
        if (arch.name, cfg.epochs) in self.fail_on:
            raise self.fail_on[(arch.name, cfg.epochs)]
        metrics = {"train_accuracy": 0.9}
        if (arch.name, cfg.epochs) in self.time_out_on:
            metrics["timed_out"] = 1.0
        return TrainResult(
            run_id=f"{arch.name}-{cfg.epochs}",
            backend="mock",
            weights_path=f"{arch.name}/{cfg.epochs}.pt",
            num_classes=train_ref.num_classes,
            epochs_run=cfg.epochs,
            metrics=metrics,
        )


class _ScoreMapInferBackend:
    """Returns exact accuracies from ``scores`` on 10 binary samples."""

    name = "score-map"

    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores

    def infer(self, weights_path, dataset):
        name = Path(weights_path).parent.name
        acc = self._scores[name]
        n_pos = int(round(acc * 10))
        return InferResult(
            run_id="infer",
            num_samples=10,
            num_classes=2,
            predictions=[0] * 10,
            true_labels=[0] * n_pos + [1] * (10 - n_pos),
            accuracy=acc,
            backend=self.name,
        )


def _halving_later_rung_failure_search(
    monkeypatch,
    *,
    fail_on: dict[tuple[str, int], Exception],
    recheck_top_n: int = 0,
    recheck_epochs: int | None = None,
    rounds: int = 1,
    halving_rungs: tuple[int, ...] = (2, 4),
    time_out_on: set[tuple[str, int]] | None = None,
    infer_backend=None,
):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    cands = [
        _cand("cand_a", "cnn", [1, 1], [16, 32]),
        _cand("cand_b", "cnn", [1, 1], [24, 48]),
        _cand("cand_c", "cnn", [1, 1], [32, 64]),
        _cand("cand_d", "cnn", [1, 1], [40, 80]),
    ]
    batches = [cands] if rounds == 1 else [cands, []]
    gen = _RecordingPromptGenerator(ArchitectureGenerator(model=make_scripted_generator(batches)))
    backend = _RungFailureTrainBackend(fail_on, time_out_on)
    search = ArchitectureSearch(
        generator=gen,
        judge=ArchitectureJudge(model=make_scripted_judge([0, 1, 2, 3])),
        train_backend=backend,
        infer_backend=infer_backend or _ScoreMapInferBackend(
            {"cand_a": 0.9, "cand_b": 0.7, "cand_c": 0.6, "cand_d": 0.5}
        ),
        num_candidates=4,
        top_k=4,
        rounds=rounds,
        candidate_epochs=4,
        strategy="halving",
        halving_rungs=list(halving_rungs),
        halving_eta=2,
        time_cap_s=None if time_out_on is None else 60.0,
        recheck_top_n=recheck_top_n,
        recheck_epochs=recheck_epochs,
    )
    return search, backend, gen


def test_halving_later_rung_failure_is_noted_in_round2_prompt(monkeypatch):
    search, _backend, gen = _halving_later_rung_failure_search(
        monkeypatch,
        fail_on={("cand_a", 4): RuntimeError("boom at rung 1")},
        rounds=2,
    )

    result = _run(search)

    assert result.round_records[0].round_winner == "cand_b"
    history_lines = [line for line in gen.prompts[1].splitlines() if line.startswith("- cand_")]
    assert len(history_lines) == 4
    by_name = {line.split()[1]: line for line in history_lines}
    assert "[FAILED when trained for more epochs]" in by_name["cand_a"]
    for name in ("cand_b", "cand_c", "cand_d"):
        assert "[FAILED when trained for more epochs]" not in by_name[name]


def test_halving_later_rung_failure_does_not_take_recheck_slot_from_healthy(monkeypatch):
    search, backend, _gen = _halving_later_rung_failure_search(
        monkeypatch,
        fail_on={
            ("cand_a", 4): RuntimeError("boom at rung 1"),
            ("cand_a", 6): RuntimeError("boom at recheck"),
        },
        recheck_top_n=2,
        recheck_epochs=6,
    )

    result = _run(search)

    recheck_calls = [name for name, ep in backend.calls if ep == 6]
    assert recheck_calls == ["cand_b", "cand_c"]
    assert result.recheck_failed == []
    assert [ev.name for ev in result.recheck_evals or []] == ["cand_b", "cand_c"]


def test_halving_later_rung_failure_is_rechecked_last_with_enough_slots(monkeypatch):
    search, backend, _gen = _halving_later_rung_failure_search(
        monkeypatch,
        fail_on={("cand_a", 4): RuntimeError("transient rung-1 error")},
        recheck_top_n=4,
        recheck_epochs=6,
    )

    result = _run(search)

    recheck_calls = [name for name, ep in backend.calls if ep == 6]
    assert recheck_calls == ["cand_b", "cand_c", "cand_d", "cand_a"]
    assert [ev.name for ev in result.recheck_evals or []] == ["cand_b", "cand_c", "cand_d", "cand_a"]
    assert result.winner.name == "cand_a"


def test_halving_without_later_rung_failure_keeps_prompt_and_recheck_order(monkeypatch):
    search, backend, gen = _halving_later_rung_failure_search(
        monkeypatch,
        fail_on={},
        recheck_top_n=2,
        recheck_epochs=6,
        rounds=2,
    )

    result = _run(search)

    history_lines = [line for line in gen.prompts[1].splitlines() if line.startswith("- cand_")]
    assert len(history_lines) == 4
    assert all("FAILED" not in line for line in history_lines)
    recheck_calls = [name for name, ep in backend.calls if ep == 6]
    assert recheck_calls == ["cand_a", "cand_b"]
    assert result.winner.name == "cand_a"


@pytest.mark.parametrize(
    ("crashes", "later_rungs"),
    [
        ([("cand_a", 4)], [["cand_a", "cand_b"], ["cand_b"]]),
        ([("cand_a", 4), ("cand_b", 4)], [["cand_a", "cand_b"], ["cand_c"]]),
        ([("cand_a", 2), ("cand_b", 2)], [["cand_c"], ["cand_c"]]),
    ],
    ids=["finalist", "first-two-finalists", "whole-middle-rung"],
)
def test_halving_trains_next_best_when_every_promoted_candidate_crashes(
    monkeypatch, crashes, later_rungs
):
    search, backend, _gen = _halving_later_rung_failure_search(
        monkeypatch,
        fail_on={crash: RuntimeError("boom") for crash in crashes},
        halving_rungs=(1, 2, 4),
    )

    result = _run(search)

    record = result.round_records[0]
    assert [[ev.name for ev in rung] for rung in record.rung_evals or []][1:] == later_rungs
    assert [f.name for f in record.failed] == [name for name, _ in crashes]
    assert result.winner.name == later_rungs[-1][0]
    assert result.winner_eval.epochs_completed == 4
    trained = sum(len(rung) for rung in record.rung_evals or [])
    assert len(backend.calls) == trained + len(crashes)


def test_halving_next_best_prefers_the_candidate_that_got_furthest(monkeypatch):
    scores = {("cand_a", 1): 0.9, ("cand_b", 1): 0.8, ("cand_c", 1): 0.7, ("cand_d", 1): 0.6}
    scores |= {("cand_a", 2): 0.9, ("cand_b", 2): 0.5, ("cand_b", 4): 0.5}
    search, backend, _gen = _halving_later_rung_failure_search(
        monkeypatch,
        fail_on={("cand_a", 4): RuntimeError("boom")},
        halving_rungs=(1, 2, 4),
        infer_backend=_EpochScoreInferBackend(scores),
    )

    assert _run(search).winner.name == "cand_b"
    assert [name for name, ep in backend.calls if ep == 4] == ["cand_a", "cand_b"]


def test_halving_does_not_replace_a_crash_when_another_promoted_candidate_finishes(monkeypatch):
    search, backend, _gen = _halving_later_rung_failure_search(
        monkeypatch,
        fail_on={("cand_a", 2): RuntimeError("boom")},
        halving_rungs=(1, 2, 4),
    )

    assert _run(search).winner.name == "cand_b"
    assert backend.calls[4:] == [("cand_a", 2), ("cand_b", 2), ("cand_b", 4)]


def test_halving_raises_when_every_candidate_crashes_at_the_last_rung(monkeypatch):
    names = ["cand_a", "cand_b", "cand_c", "cand_d"]
    search, backend, _gen = _halving_later_rung_failure_search(
        monkeypatch,
        fail_on={(name, 4): RuntimeError("boom") for name in names},
        halving_rungs=(1, 2, 4),
    )

    with pytest.raises(RuntimeError, match="no evaluable candidate"):
        _run(search)
    assert [name for name, ep in backend.calls if ep == 4] == names


@pytest.mark.parametrize(
    ("crashes", "timeouts"),
    [
        ([], [("cand_a", 4)]),
        ([("cand_a", 4)], [("cand_b", 4)]),
        ([], [("cand_a", 2), ("cand_b", 2)]),
    ],
    ids=["finalist", "replacement", "whole-middle-rung"],
)
def test_halving_does_not_replace_a_candidate_that_times_out(monkeypatch, crashes, timeouts):
    search, backend, _gen = _halving_later_rung_failure_search(
        monkeypatch,
        fail_on={crash: RuntimeError("boom") for crash in crashes},
        halving_rungs=(1, 2, 4),
        time_out_on=set(timeouts),
    )

    with pytest.raises(RuntimeError, match="no evaluable candidate"):
        _run(search)
    last = [*crashes, *timeouts]
    assert backend.calls[-len(last):] == last


_FAILED_HEADER = "TRIED BUT FAILED (no score; repeats are discarded):"


def _failed_block(prompt: str) -> list[str]:
    """The candidate lines under the failure header."""
    _, _, rest = prompt.partition(_FAILED_HEADER + "\n")
    return rest.partition("\n\n")[0].splitlines()


@pytest.mark.parametrize("stage", ["build", "probe", "evaluate"])
def test_failure_in_each_stage_is_listed_in_later_prompts(monkeypatch, stage):
    error = RuntimeError("secret detail in /home/me/data")

    def params_m(spec):
        if stage == "build" and spec.name == "boom":
            raise error
        return 0.1

    monkeypatch.setattr("dlens.agents._architecture_search._params_m", params_m)
    search, _ = _failing_search(
        [
            [_cand("boom", "vit", [1, 2], [16, 32]), _cand("ok", "cnn")],
            [_cand("ok2", "cnn", [1, 2])],
            [_cand("ok3", "cnn", [2, 2])],
        ],
        {} if stage == "build" else {"boom": error},
        {"ok": 1.0, "ok2": 1.0, "ok3": 1.0},
        rounds=3,
        probe_cost=stage == "probe",
    )
    gen = search.generator = _RecordingPromptGenerator(search.generator)

    result = _run(search)

    assert [(f.name, f.stage) for f in result.round_records[0].failed] == [("boom", stage)]
    assert _FAILED_HEADER not in gen.prompts[0]
    for prompt in gen.prompts[1:]:
        assert _failed_block(prompt) == [
            f"- boom (family=vit, depths=[1, 2], widths=[16, 32]): failed at {stage}: RuntimeError"
        ]
        assert "secret detail" not in prompt and "/home/me" not in prompt
        assert "- ok (family=cnn" in prompt.partition(_FAILED_HEADER)[0]


def test_prompt_lists_the_failures_when_a_whole_round_fails(monkeypatch):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, _ = _failing_search(
        [[_cand("a"), _cand("b", "cnn")], [_cand("c", "cnn", [1, 2])]],
        {"a": RuntimeError("a blew up"), "b": MemoryError("b blew up")},
        {"c": 1.0},
        rounds=2,
    )
    gen = search.generator = _RecordingPromptGenerator(search.generator)

    result = _run(search)

    assert result.winner.name == "c"
    assert "(no candidate has a score yet)" in gen.prompts[1]
    assert _failed_block(gen.prompts[1]) == [
        "- a (family=resnet, depths=[1, 1], widths=[8, 16]): failed at evaluate: RuntimeError",
        "- b (family=cnn, depths=[1, 1], widths=[8, 16]): failed at evaluate: MemoryError",
    ]
    assert "blew up" not in gen.prompts[1]


def test_candidate_that_fails_to_build_twice_is_listed_once(monkeypatch):
    def params_m(spec):
        if spec.family is ArchFamily.VIT:
            raise RuntimeError("cannot build")
        return 0.1

    monkeypatch.setattr("dlens.agents._architecture_search._params_m", params_m)
    search, _ = _failing_search(
        [
            [_cand("boom", "vit"), _cand("ok", "cnn")],
            [_cand("boom_again", "vit"), _cand("ok2", "cnn", [1, 2])],
            [_cand("ok3", "cnn", [2, 2])],
        ],
        {},
        {"ok": 1.0, "ok2": 1.0, "ok3": 1.0},
        rounds=3,
    )
    gen = search.generator = _RecordingPromptGenerator(search.generator)

    result = _run(search)

    # A build failure is still not a duplicate, so it is tried again.
    assert result.round_records[1].dropped_duplicate == []
    assert [f.name for f in result.round_records[1].failed] == ["boom_again"]
    assert len(_failed_block(gen.prompts[2])) == 1


def test_probe_failure_that_later_gets_a_score_leaves_the_failed_block(monkeypatch):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, _ = _failing_search(
        [
            [_cand("flaky"), _cand("ok", "cnn")],
            [_cand("retry")],
            [_cand("ok2", "cnn", [2, 2])],
        ],
        {"flaky": RuntimeError("transient")},
        {"ok": 1.0, "retry": 1.0, "ok2": 1.0},
        rounds=3,
        probe_cost=True,
    )
    gen = search.generator = _RecordingPromptGenerator(search.generator)

    _run(search)

    assert len(_failed_block(gen.prompts[1])) == 1
    assert _FAILED_HEADER not in gen.prompts[2]
    assert "- retry (family=resnet" in gen.prompts[2]


def test_halving_first_rung_failure_is_listed_and_later_rung_failure_is_not(monkeypatch):
    search, _backend, gen = _halving_later_rung_failure_search(
        monkeypatch,
        fail_on={
            ("cand_d", 2): RuntimeError("boom at rung 0"),
            ("cand_a", 4): RuntimeError("boom at rung 1"),
        },
        rounds=2,
    )

    result = _run(search)

    assert [f.name for f in result.round_records[0].failed] == ["cand_d", "cand_a"]
    prompt = gen.prompts[1]
    assert _failed_block(prompt) == [
        "- cand_d (family=cnn, depths=[1, 1], widths=[40, 80]): failed at evaluate: RuntimeError"
    ]
    assert prompt.count("- cand_a ") == 1
    assert "[FAILED when trained for more epochs]" in prompt.partition(_FAILED_HEADER)[0]
    assert "boom" not in prompt


def test_prompt_without_a_failure_is_unchanged(monkeypatch):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, _ = _failing_search(
        [[_cand("a"), _cand("b", "cnn")], [_cand("c", "cnn", [1, 2])]],
        {},
        {"a": 1.0, "b": 1.0, "c": 1.0},
        rounds=2,
    )
    gen = search.generator = _RecordingPromptGenerator(search.generator)

    _run(search)

    assert gen.prompts[0] == "failure tolerance test\nPropose exactly 2 candidates."
    table = "\n".join(
        f"- {name} (family={family}, depths=[1, 1], widths=[8, 16], 0.1M params): "
        "val_accuracy=1.0000, train_accuracy=0.5000, gap=-0.5000"
        for name, family in (("a", "resnet"), ("b", "cnn"))
    )
    assert gen.prompts[1] == "failure tolerance test" + ARCH_GENERATOR_ITERATIVE_SUFFIX.format(
        history=table, n=2
    )


def test_explore_labels_stay_correct_when_a_judge_candidate_fails(monkeypatch):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    batch = [
        _cand("judge_boom"),
        _cand("judge_ok", "cnn"),
        _cand("explored_one", "vit", [1, 1], [16, 32]),
    ]
    search, backend = _failing_search(
        [batch],
        {"judge_boom": RuntimeError("judge pick blew up")},
        {"judge_ok": 0.5, "explored_one": 1.0},
        ranking=[0, 1, 2],
        top_k=2,
        explore_k=1,
        explore_seed=0,
    )

    result = _run(search)

    evals = {ev.name: ev.source for ev in result.round_records[0].evals}
    assert evals == {"judge_ok": "judge", "explored_one": "explore"}
    assert backend.trained == ["judge_ok", "explored_one"]
    assert result.winner.name == "explored_one"


def test_evaluate_still_raises_when_called_without_a_failure_sink(monkeypatch):
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, _ = _failing_search(
        [[_cand("boom")]], {"boom": RuntimeError("no sink here")}, {}, top_k=1
    )
    spec = ArchitectureSpec(**_cand("boom"))

    with pytest.raises(RuntimeError, match="no sink here"):
        asyncio.run(search._evaluate([spec], _DATASET, _DATASET, {}, tag="test"))


class _FailsOnCall:
    """Wraps a scripted agent and raises ``error`` on its ``failing_call``-th call."""

    def __init__(self, agent, failing_call: int, error: Exception) -> None:
        self.agent = agent
        self.failing_call = failing_call
        self.error = error
        self.calls = 0

    async def arun(self, prompt):
        self.calls += 1
        if self.calls == self.failing_call:
            raise self.error
        return await self.agent.arun(prompt)


def _outage_search(monkeypatch, **kwargs):
    # A fixed clock keeps the seconds stored in each round record equal between runs.
    monkeypatch.setattr("dlens.agents._architecture_search.time", Mock(monotonic=lambda: 0.0))
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    search, _ = _failing_search(
        [
            [_cand("r1_a"), _cand("r1_b", "cnn"), _unsized("r1_unsized")],
            [_cand("r2_a", "vit", [1, 1], [16, 32]), _unsized("r2_unsized")],
            [_cand("r3_a", "cnn", [1, 1], [16, 32]), _unsized("r3_unsized")],
        ],
        {},
        # Round 1 stays the best, so the winner is not just the last finished round's.
        {"r1_a": 1.0, "r1_b": 0.5, "r2_a": 0.5, "r3_a": 0.5},
        **kwargs,
    )
    return search


@pytest.mark.parametrize("failing_round", [2, 3])
@pytest.mark.parametrize("call", ["generator", "judge"])
@pytest.mark.parametrize(
    ("error", "class_name"),
    [
        (
            ModelHTTPError(status_code=429, model_name="fake", body="secret-request-detail"),
            "ModelHTTPError",
        ),
        (
            ModelAPIError(model_name="fake", message="Connection error. secret-request-detail"),
            "ModelAPIError",
        ),
    ],
    ids=["http-429", "connection"],
)
def test_api_error_in_a_later_round_keeps_the_finished_rounds(
    monkeypatch, capsys, call, error, class_name, failing_round
):
    finished = _run(_outage_search(monkeypatch, rounds=failing_round - 1))
    search = _outage_search(monkeypatch, rounds=failing_round, recheck_top_n=1, recheck_epochs=2)
    setattr(search, call, _FailsOnCall(getattr(search, call), failing_round, error))

    with pytest.raises(SearchCallError) as exc_info:
        _run(search)

    assert exc_info.value.__cause__ is error
    assert str(exc_info.value) == f"{call} call failed in round {failing_round} ({class_name})"
    result = exc_info.value.result
    assert result.model_dump(exclude={"timings"}) == finished.model_dump(exclude={"timings"})
    assert "search_total_s" in result.timings
    # The class name is reported; the error's own text is not.
    assert "secret-request-detail" not in result.model_dump_json()
    assert "secret-request-detail" not in capsys.readouterr().out


@pytest.mark.parametrize("call", ["generator", "judge"])
def test_unexpected_model_behavior_in_round_two_propagates_unchanged(monkeypatch, call):
    error = UnexpectedModelBehavior("invalid output")
    search = _outage_search(monkeypatch, rounds=2)
    setattr(search, call, _FailsOnCall(getattr(search, call), 2, error))

    with pytest.raises(UnexpectedModelBehavior) as exc_info:
        _run(search)
    assert exc_info.value is error


@pytest.mark.parametrize("call", ["generator", "judge"])
def test_api_error_in_round_one_propagates_unchanged(monkeypatch, call):
    error = ModelHTTPError(status_code=429, model_name="fake")
    search = _outage_search(monkeypatch, rounds=2)
    setattr(search, call, _FailsOnCall(getattr(search, call), 1, error))

    with pytest.raises(ModelHTTPError) as exc_info:
        _run(search)
    assert exc_info.value is error
