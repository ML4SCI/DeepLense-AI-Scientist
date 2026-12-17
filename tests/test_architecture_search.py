"""Tree-based architecture search — fully offline (scripted LLMs + tiny training)."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from dlens.agents._architecture_search import (
    ArchitectureGenerator,
    ArchitectureJudge,
    ArchitectureSearch,
    CandidateEval,
)
from dlens.agents._scripted_search import make_scripted_generator, make_scripted_judge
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
    probabilities = [[0.8, 0.2], [0.7, 0.3], [0.3, 0.7], [0.2, 0.8]]
    search = _metric_search([0.0], probabilities)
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
    probabilities = [[0.8, 0.2], [0.7, 0.3], [0.3, 0.7], [0.2, 0.8]]
    search = _metric_search(accuracies, probabilities)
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

    async def evaluate(specs, train_ref, val_ref, timings, tag):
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


@pytest.mark.parametrize("bad_top_k", [0, -1, -5, False, True])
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
@pytest.mark.parametrize("bad_value", [0, -1, False, True])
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
    assert result.round_records[0].judge_ranking == [2, 1, 0, 3]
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
    assert fallback_res.round_records[0].judge_ranking == [0, 1, 2, 3]
    assert trained == ["c0", "c1"]


def test_search_does_not_ban_untrained_judge_rejected_candidates(monkeypatch):
    # Round 1: cand_b (vit [2,2]/[64,128]) is rejected by the judge (top_k=1) and never trained.
    # Round 2: re-proposing cand_b via an equivalent partition is allowed and trained
    #          (while intra-round duplicate with depths=None is still dropped via round_seen,
    #          and already-trained cand_a is dropped via evaluated).
    # Round 3: once cand_b has been evaluated in Round 2, re-proposing it in Round 3 is dropped.
    batch1 = [
        _cand("cand_a", "cnn", [1, 1], [8, 16]),
        _cand("cand_b", "vit", [2, 2], [64, 128]),
    ]
    batch2 = [
        _cand("cand_a", "cnn", [1, 1], [8, 16]),
        _cand("cand_b_revisited", "vit", [1, 3], [32, 128]),
        _preset_cand("cand_b_intra_round_dup", "vit"),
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
    assert result.winner_eval.source is None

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
        assert "explored" not in dumped["round_records"][0]
        assert all("source" not in ev for ev in dumped["round_records"][0]["evals"])
        assert "source" not in dumped["winner_eval"]
    assert "explored" not in result.round_records[0].model_dump()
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


@pytest.mark.parametrize("bad_explore_k", [-1, -3, False, True])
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
