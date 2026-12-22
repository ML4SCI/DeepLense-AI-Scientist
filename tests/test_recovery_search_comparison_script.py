"""Offline checks for scripts/run_recovery_search_comparison.py (#475 M5)."""

from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import numpy as np
import pytest

from dlens.schemas._model_design import ArchitectureSpec
from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend

REPO = Path(__file__).resolve().parents[1]
CLASSES = ("no_sub", "cdm", "axion")


class _EpochAwareStubTrain:
    """Stub training backend recording epochs and candidate name in weights_path."""

    def __init__(self, output_root=None, seed=0):
        self.output_root = output_root
        self.seed = seed

    def train(self, dataset, architecture, config):
        result = MockTrainBackend().train(dataset, architecture, config)
        return result.model_copy(
            update={
                "weights_path": f"{architecture.name}@{config.epochs}",
                "metrics": {
                    "epochs_run": float(config.epochs),
                    "timed_out": 0.0,
                },
            }
        )


class _SplitAndBudgetStubInfer:
    """Stub inference whose accuracy depends on candidate, split, and epochs."""

    def infer(self, weights_path, dataset):
        name, epochs_raw = weights_path.split("@", 1)
        epochs = int(epochs_raw)
        is_test = Path(dataset.root).name == "test"
        result = MockInferBackend().infer(weights_path, dataset)
        labels = list(result.true_labels)
        n = len(labels)
        if is_test:
            if name == "cand_explored":
                n_correct = n if epochs >= 8 else max(1, n // 2)
            elif name == "cand_shortlist_1":
                n_correct = n - 1 if epochs >= 8 else max(1, n // 2)
            else:
                n_correct = max(1, n // 3)
        else:
            if name == "cand_explored":
                n_correct = max(1, n - 2) if epochs <= 4 else n
            elif name == "cand_shortlist_1":
                n_correct = n - 2 if epochs >= 8 else n - 1
            else:
                n_correct = max(1, n // 2)

        preds = []
        probs = []
        for idx, lbl in enumerate(labels):
            row = [0.05, 0.05, 0.05]
            pred = lbl if idx < n_correct else (lbl + 1) % 3
            row[pred] = 0.90
            preds.append(pred)
            probs.append(row)
        acc = n_correct / n
        return result.model_copy(
            update={"accuracy": acc, "predictions": preds, "probabilities": probs}
        )


class _JudgeAlwaysWinsStubInfer:
    """Stub inference where the judge's top-ranked pick wins on all splits/budgets."""

    def infer(self, weights_path, dataset):
        name, _ = weights_path.split("@", 1)
        result = MockInferBackend().infer(weights_path, dataset)
        labels = list(result.true_labels)
        n = len(labels)
        n_correct = n if name == "cand_shortlist_1" else max(1, n // 3)
        preds = []
        probs = []
        for idx, lbl in enumerate(labels):
            row = [0.05, 0.05, 0.05]
            pred = lbl if idx < n_correct else (lbl + 1) % 3
            row[pred] = 0.90
            preds.append(pred)
            probs.append(row)
        return result.model_copy(
            update={
                "accuracy": n_correct / n,
                "predictions": preds,
                "probabilities": probs,
            }
        )


def _write_tiny_dataset(root: Path, splits: tuple[str, ...] = ("train_small", "val")) -> None:
    for split in splits:
        split_dir = root / split
        split_dir.mkdir(exist_ok=True)
        for cls in CLASSES:
            for idx in range(2):
                np.save(
                    split_dir / f"{cls}_{idx}.npy",
                    np.zeros((150, 150), dtype="float32"),
                )


def _write_source_json(path: Path) -> None:
    payload = {
        "search": {
            "proposed": [
                {"name": "cand_shortlist_1", "family": "cnn", "depths": [2, 2], "widths": [16, 32]},
                {"name": "cand_shortlist_2", "family": "resnet", "depths": [2, 2], "widths": [16, 32]},
                {"name": "cand_explored", "family": "vit", "depths": [2, 2], "widths": [16, 32]},
            ],
            "judge_ranking": [0, 1, 2],
            "rounds": [[
                {"name": "cand_shortlist_1"},
                {"name": "cand_shortlist_2"},
            ]],
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_comparison_script_replays_source_with_test_dir_equal_budget_and_rungs(
    tmp_path, monkeypatch
):
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_recovery_search_comparison as script

    _write_tiny_dataset(tmp_path, splits=("train_small", "val", "test"))
    source = tmp_path / "source.json"
    _write_source_json(source)
    out_json = tmp_path / "comparison.json"
    out_md = tmp_path / "comparison.md"

    monkeypatch.setattr(torch_backends, "TorchTrainBackend", _EpochAwareStubTrain)
    monkeypatch.setattr(torch_backends, "TorchInferBackend", _SplitAndBudgetStubInfer)

    rc = script.main(
        [
            "--source",
            str(source),
            "--data-root",
            str(tmp_path),
            "--train-dir",
            "train_small",
            "--val-dir",
            "val",
            "--test-dir",
            "test",
            "--top-k",
            "1",
            "--candidate-epochs",
            "4",
            "--explore-k",
            "2",
            "--halving-rungs",
            "2,4",
            "--recheck-top-n",
            "2",
            "--recheck-epochs",
            "8",
            "--equal-budget-baseline",
            "--out",
            str(out_json),
            "--md-out",
            str(out_md),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    comp = report["comparison"]

    assert report["config"]["n_candidates"] == 3
    assert comp["baseline_winner"] == "cand_shortlist_1"
    assert comp["recovery_winner"] == "cand_explored"
    assert comp["winner_changed"] is True
    assert comp["recovery_explored_won"] is True
    assert comp["recovery_recheck_flipped_winner"] is True
    assert comp["baseline_val_accuracy"] == pytest.approx(5 / 6)
    assert comp["recovery_val_accuracy"] == pytest.approx(1.0)
    assert comp["baseline_test_accuracy"] == pytest.approx(0.5)
    assert comp["recovery_test_accuracy"] == pytest.approx(1.0)
    assert comp["test_accuracy_delta"] == pytest.approx(0.5)
    # Equal-budget retrain ran cand_shortlist_1 at 8 epochs (4/6 val, 5/6 test)
    assert comp["equal_budget_baseline_val_at_recheck"] == pytest.approx(4 / 6, abs=1e-5)
    assert comp["equal_budget_val_delta"] == pytest.approx(2 / 6, abs=1e-5)
    assert comp["equal_budget_baseline_test_accuracy"] == pytest.approx(5 / 6, abs=1e-5)
    assert comp["equal_budget_test_delta"] == pytest.approx(1 / 6, abs=1e-5)
    # All 4 paired bootstrap CIs must bound their deltas in the positive direction
    for delta_key, ci_key in (
        ("val_accuracy_delta", "val_delta_ci95"),
        ("test_accuracy_delta", "test_delta_ci95"),
        ("equal_budget_val_delta", "equal_budget_val_delta_ci95"),
        ("equal_budget_test_delta", "equal_budget_test_delta_ci95"),
    ):
        lo, hi = comp[ci_key]
        assert lo <= comp[delta_key] <= hi
        assert lo >= 0.0 and hi > 0.0
    # 3*2 + 2*4 + 2*8 = 30 candidate-epochs across all halving rungs + rechecks
    assert comp["baseline_candidate_epochs"] == 4
    assert comp["recovery_candidate_epochs"] == 30
    assert len(report["winner_eval_details"]["baseline_val_predictions"]) == 6
    assert len(report["winner_eval_details"]["recovery_val_predictions"]) == 6
    assert len(report["winner_eval_details"]["equal_budget_baseline_val_predictions"]) == 6
    assert len(report["winner_eval_details"]["baseline_test_predictions"]) == 6
    assert len(report["winner_eval_details"]["recovery_test_predictions"]) == 6
    assert len(report["winner_eval_details"]["equal_budget_baseline_test_predictions"]) == 6
    assert set(report["provenance"]["split_sha256"].keys()) == {"train_small", "val", "test"}
    assert "git_dirty" in report["environment"]
    md_text = out_md.read_text(encoding="utf-8")
    assert "Equal-budget comparison (8 vs 8 epochs)" in md_text
    assert "How to Read This" in md_text


def test_comparison_script_reports_false_when_judge_pick_wins(tmp_path, monkeypatch):
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_recovery_search_comparison as script

    _write_tiny_dataset(tmp_path, splits=("train_small", "val"))
    source = tmp_path / "source.json"
    _write_source_json(source)
    out_json = tmp_path / "judge_wins.json"

    monkeypatch.setattr(torch_backends, "TorchTrainBackend", _EpochAwareStubTrain)
    monkeypatch.setattr(torch_backends, "TorchInferBackend", _JudgeAlwaysWinsStubInfer)

    rc = script.main(
        [
            "--source",
            str(source),
            "--data-root",
            str(tmp_path),
            "--top-k",
            "1",
            "--candidate-epochs",
            "4",
            "--explore-k",
            "1",
            "--recheck-top-n",
            "0",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    comp = report["comparison"]
    assert comp["baseline_winner"] == "cand_shortlist_1"
    assert comp["recovery_winner"] == "cand_shortlist_1"
    assert comp["winner_changed"] is False
    assert comp["recovery_explored_won"] is False
    assert comp["recovery_recheck_evals"] == 0


def test_live_llm_filters_unbuildable_and_duplicate_before_judging(tmp_path, monkeypatch):
    import dlens.agents._architecture_search as arch_search
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_recovery_search_comparison as script

    _write_tiny_dataset(tmp_path, splits=("train_small", "val"))
    out_json = tmp_path / "live_filtered.json"

    unbuildable = ArchitectureSpec(
        name="bad_zero",
        family="vit",
        input_shape=(150, 150),
        channels=1,
        num_classes=3,
        depths=None,
        widths=None,
    )
    valid_a = ArchitectureSpec(
        name="cand_shortlist_1",
        family="cnn",
        input_shape=(150, 150),
        channels=1,
        num_classes=3,
        depths=[2, 2],
        widths=[16, 32],
    )
    dup_a = ArchitectureSpec(
        name="cand_shortlist_1_dup",
        family="cnn",
        input_shape=(150, 150),
        channels=1,
        num_classes=3,
        depths=[2, 2],
        widths=[16, 32],
    )
    valid_b = ArchitectureSpec(
        name="cand_explored",
        family="vit",
        input_shape=(150, 150),
        channels=1,
        num_classes=3,
        depths=[2, 2],
        widths=[16, 32],
    )

    class _StubGen:
        async def arun(self, prompt, **kwargs):
            return types.SimpleNamespace(
                output=arch_search.CandidateProposals(
                    candidates=[unbuildable, valid_a, dup_a, valid_b],
                    reasoning="stub",
                )
            )

    seen_prompts: list[str] = []

    class _StubJudge:
        async def arun(self, prompt, **kwargs):
            seen_prompts.append(prompt)
            return types.SimpleNamespace(
                output=arch_search.JudgeVerdict(ranking=[0, 1], reasoning="stub")
            )

    monkeypatch.setattr(arch_search, "ArchitectureGenerator", lambda: _StubGen())
    monkeypatch.setattr(arch_search, "ArchitectureJudge", lambda: _StubJudge())
    monkeypatch.setattr(torch_backends, "TorchTrainBackend", _EpochAwareStubTrain)
    monkeypatch.setattr(torch_backends, "TorchInferBackend", _JudgeAlwaysWinsStubInfer)

    rc = script.main(
        [
            "--live-llm",
            "--data-root",
            str(tmp_path),
            "--n-candidates",
            "4",
            "--top-k",
            "1",
            "--candidate-epochs",
            "4",
            "--explore-k",
            "1",
            "--recheck-top-n",
            "0",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert len(seen_prompts) == 1
    assert "bad_zero" not in seen_prompts[0]
    assert "cand_shortlist_1_dup" not in seen_prompts[0]


def test_stats_helpers_and_canonical_digest(tmp_path):
    from scripts import run_recovery_search_comparison as script

    lo, hi = script._wilson_ci(1264, 1800)
    assert lo == pytest.approx(0.680685, abs=1e-5)
    assert hi == pytest.approx(0.722898, abs=1e-5)

    b_lo, b_hi = script._paired_bootstrap_ci([0, 0, 1, 1], [1, 1, 1, 1])
    assert b_lo >= 0.0 and b_hi <= 1.0
    # 95% vs 90% distinction on 100 samples (half +1, half -1 -> sd=0.1, 95% ~ +-0.196 vs 90% ~ +-0.1645)
    sym_lo, sym_hi = script._paired_bootstrap_ci([0] * 50 + [1] * 50, [1] * 50 + [0] * 50)
    assert sym_lo < -0.175 and sym_hi > 0.175
    assert script._mcnemar_exact_p([0, 0, 0, 1], [1, 1, 1, 1]) == pytest.approx(0.25)

    f1 = tmp_path / "b.npy"
    f2 = tmp_path / "a.npy"
    f1.write_bytes(b"123")
    f2.write_bytes(b"456")
    expected = hashlib.sha256(
        (
            f"{hashlib.sha256(b'456').hexdigest()}  a.npy\n"
            f"{hashlib.sha256(b'123').hexdigest()}  b.npy\n"
        ).encode("utf-8")
    ).hexdigest()
    assert script._dir_filelist_sha256(tmp_path) == expected


def test_comparison_script_refuses_docs_and_existing_files_and_mismatched_n(tmp_path):
    from scripts import run_recovery_search_comparison as script

    published = REPO / "docs" / "paper_run.json"
    with pytest.raises(SystemExit):
        script.main(
            [
                "--source",
                str(published),
                "--data-root",
                str(tmp_path),
                "--out",
                str(REPO / "docs" / "any_new_file.json"),
            ]
        )

    with pytest.raises(SystemExit):
        script.main(
            [
                "--source",
                str(published),
                "--data-root",
                str(tmp_path),
                "--out",
                str(tmp_path / "ok.json"),
                "--md-out",
                str(REPO / "docs" / "any_new_file.md"),
            ]
        )

    existing = tmp_path / "already_there.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        script.main(
            [
                "--source",
                str(published),
                "--data-root",
                str(tmp_path),
                "--out",
                str(existing),
            ]
        )

    _write_tiny_dataset(tmp_path)
    with pytest.raises(SystemExit):
        script.main(
            [
                "--source",
                str(published),
                "--data-root",
                str(tmp_path),
                "--n-candidates",
                "6",
                "--out",
                str(tmp_path / "mismatch.json"),
            ]
        )


def test_pool_validity_regret_and_provenance_checks(tmp_path, monkeypatch):
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_recovery_search_comparison as script

    _write_tiny_dataset(tmp_path, splits=("train_small", "val"))
    source = tmp_path / "source.json"
    _write_source_json(source)

    e4_json = tmp_path / "e4.json"
    e3b_json = tmp_path / "e3b.json"
    e4_json.write_text(
        json.dumps(
            {
                "mode": "e4",
                "source": str(source),
                "epochs": 8,
                "seed": 0,
                "train_dir": "train_small",
                "val_dir": "val",
                "n_train": 6,
                "n_val": 6,
                "results": [
                    {"name": "cand_shortlist_1", "family": "cnn", "judge_rank": 1, "val_accuracy": 0.70},
                    {"name": "cand_shortlist_2", "family": "resnet", "judge_rank": 2, "val_accuracy": 0.55},
                ],
            }
        ),
        encoding="utf-8",
    )
    e3b_json.write_text(
        json.dumps(
            {
                "mode": "e3b",
                "source": str(source),
                "epochs": 8,
                "seed": 0,
                "train_dir": "train_small",
                "val_dir": "val",
                "n_train": 6,
                "n_val": 6,
                "results": [
                    {"name": "cand_explored", "family": "vit", "judge_rank": 3, "val_accuracy": 0.95},
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(torch_backends, "TorchTrainBackend", _EpochAwareStubTrain)
    monkeypatch.setattr(torch_backends, "TorchInferBackend", _SplitAndBudgetStubInfer)

    out_json = tmp_path / "with_pool.json"
    out_md = tmp_path / "with_pool.md"
    rc = script.main(
        [
            "--source",
            str(source),
            "--data-root",
            str(tmp_path),
            "--top-k",
            "1",
            "--candidate-epochs",
            "4",
            "--explore-k",
            "2",
            "--halving-rungs",
            "2,4",
            "--recheck-top-n",
            "2",
            "--recheck-epochs",
            "8",
            "--equal-budget-baseline",
            "--e4-json",
            str(e4_json),
            "--e3b-json",
            str(e3b_json),
            "--out",
            str(out_json),
            "--md-out",
            str(out_md),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    comp = report["comparison"]
    assert comp["pool_best_name"] == "cand_explored"
    assert comp["recovery_regret"] == pytest.approx(0.0)
    assert comp["baseline_equal_budget_regret"] == pytest.approx(0.25)
    assert report["pool_provenance"]["e4"]["epochs"] == 8
    assert report["pool_provenance"]["e3b"]["n_val"] == 6
    md_text = out_md.read_text(encoding="utf-8")
    assert "Full 3-Candidate Pool at 8 Epochs" in md_text
    assert "8-epoch replicates" in md_text

    # Mismatched epochs in validity JSON must fail cleanly
    bad_e4 = tmp_path / "bad_e4.json"
    bad_e4.write_text(
        e4_json.read_text(encoding="utf-8").replace('"epochs": 8', '"epochs": 10'),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        script.main(
            [
                "--source",
                str(source),
                "--data-root",
                str(tmp_path),
                "--recheck-top-n",
                "2",
                "--recheck-epochs",
                "8",
                "--e4-json",
                str(bad_e4),
                "--out",
                str(tmp_path / "bad_pool.json"),
            ]
        )
