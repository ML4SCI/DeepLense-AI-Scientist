"""Offline checks for scripts/run_recovery_search_comparison.py (#475 M5)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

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
                n_correct = max(1, n // 2)
            else:
                n_correct = max(1, n // 3)
        else:
            if name == "cand_explored":
                n_correct = max(1, n - 2) if epochs <= 4 else n
            elif name == "cand_shortlist_1":
                n_correct = max(1, n - 1)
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


def test_comparison_script_replays_source_with_test_dir_and_intervals(tmp_path, monkeypatch):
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
    assert len(comp["baseline_test_ci95"]) == 2
    assert len(comp["test_delta_ci95"]) == 2
    assert len(report["winner_eval_details"]["baseline_test_predictions"]) == 6
    assert len(report["winner_eval_details"]["recovery_test_predictions"]) == 6
    assert set(report["provenance"]["split_sha256"].keys()) == {"train_small", "val", "test"}
    assert "torch" in report["environment"]
    md_text = out_md.read_text(encoding="utf-8")
    assert "How to Read This" in md_text
    assert "95% Wilson CI" in md_text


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
