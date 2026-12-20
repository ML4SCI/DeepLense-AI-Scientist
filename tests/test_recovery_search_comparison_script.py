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


class _BudgetDependentStubInfer:
    """Stub inference where a slow-starting explored candidate wins at higher epochs."""

    def infer(self, weights_path, dataset):
        name, epochs_raw = weights_path.split("@", 1)
        epochs = int(epochs_raw)
        result = MockInferBackend().infer(weights_path, dataset)
        labels = list(result.true_labels)
        n = len(labels)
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


def _write_tiny_dataset(root: Path) -> None:
    for split in ("train_small", "val"):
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


def test_comparison_script_replays_source_and_recovers_winner(tmp_path, monkeypatch):
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_recovery_search_comparison as script

    _write_tiny_dataset(tmp_path)
    source = tmp_path / "source.json"
    _write_source_json(source)
    out_json = tmp_path / "comparison.json"
    out_md = tmp_path / "comparison.md"

    monkeypatch.setattr(torch_backends, "TorchTrainBackend", _EpochAwareStubTrain)
    monkeypatch.setattr(torch_backends, "TorchInferBackend", _BudgetDependentStubInfer)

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
            "--n-candidates",
            "3",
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

    assert comp["baseline_winner"] == "cand_shortlist_1"
    assert comp["recovery_winner"] == "cand_explored"
    assert comp["winner_changed"] is True
    assert comp["recovery_explored_won"] is True
    assert comp["recovery_recheck_flipped_winner"] is True
    assert comp["val_accuracy_delta"] > 0.0
    assert comp["baseline_evals"] == 1
    assert comp["recovery_evals"] == 3
    assert out_md.exists()
    assert "Recovery Architecture Search Comparison" in out_md.read_text(encoding="utf-8")


def test_comparison_script_refuses_published_artifacts(tmp_path):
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
                str(published),
            ]
        )

    published_md = REPO / "docs" / "ARCHITECTURE_SEARCH_RESULTS.md"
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
                str(published_md),
            ]
        )


def test_comparison_script_parses_real_paper_run_and_allows_recheck_disabled(tmp_path, monkeypatch):
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_recovery_search_comparison as script

    paper_run = REPO / "docs" / "paper_run.json"
    section = script._load_search_section(str(paper_run))
    specs, ranked = script._specs_from_source(section)
    assert len(specs) > 0
    assert len(ranked) > 0

    _write_tiny_dataset(tmp_path)
    source = tmp_path / "source.json"
    _write_source_json(source)
    out_json = tmp_path / "no_recheck.json"

    monkeypatch.setattr(torch_backends, "TorchTrainBackend", _EpochAwareStubTrain)
    monkeypatch.setattr(torch_backends, "TorchInferBackend", _BudgetDependentStubInfer)

    rc = script.main(
        [
            "--source",
            str(source),
            "--data-root",
            str(tmp_path),
            "--n-candidates",
            "3",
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
    assert report["comparison"]["recovery_recheck_evals"] == 0
