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
    # The filter dropped 2 of the 4 proposals, so the recorded pool size
    # is the filtered count, not the requested --n-candidates.
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["config"]["n_candidates"] == 2


def test_live_llm_empty_pool_raises_no_evaluable_candidate(tmp_path, monkeypatch):
    # If the filter drops every proposal, main() raises the same
    # RuntimeError ArchitectureSearch raises on an empty pool (on main
    # that error only surfaces downstream, after a pointless judge call;
    # the guard raises it before judging, and without it setting
    # n_candidates = 0 would raise a misleading ValueError instead).
    import dlens.agents._architecture_search as arch_search
    from scripts import run_recovery_search_comparison as script

    _write_tiny_dataset(tmp_path, splits=("train_small", "val"))
    unbuildable = ArchitectureSpec(
        name="bad_zero",
        family="vit",
        input_shape=(150, 150),
        channels=1,
        num_classes=3,
        depths=None,
        widths=None,
    )

    class _StubGen:
        async def arun(self, prompt, **kwargs):
            return types.SimpleNamespace(
                output=arch_search.CandidateProposals(
                    candidates=[unbuildable], reasoning="stub"
                )
            )

    judge_calls: list[str] = []

    class _StubJudge:
        async def arun(self, prompt, **kwargs):
            judge_calls.append(prompt)
            return types.SimpleNamespace(
                output=arch_search.JudgeVerdict(ranking=[], reasoning="stub")
            )

    monkeypatch.setattr(arch_search, "ArchitectureGenerator", lambda: _StubGen())
    monkeypatch.setattr(arch_search, "ArchitectureJudge", lambda: _StubJudge())

    with pytest.raises(
        RuntimeError, match="architecture search produced no evaluable candidate"
    ):
        script.main(
            [
                "--live-llm",
                "--data-root",
                str(tmp_path),
                "--n-candidates",
                "1",
                "--out",
                str(tmp_path / "empty.json"),
            ]
        )
    assert judge_calls == []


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


@pytest.mark.parametrize(
    ("e4_results", "e3b_results", "expected_message"),
    [
        (
            [{"name": "duplicate_candidate", "val_accuracy": 0.90}],
            [{"name": "duplicate_candidate", "val_accuracy": 0.40}],
            "appears in both the shortlisted and rejected pools",
        ),
        (
            [
                {"name": "duplicate_candidate", "val_accuracy": 0.90},
                {"name": "duplicate_candidate", "val_accuracy": 0.80},
            ],
            [],
            "appears more than once in the e4 JSON",
        ),
        (
            [],
            [
                {"name": "duplicate_candidate", "val_accuracy": 0.90},
                {"name": "duplicate_candidate", "val_accuracy": 0.80},
            ],
            "appears more than once in the e3b JSON",
        ),
    ],
)
def test_pool_validity_rejects_duplicate_candidate_names(
    tmp_path, e4_results, e3b_results, expected_message
):
    from scripts import run_recovery_search_comparison as script

    e4_json = tmp_path / "e4.json"
    e3b_json = tmp_path / "e3b.json"

    e4_json.write_text(
        json.dumps({"results": e4_results}),
        encoding="utf-8",
    )
    e3b_json.write_text(
        json.dumps({"results": e3b_results}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as exc_info:
        script._load_pool_validity(str(e4_json), str(e3b_json))

    assert expected_message in str(exc_info.value)


def test_pool_validity_rejects_swapped_pool_files(tmp_path):
    from scripts import run_recovery_search_comparison as script

    e4_json = tmp_path / "e4.json"
    e3b_json = tmp_path / "e3b.json"

    e4_json.write_text(
        json.dumps({"mode": "e3b", "results": []}),
        encoding="utf-8",
    )
    e3b_json.write_text(
        json.dumps({"mode": "e4", "results": []}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="e4 JSON.*expected 'e4'"):
        script._load_pool_validity(str(e4_json), str(e3b_json))


def test_pool_validity_rejects_same_file_for_both_pools(tmp_path):
    from scripts import run_recovery_search_comparison as script

    pool_json = tmp_path / "pool.json"
    pool_json.write_text(
        json.dumps({"mode": "e4", "results": []}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="same JSON file"):
        script._load_pool_validity(str(pool_json), str(pool_json))


def test_pool_validity_accepts_files_without_mode(tmp_path):
    from scripts import run_recovery_search_comparison as script

    e4_json = tmp_path / "e4.json"
    e3b_json = tmp_path / "e3b.json"

    e4_json.write_text(
        json.dumps({"results": []}),
        encoding="utf-8",
    )
    e3b_json.write_text(
        json.dumps({"results": []}),
        encoding="utf-8",
    )

    rows, provenance = script._load_pool_validity(
        str(e4_json), str(e3b_json)
    )

    assert rows == []
    assert provenance["e4"]["mode"] is None
    assert provenance["e3b"]["mode"] is None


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
    assert comp["baseline_regret"] == pytest.approx(0.25)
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


def test_format_markdown_matches_committed_docs_and_key_sections():
    from scripts import run_recovery_search_comparison as script

    repo_root = Path(__file__).resolve().parent.parent
    json_path = repo_root / "docs" / "recovery_search_comparison.json"
    md_path = repo_root / "docs" / "RECOVERY_SEARCH_RESULTS.md"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    committed_md = md_path.read_text(encoding="utf-8")

    rendered = script.format_markdown_report(payload)
    assert rendered == committed_md
    assert "finished above `resnet_small_s4` in every 12-epoch copy" in rendered
    assert "stage flipped the winner to `cnn_medium_s4`" in rendered
    assert "both cut after the 2-epoch rung; neither reached the 4-epoch rung" in rendered
    assert "`resnet_large_s4` (0.3333 at 2 ep, pool #2/10 (0.7556 @ 12 ep))" in rendered
    assert "`resnet_tiny_s3` (0.3272 at 2 ep, pool #9/10 (0.3839 @ 12 ep))" in rendered
    assert "exact McNemar p < 0.0001" in rendered
    assert script._fmt_p(5.8e-22) == "p < 0.0001"
    assert script._fmt_p(0.0123) == "p=0.0123"


def test_overlapping_recheck_copies_omit_above_in_every_copy_claims():
    from scripts import run_recovery_search_comparison as script

    payload = {
        "mode": "replay-source",
        "source": "docs/paper_run.json",
        "config": {
            "n_candidates": 4,
            "top_k": 2,
            "max_rounds": 1,
            "train_dir": "train_small",
            "val_dir": "val",
            "test_dir": None,
            "n_train": 100,
            "n_val": 100,
            "candidate_epochs": 4,
            "halving_rungs": [2, 4],
            "recheck_epochs": 12,
            "explore_k": 1,
            "time_cap_s": 60.0,
            "probe_cost": True,
            "recheck_top_n": 2,
        },
        "baseline": {"rounds": [], "winner": {"name": "base_m"}, "winner_eval": {"val_accuracy": 0.70}},
        "recovery": {
            "rounds": [],
            "round_records": [],
            "recheck_evals": [
                {"name": "rec_m", "val_accuracy": 0.78},
                {"name": "base_m", "val_accuracy": 0.71},
            ],
            "winner": {"name": "rec_m"},
            "winner_eval": {"val_accuracy": 0.78},
        },
        "pool_12ep": [
            {"name": "base_m", "judge_rank": 1, "status": "shortlisted", "val_accuracy": 0.79, "epochs": 12},
            {"name": "rec_m", "judge_rank": 2, "status": "shortlisted", "val_accuracy": 0.72, "epochs": 12},
        ],
        "comparison": {
            "baseline_winner": "base_m",
            "recovery_winner": "rec_m",
            "winner_changed": True,
            "baseline_val_accuracy": 0.70,
            "recovery_val_accuracy": 0.78,
            "val_accuracy_delta": 0.08,
            "equal_budget_baseline_val_at_recheck": 0.75,
            "equal_budget_val_delta": 0.03,
            "pool_best_name": "base_m",
            "pool_best_val_accuracy": 0.79,
            "recovery_regret": 0.07,
            "baseline_regret": 0.0,
            "recovery_explored_won": False,
            "recovery_recheck_flipped_winner": True,
            "baseline_evals": 2,
            "recovery_evals": 3,
            "recovery_recheck_evals": 2,
            "recovery_timed_out_evals": 0,
            "baseline_candidate_epochs": 8,
            "recovery_candidate_epochs": 30,
            "baseline_wall_s": 10.0,
            "recovery_wall_s": 20.0,
        },
    }
    md_text = script.format_markdown_report(payload)
    assert "**Headline:**" not in md_text
    assert "finished above" not in md_text
    assert "in every 12-epoch copy" not in md_text


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("source", "other_source.json"),
        ("seed", 99),
        ("train_dir", "other_train"),
        ("val_dir", "other_val"),
        ("n_train", 999),
        ("n_val", 999),
        ("epochs", 10),
    ],
)
def test_pool_provenance_mismatch_raises_for_all_fields(tmp_path, field, bad_value):
    from scripts import run_recovery_search_comparison as script

    pool_file = tmp_path / "e4.json"
    record = {
        "mode": "e4",
        "source": "docs/paper_run.json",
        "epochs": 12,
        "seed": 0,
        "train_dir": "train_small",
        "val_dir": "val",
        "n_train": 1800,
        "n_val": 1800,
        "results": [{"name": "m1", "val_accuracy": 0.8}],
    }
    record[field] = bad_value
    pool_file.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        script._load_pool_validity(
            str(pool_file),
            None,
            expected_source="docs/paper_run.json",
            expected_seed=0,
            expected_train_dir="train_small",
            expected_val_dir="val",
            expected_n_train=1800,
            expected_n_val=1800,
            expected_epochs=12,
        )


def test_resummarize_recomputes_exact_counts_and_records_provenance(tmp_path):
    from scripts import run_recovery_search_comparison as script

    # 9 samples so integer ratios differ from 6-decimal rounded differences
    val_labels = [0] * 9
    base_val_preds = [0] * 6 + [1] * 3  # 6/9
    rec_val_preds = [0] * 8 + [1] * 1   # 8/9
    eq_val_preds = [0] * 5 + [1] * 4    # 5/9 -> delta 8/9 - 5/9 = 3/9 = 0.333333
    test_labels = [0] * 9
    base_test_preds = [0] * 6 + [1] * 3  # 6/9
    rec_test_preds = [0] * 7 + [1] * 2   # 7/9 -> delta 1/9 = 0.111111
    eq_test_preds = [0] * 5 + [1] * 4    # 5/9 -> delta 2/9 = 0.222222

    e4_json = tmp_path / "e4.json"
    e4_json.write_text(
        json.dumps(
            {
                "mode": "e4",
                "source": "docs/paper_run.json",
                "epochs": 12,
                "seed": 0,
                "train_dir": "train_small",
                "val_dir": "val",
                "n_train": 9,
                "n_val": 9,
                "results": [
                    {"name": "rec_m", "judge_rank": 2, "val_accuracy": 8 / 9},
                    {"name": "base_m", "judge_rank": 1, "val_accuracy": 5 / 9},
                ],
            }
        ),
        encoding="utf-8",
    )

    saved_json = tmp_path / "saved.json"
    saved_payload = {
        "mode": "replay-source",
        "source": "docs/paper_run.json",
        "environment": {
            "python": "3.12.10",
            "torch": "2.11.0",
            "cuda_version": "12.8",
            "device": "Test GPU",
            "git_commit": "orig123",
            "git_dirty": False,
        },
        "provenance": {
            "dataset_generator": "old gen",
            "split_sha256": {"train_small": "aaa", "val": "bbb"},
            "command": "uv run python scripts/run_recovery_search_comparison.py --source docs/paper_run.json",
        },
        "config": {
            "train_dir": "train_small",
            "val_dir": "val",
            "test_dir": "test",
            "n_train": 9,
            "n_val": 9,
            "n_test": 9,
            "seed": 0,
            "n_candidates": 2,
            "top_k": 1,
            "max_rounds": 1,
            "candidate_epochs": 4,
            "explore_k": 0,
            "explore_seed": 0,
            "time_cap_s": 60.0,
            "probe_cost": True,
            "halving_eta": 2,
            "halving_rungs": [2, 4],
            "recheck_top_n": 2,
            "recheck_epochs": 12,
            "equal_budget_baseline": True,
        },
        "baseline": {
            "rounds": [],
            "winner": {"name": "base_m"},
            "winner_eval": {"val_accuracy": 6 / 9},
        },
        "recovery": {
            "rounds": [],
            "round_records": [],
            "recheck_evals": [
                {"name": "rec_m", "val_accuracy": 8 / 9},
                {"name": "base_m", "val_accuracy": 6 / 9},
            ],
            "winner": {"name": "rec_m"},
            "winner_eval": {"val_accuracy": 8 / 9},
        },
        "winner_eval_details": {
            "baseline_val_predictions": base_val_preds,
            "recovery_val_predictions": rec_val_preds,
            "equal_budget_baseline_val_predictions": eq_val_preds,
            "val_true_labels": val_labels,
            "baseline_test_predictions": base_test_preds,
            "recovery_test_predictions": rec_test_preds,
            "equal_budget_baseline_test_predictions": eq_test_preds,
            "test_true_labels": test_labels,
        },
        "comparison": {"baseline_wall_s": 12.0, "recovery_wall_s": 24.0},
    }
    saved_json.write_text(json.dumps(saved_payload), encoding="utf-8")

    out_json = tmp_path / "resum.json"
    out_md = tmp_path / "resum.md"
    rc = script.main(
        [
            "--resummarize",
            str(saved_json),
            "--e4-json",
            str(e4_json),
            "--dataset-generator",
            "new gen",
            "--prior-replicate-note",
            "Earlier note.",
            "--out",
            str(out_json),
            "--md-out",
            str(out_md),
        ]
    )
    assert rc == 0
    resum = json.loads(out_json.read_text(encoding="utf-8"))
    assert resum["environment"]["git_commit"] == "orig123"
    assert resum["provenance"]["command"].endswith("--source docs/paper_run.json")
    assert resum["provenance"]["dataset_generator"] == "new gen"
    assert resum["provenance"]["prior_replicate_note"] == "Earlier note."
    assert resum["resummarize"]["git_commit"] is not None
    assert "--resummarize '<saved.json>'" in resum["resummarize"]["command"] or "--resummarize <saved.json>" in resum["resummarize"]["command"]
    assert resum["comparison"]["test_accuracy_delta"] == pytest.approx(round(1 / 9, 6))
    assert resum["comparison"]["equal_budget_test_delta"] == pytest.approx(round(2 / 9, 6))
    assert resum["comparison"]["equal_budget_val_delta"] == pytest.approx(round(3 / 9, 6))
    assert resum["comparison"]["baseline_regret"] == pytest.approx(round(3 / 9, 6))
    md_text = out_md.read_text(encoding="utf-8")
    assert "Re-summarized at:" in md_text
    assert "Re-summary command:" in md_text
    assert "Earlier note." in md_text

    # Re-summarizing the committed 1,800-sample JSON must preserve comparison unchanged
    # (catches regressions to rounded subtraction or reading old comparison values).
    committed_json = Path(__file__).resolve().parent.parent / "docs" / "recovery_search_comparison.json"
    committed_payload = json.loads(committed_json.read_text(encoding="utf-8"))
    committed_out = tmp_path / "committed_resum.json"
    rc_committed = script.main(
        [
            "--resummarize",
            str(committed_json),
            "--out",
            str(committed_out),
        ]
    )
    assert rc_committed == 0
    resum_committed = json.loads(committed_out.read_text(encoding="utf-8"))
    assert resum_committed["comparison"] == committed_payload["comparison"]
    assert resum_committed["comparison"]["equal_budget_val_delta"] == 0.137778
    assert resum_committed["comparison"]["test_accuracy_delta"] == 0.122778


def test_specs_from_source_replays_duplicate_dropped_and_failed_candidates():
    """Replay returns only judged candidates and indexes into that exact list (#917)."""
    import asyncio

    import scripts.run_recovery_search_comparison as script
    from dlens.agents._architecture_search import ArchitectureSearch
    from dlens.schemas._downstream import DatasetRef

    section = {
        "round_records": [
            {
                "round_index": 1,
                "proposed": [
                    {
                        "name": "twin_a",
                        "family": "cnn",
                        "input_shape": [150, 150],
                        "channels": 1,
                        "num_classes": 3,
                        "depths": [2, 2],
                        "widths": [16, 32],
                    },
                    {
                        "name": "twin_b",
                        "family": "cnn",
                        "input_shape": [150, 150],
                        "channels": 1,
                        "num_classes": 3,
                        "depths": [2, 2],
                        "widths": [16, 32],
                    },
                    {
                        "name": "res_b",
                        "family": "resnet",
                        "input_shape": [150, 150],
                        "channels": 1,
                        "num_classes": 3,
                        "depths": [2, 2],
                        "widths": [16, 32],
                    },
                ],
                "dropped_unbuildable": [],
                "dropped_duplicate": ["twin_b"],
                "judge_ranking": [1, 0],  # res_b first, twin_a second
                "failed": [],
            }
        ]
    }
    specs, ranked = script._specs_from_source(section)
    assert [s.name for s in specs] == ["twin_a", "res_b"]
    assert ranked == [1, 0]

    search = ArchitectureSearch(
        generator=script._ReplayGenerator(specs),
        judge=script._ReplayJudge(ranked),
        train_backend=MockTrainBackend(),
        infer_backend=MockInferBackend(),
        num_candidates=len(specs),
        top_k=1,
        rounds=1,
        candidate_epochs=1,
    )
    ref = DatasetRef(root="mock", class_names=list(CLASSES), image_shape=(150, 150), num_samples=6)
    result = asyncio.run(search.search(task_description="test", train_ref=ref, val_ref=ref))
    assert result.round_records[0].shortlist == ["res_b"]
    assert result.round_records[0].judge_ranking == [1, 0]

    # A candidate that failed at build/probe time is also excluded even if it would pass here.
    probe_failed = {
        "round_records": [
            {
                "round_index": 1,
                "proposed": [
                    {
                        "name": "flaky_probe",
                        "family": "cnn",
                        "input_shape": [150, 150],
                        "channels": 1,
                        "num_classes": 3,
                        "depths": [2, 2],
                        "widths": [8, 16],
                    },
                    *section["round_records"][0]["proposed"][:1],
                    *section["round_records"][0]["proposed"][2:],
                ],
                "dropped_unbuildable": [],
                "dropped_duplicate": [],
                "judge_ranking": [0, 1],
                "failed": [{"name": "flaky_probe", "stage": "probe", "error": "RuntimeError", "message": "OOM"}],
            }
        ]
    }
    specs_probe, ranked_probe = script._specs_from_source(probe_failed)
    assert [s.name for s in specs_probe] == ["twin_a", "res_b"]
    assert ranked_probe == [0, 1]


def test_specs_from_source_omits_unranked_candidates_and_handles_presets():
    """Unranked (None) entries are omitted without TypeError; presets omit depths/widths."""
    import scripts.run_recovery_search_comparison as script

    synthetic = {
        "round_records": [
            {
                "round_index": 1,
                "proposed": [
                    {
                        "name": "unranked_cnn",
                        "family": "cnn",
                        "input_shape": [150, 150],
                        "channels": 1,
                        "num_classes": 3,
                        "depths": [2, 2],
                        "widths": [16, 32],
                    },
                    {
                        "name": "resnet18",
                        "family": "resnet",
                        "input_shape": [150, 150],
                        "channels": 1,
                        "num_classes": 3,
                    },
                ],
                "dropped_unbuildable": [],
                "dropped_duplicate": [],
                "judge_ranking": [1],
                "failed": [],
            }
        ]
    }
    specs, ranked = script._specs_from_source(synthetic)
    assert [s.name for s in specs] == ["unranked_cnn", "resnet18"]
    assert specs[1].depths is None
    assert specs[1].widths is None
    assert ranked == [1]

    # When the judge ranks nothing, keep the replayed ranking empty instead of inventing one.
    none_ranked = {
        "round_records": [{**synthetic["round_records"][0], "judge_ranking": []}]
    }
    specs_empty, ranked_empty = script._specs_from_source(none_ranked)
    assert [s.name for s in specs_empty] == ["unranked_cnn", "resnet18"]
    assert ranked_empty == []

    # Committed record where the judge left out cnn_small_deep.
    ai_section = script._load_search_section(str(REPO / "docs" / "ai_scientist_run.json"))
    ai_specs, ai_ranked = script._specs_from_source(ai_section)
    assert len(ai_specs) == 10
    assert len(ai_ranked) == 9
    ranked_names = [ai_specs[i].name for i in ai_ranked]
    assert "cnn_small_deep" not in ranked_names


def test_specs_from_source_preserves_paper_run_specs_and_ranking():
    """docs/paper_run.json keeps the exact same specs and judge ranking (#917)."""
    import scripts.run_recovery_search_comparison as script

    paper_section = script._load_search_section(str(REPO / "docs" / "paper_run.json"))
    specs, ranked = script._specs_from_source(paper_section)
    assert [s.name for s in specs] == [c["name"] for c in paper_section["proposed"]]
    assert ranked == [4, 2, 3, 6, 7, 5, 8, 0, 1, 9]


def _summary_dump(winner, winner_val, rounds, recheck, round_records="missing"):
    dump = {
        "winner": {"name": winner},
        "winner_eval": {"val_accuracy": winner_val},
        "rounds": rounds,
        "recheck_evals": recheck,
    }
    if round_records != "missing":
        dump["round_records"] = round_records
    return dump


def test_pre_recheck_best_from_round_winner_table():
    """Flip compares against round_winner, not a cross-budget max (#936)."""
    from scripts.run_recovery_search_comparison import summarize_comparison

    baseline = _summary_dump("A", 0.45, [[{"name": "A", "val_accuracy": 0.45}]], [])
    # A/B promoted to the 4-epoch rung, C/D eliminated at 2 epochs with
    # higher short-budget scores; recheck keeps A the winner.
    rounds = [[
        {"name": "A", "val_accuracy": 0.45, "epochs_completed": 4},
        {"name": "B", "val_accuracy": 0.44, "epochs_completed": 4},
        {"name": "C", "val_accuracy": 0.50, "epochs_completed": 2},
        {"name": "D", "val_accuracy": 0.49, "epochs_completed": 2},
    ]]
    recheck = [
        {"name": "A", "val_accuracy": 0.46, "epochs_completed": 8},
        {"name": "B", "val_accuracy": 0.43, "epochs_completed": 8},
    ]
    cases = [
        # (round_records, expected flip)
        ([{"round_winner": "A"}], False),  # no flip: A already winning
        ([{"round_winner": "B"}], True),  # real flip: B -> A at recheck
        ([], True),  # empty records: old cross-budget max crowns C
        ("missing", True),  # no records key: same old fallback
        ([{"round_winner": None}], True),  # winner not recorded: fallback
    ]
    for round_records, expected in cases:
        recovery = _summary_dump("A", 0.46, rounds, recheck, round_records)
        comp = summarize_comparison(
            baseline, recovery, baseline_wall_s=1.0, recovery_wall_s=1.0
        )
        assert comp["recovery_recheck_flipped_winner"] is expected, round_records

    # Cut candidate C is brought back for the recheck (recheck_top_n=3
    # shape) and wins it: a real flip away from round winner A, even
    # though C also holds the cross-budget max in rounds.
    recovery = _summary_dump(
        "C",
        0.52,
        rounds,
        [
            {"name": "A", "val_accuracy": 0.46, "epochs_completed": 8},
            {"name": "B", "val_accuracy": 0.43, "epochs_completed": 8},
            {"name": "C", "val_accuracy": 0.52, "epochs_completed": 8},
        ],
        [{"round_winner": "A"}],
    )
    comp = summarize_comparison(baseline, recovery, baseline_wall_s=1.0, recovery_wall_s=1.0)
    assert comp["recovery_recheck_flipped_winner"] is True

    # Finalist B raised at the 4-epoch rung, so it has no finished eval
    # in rounds; A was already the round winner and stays winner at
    # recheck: no flip, despite cut candidate C's higher 2-epoch score.
    raised_rounds = [[
        {"name": "A", "val_accuracy": 0.45, "epochs_completed": 4},
        {"name": "C", "val_accuracy": 0.50, "epochs_completed": 2},
        {"name": "D", "val_accuracy": 0.49, "epochs_completed": 2},
    ]]
    recovery = _summary_dump("A", 0.46, raised_rounds, recheck, [{"round_winner": "A"}])
    comp = summarize_comparison(baseline, recovery, baseline_wall_s=1.0, recovery_wall_s=1.0)
    assert comp["recovery_recheck_flipped_winner"] is False


def test_timed_out_baseline_recheck_variants():
    """Timed-out recheck evals never supply the baseline copy value."""
    from scripts.run_recovery_search_comparison import summarize_comparison

    baseline = _summary_dump("base_m", 0.60, [[{"name": "base_m", "val_accuracy": 0.60}]], [])
    rounds = [[
        {"name": "rec_m", "val_accuracy": 0.70, "epochs_completed": 4},
        {"name": "base_m", "val_accuracy": 0.60, "epochs_completed": 4},
    ]]
    records = [{"round_winner": "rec_m"}]

    # Baseline recheck timed out: no copy value, and the recheck copy is
    # not relabelled as an equal-budget retrain.
    recovery = _summary_dump(
        "rec_m", 0.72, rounds,
        [
            {"name": "rec_m", "val_accuracy": 0.72},
            {"name": "base_m", "val_accuracy": 0.99, "timed_out": True},
        ],
        records,
    )
    comp = summarize_comparison(baseline, recovery, baseline_wall_s=1.0, recovery_wall_s=1.0)
    assert comp["recheck_copy_baseline_val"] is None
    assert comp["recheck_copy_val_delta"] is None
    assert comp["equal_budget_baseline_val_at_recheck"] is None
    assert comp["equal_budget_val_delta"] is None
    assert comp["recovery_timed_out_evals"] == 1

    # A finished baseline copy after a timed-out one is the one used,
    # and with no retrain value it also fills the equal-budget section.
    recovery["recheck_evals"].append({"name": "base_m", "val_accuracy": 0.61})
    comp = summarize_comparison(baseline, recovery, baseline_wall_s=1.0, recovery_wall_s=1.0)
    assert comp["recheck_copy_baseline_val"] == 0.61
    assert comp["equal_budget_baseline_val_at_recheck"] == 0.61
    assert comp["equal_budget_val_delta"] == 0.11
    assert comp["recovery_timed_out_evals"] == 1

    # Timed-out history evals and recheck evals both count.
    recovery["rounds"][0].append(
        {"name": "slow_m", "val_accuracy": 0.10, "timed_out": True}
    )
    comp = summarize_comparison(baseline, recovery, baseline_wall_s=1.0, recovery_wall_s=1.0)
    assert comp["recovery_timed_out_evals"] == 2


def test_no_finished_winner_recheck_omits_equal_budget():
    """Every recheck timed out / failed: no flip, no equal-budget values."""
    from scripts.run_recovery_search_comparison import summarize_comparison

    baseline = _summary_dump("base_m", 0.60, [[{"name": "base_m", "val_accuracy": 0.60}]], [])
    rounds = [[
        {"name": "rec_m", "val_accuracy": 0.70, "epochs_completed": 4},
        {"name": "base_m", "val_accuracy": 0.60, "epochs_completed": 4},
    ]]
    records = [{"round_winner": "rec_m"}]
    eq_keys = [
        "equal_budget_baseline_val_at_recheck",
        "equal_budget_baseline_val_ci95",
        "equal_budget_val_delta",
        "equal_budget_val_delta_ci95",
        "equal_budget_baseline_test_accuracy",
        "equal_budget_baseline_test_ci95",
        "equal_budget_test_delta",
        "equal_budget_test_delta_ci95",
        "equal_budget_test_mcnemar_p",
    ]
    variants = [
        # Every recheck timed out.
        [
            {"name": "rec_m", "val_accuracy": 0.72, "timed_out": True},
            {"name": "base_m", "val_accuracy": 0.61, "timed_out": True},
        ],
        # Every recheck raised: no evals recorded at all.
        [],
        # Only the baseline copy finished; the winner's recheck timed out.
        [
            {"name": "rec_m", "val_accuracy": 0.72, "timed_out": True},
            {"name": "base_m", "val_accuracy": 0.61},
        ],
    ]
    for recheck in variants:
        recovery = _summary_dump("rec_m", 0.70, rounds, recheck, records)
        comp = summarize_comparison(
            baseline,
            recovery,
            baseline_wall_s=1.0,
            recovery_wall_s=1.0,
            recovery_test_accuracy=0.71,
            equal_budget_baseline_val=0.62,
            equal_budget_baseline_val_correct=[1, 1, 0, 1],
            recovery_val_correct=[1, 1, 1, 0],
            equal_budget_baseline_test=0.63,
            equal_budget_baseline_test_correct=[1, 0, 1, 1],
            recovery_test_correct=[1, 1, 0, 1],
        )
        assert comp["recovery_recheck_flipped_winner"] is False, recheck
        for key in eq_keys:
            assert comp[key] is None, (key, recheck)
    # Timed-out rechecks are counted even when nothing finished.
    recovery = _summary_dump("rec_m", 0.70, rounds, variants[0], records)
    comp = summarize_comparison(baseline, recovery, baseline_wall_s=1.0, recovery_wall_s=1.0)
    assert comp["recovery_timed_out_evals"] == 2
    assert comp["recheck_copy_baseline_val"] is None


def _markdown_payload(equal_budget_baseline):
    return {
        "mode": "replay-source",
        "source": "docs/paper_run.json",
        "config": {
            "n_candidates": 4,
            "top_k": 2,
            "max_rounds": 1,
            "train_dir": "train_small",
            "val_dir": "val",
            "test_dir": None,
            "n_train": 100,
            "n_val": 100,
            "candidate_epochs": 4,
            "halving_rungs": [2, 4],
            "recheck_epochs": 12,
            "explore_k": 1,
            "time_cap_s": 60.0,
            "probe_cost": True,
            "recheck_top_n": 2,
            "equal_budget_baseline": equal_budget_baseline,
        },
        "baseline": {"rounds": [], "winner": {"name": "base_m"}, "winner_eval": {"val_accuracy": 0.70}},
        "recovery": {
            "rounds": [],
            "round_records": [],
            "recheck_evals": [
                {"name": "rec_m", "val_accuracy": 0.99, "timed_out": True},
                {"name": "rec_m", "val_accuracy": 0.78},
                {"name": "base_m", "val_accuracy": 0.71},
            ],
            "winner": {"name": "rec_m"},
            "winner_eval": {"val_accuracy": 0.78},
        },
        "pool_12ep": [
            {"name": "base_m", "judge_rank": 1, "status": "shortlisted", "val_accuracy": 0.72, "epochs": 12},
            {"name": "rec_m", "judge_rank": 2, "status": "shortlisted", "val_accuracy": 0.76, "epochs": 12},
        ],
        "comparison": {
            "baseline_winner": "base_m",
            "recovery_winner": "rec_m",
            "winner_changed": True,
            "baseline_val_accuracy": 0.70,
            "recovery_val_accuracy": 0.78,
            "val_accuracy_delta": 0.08,
            "equal_budget_baseline_val_at_recheck": 0.75,
            "equal_budget_val_delta": 0.03,
            "recheck_copy_baseline_val": 0.71,
            "recheck_copy_val_delta": 0.07,
            "pool_best_name": "rec_m",
            "pool_best_val_accuracy": 0.76,
            "recovery_regret": 0.0,
            "baseline_regret": 0.04,
            "recovery_explored_won": False,
            "recovery_recheck_flipped_winner": True,
            "baseline_evals": 2,
            "recovery_evals": 3,
            "recovery_recheck_evals": 3,
            "recovery_timed_out_evals": 1,
            "baseline_candidate_epochs": 8,
            "recovery_candidate_epochs": 30,
            "baseline_wall_s": 10.0,
            "recovery_wall_s": 20.0,
        },
    }


def test_equal_budget_retrain_notes_only_when_flag_set():
    """Retrain notes need the flag; timed-out rechecks stay out of notes."""
    from scripts import run_recovery_search_comparison as script

    md_off = script.format_markdown_report(_markdown_payload(False))
    assert "equal-budget retrain" not in md_off
    # The timed-out 0.99 recheck must not appear as a replicate/pool note;
    # the finished 0.78 copy is the one recorded.
    assert "0.9900" not in md_off
    assert "0.7800 (recheck)" in md_off

    md_on = script.format_markdown_report(_markdown_payload(True))
    assert "0.7500 (equal-budget retrain)" in md_on
    assert "0.9900" not in md_on


def test_timed_out_baseline_recheck_next_to_retrain_shows_only_retrain():
    """A timed-out baseline recheck must not surface next to the retrain.

    Unlike the rec_m case above, no finished base_m recheck follows the
    timed-out one, so nothing masks a missing timed_out filter in
    recheck_by_name: the baseline's only 12-epoch scores in the report
    are the retrain (and pool) values.
    """
    from scripts import run_recovery_search_comparison as script

    payload = _markdown_payload(True)
    payload["recovery"]["recheck_evals"] = [
        {"name": "rec_m", "val_accuracy": 0.78},
        {"name": "base_m", "val_accuracy": 0.99, "timed_out": True},
    ]
    payload["comparison"]["recheck_copy_baseline_val"] = None
    payload["comparison"]["recheck_copy_val_delta"] = None

    md = script.format_markdown_report(payload)
    assert "0.9900" not in md
    assert "0.7500 (equal-budget retrain)" in md
    assert "`base_m` 0.7500 (equal-budget retrain), 0.7200 (pool)" in md


def test_resummarize_drops_old_equal_budget_value_without_flag(tmp_path):
    """Re-summarize must not carry over an invented equal-budget value.

    The saved payload's base_m recheck copy scored 0.71; the saved
    equal-budget value 0.75 is only real when the retrain flag was set.
    Without the flag the section falls back to the finished recheck
    copy (0.71, not the saved 0.75), and a timed-out copy leaves no
    equal-budget value at all.
    """
    from scripts import run_recovery_search_comparison as script

    def _saved(flag, base_recheck_timed_out):
        payload = _markdown_payload(flag)
        if base_recheck_timed_out:
            for ev in payload["recovery"]["recheck_evals"]:
                if ev["name"] == "base_m":
                    ev["timed_out"] = True
        payload["winner_eval_details"] = {}
        payload["comparison"] = {
            "baseline_wall_s": 10.0,
            "recovery_wall_s": 20.0,
            "equal_budget_baseline_val_at_recheck": 0.75,
            "equal_budget_baseline_test_accuracy": 0.74,
        }
        path = tmp_path / f"saved_{flag}_{base_recheck_timed_out}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    cases = [
        # (flag, base recheck timed out, expected val, expected delta)
        (False, True, None, None),  # nothing finished to fall back to
        (False, False, 0.71, 0.07),  # finished copy, not saved 0.75
        (True, False, 0.75, 0.03),  # real retrain wins over the copy
        (True, True, 0.75, 0.03),  # retrain stands without a copy
    ]
    for flag, timed_out, expected, expected_delta in cases:
        out_json = tmp_path / f"out_{flag}_{timed_out}.json"
        rc = script.main(
            ["--resummarize", str(_saved(flag, timed_out)), "--out", str(out_json)]
        )
        assert rc == 0
        comp = json.loads(out_json.read_text(encoding="utf-8"))["comparison"]
        assert comp["equal_budget_baseline_val_at_recheck"] == expected, (flag, timed_out)
        assert comp["equal_budget_val_delta"] == expected_delta, (flag, timed_out)
        if not flag:
            # The saved retrain test value is never carried over either.
            assert comp["equal_budget_baseline_test_accuracy"] is None


def _live_spec(name, depths, widths=(16, 32), family="cnn"):
    return ArchitectureSpec(
        name=name,
        family=family,
        input_shape=(150, 150),
        channels=1,
        num_classes=3,
        depths=list(depths) if depths is not None else None,
        widths=list(widths) if widths is not None else None,
    )


def _train_ref():
    return types.SimpleNamespace(num_classes=3, image_shape=(150, 150))


def test_filter_live_candidates_suffixes_duplicate_names():
    from scripts import run_recovery_search_comparison as script

    proposed = [
        _live_spec("cnn_small", [2, 2]),
        _live_spec("cnn_small", [3, 2]),
        _live_spec("cnn_small", [2, 3]),
    ]
    specs = script._filter_live_candidates(proposed, _train_ref())
    assert [s.name for s in specs] == ["cnn_small", "cnn_small_2", "cnn_small_3"]
    # No candidate dropped and structures untouched.
    assert [s.depths for s in specs] == [[2, 2], [3, 2], [2, 3]]


def test_filter_live_candidates_suffix_skips_taken_names():
    from scripts import run_recovery_search_comparison as script

    proposed = [
        _live_spec("cnn_small", [2, 2]),
        _live_spec("cnn_small_2", [3, 2]),
        _live_spec("cnn_small", [2, 3]),
        _live_spec("cnn_small_2", [3, 3]),
    ]
    specs = script._filter_live_candidates(proposed, _train_ref())
    assert [s.name for s in specs] == [
        "cnn_small",
        "cnn_small_2",
        "cnn_small_3",
        "cnn_small_2_2",
    ]


def test_filter_live_candidates_unique_names_unchanged():
    from scripts import run_recovery_search_comparison as script

    proposed = [
        _live_spec("cnn_small", [2, 2]),
        _live_spec("CNN_small", [3, 2]),
        _live_spec(" cnn_small ", [2, 3]),
        _live_spec("resnet34", None, widths=None, family="resnet"),
    ]
    specs = script._filter_live_candidates(proposed, _train_ref())
    # Exact-name matching only: case/whitespace variants are distinct labels
    # (and distinct checkpoint keys), so nothing is renamed or rewritten.
    assert specs == proposed


def test_filter_live_candidates_renamed_preset_keeps_structure():
    from dlens.agents._architecture_search import _has_default_size, _structure_key
    from scripts import run_recovery_search_comparison as script

    # resnet34 with explicit depths first, then a bare resnet34 preset whose
    # size comes from its name; same for resnet18.
    proposed = [
        _live_spec("resnet34", [2, 2], family="resnet"),
        _live_spec("resnet34", None, widths=None, family="resnet"),
        _live_spec("resnet18", [3, 3], family="resnet"),
        _live_spec("resnet18", None, widths=None, family="resnet"),
    ]
    specs = script._filter_live_candidates(proposed, _train_ref())
    assert [s.name for s in specs] == [
        "resnet34",
        "resnet34_2",
        "resnet18",
        "resnet18_2",
    ]
    # Renamed presets carry their preset size explicitly, so the search
    # filter keeps them and their structure is unchanged.
    assert specs[1].depths == [3, 4, 6, 3]
    assert specs[1].widths == [64, 128, 256, 512]
    assert specs[3].depths == [2, 2, 2, 2]
    assert specs[3].widths == [64, 128, 256, 512]
    for original, renamed in zip(proposed, specs, strict=True):
        assert _structure_key(renamed) == _structure_key(original)
        assert not _has_default_size(renamed)
    # Candidates that already had depths keep them as proposed.
    assert specs[0].depths == [2, 2]
    assert specs[2].depths == [3, 3]


class _StructureStubTrain:
    """Train stub encoding structure (and timeout) in the checkpoint path.

    ``correct`` maps (depths tuple, epochs) to val-correct counts out of 6;
    ``timeout_repeats`` makes every repeat training of the same candidate at
    the same epochs report ``timed_out`` with a worse checkpoint.
    """

    correct: dict = {}
    timeout_repeats = False
    calls: dict = {}

    def __init__(self, output_root=None, seed=0):
        self.output_root = output_root
        self.seed = seed

    def train(self, dataset, architecture, config, **kwargs):
        tag = ",".join(str(d) for d in (architecture.depths or []))
        key = (self.output_root, architecture.name, tag, config.epochs)
        seen = type(self).calls.get(key, 0)
        type(self).calls[key] = seen + 1
        timed_out = type(self).timeout_repeats and seen > 0
        suffix = "|timeout" if timed_out else ""
        result = MockTrainBackend().train(dataset, architecture, config)
        return result.model_copy(
            update={
                "weights_path": f"{tag}{suffix}@{config.epochs}",
                "metrics": {
                    "train_accuracy": 0.9,
                    "epochs_run": float(config.epochs),
                    "timed_out": 1.0 if timed_out else 0.0,
                },
                "epochs_run": config.epochs,
            }
        )


class _StructureStubInfer:
    """Infer stub scoring checkpoints by the structure tag in their path."""

    def infer(self, weights_path, dataset):
        tag, epochs_raw = weights_path.split("@", 1)
        epochs = int(epochs_raw)
        if tag.endswith("|timeout"):
            n_correct = 2
        else:
            depths = tuple(int(d) for d in tag.split(",") if d)
            n_correct = _StructureStubTrain.correct[(depths, epochs)]
        result = MockInferBackend().infer(weights_path, dataset)
        labels = list(result.true_labels)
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
                "accuracy": n_correct / len(labels),
                "predictions": preds,
                "probabilities": probs,
            }
        )


def _run_live_comparison(tmp_path, monkeypatch, *, candidates, ranking, correct,
                         timeout_repeats=False, recheck_epochs=4, extra_args=()):
    import dlens.agents._architecture_search as arch_search
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_recovery_search_comparison as script

    _write_tiny_dataset(tmp_path, splits=("train_small", "val"))
    out_json = tmp_path / "live_dup.json"
    _StructureStubTrain.correct = correct
    _StructureStubTrain.timeout_repeats = timeout_repeats
    _StructureStubTrain.calls = {}

    class _StubGen:
        async def arun(self, prompt, **kwargs):
            return types.SimpleNamespace(
                output=arch_search.CandidateProposals(
                    candidates=list(candidates), reasoning="stub"
                )
            )

    class _StubJudge:
        async def arun(self, prompt, **kwargs):
            return types.SimpleNamespace(
                output=arch_search.JudgeVerdict(ranking=list(ranking), reasoning="stub")
            )

    monkeypatch.setattr(arch_search, "ArchitectureGenerator", lambda: _StubGen())
    monkeypatch.setattr(arch_search, "ArchitectureJudge", lambda: _StubJudge())
    monkeypatch.setattr(torch_backends, "TorchTrainBackend", _StructureStubTrain)
    monkeypatch.setattr(torch_backends, "TorchInferBackend", _StructureStubInfer)

    rc = script.main(
        [
            "--live-llm",
            "--data-root",
            str(tmp_path),
            "--n-candidates",
            str(len(candidates)),
            "--top-k",
            "2",
            "--candidate-epochs",
            "4",
            "--explore-k",
            "1",
            "--halving-rungs",
            "4",
            "--recheck-top-n",
            "2",
            "--recheck-epochs",
            str(recheck_epochs),
            "--out",
            str(out_json),
            *extra_args,
        ]
    )
    assert rc == 0
    return json.loads(out_json.read_text(encoding="utf-8"))


def _saved_val_correct(report, arm):
    details = report["winner_eval_details"]
    preds = details[f"{arm}_val_predictions"]
    labels = details["val_true_labels"]
    return sum(int(p == y) for p, y in zip(preds, labels, strict=True))


def _dup_candidates():
    # Two different structures proposed under one name, plus a third model.
    return [
        _live_spec("cnn_small", [2, 2]),
        _live_spec("cnn_small", [3, 2]),
        _live_spec("other", [2, 3]),
    ]


_DUP_CORRECT = {((2, 2), 4): 5, ((3, 2), 4): 4, ((2, 3), 4): 3}


@pytest.mark.parametrize("ranking", [[0, 1, 2], [1, 0, 2]])
def test_same_name_winner_checkpoint_saved_in_both_arms(
    tmp_path, monkeypatch, ranking
):
    # Cases A/B: winner trained first or second; each arm must save the
    # winner's own checkpoint (5/6), not the same-name runner-up's (4/6).
    report = _run_live_comparison(
        tmp_path,
        monkeypatch,
        candidates=_dup_candidates(),
        ranking=ranking,
        correct=_DUP_CORRECT,
    )
    assert report["config"]["n_candidates"] == 3
    for arm in ("baseline", "recovery"):
        assert report[arm]["winner"]["depths"] == [2, 2]
        assert _saved_val_correct(report, arm) == 5
    names = [c["name"] for c in report["baseline"]["proposed"]]
    assert len(set(names)) == 3


def test_recheck_picking_same_name_other_model_flips_winner(tmp_path, monkeypatch):
    # Case C: at 4 epochs [2,2] wins, at the 8-epoch recheck [3,2] wins.
    correct = {
        ((2, 2), 4): 5,
        ((3, 2), 4): 4,
        ((2, 3), 4): 3,
        ((2, 2), 8): 4,
        ((3, 2), 8): 6,
    }
    report = _run_live_comparison(
        tmp_path,
        monkeypatch,
        candidates=_dup_candidates(),
        ranking=[0, 1, 2],
        correct=correct,
        recheck_epochs=8,
    )
    comp = report["comparison"]
    assert report["baseline"]["winner"]["depths"] == [2, 2]
    assert report["recovery"]["winner"]["depths"] == [3, 2]
    assert comp["winner_changed"] is True
    assert comp["recovery_recheck_flipped_winner"] is True
    assert _saved_val_correct(report, "recovery") == 6


def test_timed_out_recheck_keeps_finished_winner_checkpoint(tmp_path, monkeypatch):
    # Case D: distinct names, recheck budget equals the last halving rung,
    # and both rechecks time out; the finished winner checkpoint (5/6)
    # must stay saved instead of the cut-off recheck checkpoint (2/6).
    candidates = [
        _live_spec("cand_a", [2, 2]),
        _live_spec("cand_b", [3, 2]),
        _live_spec("other", [2, 3]),
    ]
    report = _run_live_comparison(
        tmp_path,
        monkeypatch,
        candidates=candidates,
        ranking=[0, 1, 2],
        correct=_DUP_CORRECT,
        timeout_repeats=True,
        extra_args=("--time-cap-s", "60"),
    )
    assert report["recovery"]["winner"]["name"] == "cand_a"
    assert _saved_val_correct(report, "baseline") == 5
    assert _saved_val_correct(report, "recovery") == 5


@pytest.mark.parametrize("flag", ["--out", "--md-out"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_output_directory_rejected_before_work(tmp_path, monkeypatch, flag, overwrite):
    import dlens.agents._architecture_search as arch_search
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_recovery_search_comparison as script

    _write_tiny_dataset(tmp_path, splits=("train_small", "val"))
    target_dir = tmp_path / "existing_dir"
    target_dir.mkdir()
    other_out = tmp_path / "report.json"

    called = []
    monkeypatch.setattr(
        script,
        "_dir_filelist_sha256",
        lambda path: called.append(("hash", path)),
    )
    monkeypatch.setattr(
        arch_search,
        "ArchitectureGenerator",
        lambda: called.append("generator"),
    )
    monkeypatch.setattr(
        arch_search,
        "ArchitectureJudge",
        lambda: called.append("judge"),
    )
    monkeypatch.setattr(
        torch_backends,
        "TorchTrainBackend",
        lambda *args, **kwargs: called.append("train"),
    )

    argv = [
        "--live-llm",
        "--data-root",
        str(tmp_path),
        "--out",
        str(target_dir if flag == "--out" else other_out),
    ]
    if flag == "--md-out":
        argv.extend(["--md-out", str(target_dir)])
    if overwrite:
        argv.append("--overwrite")

    with pytest.raises(SystemExit) as exc_info:
        script.main(argv)

    assert exc_info.value.code == 2
    assert called == []


def test_equal_budget_baseline_requires_recheck_top_n(tmp_path, monkeypatch):
    import dlens.agents._architecture_search as arch_search
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_recovery_search_comparison as script

    _write_tiny_dataset(tmp_path, splits=("train_small", "val"))
    out_json = tmp_path / "report.json"

    called = []
    monkeypatch.setattr(
        script,
        "_dir_filelist_sha256",
        lambda path: called.append(("hash", path)),
    )
    monkeypatch.setattr(
        arch_search,
        "ArchitectureGenerator",
        lambda: called.append("generator"),
    )
    monkeypatch.setattr(
        arch_search,
        "ArchitectureJudge",
        lambda: called.append("judge"),
    )
    monkeypatch.setattr(
        torch_backends,
        "TorchTrainBackend",
        lambda *args, **kwargs: called.append("train"),
    )

    with pytest.raises(SystemExit) as exc_info:
        script.main(
            [
                "--live-llm",
                "--data-root",
                str(tmp_path),
                "--recheck-top-n",
                "0",
                "--equal-budget-baseline",
                "--out",
                str(out_json),
            ]
        )

    assert exc_info.value.code == 2
    assert called == []


def test_pool_validity_error_stops_before_hashing_and_llm(tmp_path, monkeypatch):
    import dlens.agents._architecture_search as arch_search
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_recovery_search_comparison as script

    _write_tiny_dataset(tmp_path, splits=("train_small", "val"))
    e4_path = tmp_path / "e4.json"
    e4_path.write_text(
        json.dumps(
            {
                "seed": 999,
                "train_dir": "train_small",
                "val_dir": "val",
                "n_train": 6,
                "n_val": 6,
                "epochs": 4,
                "results": [],
            }
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "report.json"

    called = []
    monkeypatch.setattr(
        script,
        "_dir_filelist_sha256",
        lambda path: called.append(("hash", path)),
    )
    monkeypatch.setattr(
        arch_search,
        "ArchitectureGenerator",
        lambda: called.append("generator"),
    )
    monkeypatch.setattr(
        arch_search,
        "ArchitectureJudge",
        lambda: called.append("judge"),
    )
    monkeypatch.setattr(
        torch_backends,
        "TorchTrainBackend",
        lambda *args, **kwargs: called.append("train"),
    )

    with pytest.raises(SystemExit) as exc_info:
        script.main(
            [
                "--live-llm",
                "--data-root",
                str(tmp_path),
                "--seed",
                "0",
                "--top-k",
                "1",
                "--candidate-epochs",
                "1",
                "--recheck-top-n",
                "0",
                "--e4-json",
                str(e4_path),
                "--out",
                str(out_json),
            ]
        )

    assert exc_info.value.code == 2
    assert called == []


def test_source_validation_error_stops_before_hashing(tmp_path, monkeypatch):
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_recovery_search_comparison as script

    _write_tiny_dataset(tmp_path, splits=("train_small", "val"))
    source_path = tmp_path / "source.json"
    source_path.write_text(
        json.dumps(
            {
                "proposed": [
                    {
                        "name": "resnet18",
                        "family": "resnet",
                        "input_shape": [8, 8],
                        "channels": 1,
                        "num_classes": 3,
                    }
                ],
                "dropped_unbuildable": [],
                "judge_ranking": [0],
            }
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "report.json"

    called = []
    monkeypatch.setattr(
        script,
        "_dir_filelist_sha256",
        lambda path: called.append(("hash", path)),
    )
    monkeypatch.setattr(
        torch_backends,
        "TorchTrainBackend",
        lambda *args, **kwargs: called.append("train"),
    )

    with pytest.raises(SystemExit) as exc_info:
        script.main(
            [
                "--source",
                str(source_path),
                "--data-root",
                str(tmp_path),
                "--n-candidates",
                "5",
                "--top-k",
                "1",
                "--candidate-epochs",
                "1",
                "--recheck-top-n",
                "0",
                "--out",
                str(out_json),
            ]
        )

    assert exc_info.value.code == 2
    assert called == []


@pytest.mark.parametrize(
    "fail_rank_pos",
    [None, 0, 5, 9, 7],
    ids=[
        "no_probe_failure",
        "first_ranked_fails",
        "middle_ranked_fails",
        "last_ranked_fails",
        "index_zero_fails",
    ],
)
def test_replay_judge_preserves_order_when_probe_fails(fail_rank_pos):
    import asyncio

    from dlens.agents._architecture_search import ArchitectureSearch
    from dlens.schemas._downstream import DatasetRef
    from scripts import run_recovery_search_comparison as script

    paper = json.loads((REPO / "docs" / "paper_run.json").read_text(encoding="utf-8"))
    specs, ranked = script._specs_from_source(paper["search"])
    names = [c.name for c in specs]
    fail_name = None if fail_rank_pos is None else specs[ranked[fail_rank_pos]].name

    class _FailingProbeTrain(MockTrainBackend):
        def train(self, dataset, architecture, config, **kwargs):
            if architecture.name == fail_name:
                raise RuntimeError("simulated probe failure")
            return super().train(dataset, architecture, config, **kwargs)

    search = ArchitectureSearch(
        generator=script._ReplayGenerator(specs),
        judge=script._ReplayJudge(ranked, names),
        train_backend=_FailingProbeTrain(),
        infer_backend=MockInferBackend(),
        num_candidates=len(specs),
        top_k=4,
        rounds=1,
        candidate_epochs=1,
        probe_cost=True,
    )
    ref = DatasetRef(
        root="mock", class_names=list(CLASSES), image_shape=(150, 150), num_samples=6
    )
    result = asyncio.run(
        search.search(task_description="test", train_ref=ref, val_ref=ref)
    )
    rr = result.round_records[0]

    surviving = [s.name for s in specs if s.name != fail_name]
    expected_order = [specs[i].name for i in ranked if specs[i].name != fail_name]
    actual_order = [surviving[i] for i in rr.judge_ranking]

    assert actual_order == expected_order
    assert rr.shortlist == expected_order[:4]
    if fail_name is None:
        assert rr.judge_ranking == ranked


def test_replay_judge_skips_out_of_range_indices():
    import asyncio

    from scripts import run_recovery_search_comparison as script

    judge = script._ReplayJudge([99, -1, 1, 0], ["cand_a", "cand_b"])
    prompt = "Candidates:\n[0] name=cand_a family=cnn\n[1] name=cand_b family=resnet\n"
    verdict = asyncio.run(judge.arun(prompt))
    assert verdict.output.ranking == [1, 0]


def test_replay_judge_handles_names_with_spaces():
    import asyncio

    from scripts import run_recovery_search_comparison as script

    judge = script._ReplayJudge([99, -1, 1, 0], ["wide cnn", "deep resnet"])
    prompt = (
        "Candidates:\n"
        "[0] name=wide cnn family=cnn depths=[2, 2] widths=[16, 32] params=0.1M\n"
        "[1] name=deep resnet family=resnet depths=[2, 2] widths=[32, 64] params=0.5M\n"
    )
    verdict = asyncio.run(judge.arun(prompt))
    assert verdict.output.ranking == [1, 0]


@pytest.mark.parametrize("mode", ["source", "live"])
def test_main_passes_candidate_names_to_replay_judge(mode, tmp_path, monkeypatch):
    from dlens.agents import _architecture_search as arch_mod
    from scripts import run_recovery_search_comparison as script

    paper = json.loads((REPO / "docs" / "paper_run.json").read_text(encoding="utf-8"))
    source_path = tmp_path / "source.json"
    source_path.write_text(json.dumps(paper), encoding="utf-8")
    specs, ranked = script._specs_from_source(paper["search"])
    expected_names = [c.name for c in specs]

    train_dir = tmp_path / "train_small"
    val_dir = tmp_path / "val"
    for d in (train_dir, val_dir):
        d.mkdir()
        for cls in CLASSES:
            np.save(d / f"{cls}_0000.npy", np.zeros((150, 150), dtype=np.float32))

    recorded: list[tuple[list[int], list[str] | None]] = []

    class _StopAfterJudge(Exception):
        pass

    class _SpyReplayJudge:
        def __init__(self, ranking, candidate_names=None):
            recorded.append(
                (list(ranking), list(candidate_names) if candidate_names is not None else None)
            )
            raise _StopAfterJudge()

    class _FakeGen:
        async def arun(self, _prompt):
            return types.SimpleNamespace(output=types.SimpleNamespace(candidates=specs))

    class _FakeJudge:
        async def arun(self, _prompt):
            return types.SimpleNamespace(output=types.SimpleNamespace(ranking=ranked))

    monkeypatch.setattr(script, "_ReplayJudge", _SpyReplayJudge)
    monkeypatch.setattr(arch_mod, "ArchitectureGenerator", _FakeGen)
    monkeypatch.setattr(arch_mod, "ArchitectureJudge", _FakeJudge)

    argv = [
        "--data-root",
        str(tmp_path),
        "--train-dir",
        "train_small",
        "--val-dir",
        "val",
        "--top-k",
        "4",
        "--candidate-epochs",
        "1",
        "--recheck-top-n",
        "0",
        "--out",
        str(tmp_path / "out.json"),
    ]
    if mode == "source":
        argv = ["--source", str(source_path), *argv]
    else:
        argv = ["--live-llm", *argv]

    with pytest.raises(_StopAfterJudge):
        script.main(argv)

    assert recorded == [(ranked, expected_names)]
