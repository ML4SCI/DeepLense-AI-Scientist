"""Artifact-shape checks for the multi-seed experiment runner."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from dlens.schemas._model_design import ArchFamily, ArchitectureSpec


def test_experiment_b_metrics_include_round_records(tmp_path, monkeypatch):
    from scripts import run_multi_seed as script

    architecture = ArchitectureSpec(
        name="candidate",
        family=ArchFamily.CNN,
        input_shape=(150, 150),
        num_classes=3,
        depths=[1, 1],
        widths=[8, 16],
    )
    round_records = [{"round_index": 1}, {"round_index": 2}]

    class SearchResult:
        proposed = [architecture]
        winner = architecture
        winner_eval = SimpleNamespace(params_m=0.001, val_accuracy=0.5)

        def model_dump(self, mode):
            return {
                "proposed": [architecture.model_dump(mode=mode)],
                "dropped_unbuildable": [],
                "judge_ranking": [0],
                "judge_reasoning": "scripted",
                "rounds": [[{"name": "candidate", "val_accuracy": 0.5}], []],
                "round_records": round_records,
            }

    class Search:
        def __init__(self, **kwargs):
            pass

        async def search(self, **kwargs):
            return SearchResult()

    async def tune_and_test(**kwargs):
        return {"tuning": "stubbed"}

    monkeypatch.setattr(script, "ArchitectureGenerator", lambda **kwargs: None)
    monkeypatch.setattr(script, "ArchitectureJudge", lambda **kwargs: None)
    monkeypatch.setattr(script, "ArchitectureSearch", Search)
    monkeypatch.setattr(script, "TorchTrainBackend", lambda **kwargs: None)
    monkeypatch.setattr(script, "TorchInferBackend", lambda **kwargs: None)
    monkeypatch.setattr(script, "tune_and_test", tune_and_test)
    monkeypatch.setattr(script, "collect_checkpoints", lambda *args: [])
    monkeypatch.setattr(script, "environment_info", lambda llm_id: {})

    args = SimpleNamespace(
        pipeline_runs=1,
        seeds=[0],
        num_candidates=1,
        top_k=1,
        rounds=2,
        refine_variants=1,
        candidate_epochs=1,
        tune_epochs=1,
        tune_iterations=1,
        test_root=str(tmp_path),
    )
    data_ref = SimpleNamespace(image_shape=(150, 150), num_samples=6)
    asyncio.run(script.experiment_b(
        args, ["no_sub", "cdm", "axion"], data_ref, data_ref, None, "stub", str(tmp_path)
    ))

    metrics_path = tmp_path / "experiment_b" / "expB_run0_seed0" / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    assert metrics["round_records"] == round_records
