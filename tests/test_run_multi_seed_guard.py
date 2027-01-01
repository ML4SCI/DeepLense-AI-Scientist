"""Campaign-scoped held-out test guard for scripts/run_multi_seed.py."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    ("cuda_available", "mps_available", "expected_device"),
    [
        (True, False, "cuda"),
        (True, True, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
def test_environment_info_reports_selected_torch_device(
    monkeypatch, cuda_available, mps_available, expected_device
):
    from scripts import run_multi_seed as script

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(
        torch.backends.mps,
        "is_available",
        lambda: mps_available,
    )

    environment = script.environment_info("test-model")

    assert environment["device"] == expected_device


@pytest.mark.parametrize("in_other_repo", [True, False], ids=["other-repo", "no-repo"])
def test_environment_info_commit_is_the_dlens_commit_from_any_folder(
    monkeypatch, tmp_path, in_other_repo
):
    """The saved commit is DLens's, not that of the folder the script starts in (#964)."""
    from scripts import run_multi_seed as script

    def git(folder, *args):
        return subprocess.run(["git", "-C", str(folder), *args], capture_output=True,
                              text=True, check=True).stdout.strip()

    if in_other_repo:
        git(tmp_path, "init", "-q")
        git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "-c",
            "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", "x")
    monkeypatch.chdir(tmp_path)

    commit = script.environment_info("test-model")["git_commit"]
    assert commit == git(Path(__file__).parent, "rev-parse", "HEAD")


def test_environment_info_commit_is_unknown_when_git_fails(monkeypatch, tmp_path):
    from scripts import run_multi_seed as script

    monkeypatch.setenv("GIT_DIR", str(tmp_path / "missing"))

    assert script.environment_info("test-model")["git_commit"] == "unknown"


def _install_fake_backends(monkeypatch, script):
    class FakeTrainBackend:
        def __init__(self, output_root, seed):
            self.output_root = output_root
            self.seed = seed
            self.calls = 0

        def train(self, train_ref, architecture, training_config):
            self.calls += 1
            run_dir = Path(self.output_root) / f"iteration-{self.calls}"
            run_dir.mkdir(parents=True, exist_ok=True)
            weights_path = run_dir / "model.pt"
            weights_path.write_bytes(b"fake checkpoint")
            return SimpleNamespace(
                weights_path=str(weights_path),
                metrics={"train_accuracy": 0.9},
            )

    class FakeInferBackend:
        def infer(self, weights_path, dataset_ref):
            return SimpleNamespace(
                accuracy=0.8,
                predictions=[0],
                probabilities=[[0.8, 0.2]],
                true_labels=[0],
            )

    class FakeExperimentLoop:
        def __init__(self, strategy, train_backend, infer_backend):
            self.train_backend = train_backend
            self.infer_backend = infer_backend

        async def run(
            self, *, train_ref, val_ref, architecture, training_config, **kwargs
        ):
            trained = self.train_backend.train(
                train_ref, architecture, training_config
            )
            inferred = self.infer_backend.infer(trained.weights_path, val_ref)
            run = SimpleNamespace(
                iteration=0,
                train_result=trained,
                infer_result=inferred,
                analysis_result=SimpleNamespace(
                    accuracy=inferred.accuracy,
                    macro_auc=0.7,
                    confusion_matrix=[[1]],
                ),
                architecture=architecture,
                planner_decision=None,
            )
            return SimpleNamespace(runs=[run])

    monkeypatch.setattr(
        script,
        "dataset_ref",
        lambda root, classes: SimpleNamespace(
            image_shape=(8, 8), num_samples=4
        ),
    )
    monkeypatch.setattr(
        script, "build_llm", lambda: SimpleNamespace(model_name="test-model")
    )
    monkeypatch.setattr(script, "_llm_model_id", lambda: "test-model")
    monkeypatch.setattr(script, "TorchTrainBackend", FakeTrainBackend)
    monkeypatch.setattr(script, "TorchInferBackend", FakeInferBackend)
    monkeypatch.setattr(script, "ExperimentLoop", FakeExperimentLoop)
    monkeypatch.setattr(script, "ExperimentPlanner", lambda **kwargs: object())
    monkeypatch.setattr(script, "ReActPlannerStrategy", lambda planner: object())
    monkeypatch.setattr(
        script,
        "compute_analysis",
        lambda infer_result, classes: SimpleNamespace(
            macro_auc=0.7,
            per_class={},
            confusion_matrix=[[1]],
        ),
    )
    monkeypatch.setattr(script, "trajectory_json", lambda state: [])
    monkeypatch.setattr(script, "stop_reason_of", lambda state: None)


@pytest.fixture
def held_out(tmp_path_factory):
    return tmp_path_factory.mktemp("held-out")


def _run_campaign(monkeypatch, script, seed, artifact_root, held_out, *, include_b=False):
    argv = [
        "run_multi_seed.py",
        "--data-root",
        "unused",
        "--test-root",
        str(held_out),
        "--artifact-root",
        str(artifact_root),
        "--seeds",
        str(seed),
    ]
    if not include_b:
        argv.append("--skip-b")
    else:
        argv.extend(["--pipeline-runs", "1"])
    monkeypatch.setattr(sys, "argv", argv)
    return asyncio.run(script.main())


@pytest.mark.parametrize(
    "seeds,expected_distinct,expect_note",
    [([7], 1, True), ([7, 8, 9], 3, False)],
    ids=["repeated-pipeline-seed", "distinct-pipeline-seeds"],
)
def test_main_labels_experiment_b_pipeline_run_unit(
    monkeypatch, tmp_path, capsys, seeds, expected_distinct, expect_note
):
    from scripts import run_multi_seed as script

    _install_fake_backends(monkeypatch, script)

    async def fake_experiment_b(args, classes, train_ref, val_ref, llm, llm_id, art_root):
        return [
            {"run_id": f"expB_run{index}_seed{seeds[index % len(seeds)]}",
             "architecture": "cnn", "best_architecture": "cnn",
             "architecture_changed": False, "winner_params_m": 1.0,
             "seed": seeds[index % len(seeds)], "iterations": 1, "best_iteration": 0,
             "val_accuracy": 0.8, "val_macro_auc": 0.9, "gap": 0.1,
             "stop_reason": "complete", "search_seconds": 1.0, "tuning_seconds": 1.0,
             "test": {"test_accuracy": 0.8, "test_macro_auc": 0.9}}
            for index in range(3)
        ]

    monkeypatch.setattr(script, "experiment_b", fake_experiment_b)
    (tmp_path / "test").mkdir()
    artifacts = tmp_path / "experiment-b"
    monkeypatch.setattr(sys, "argv", [
        "run_multi_seed.py", "--data-root", str(tmp_path), "--test-root", str(tmp_path / "test"),
        "--artifact-root", str(artifacts), "--seeds", ",".join(map(str, seeds)),
        "--pipeline-runs", "3", "--skip-a",
    ])
    assert asyncio.run(script.main()) == 0

    output = capsys.readouterr().out
    assert ("repeats training seeds" in output) is expect_note
    summary = json.loads((artifacts / "seed_summary.json").read_text())
    metric = summary["experiment_b"]["test_accuracy"]
    assert metric["unit"] == "pipeline_run"
    assert metric["n_runs"] == 3
    assert metric["n_distinct_seeds"] == expected_distinct


@pytest.mark.parametrize("second_seed", [7, 8], ids=["same-seed", "different-seed"])
def test_main_uses_fresh_guard_for_each_campaign(
    monkeypatch, tmp_path, held_out, second_seed
):
    from scripts import run_multi_seed as script

    _install_fake_backends(monkeypatch, script)
    campaign_guard = script.TestSetGuard()
    monkeypatch.setattr(script, "GUARD", campaign_guard)
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"

    assert _run_campaign(monkeypatch, script, 7, first_root, held_out) == 0
    first_manifest = json.loads((first_root / "manifest.json").read_text())
    assert len(first_manifest["experiment_a"]) == 2
    assert first_manifest["test_evaluations"] == 2

    assert _run_campaign(monkeypatch, script, second_seed, second_root, held_out) == 0
    second_manifest = json.loads((second_root / "manifest.json").read_text())
    assert len(second_manifest["experiment_a"]) == 2
    assert second_manifest["test_evaluations"] == 2
    assert script.GUARD is campaign_guard


def test_split_campaign_preserves_existing_files(monkeypatch, tmp_path, held_out, capsys):
    from scripts import run_multi_seed as script

    _install_fake_backends(monkeypatch, script)
    root = tmp_path / "campaign"
    root.mkdir()
    assert _run_campaign(monkeypatch, script, 7, root, held_out) == 0

    def snapshot():
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    async def unexpected_b(*args, **kwargs):
        pytest.fail("Experiment B started in an existing campaign")

    monkeypatch.setattr(script, "experiment_b", unexpected_b)
    before = snapshot()
    assert json.loads(before[Path("manifest.json")])["experiment_a"]
    monkeypatch.setattr(sys, "argv", [
        "run_multi_seed.py", "--data-root", "unused", "--test-root", str(held_out),
        "--artifact-root", str(root), "--seeds", "7", "--skip-a",
    ])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())
    assert exc.value.code == 2
    err = capsys.readouterr().err.split("error:")[-1]
    assert "--artifact-root" in err and "--tag" in err
    assert snapshot() == before


@pytest.mark.parametrize(
    "marker", ["manifest.json", "seed_summary.json", "experiment_a", "experiment_b"]
)
def test_campaign_marker_checked_inside_tag(monkeypatch, tmp_path, held_out, marker):
    from scripts import run_multi_seed as script

    _install_fake_backends(monkeypatch, script)
    used = tmp_path / "used"
    used.mkdir()
    if marker.endswith(".json"):
        (used / marker).write_text("{}")
    else:
        (used / marker).mkdir()
    argv = [
        "run_multi_seed.py", "--data-root", "unused", "--test-root", str(held_out),
        "--artifact-root", str(tmp_path), "--seeds", "7", "--skip-b", "--tag",
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "used"])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())
    assert exc.value.code == 2
    assert list(used.iterdir()) == [used / marker]

    # Only the resolved tag directory determines whether this campaign is new.
    (tmp_path / "manifest.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", [*argv, "fresh"])
    assert asyncio.run(script.main()) == 0
    assert (tmp_path / "fresh" / "manifest.json").is_file()
    assert (tmp_path / "manifest.json").read_text() == "{}"


@pytest.mark.parametrize("backend", ["_train_runs", "_search_runs"])
@pytest.mark.parametrize("with_neighbor", [False, True], ids=["alone", "with-neighbor"])
def test_collect_checkpoints_treats_brackets_literally(tmp_path, backend, with_neighbor):
    from scripts.run_multi_seed import collect_checkpoints

    run_dir = tmp_path / "trial[1]"
    root = run_dir / backend
    for run_id in ("run-b", "run-a"):
        (root / run_id).mkdir(parents=True)
        (root / run_id / "model.pt").write_bytes(run_id.encode())
        if with_neighbor:
            neighbor = tmp_path / "trial1" / backend / run_id
            neighbor.mkdir(parents=True)
            (neighbor / "model.pt").write_bytes(b"wrong checkpoint")

    rows = collect_checkpoints(str(run_dir), str(root))

    assert [row["run_id"] for row in rows] == ["run-a", "run-b"]
    assert [(run_dir / row["file"]).read_bytes() for row in rows] == [b"run-a", b"run-b"]


@pytest.mark.parametrize(
    "name", ["README.md", "experiment_a_full.json", "experiment_b_full.json"]
)
def test_standalone_output_stops_campaign(monkeypatch, tmp_path, held_out, capsys, name):
    from scripts import run_multi_seed as script

    _install_fake_backends(monkeypatch, script)
    saved = tmp_path / name
    original = b'[{"previous": true}]\n'
    saved.write_bytes(original)

    with pytest.raises(SystemExit) as exc:
        _run_campaign(monkeypatch, script, 7, tmp_path, held_out)

    assert exc.value.code == 2
    error = capsys.readouterr().err.split("error:")[-1]
    assert name in error
    assert "--artifact-root" in error and "--tag" in error
    assert list(tmp_path.iterdir()) == [saved]
    assert saved.read_bytes() == original


def test_campaign_preserves_unrelated_file(monkeypatch, tmp_path, held_out):
    from scripts import run_multi_seed as script

    _install_fake_backends(monkeypatch, script)
    notes = tmp_path / "notes.txt"
    notes.write_bytes(b"keep me")

    assert _run_campaign(monkeypatch, script, 7, tmp_path, held_out) == 0
    assert (tmp_path / "manifest.json").is_file()
    assert notes.read_bytes() == b"keep me"


def test_experiments_share_guard_within_campaign(monkeypatch, tmp_path, held_out):
    from scripts import run_multi_seed as script

    _install_fake_backends(monkeypatch, script)
    campaign_guard = script.TestSetGuard()
    monkeypatch.setattr(script, "GUARD", campaign_guard)
    observed_guards = []
    evaluate_on_test = script.evaluate_on_test

    def record_guard(*args, **kwargs):
        observed_guards.append(script.GUARD)
        return evaluate_on_test(*args, **kwargs)

    class FakeArchitectureSearch:
        def __init__(self, **kwargs):
            pass

        async def search(self, **kwargs):
            winner = script.spec_of(
                script.CNN_MEDIUM_S4, kwargs["train_ref"].image_shape, 3
            )
            return SimpleNamespace(
                winner=winner,
                winner_eval=SimpleNamespace(params_m=0.1, val_accuracy=0.8),
                proposed=[winner],
                model_dump=lambda mode="json": {},
            )

    monkeypatch.setattr(script, "evaluate_on_test", record_guard)
    monkeypatch.setattr(script, "ArchitectureGenerator", lambda **kwargs: None)
    monkeypatch.setattr(script, "ArchitectureJudge", lambda **kwargs: None)
    monkeypatch.setattr(script, "ArchitectureSearch", FakeArchitectureSearch)

    artifact_root = tmp_path / "both-experiments"
    assert _run_campaign(
        monkeypatch, script, 7, artifact_root, held_out, include_b=True
    ) == 0

    manifest = json.loads((artifact_root / "manifest.json").read_text())
    assert manifest["test_evaluations"] == 3
    assert len(observed_guards) == 3
    assert all(guard is campaign_guard for guard in observed_guards)

    with pytest.raises(SystemExit) as exc:
        _run_campaign(monkeypatch, script, 7, artifact_root, held_out, include_b=True)
    assert exc.value.code == 2
    assert len(observed_guards) == 3


def test_failed_campaign_does_not_contaminate_next_invocation(
    monkeypatch, tmp_path, held_out
):
    from scripts import run_multi_seed as script

    _install_fake_backends(monkeypatch, script)
    campaign_guard = script.TestSetGuard()
    monkeypatch.setattr(script, "GUARD", campaign_guard)
    original_experiment_b = script.experiment_b

    async def fail_after_experiment_a(*args, **kwargs):
        raise RuntimeError("simulated Experiment B failure")

    monkeypatch.setattr(script, "experiment_b", fail_after_experiment_a)
    with pytest.raises(RuntimeError, match="simulated Experiment B failure"):
        _run_campaign(
            monkeypatch, script, 7, tmp_path / "failed", held_out, include_b=True
        )
    assert campaign_guard.evaluations == 2

    monkeypatch.setattr(script, "experiment_b", original_experiment_b)
    assert _run_campaign(monkeypatch, script, 7, tmp_path / "retry", held_out) == 0
    manifest = json.loads((tmp_path / "retry" / "manifest.json").read_text())
    assert manifest["test_evaluations"] == 2


def test_duplicate_test_evaluation_is_rejected_within_campaign(
    monkeypatch,
):
    from scripts import run_multi_seed as script

    guard = script.TestSetGuard()
    monkeypatch.setattr(script, "GUARD", guard)
    monkeypatch.setattr(
        script,
        "dataset_ref",
        lambda root, classes: SimpleNamespace(num_samples=1),
    )
    monkeypatch.setattr(
        script,
        "TorchInferBackend",
        lambda: SimpleNamespace(
            infer=lambda weights_path, test_ref: SimpleNamespace(
                accuracy=0.8,
                predictions=[0],
                probabilities=[[0.8, 0.2]],
                true_labels=[0],
            )
        ),
    )
    monkeypatch.setattr(
        script,
        "compute_analysis",
        lambda infer_result, classes: SimpleNamespace(
            macro_auc=0.7,
            per_class={},
            confusion_matrix=[[1]],
        ),
    )

    with pytest.raises(AssertionError, match="selection/tuning not complete"):
        script.evaluate_on_test("run-1", "weights.pt", "test", ["a", "b"])

    guard.unlock("run-1")
    script.evaluate_on_test("run-1", "weights.pt", "test", ["a", "b"])
    with pytest.raises(AssertionError, match="already evaluated once"):
        script.evaluate_on_test("run-1", "weights.pt", "test", ["a", "b"])
