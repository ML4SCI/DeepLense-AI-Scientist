# tests/test_planner_diagnostics_cli.py
"""Offline CLI tests for --planner-diagnostics in E1 v2 and experiment loop scripts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dlens.agents._experiment_loop import ExperimentLoop, compact_state
from dlens.agents._experiment_planner import ExperimentPlanner, ReActPlannerStrategy
from dlens.prompts._planner import (
    DIAGNOSTIC_PLANNER_INSTRUCTIONS,
    PLANNER_SYSTEM_PROMPT,
)
from dlens.schemas._dataset_plan import (
    DatasetClassSpec,
    DatasetManifest,
    DatasetPlan,
    DatasetPlanStatus,
    SubstructureType,
)
from dlens.schemas._downstream import DatasetRef, InferResult, TrainResult
from dlens.schemas._experiment import ExperimentState
from dlens.schemas._simulation import SimModelConfig
from dlens.tools._dataset_integrity import DATASET_SHA256_RULE, canonical_dataset_sha256
from dlens.tools._dataset_plan import execute_dataset_plan
from dlens.tools._sim_backends import MockBackend
from scripts import run_experiment_loop, run_planner_reliability_v2


def _capture_system_and_user(messages: list[ModelMessage]) -> tuple[str, str]:
    sys_parts: list[str] = []
    user_raw: str | None = None
    for msg in messages:
        for part in msg.parts:
            content = getattr(part, "content", None)
            if not isinstance(content, str):
                continue
            kind = getattr(part, "part_kind", "")
            if kind == "system-prompt":
                sys_parts.append(content)
            elif kind == "user-prompt":
                user_raw = content
    assert user_raw is not None
    return "\n".join(sys_parts), user_raw


@pytest.mark.parametrize("enable_diag", [False, True])
def test_e1_v2_cli_flag_default_path_metadata_and_planner_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enable_diag: bool,
):
    captured_prompts: list[tuple[str, str]] = []
    created_planners: list[ExperimentPlanner] = []

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured_prompts.append(_capture_system_and_user(messages))
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {"action": "train", "rationale": "stub", "updated_params": {"dropout": 0.1}},
                )
            ]
        )

    class _FakePlanner(ExperimentPlanner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_planners.append(self)

    baseline_default = tmp_path / "e1_planner_v2.json"
    diag_default = tmp_path / "e1_planner_v2_diagnostics.json"
    monkeypatch.setattr(run_planner_reliability_v2, "DEFAULT_OUT", baseline_default)
    monkeypatch.setattr(run_planner_reliability_v2, "DEFAULT_DIAGNOSTICS_OUT", diag_default)
    monkeypatch.setattr(
        "dlens.agents._models.OpenAIModel",
        lambda model_name="gpt-5.2": FunctionModel(fake_llm),
    )
    monkeypatch.setattr("dlens.agents._experiment_planner.ExperimentPlanner", _FakePlanner)

    argv = [
        "run_planner_reliability_v2.py",
        "--trials",
        "1",
        "--states",
        "overfit",
        "--model",
        "stub-model",
    ]
    if enable_diag:
        argv.append("--planner-diagnostics")
    monkeypatch.setattr(sys, "argv", argv)

    rc = asyncio.run(run_planner_reliability_v2.main())
    assert rc == 0

    assert len(created_planners) == 1
    assert created_planners[0].include_diagnostics is enable_diag

    expected_out = diag_default if enable_diag else baseline_default
    assert expected_out.exists()
    assert not (baseline_default if enable_diag else diag_default).exists()

    written = json.loads(expected_out.read_text(encoding="utf-8"))
    assert written["harness_version"] == "e1_v2"
    assert written["include_diagnostics"] is enable_diag
    assert list(written.keys())[1] == "include_diagnostics"

    assert len(captured_prompts) == 1
    sys_prompt, user_raw = captured_prompts[0]
    overfit_state = ExperimentState.model_validate(
        run_planner_reliability_v2.build_states()["overfit"]["state"]
    )
    if enable_diag:
        assert DIAGNOSTIC_PLANNER_INSTRUCTIONS in sys_prompt
        parsed = json.loads(user_raw)
        assert "diagnostic_summary" in parsed
        assert parsed["diagnostic_summary"]["loop_context"]["available"] is False
    else:
        assert sys_prompt == created_planners[0]._build_system_prompt(PLANNER_SYSTEM_PROMPT)
        assert DIAGNOSTIC_PLANNER_INSTRUCTIONS not in sys_prompt
        assert user_raw == json.dumps(compact_state(overfit_state))
        assert "diagnostic_summary" not in user_raw


def test_e1_v2_explicit_out_overrides_default_and_protects_published_e1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    custom_out = tmp_path / "custom_e1_v2_diag.json"
    monkeypatch.setattr(
        "dlens.agents._models.OpenAIModel",
        lambda model_name="gpt-5.2": FunctionModel(
            lambda m, info: ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name,
                        {"action": "report", "rationale": "stub", "updated_params": {}},
                    )
                ]
            )
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_planner_reliability_v2.py",
            "--out",
            str(custom_out),
            "--trials",
            "1",
            "--states",
            "overfit",
            "--planner-diagnostics",
        ],
    )
    assert asyncio.run(run_planner_reliability_v2.main()) == 0
    assert custom_out.exists()
    assert json.loads(custom_out.read_text(encoding="utf-8"))["include_diagnostics"] is True

    # Published E1 artifact refusal remains intact with --planner-diagnostics.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_planner_reliability_v2.py",
            "--out",
            str(run_planner_reliability_v2.PUBLISHED_E1_ARTIFACT),
            "--planner-diagnostics",
        ],
    )
    with pytest.raises(ValueError, match="published E1 artifact"):
        asyncio.run(run_planner_reliability_v2.main())


class _FakeTorchTrainBackend:
    def __init__(self, output_root: str) -> None:
        self.output_root = output_root
        self.calls = 0

    name = "fake-train"

    def train(self, dataset, architecture, config) -> TrainResult:
        self.calls += 1
        # Iteration 0 overfits (gap > 0.06); Iteration 1 closes gap cleanly.
        t_acc = 0.92 if self.calls == 1 else 0.84
        return TrainResult(
            run_id=f"run-{self.calls}",
            weights_path="/tmp/fake.pt",
            backend=self.name,
            num_classes=dataset.num_classes,
            metrics={"train_accuracy": t_acc, "final_loss": 0.25},
            epochs_run=config.epochs,
        )


class _FakeTorchInferBackend:
    def __init__(self) -> None:
        self.calls = 0

    name = "fake-infer"

    def infer(self, weights_path: str, dataset) -> InferResult:
        self.calls += 1
        val_acc = 0.70 if self.calls == 1 else 0.82
        n = 100
        ok = int(round(val_acc * n))
        return InferResult(
            run_id=f"inf-{self.calls}",
            num_samples=n,
            num_classes=dataset.num_classes,
            predictions=[0] * ok + [1] * (n - ok),
            true_labels=[0] * n,
            accuracy=val_acc,
            backend=self.name,
        )


@pytest.mark.parametrize("enable_diag", [False, True])
@pytest.mark.parametrize("enable_manifest", [False, True])
def test_run_experiment_loop_cli_flag_strategy_and_trajectory_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enable_diag: bool,
    enable_manifest: bool,
):
    captured_prompts: list[tuple[str, str]] = []
    created_planners: list[ExperimentPlanner] = []
    created_strategies: list[ReActPlannerStrategy] = []

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured_prompts.append(_capture_system_and_user(messages))
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {"action": "train", "rationale": "add dropout", "updated_params": {"dropout": 0.2}},
                )
            ]
        )

    class _TrackedPlanner(ExperimentPlanner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_planners.append(self)

    class _TrackedStrategy(ReActPlannerStrategy):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_strategies.append(self)

    data_root = tmp_path / "data"
    data_root.mkdir()
    out_json = tmp_path / "traj.json"
    ds_ref = DatasetRef(
        root=str(data_root / "train_small"),
        class_names=["no_sub", "cdm", "axion"],
        image_shape=(64, 64),
        num_samples=100,
    )

    hashed: list[tuple[str, list[str]]] = []

    def fake_hashes(root: str, class_names: list[str]) -> dict[str, str]:
        hashed.append((root, list(class_names)))
        # Both splits share one stand-in folder here, so differ by call.
        return {"no_sub_0.npy": hashlib.sha256(str(len(hashed)).encode()).hexdigest()}

    monkeypatch.setattr(run_experiment_loop, "_ref", lambda path, classes: ds_ref)
    monkeypatch.setattr(run_experiment_loop, "loader_file_sha256s", fake_hashes)
    monkeypatch.setattr(
        run_experiment_loop,
        "OpenAIModel",
        lambda model_name="gpt-5.2": FunctionModel(fake_llm),
    )
    monkeypatch.setattr(run_experiment_loop, "ExperimentPlanner", _TrackedPlanner)
    monkeypatch.setattr(run_experiment_loop, "ReActPlannerStrategy", _TrackedStrategy)
    monkeypatch.setattr(run_experiment_loop, "TorchTrainBackend", _FakeTorchTrainBackend)
    monkeypatch.setattr(run_experiment_loop, "TorchInferBackend", _FakeTorchInferBackend)

    argv = [
        "run_experiment_loop.py",
        "--data-root",
        str(data_root),
        "--out-json",
        str(out_json),
        "--max-iterations",
        "3",
        "--epochs",
        "2",
    ]
    if enable_diag:
        argv.append("--planner-diagnostics")
    if enable_manifest:
        argv.append("--write-run-manifest")
    monkeypatch.setattr(sys, "argv", argv)

    rc = asyncio.run(run_experiment_loop.main())
    assert rc == 0

    assert len(created_planners) == 1
    assert len(created_strategies) == 1
    assert created_planners[0].include_diagnostics is enable_diag
    assert created_strategies[0].include_diagnostics is enable_diag

    # Iteration 0 triggers planner; iteration 1 closes gap and triggers [loop guard].
    assert len(captured_prompts) == 1
    sys_prompt, user_raw = captured_prompts[0]
    if enable_diag:
        assert DIAGNOSTIC_PLANNER_INSTRUCTIONS in sys_prompt
        parsed = json.loads(user_raw)
        assert "diagnostic_summary" in parsed
        assert parsed["diagnostic_summary"]["loop_context"]["available"] is True
        assert parsed["diagnostic_summary"]["loop_context"]["gap_threshold"] == pytest.approx(0.06)
    else:
        assert sys_prompt == created_planners[0]._build_system_prompt(PLANNER_SYSTEM_PROMPT)
        assert DIAGNOSTIC_PLANNER_INSTRUCTIONS not in sys_prompt
        assert "diagnostic_summary" not in user_raw
        assert "loop_context" not in user_raw

    traj = json.loads(out_json.read_text(encoding="utf-8"))
    assert traj["include_diagnostics"] is enable_diag
    assert len(traj["runs"]) == 2
    assert "[loop guard]" in traj["runs"][1]["planner_decision"]["rationale"]
    for run in traj["runs"]:
        assert "include_diagnostics" not in run

    manifest_path = tmp_path / "traj.run_manifest.json"
    assert manifest_path.exists() is enable_manifest
    # Without --write-run-manifest no dataset file is read for a digest (#867).
    assert len(hashed) == (2 if enable_manifest else 0)

    if enable_manifest:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        trajectory_record = next(
            record for record in manifest["stage_records"]
            if record["stage"] == "trajectory"
        )
        assert Path(trajectory_record["path"]) == Path("traj.json")
        assert trajectory_record["sha256"] == hashlib.sha256(
            out_json.read_bytes()
        ).hexdigest()


@pytest.mark.parametrize("enable_shadow", [False, True])
def test_run_experiment_loop_shadow_planner_flag_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enable_shadow: bool,
):
    llm_calls = 0
    forwarded_shadow_flags: list[bool] = []
    real_run = ExperimentLoop.run

    async def _spied_run(self, *args, **kwargs):
        forwarded_shadow_flags.append(kwargs.get("shadow_planner"))
        return await real_run(self, *args, **kwargs)

    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal llm_calls
        llm_calls += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {"action": "train", "rationale": "add dropout", "updated_params": {"dropout": 0.2}},
                )
            ]
        )

    data_root = tmp_path / "data"
    data_root.mkdir()
    out_json = tmp_path / "traj.json"
    ds_ref = DatasetRef(
        root=str(data_root / "train_small"),
        class_names=["no_sub", "cdm", "axion"],
        image_shape=(64, 64),
        num_samples=100,
    )

    monkeypatch.setattr(ExperimentLoop, "run", _spied_run)
    monkeypatch.setattr(run_experiment_loop, "_ref", lambda path, classes: ds_ref)
    monkeypatch.setattr(
        run_experiment_loop,
        "OpenAIModel",
        lambda model_name="gpt-5.2": FunctionModel(fake_llm),
    )
    monkeypatch.setattr(run_experiment_loop, "TorchTrainBackend", _FakeTorchTrainBackend)
    monkeypatch.setattr(run_experiment_loop, "TorchInferBackend", _FakeTorchInferBackend)

    argv = [
        "run_experiment_loop.py",
        "--data-root",
        str(data_root),
        "--out-json",
        str(out_json),
        "--max-iterations",
        "3",
        "--epochs",
        "2",
    ]
    if enable_shadow:
        argv.append("--shadow-planner")
    monkeypatch.setattr(sys, "argv", argv)

    rc = asyncio.run(run_experiment_loop.main())
    assert rc == 0
    assert forwarded_shadow_flags == [enable_shadow]

    traj = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(traj["runs"]) == 2
    assert traj["runs"][1]["planner_decision"]["action"] == "report"
    assert traj["runs"][1]["planner_decision"]["source"] == "loop_guard"
    for key in ("shadow_planner_decision", "shadow_guard_kind", "shadow_planner_error"):
        assert key not in traj["runs"][0]

    if enable_shadow:
        assert llm_calls == 2
        assert traj["runs"][1]["shadow_guard_kind"] == "gap_closed"
        assert traj["runs"][1]["shadow_planner_decision"]["action"] == "train"
        assert traj["runs"][1]["shadow_planner_decision"]["source"] == "planner"
        assert "shadow_planner_error" not in traj["runs"][1]
    else:
        assert llm_calls == 1
        for key in ("shadow_planner_decision", "shadow_guard_kind", "shadow_planner_error"):
            assert key not in traj["runs"][1]


def test_run_experiment_loop_shadow_planner_help_text(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    monkeypatch.setattr(sys, "argv", ["run_experiment_loop.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(run_experiment_loop.main())
    assert exc.value.code == 0

    help_text = " ".join(capsys.readouterr().out.split()).lower()
    assert "--shadow-planner" in help_text
    assert "llm" in help_text
    assert "one extra" in help_text
    assert "cost" in help_text


@pytest.mark.parametrize("strategy", ["random", "tree"])
def test_shadow_planner_requires_react(
    strategy: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    def unexpected_read(*args, **kwargs):
        pytest.fail("dataset read before strategy validation")

    def unexpected_train(*args, **kwargs):
        pytest.fail("training started before strategy validation")

    output_dir = tmp_path / "out"
    monkeypatch.setattr(run_experiment_loop, "_ref", unexpected_read)
    monkeypatch.setattr(run_experiment_loop, "TorchTrainBackend", unexpected_train)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(tmp_path),
            "--out-json",
            str(output_dir / "traj.json"),
            "--strategy",
            strategy,
            "--shadow-planner",
        ],
    )
    with pytest.raises(SystemExit) as caught:
        asyncio.run(run_experiment_loop.main())
    assert caught.value.code == 2
    assert "--shadow-planner requires the ReAct planner" in capsys.readouterr().err
    assert not output_dir.exists()
    assert list(tmp_path.iterdir()) == []



@pytest.mark.parametrize("manifest_arg", ["--train-manifest", "--val-manifest"])
def test_run_experiment_loop_requires_run_manifest_flag(
    monkeypatch: pytest.MonkeyPatch,
    manifest_arg: str,
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            ".",
            manifest_arg,
            "dataset_manifest.json",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(run_experiment_loop.main())

    assert exc_info.value.code == 2


_MANIFEST_CLASSES = ["no_sub", "cdm", "axion"]


def _write_npy_dataset(
    root: Path,
    shape: tuple[int, int] = (8, 8),
    per_class: int = 2,
    first_value: float = 0.0,
) -> None:
    """Write distinct images; give each split its own ``first_value`` range (#1013)."""
    root.mkdir(parents=True, exist_ok=True)
    value = first_value
    for name in _MANIFEST_CLASSES:
        for i in range(per_class):
            np.save(root / f"{name}_{i}.npy", np.full(shape, value, dtype=np.float32))
            value += 1.0


def _write_dataset_manifest(
    folder: Path,
    *,
    status: DatasetPlanStatus = DatasetPlanStatus.COMPLETED,
    class_names: list[str] | None = None,
    image_shape: tuple[int, int] = (8, 8),
    seed: int = 11,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    manifest = DatasetManifest(
        plan_id=f"plan-{folder.name}",
        status=status,
        created_at="2026-12-23T00:00:00+00:00",
        updated_at="2026-12-23T00:00:00+00:00",
        output_dir=str(folder),
        plan=DatasetPlan(
            classes=[DatasetClassSpec(substructure_type=SubstructureType.CDM, num_images=6)]
        ),
        class_names=class_names or list(_MANIFEST_CLASSES),
        class_mapping={},
        image_shape=image_shape,
        total_requested=6,
        total_generated=6,
        per_class_requested={},
        per_class_generated={},
        backend="test",
        seed=seed,
        seed_rule=f"rule-{seed}",
    )
    path = folder / "manifest.json"
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return path


def _run_loop_with_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    backends: list[_FakeTorchTrainBackend],
) -> int:
    class _TrackedTrainBackend(_FakeTorchTrainBackend):
        def __init__(self, output_root: str) -> None:
            super().__init__(output_root)
            backends.append(self)

    monkeypatch.setattr(run_experiment_loop, "TorchTrainBackend", _TrackedTrainBackend)
    monkeypatch.setattr(run_experiment_loop, "TorchInferBackend", _FakeTorchInferBackend)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(tmp_path / "data"),
            "--out-json",
            str(tmp_path / "traj.json"),
            "--strategy",
            "random",
            "--max-iterations",
            "2",
            "--epochs",
            "1",
            "--write-run-manifest",
            *extra_args,
        ],
    )
    return asyncio.run(run_experiment_loop.main())


@pytest.fixture
def manifest_data(tmp_path: Path) -> Path:
    data_root = tmp_path / "data"
    _write_npy_dataset(data_root / "train_small")
    _write_npy_dataset(data_root / "val", first_value=100.0)
    return data_root


@pytest.mark.parametrize(
    ("flag", "folder", "manifest_kwargs", "message"),
    [
        (
            "--train-manifest",
            "train_small",
            {"status": DatasetPlanStatus.FAILED},
            "not completed",
        ),
        ("--train-manifest", "elsewhere", {}, "describes folder"),
        (
            "--train-manifest",
            "train_small",
            {"class_names": ["no_sub", "cdm", "vortex"]},
            "class names",
        ),
        ("--train-manifest", "train_small", {"image_shape": (16, 16)}, "image_shape"),
        ("--val-manifest", "train_small", {}, "describes folder"),
        (
            "--val-manifest",
            "val",
            {"status": DatasetPlanStatus.RUNNING},
            "not completed",
        ),
        ("--val-manifest", "val", {"image_shape": (16, 16)}, "image_shape"),
    ],
)
def test_run_experiment_loop_refuses_dataset_manifest_for_other_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    manifest_data: Path,
    flag: str,
    folder: str,
    manifest_kwargs: dict,
    message: str,
):
    manifest_path = _write_dataset_manifest(manifest_data / folder, **manifest_kwargs)
    backends: list[_FakeTorchTrainBackend] = []

    with pytest.raises(SystemExit) as exc_info:
        _run_loop_with_manifests(
            tmp_path, monkeypatch, [flag, str(manifest_path)], backends
        )

    assert exc_info.value.code == 2
    assert backends == []
    err = capsys.readouterr().err
    assert flag in err
    assert message in err
    assert not (tmp_path / "traj.json").exists()
    assert not (tmp_path / "traj.run_manifest.json").exists()


def test_run_experiment_loop_accepts_matching_dataset_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manifest_data: Path,
):
    # Class order differs from --classes on purpose: names are compared as a set.
    _write_dataset_manifest(
        manifest_data / "train_small",
        class_names=["axion", "no_sub", "cdm"],
        seed=11,
    )
    val_manifest = _write_dataset_manifest(manifest_data / "val", seed=22)

    backends: list[_FakeTorchTrainBackend] = []
    rc = _run_loop_with_manifests(
        tmp_path,
        monkeypatch,
        [
            "--train-manifest",
            str(manifest_data / "train_small"),
            "--val-manifest",
            str(val_manifest),
        ],
        backends,
    )

    assert rc == 0
    assert len(backends) == 1 and backends[0].calls >= 1
    manifest = json.loads((tmp_path / "traj.run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["datasets"]["training"]["seed"] == 11
    assert manifest["datasets"]["training"]["seed_rule"] == "rule-11"
    assert manifest["datasets"]["validation"]["seed"] == 22
    # The manifests are unhashed, so this digest can only come from the folder (#867).
    assert manifest["datasets"]["training"]["sha256"] == canonical_dataset_sha256(
        manifest_data / "train_small", _MANIFEST_CLASSES
    )
    stages = {record["stage"]: record["path"] for record in manifest["stage_records"]}
    assert Path(stages["training_dataset"]) == Path("data/train_small/manifest.json")
    assert Path(stages["validation_dataset"]) == Path("data/val/manifest.json")


def test_run_experiment_loop_records_folder_digests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manifest_data: Path,
):
    # The fixture gives the two folders different images, so a swapped
    # training/validation digest would show.
    backends: list[_FakeTorchTrainBackend] = []
    rc = _run_loop_with_manifests(tmp_path, monkeypatch, [], backends)

    assert rc == 0
    manifest = json.loads((tmp_path / "traj.run_manifest.json").read_text(encoding="utf-8"))
    for name, folder in (("training", "train_small"), ("validation", "val")):
        identity = manifest["datasets"][name]
        assert identity["sha256"] == canonical_dataset_sha256(
            manifest_data / folder, _MANIFEST_CLASSES
        )
        assert identity["sha256_rule"] == DATASET_SHA256_RULE
    assert (
        manifest["datasets"]["training"]["sha256"]
        != manifest["datasets"]["validation"]["sha256"]
    )


def test_run_experiment_loop_digest_matches_hashed_dataset_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    data_root = tmp_path / "data"
    plan = DatasetPlan(
        classes=[
            DatasetClassSpec(substructure_type=SubstructureType.NO_SUBSTRUCTURE, num_images=2),
            DatasetClassSpec(substructure_type=SubstructureType.CDM, num_images=2),
            DatasetClassSpec(substructure_type=SubstructureType.VORTEX, num_images=2),
        ],
        axion_mass=1e-23,
        z_source=1.0,
        model_config_name=SimModelConfig.MODEL_II,
    )
    dataset_manifest = execute_dataset_plan(
        plan,
        backend=MockBackend(seed=0),
        output_root=data_root,
        plan_id="train_hashed",
        hash_files=True,
    )
    assert dataset_manifest.dataset_sha256 is not None
    _write_npy_dataset(data_root / "val", shape=tuple(dataset_manifest.image_shape))

    backends: list[_FakeTorchTrainBackend] = []
    rc = _run_loop_with_manifests(
        tmp_path,
        monkeypatch,
        [
            "--train-dir",
            "train_hashed",
            "--train-manifest",
            str(data_root / "train_hashed"),
        ],
        backends,
    )

    assert rc == 0
    manifest = json.loads((tmp_path / "traj.run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["datasets"]["training"]["sha256"] == dataset_manifest.dataset_sha256


def test_run_experiment_loop_stops_before_training_when_folder_cannot_be_hashed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    manifest_data: Path,
):
    def unreadable(root: str, class_names: list[str]) -> dict[str, str]:
        raise OSError(f"permission denied: {root}")

    monkeypatch.setattr(run_experiment_loop, "loader_file_sha256s", unreadable)
    backends: list[_FakeTorchTrainBackend] = []

    with pytest.raises(SystemExit) as exc_info:
        _run_loop_with_manifests(tmp_path, monkeypatch, [], backends)

    assert exc_info.value.code == 2
    assert backends == []
    err = capsys.readouterr().err
    assert "--train-dir" in err
    assert "can't be hashed" in err
    assert not (tmp_path / "traj.json").exists()
    assert not (tmp_path / "traj.run_manifest.json").exists()


def _plan_split(data_root: Path, plan_id: str, per_class: int, seed: int) -> Path:
    plan = DatasetPlan(
        classes=[
            DatasetClassSpec(substructure_type=t, num_images=per_class)
            for t in (
                SubstructureType.NO_SUBSTRUCTURE,
                SubstructureType.CDM,
                SubstructureType.VORTEX,
            )
        ],
        axion_mass=1e-23,
        z_source=1.0,
        model_config_name=SimModelConfig.MODEL_II,
        seed=seed,
    )
    execute_dataset_plan(plan, backend=MockBackend(), output_root=data_root, plan_id=plan_id)
    return data_root / plan_id


def _plan_split_args(data_root: Path) -> list[str]:
    return [
        "--train-dir",
        "train_plan",
        "--val-dir",
        "val_plan",
        "--train-manifest",
        str(data_root / "train_plan"),
        "--val-manifest",
        str(data_root / "val_plan"),
    ]


@pytest.mark.parametrize(
    ("val_per_class", "copies"),
    [(2, "6 of 6"), (1, "3 of 3")],
    ids=["same-counts", "fewer-validation-images"],
)
def test_run_experiment_loop_refuses_validation_images_copied_from_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    val_per_class: int,
    copies: str,
):
    # Two dataset plans with the same seed render the same images (#1013).
    data_root = tmp_path / "data"
    _plan_split(data_root, "train_plan", per_class=2, seed=7)
    _plan_split(data_root, "val_plan", per_class=val_per_class, seed=7)
    backends: list[_FakeTorchTrainBackend] = []

    with pytest.raises(SystemExit) as exc_info:
        _run_loop_with_manifests(tmp_path, monkeypatch, _plan_split_args(data_root), backends)

    assert exc_info.value.code == 2
    assert backends == []
    err = capsys.readouterr().err
    assert "--val-dir" in err and "--train-dir" in err
    assert f"has {copies} images that are byte-for-byte copies" in err
    assert "for example axion_00000.npy and axion_00000.npy" in err
    assert not (tmp_path / "traj.json").exists()
    assert not (tmp_path / "traj.run_manifest.json").exists()


def test_run_experiment_loop_trains_on_plans_with_different_seeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    data_root = tmp_path / "data"
    train_dir = _plan_split(data_root, "train_plan", per_class=2, seed=7)
    val_dir = _plan_split(data_root, "val_plan", per_class=2, seed=8)
    backends: list[_FakeTorchTrainBackend] = []

    rc = _run_loop_with_manifests(tmp_path, monkeypatch, _plan_split_args(data_root), backends)

    assert rc == 0
    assert len(backends) == 1 and backends[0].calls >= 1
    manifest = json.loads((tmp_path / "traj.run_manifest.json").read_text(encoding="utf-8"))
    for name, folder in (("training", train_dir), ("validation", val_dir)):
        assert manifest["datasets"][name]["sha256"] == canonical_dataset_sha256(
            folder, _MANIFEST_CLASSES
        )


def test_run_experiment_loop_without_run_manifest_does_not_compare_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    data_root = tmp_path / "data"
    _plan_split(data_root, "train_plan", per_class=2, seed=7)
    _plan_split(data_root, "val_plan", per_class=2, seed=7)
    backends: list[_FakeTorchTrainBackend] = []

    class _TrackedTrainBackend(_FakeTorchTrainBackend):
        def __init__(self, output_root: str) -> None:
            super().__init__(output_root)
            backends.append(self)

    monkeypatch.setattr(run_experiment_loop, "TorchTrainBackend", _TrackedTrainBackend)
    monkeypatch.setattr(run_experiment_loop, "TorchInferBackend", _FakeTorchInferBackend)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--out-json",
            str(tmp_path / "traj.json"),
            "--strategy",
            "random",
            "--max-iterations",
            "2",
            "--epochs",
            "1",
            "--train-dir",
            "train_plan",
            "--val-dir",
            "val_plan",
        ],
    )

    assert asyncio.run(run_experiment_loop.main()) == 0
    assert len(backends) == 1 and backends[0].calls >= 1
    assert (tmp_path / "traj.json").exists()
    assert not (tmp_path / "traj.run_manifest.json").exists()
