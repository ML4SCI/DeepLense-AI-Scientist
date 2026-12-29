"""Offline tests for the opt-in open-weight arm of the paired comparison."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from dlens.agents import _experiment_loop
from dlens.agents._scripted_planner import make_scripted_planner_model
from dlens.config import OPEN_WEIGHT_PROVIDERS
from dlens.schemas._downstream import InferResult
from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend
from scripts import compare_planners as cli


def run_comparison(out, *args):
    assert asyncio.run(cli.main(["--out-dir", str(out), *args])) == 0
    return json.loads((out / "comparison.json").read_text(encoding="utf-8"))


@pytest.fixture
def data_root(tmp_path):
    for split in ("train_small", "val", "test"):
        (tmp_path / split).mkdir()
        for name in ("a", "b"):
            np.save(tmp_path / split / f"{name}_0.npy", np.zeros((8, 8)))
    return tmp_path


@pytest.mark.parametrize("provider", OPEN_WEIGHT_PROVIDERS)
def test_mock_open_weight_arm_needs_no_model_server(tmp_path, monkeypatch, provider):
    def unexpected(*args, **kwargs):
        pytest.fail("Mock comparison attempted to use real resources")

    for name in ("build_llm", "build_dataset_ref", "TorchTrainBackend", "TorchInferBackend"):
        monkeypatch.setattr(cli, name, unexpected)
    out = tmp_path / "out"
    report = run_comparison(
        out, "--mock", "--seeds", "7", "--max-runs", "2", "--planner-provider", provider
    )
    (group,) = report["runs"]
    assert set(group) == {"react", "random", "open_weight"}
    row = group["open_weight"]
    assert row["planner"] == {"provider": provider, "model": "scripted"}
    assert "planner" not in group["react"]
    assert group["react"]["training_runs"] == group["random"]["training_runs"] == 2
    assert row["training_runs"] == 2
    assert row["trajectory"][0]["decision"]["source"] == "planner"
    assert row["trajectory"][1]["decision"]["source"] == "loop_guard"
    assert (
        row["trajectory"][0]["training_config"]
        == group["react"]["trajectory"][0]["training_config"]
    )
    assert json.loads((out / "open_weight" / "seed_7.json").read_text(encoding="utf-8")) == row
    assert report["summary"]["paired_minus_random"]["open_weight"]["matched_runs"] == [2]
    direct = report["summary"]["paired_open_weight_minus_react"]
    assert direct["matched_runs"] == [2]
    assert direct["test_accuracy"]["values"] == [0.0]
    assert direct["test_accuracy"]["ci95"] is None


def test_mock_three_arm_comparison_without_hosted(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Mock comparison attempted to initialize a hosted or real model")

    for name in ("build_llm", "_llm_model_id", "TorchTrainBackend", "TorchInferBackend"):
        monkeypatch.setattr(cli, name, unexpected)
    out = tmp_path / "out"
    report = run_comparison(
        out,
        "--mock",
        "--skip-hosted",
        "--include-tree",
        "--planner-provider",
        "ollama",
        "--seeds",
        "7,1,4",
        "--max-runs",
        "3",
    )
    assert report["react_model"] is None
    assert set(report["summary"]) == {"arms", "paired_minus_random"}
    assert set(report["summary"]["arms"]) == {"random", "tree", "open_weight"}
    paired = report["summary"]["paired_minus_random"]
    assert set(paired) == {"tree", "open_weight"}
    for seed, group in zip((7, 1, 4), report["runs"], strict=True):
        assert set(group) == {"random", "tree", "open_weight"}
        for arm, row in group.items():
            assert row["seed"] == seed
            assert row["training_runs"] == 3
            assert row["planner_failed"] is False
            assert (
                row["trajectory"][0]["training_config"]
                == group["random"]["trajectory"][0]["training_config"]
            )
            saved = out / arm / f"seed_{seed}.json"
            assert json.loads(saved.read_text(encoding="utf-8")) == row
    assert not (out / "react").exists()
    assert len(list(out.glob("*/seed_*.json"))) == 9
    for arm in paired:
        assert paired[arm]["matched_runs"] == [3, 3, 3]
        assert paired[arm]["test_accuracy"]["ci95"] == [0.0, 0.0]


def test_real_path_without_hosted_credentials(data_root, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("DLENS_LLM", "unused-hosted-model")
    local = make_scripted_planner_model(
        [{"action": "train", "updated_params": {"dropout": 0.25}, "rationale": "Try dropout."}]
    )
    calls = []

    def build_model(model_id, **kwargs):
        assert kwargs.get("provider") == "ollama"
        calls.append((model_id, kwargs))
        return local

    def unexpected(*args, **kwargs):
        pytest.fail("Hosted model must not be resolved when --skip-hosted is set")

    monkeypatch.setattr(cli, "_llm_model_id", unexpected)
    monkeypatch.setattr(cli, "build_llm", build_model)
    monkeypatch.setattr(cli, "TorchTrainBackend", lambda **kwargs: MockTrainBackend())
    monkeypatch.setattr(cli, "TorchInferBackend", MockInferBackend)
    out = data_root / "out"
    report = run_comparison(
        out,
        "--data-root",
        str(data_root),
        "--test-root",
        str(data_root / "test"),
        "--classes",
        "a,b",
        "--skip-hosted",
        "--include-tree",
        "--planner-provider",
        "ollama",
        "--planner-model",
        "local-model",
        "--planner-port",
        "11435",
        "--max-runs",
        "2",
        "--seeds",
        "7,1",
    )
    assert calls == [("local-model", {"provider": "ollama", "port": "11435"})]
    assert report["react_model"] is None
    assert not (out / "react").exists()
    assert "paired_open_weight_minus_react" not in report["summary"]
    for group in report["runs"]:
        assert set(group) == {"random", "tree", "open_weight"}
        row = group["open_weight"]
        assert row["planner"] == {"provider": "ollama", "model": local.model_name}
        assert row["trajectory"][0]["decision"]["updated_params"] == {"dropout": 0.25}


@pytest.mark.parametrize(
    "provider,model,port",
    [
        ("vllm", "local-model", "8001"),
        ("openai_compatible", None, None),
    ],
)
def test_real_path_routes_models_and_pairs_held_out_results(
    data_root, monkeypatch, provider, model, port
):
    calls, trained, tested = [], [], []
    hosted = make_scripted_planner_model([{"action": "stop", "rationale": "Hosted stop"}])
    local = make_scripted_planner_model(
        [
            {"action": "train", "updated_params": {"dropout": 0.25}, "rationale": "Try dropout."},
            {"action": "train", "updated_params": {"augment": True}, "rationale": "Try flips."},
        ]
    )

    def build_model(model_id, **kwargs):
        calls.append((model_id, kwargs))
        return local if kwargs else hosted

    class Train(MockTrainBackend):
        def __init__(self, output_root, seed):
            self.root = Path(output_root)
            self.seed = seed
            self.iteration = 0

        def train(self, dataset, architecture, config):
            assert Path(dataset.root).name == "train_small"
            trained.append((self.seed, self.root.parent.name, self.iteration, architecture, config))
            result = super().train(dataset, architecture, config)
            result.weights_path = str(self.root / str(self.iteration))
            self.iteration += 1
            return result

    class Infer:
        def infer(self, weights_path, dataset):
            path = Path(weights_path)
            arm = path.parts[-3]
            if Path(dataset.root).name == "test":
                tested.append(path)
                correct = {"react": 1, "random": 2, "open_weight": 3}[arm]
                if arm == "react":
                    # Vary the hosted score by seed to make incorrect pairing
                    # and the sign of the open-weight-minus-hosted delta visible.
                    correct = {"seed_7": 1, "seed_1": 4, "seed_4": 3}[path.parent.name]
            else:
                assert Path(dataset.root).name == "val"
                scores = [0, 3, 2] if arm == "open_weight" else [0, 2, 1]
                correct = scores[int(path.name)]
            return InferResult(
                run_id="stub",
                num_samples=4,
                num_classes=2,
                true_labels=[0, 1, 0, 1],
                predictions=[i % 2 if i < correct else 1 - i % 2 for i in range(4)],
            )

    monkeypatch.setattr(cli, "build_llm", build_model)
    monkeypatch.setattr(cli, "TorchTrainBackend", Train)
    monkeypatch.setattr(cli, "TorchInferBackend", Infer)
    flags = ["--planner-provider", provider]
    if model is not None:
        flags += ["--planner-model", model]
    if port is not None:
        flags += ["--planner-port", port]
    out = data_root / "out"
    report = run_comparison(
        out,
        "--data-root",
        str(data_root),
        "--test-root",
        str(data_root / "test"),
        "--classes",
        "a,b",
        "--model",
        "hosted-model",
        "--epochs",
        "5",
        "--max-runs",
        "3",
        "--seeds",
        "7,1,4",
        *flags,
    )
    assert calls == [(model, {"provider": provider, "port": port})] + [("hosted-model", {})] * 3
    assert report["react_model"] == "hosted-model"
    assert len(trained) == 21
    assert len(tested) == 9
    for seed, group in zip((7, 1, 4), report["runs"], strict=True):
        react, random, open_weight = (group[k] for k in ("react", "random", "open_weight"))
        assert react["training_runs"] == 1
        assert random["training_runs"] == open_weight["training_runs"] == 3
        assert react["stop_reason"] == "Hosted stop"
        assert open_weight["planner"] == {"provider": provider, "model": local.model_name}
        assert open_weight["trajectory"][0]["decision"]["updated_params"] == {"dropout": 0.25}
        assert open_weight["trajectory"][1]["decision"]["updated_params"] == {"augment": True}
        assert open_weight["best_iteration"] == 1
        assert open_weight["best_val_accuracy"] == 0.75
        assert open_weight["test_accuracy"] == 0.75
        assert open_weight["seed"] == seed
        baseline = [r[3:] for r in trained if r[0] == seed and r[2] == 0]
        assert len(baseline) == 3 and baseline[0] == baseline[1] == baseline[2]
        for arm, index in (("react", 0), ("random", 1), ("open_weight", 1)):
            assert out / arm / f"seed_{seed}" / str(index) in tested
            saved = out / arm / f"seed_{seed}.json"
            assert json.loads(saved.read_text(encoding="utf-8")) == group[arm]
    diff = report["summary"]["paired_minus_random"]["open_weight"]
    assert diff["matched_runs"] == [3] * 3
    for metric in ("best_val_accuracy", "matched_best_val_accuracy", "test_accuracy"):
        assert diff[metric]["values"] == [0.25] * 3
        assert diff[metric]["ci95"] == [0.25, 0.25]
    direct = report["summary"]["paired_open_weight_minus_react"]
    assert direct["matched_runs"] == [1] * 3
    assert direct["matched_best_val_accuracy"]["values"] == [0.0] * 3
    assert direct["best_val_accuracy"]["values"] == [0.75] * 3
    assert direct["best_val_accuracy"]["ci95"] == [0.75, 0.75]
    assert direct["test_accuracy"]["values"] == [0.5, -0.25, 0.0]
    lo, hi = direct["test_accuracy"]["ci95"]
    assert lo < 0 < hi


@pytest.mark.parametrize(
    "flags,message",
    [
        (
            ["--planner-model", "local-model"],
            "--planner-model and --planner-port require --planner-provider",
        ),
        (
            ["--planner-port", "8000"],
            "--planner-model and --planner-port require --planner-provider",
        ),
        (["--planner-provider", "openai"], "invalid choice: 'openai'"),
        (
            ["--planner-provider", "openai_compatible", "--planner-port", "8000"],
            "--planner-port does not apply to --planner-provider openai_compatible",
        ),
        (["--skip-hosted"], "--skip-hosted requires --planner-provider or --include-tree"),
    ],
)
def test_invalid_open_weight_options_leave_no_output(tmp_path, capsys, flags, message):
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="2"):
        run_comparison(out, "--mock", *flags)
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_skip_hosted_rejects_hosted_model_in_real_mode(data_root, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("Conflicting options must be rejected before initializing a model")

    monkeypatch.setattr(cli, "build_llm", unexpected)
    out = data_root / "out"
    with pytest.raises(SystemExit, match="2"):
        run_comparison(
            out,
            "--data-root",
            str(data_root),
            "--test-root",
            str(data_root / "test"),
            "--classes",
            "a,b",
            "--skip-hosted",
            "--model",
            "hosted-model",
            "--planner-provider",
            "ollama",
        )
    assert "--model cannot be used with --skip-hosted" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    "flags,arm",
    [
        (["--include-tree"], "tree"),
        (["--planner-provider", "ollama"], "open_weight"),
    ],
)
def test_skip_hosted_accepts_either_alternative_arm(tmp_path, flags, arm):
    report = run_comparison(
        tmp_path / "out", "--mock", "--skip-hosted", "--seeds", "7", "--max-runs", "1", *flags
    )
    (group,) = report["runs"]
    assert set(group) == {"random", arm}
    assert set(report["summary"]["paired_minus_random"]) == {arm}


def test_open_weight_setup_failure_leaves_output_path_available(data_root, monkeypatch):
    def build_model(model_id, **kwargs):
        if kwargs:
            raise ValueError("Missing DLENS_MODEL_BASE_URL")
        return make_scripted_planner_model([])

    monkeypatch.setattr(cli, "build_llm", build_model)
    out = data_root / "out"
    with pytest.raises(ValueError, match="Missing DLENS_MODEL_BASE_URL"):
        run_comparison(
            out,
            "--data-root",
            str(data_root),
            "--test-root",
            str(data_root / "test"),
            "--classes",
            "a,b",
            "--planner-provider",
            "openai_compatible",
        )
    assert not out.exists()


def test_invalid_open_weight_output_preserves_completed_arms(tmp_path, monkeypatch):
    attempts = []

    def invalid(messages, info):
        attempts.append(1)
        if len(attempts) % 4 == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name,
                        {
                            "action": "train",
                            "updated_params": {"dropout": 0.25},
                            "rationale": "Try dropout.",
                        },
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("Unstructured answer.")])

    monkeypatch.setattr(cli, "_open_weight_model", lambda args: FunctionModel(invalid))
    out = tmp_path / "out"
    report = run_comparison(
        out,
        "--mock",
        "--seeds",
        "7,1",
        "--max-runs",
        "4",
        "--skip-hosted",
        "--include-tree",
        "--planner-provider",
        "ollama",
    )
    assert (
        len(attempts) == 8
    )  # one valid decision and three failed attempts for each seed
    for seed, group in zip((7, 1), report["runs"], strict=True):
        assert set(group) == {"random", "tree", "open_weight"}
        row = group["open_weight"]
        assert row["planner_failed"] is True
        assert row["stopped_out_of_scope"] is False
        assert row["training_runs"] == len(row["trajectory"]) == 2
        assert row["trajectory"][-1]["decision"]["action"] == "stop"
        assert "valid decision" in row["stop_reason"]
        assert "Exceeded maximum output retries" in row["stop_reason"]
        assert row["test_accuracy"] is not None
        assert row["planner_seconds"] > 0
        for arm in group:
            saved = out / arm / f"seed_{seed}.json"
            assert json.loads(saved.read_text(encoding="utf-8")) == group[arm]
        assert not group["random"]["planner_failed"]
        assert not group["tree"]["planner_failed"]
    assert report["summary"]["paired_minus_random"]["open_weight"]["matched_runs"] == [
        2,
        2,
    ]
    assert not list(out.rglob("*.tmp"))


def test_open_weight_http_error_still_preserves_completed_arms(tmp_path, monkeypatch):
    error = ModelHTTPError(status_code=503, model_name="local", body="Service unavailable")

    def unavailable(messages, info):
        raise error

    monkeypatch.setattr(
        cli, "_open_weight_model", lambda args: FunctionModel(unavailable)
    )
    out = tmp_path / "out"
    # Newer main wraps API errors in PlannerCallError; the pinned experiment
    # revision propagates the original ModelHTTPError directly.
    expected_error = getattr(_experiment_loop, "PlannerCallError", ModelHTTPError)
    with pytest.raises(expected_error) as exc_info:
        run_comparison(
            out,
            "--mock",
            "--seeds",
            "7",
            "--max-runs",
            "2",
            "--skip-hosted",
            "--include-tree",
            "--planner-provider",
            "ollama",
        )
    assert exc_info.value is error or exc_info.value.__cause__ is error
    for arm in ("random", "tree"):
        assert (out / arm / "seed_7.json").is_file()
    assert not (out / "open_weight" / "seed_7.json").exists()
    assert not (out / "comparison.json").exists()
    assert not list(out.rglob("*.tmp"))


def test_planner_failure_counts_time_spent_on_retries(monkeypatch):
    async def invalid(state):
        raise UnexpectedModelBehavior("Exceeded maximum output retries (2)")

    clock = iter((10.0, 12.5))
    monkeypatch.setattr(cli, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    planner = cli.TrainingOnly(SimpleNamespace(name="react", decide=invalid))

    decision = asyncio.run(planner.decide(cli.ExperimentState(hypothesis="Test")))

    assert decision.action == cli.PlannerAction.STOP
    assert "Exceeded maximum output retries" in decision.rationale
    assert planner.planner_failed is True
    assert planner.planner_seconds == 2.5
