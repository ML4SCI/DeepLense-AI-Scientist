"""Offline validation checks for scripts/run_ai_scientist.py."""

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel

from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend, TrainingDivergedError

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_ai_scientist.py"
SPEC = importlib.util.spec_from_file_location("run_ai_scientist", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _make_dataset_dir(folder: Path, classes: list[str] | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for cls in classes or ["no_sub", "cdm", "axion"]:
        np.save(folder / f"{cls}_0.npy", np.zeros((4, 4), dtype=np.float32))
    return folder


def _run_main_with_argv(monkeypatch, argv: list[str]) -> int:
    monkeypatch.setattr(sys, "argv", ["run_ai_scientist.py", *argv])
    return pytest.importorskip("asyncio").run(MODULE.main())


def test_identical_train_and_val_dir_exits_with_error(tmp_path, monkeypatch, capsys):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train")

    with pytest.raises(SystemExit) as exc_info:
        _run_main_with_argv(
            monkeypatch,
            ["--data-root", str(data_root), "--train-dir", "train", "--val-dir", "train"],
        )

    assert exc_info.value.code != 0
    err = capsys.readouterr().err.lower()
    assert "train" in err or "val" in err or "same" in err or "identical" in err


def test_trailing_slash_train_and_val_dir_exits_with_error(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train")

    with pytest.raises(SystemExit) as exc_info:
        _run_main_with_argv(
            monkeypatch,
            ["--data-root", str(data_root), "--train-dir", "train/", "--val-dir", "train"],
        )

    assert exc_info.value.code != 0


def test_symlink_val_dir_pointing_to_train_exits_with_error(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    train_dir = _make_dataset_dir(data_root / "train")
    link_dir = data_root / "val_link"

    try:
        link_dir.symlink_to(train_dir, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symlink creation not permitted in this environment: {exc}")

    with pytest.raises(SystemExit) as exc_info:
        _run_main_with_argv(
            monkeypatch,
            ["--data-root", str(data_root), "--train-dir", "train", "--val-dir", "val_link"],
        )

    assert exc_info.value.code != 0


def test_distinct_train_and_val_dirs_pass_validation_before_llm(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train")
    _make_dataset_dir(data_root / "val")

    with patch.object(MODULE, "build_llm", side_effect=RuntimeError("reached_after_validation")):
        with pytest.raises(RuntimeError, match="reached_after_validation"):
            _run_main_with_argv(
                monkeypatch,
                ["--data-root", str(data_root), "--train-dir", "train", "--val-dir", "val"],
            )


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        (flag, value)
        for flag in (
            "--top-k",
            "--num-candidates",
            "--rounds",
            "--candidate-epochs",
            "--tune-epochs",
            "--tune-iterations",
        )
        for value in ("0", "-1")
    ]
    # Above TrainingConfig's limit: used to fail only in Phase B.
    + [("--candidate-epochs", "1001"), ("--tune-epochs", "1001")],
)
def test_invalid_numeric_arguments_exit_before_initialization(
    tmp_path, monkeypatch, capsys, flag, value
):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train_small")
    _make_dataset_dir(data_root / "val")
    out_json = tmp_path / "result.json"

    with (
        patch.object(
            MODULE, "build_llm", side_effect=AssertionError("build_llm was called")
        ),
        patch.object(
            MODULE,
            "ArchitectureSearch",
            side_effect=AssertionError("ArchitectureSearch was called"),
        ),
    ):
        with pytest.raises(SystemExit) as exc_info:
            _run_main_with_argv(
                monkeypatch,
                [
                    "--data-root",
                    str(data_root),
                    "--out-json",
                    str(out_json),
                    flag,
                    value,
                ],
            )

    assert exc_info.value.code == 2
    expected = f"{flag} must be <= 1000" if int(value) > 1000 else f"{flag} must be >= 1"
    assert expected in capsys.readouterr().err
    assert not out_json.exists()


@pytest.mark.parametrize("flag", ["--candidate-epochs", "--tune-epochs"])
def test_epoch_flags_accept_the_training_config_limit(tmp_path, monkeypatch, flag):
    class ChecksPassed(Exception):
        pass

    def stop(root, classes):
        raise ChecksPassed

    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train_small")
    _make_dataset_dir(data_root / "val")
    monkeypatch.setattr(MODULE, "_ref", stop)  # the first data step after the flag checks
    with pytest.raises(ChecksPassed):
        _run_main_with_argv(
            monkeypatch,
            ["--data-root", str(data_root), "--out-json", str(tmp_path / "r.json"), flag, "1000"],
        )


# --------------------------------------------------------------------------- #
# Planner provider (issue #494, milestone 2): Phase B only, defaults unchanged.
# --------------------------------------------------------------------------- #


class _Canned:
    """Attribute bag standing in for a result object."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


def _built_model() -> TestModel:
    """A real (offline) pydantic-ai model, so the agents accept it as-is."""
    return TestModel()


def _canned_search_result() -> _Canned:
    return _Canned(
        winner=_Canned(
            name="resnet18",
            family=_Canned(value="resnet"),
            depths=[2, 2, 2, 2],
            widths=[64, 128, 256, 512],
        ),
        winner_eval=_Canned(val_accuracy=0.91, params_m=11.2),
        timings={"train": 1.0},
        model_dump=lambda **_: {"winner": "resnet18"},
    )


def _patch_pipeline(monkeypatch, calls: dict) -> list[dict]:
    """Stub the expensive pipeline pieces and record the model each phase got."""
    built: list[dict] = []

    def fake_build_llm(model_id=None, **kwargs):
        model = _built_model()
        built.append({"model_id": model_id, **kwargs, "model": model})
        return model

    class _Search:
        def __init__(self, **kwargs):
            calls["search"] = kwargs

        async def search(self, **kwargs):
            return _canned_search_result()

    class _Loop:
        def __init__(self, **kwargs):
            calls["loop"] = kwargs

        async def run(self, **kwargs):
            return _Canned(runs=[], model_dump=lambda **_: {"runs": []})

    monkeypatch.setattr(MODULE, "build_llm", fake_build_llm)
    monkeypatch.setattr(MODULE, "ArchitectureSearch", _Search)
    monkeypatch.setattr(MODULE, "ExperimentLoop", _Loop)
    monkeypatch.setattr(
        MODULE,
        "best_run_by_val_accuracy",
        lambda state: _Canned(
            iteration=0,
            train_result=_Canned(metrics={"train_accuracy": 0.95}),
            infer_result=_Canned(accuracy=0.90),
            analysis_result=_Canned(macro_auc=0.97),
        ),
    )
    return built


def test_planner_provider_switches_only_phase_b(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train")
    _make_dataset_dir(data_root / "val")
    calls: dict = {}
    built = _patch_pipeline(monkeypatch, calls)

    rc = _run_main_with_argv(
        monkeypatch,
        [
            "--data-root", str(data_root),
            "--train-dir", "train", "--val-dir", "val",
            "--llm", "gpt-5.2",
            "--planner-provider", "ollama",
            "--planner-model", "qwen3:8b",
        ],
    )

    assert rc == 0
    # Phase A keeps the hosted model: built with the --llm id and no provider.
    assert built[0]["model_id"] == "gpt-5.2"
    assert "provider" not in built[0]
    # Phase B gets the open-weight model.
    assert built[1]["model_id"] == "qwen3:8b"
    assert built[1]["provider"] == "ollama"

    hosted, local = built[0]["model"], built[1]["model"]
    assert calls["search"]["generator"].config.model is hosted
    assert calls["search"]["judge"].config.model is hosted
    assert calls["loop"]["strategy"].planner.config.model is local

    payload = json.loads((data_root / "ai_scientist_run.json").read_text())
    assert payload["llm"] == "gpt-5.2"
    assert payload["planner"]["provider"] == "ollama"
    assert payload["planner"]["model"] == local.model_name


def test_default_run_builds_one_hosted_model_for_both_phases(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train")
    _make_dataset_dir(data_root / "val")
    calls: dict = {}
    built = _patch_pipeline(monkeypatch, calls)

    rc = _run_main_with_argv(
        monkeypatch,
        ["--data-root", str(data_root), "--train-dir", "train", "--val-dir", "val"],
    )

    assert rc == 0
    assert len(built) == 1
    assert "provider" not in built[0]
    assert calls["search"]["generator"].config.model is built[0]["model"]
    assert calls["loop"]["strategy"].planner.config.model is built[0]["model"]

    # The default run's JSON stays byte-identical: no planner block at all, and
    # the keys stay in the order the previous release wrote them.
    payload = json.loads((data_root / "ai_scientist_run.json").read_text())
    assert "planner" not in payload
    assert list(payload) == ["llm", "search", "tuning", "best_iteration", "runtime_s"]


def test_planner_model_without_a_provider_is_a_usage_error(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train")

    with pytest.raises(SystemExit) as exc_info:
        _run_main_with_argv(
            monkeypatch,
            ["--data-root", str(data_root), "--planner-model", "qwen3:8b"],
        )

    assert exc_info.value.code != 0


def test_planner_port_with_openai_compatible_is_a_usage_error(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train")

    with pytest.raises(SystemExit) as exc_info:
        _run_main_with_argv(
            monkeypatch,
            [
                "--data-root", str(data_root),
                "--planner-provider", "openai_compatible",
                "--planner-port", "8000",
            ],
        )

    assert exc_info.value.code != 0


def test_unknown_planner_provider_is_rejected(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    _make_dataset_dir(data_root / "train")

    with pytest.raises(SystemExit) as exc_info:
        _run_main_with_argv(
            monkeypatch,
            ["--data-root", str(data_root), "--planner-provider", "openai"],
        )

    assert exc_info.value.code != 0


# --------------------------------------------------------------------------- #
# Failures after finished work (#943): what finished is saved to a separate partial file.
# --------------------------------------------------------------------------- #


def _run_with_outage(
    monkeypatch, tmp_path, failing: str, out: Path, *extra: str, error: BaseException | None = None
) -> int:
    """Run main() on mock training; the second call that asks for ``failing`` gets a 429.

    ``failing="train"`` makes the second tuning run fail in training instead.
    ``"first-train"`` and ``"first-infer"`` raise ``error`` in the first tuning run (with one
    search round), and ``"invalid-action"`` makes every planner reply invalid.
    """
    candidate = {
        "name": "tiny", "family": "cnn", "input_shape": [4, 4],
        "depths": [1, 1], "widths": [8, 16], "rationale": "x",
    }
    replies = {
        "candidates": {"reasoning": "x", "candidates": [candidate]},
        "ranking": {"reasoning": "x", "ranking": [0]},
        "action": {"action": "train", "rationale": "x", "updated_params": {"dropout": 0.3}},
    }
    calls: list[str] = []

    def rate_limited_llm(messages, info):
        tool = info.output_tools[0]
        field = next(f for f in replies if f in tool.parameters_json_schema["properties"])
        calls.append(field)
        if field == failing and calls.count(field) == 2:
            raise ModelHTTPError(status_code=429, model_name="fake", body="secret-request-detail")
        invalid = failing == "invalid-action" and field == "action"
        return ModelResponse(parts=[ToolCallPart(tool.name, {} if invalid else replies[field])])

    class TrainBackend(MockTrainBackend):
        def train(self, *args):
            calls.append("train")
            if failing == "train" and "action" in calls:
                raise OSError("local-training-detail")
            # The search trains its one candidate first, so the second call is the first tuning run.
            if failing == "first-train" and calls.count("train") == 2:
                raise error
            return super().train(*args)

    class InferBackend(MockInferBackend):
        def infer(self, *args):
            calls.append("infer")
            if failing == "first-infer" and calls.count("infer") == 2:
                raise error
            return super().infer(*args)

    monkeypatch.setattr(MODULE, "build_llm", lambda *a, **kw: FunctionModel(rate_limited_llm))
    monkeypatch.setattr(MODULE, "TorchTrainBackend", lambda output_root: TrainBackend())
    monkeypatch.setattr(MODULE, "TorchInferBackend", InferBackend)
    _make_dataset_dir(tmp_path / "train_small")
    _make_dataset_dir(tmp_path / "val")
    out.write_bytes(b"earlier completed result")
    return _run_main_with_argv(monkeypatch, ["--data-root", str(tmp_path), *extra])


def test_search_outage_writes_partial_json_and_exits_1(tmp_path, monkeypatch, capsys):
    out = tmp_path / "ai_scientist_run.json"

    assert _run_with_outage(monkeypatch, tmp_path, "candidates", out) == 1

    assert out.read_bytes() == b"earlier completed result"
    text = (tmp_path / "ai_scientist_run.partial.json").read_text()
    written = json.loads(text)
    assert written["completed"] is False
    assert written["error_class"] == "ModelHTTPError"
    assert len(written["search"]["round_records"]) == 1
    assert "tuning" not in written

    captured = capsys.readouterr()
    assert "PHASE B" not in captured.out
    assert "generator call failed in round 2 (ModelHTTPError)" in captured.err
    assert "secret-request-detail" not in text + captured.out + captured.err


@pytest.mark.parametrize(
    ("failing", "error_class", "runs", "message"),
    [
        ("action", "ModelHTTPError", 2, "planner call failed (ModelHTTPError)"),
        ("train", "OSError", 1, "training failed (OSError)"),
    ],
    ids=["planner-429", "training-failure"],
)
def test_phase_b_failure_writes_partial_json_and_exits_1(
    tmp_path, monkeypatch, capsys, failing, error_class, runs, message
):
    out = tmp_path / "run.v2"
    extra = ["--out-json", str(out), "--rounds", "1", "--planner-provider", "ollama"]

    assert _run_with_outage(monkeypatch, tmp_path, failing, out, *extra) == 1

    assert out.read_bytes() == b"earlier completed result"
    text = (tmp_path / "run.v2.partial.json").read_text()
    written = json.loads(text)
    assert written["completed"] is False
    assert written["error_class"] == error_class
    assert written["planner"]["provider"] == "ollama"
    assert written["search"]["winner"]["name"] == "tiny"
    assert len(written["tuning"]["runs"]) == runs
    assert "predictions" not in written["tuning"]["runs"][0]["infer_result"]

    captured = capsys.readouterr()
    assert message in captured.err
    assert "secret-request-detail" not in text + captured.out + captured.err
    # A local training error is shown in full on stderr, but never saved.
    assert ("Traceback" in captured.err) == (failing == "train")
    assert ("OSError: local-training-detail" in captured.err) == (failing == "train")
    assert "local-training-detail" not in text + captured.out


@pytest.mark.parametrize(
    ("failing", "error"),
    [
        ("first-train", OSError("local-detail")),
        ("first-train", TrainingDivergedError("local-detail")),
        ("first-infer", OSError("local-detail")),
        ("invalid-action", None),
    ],
    ids=["training-failure", "training-diverged", "inference-failure", "invalid-planner-reply"],
)
def test_phase_b_failure_without_tuning_runs_saves_the_search(
    tmp_path, monkeypatch, capsys, failing, error
):
    out = tmp_path / "ai_scientist_run.json"
    # The invalid reply's __cause__ is a ValidationError, which must not be the saved class.
    error_class = type(error).__name__ if error else "UnexpectedModelBehavior"

    assert _run_with_outage(monkeypatch, tmp_path, failing, out, "--rounds", "1", error=error) == 1

    assert out.read_bytes() == b"earlier completed result"
    text = (tmp_path / "ai_scientist_run.partial.json").read_text()
    written = json.loads(text)
    assert written["completed"] is False
    assert written["error_class"] == error_class
    assert written["search"]["winner"]["name"] == "tiny"
    assert written["tuning"] is None
    assert written["best_iteration"] is None
    assert set(written["runtime_s"]) == {"phase_a", "phase_b", "total"}

    captured = capsys.readouterr()
    # The full error is shown on stderr, but the short message and the file have only its class.
    assert f"tuning failed ({error_class}); the run is incomplete" in captured.err.splitlines()
    assert "Traceback" in captured.err
    assert f"{error_class}: " in captured.err
    assert "local-detail" not in text + captured.out


def test_ctrl_c_in_the_first_tuning_run_saves_nothing(tmp_path, monkeypatch):
    out = tmp_path / "ai_scientist_run.json"

    with pytest.raises(KeyboardInterrupt):
        _run_with_outage(
            monkeypatch, tmp_path, "first-train", out, "--rounds", "1", error=KeyboardInterrupt()
        )

    assert out.read_bytes() == b"earlier completed result"
    assert not list(tmp_path.glob("*.partial.json"))
