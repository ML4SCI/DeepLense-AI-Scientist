"""Offline regressions for the round-3 evaluation in finish_broader_search."""

import asyncio
import json

import pytest

from dlens.schemas._downstream import DatasetRef, InferResult
from dlens.tools import _torch_backends
from dlens.tools._training import MockTrainBackend
from scripts import finish_broader_search as script


@pytest.mark.parametrize("first_accuracy", [0.0, None], ids=["zero", "missing"])
def test_round3_validation_accuracy(tmp_path, monkeypatch, first_accuracy):
    first, second = (candidate[0] for candidate in script.ROUND3[:2])
    dataset = DatasetRef(
        root=str(tmp_path),
        class_names=["no_sub", "cdm", "axion"],
        image_shape=(150, 150),
        num_samples=6,
    )

    class StubTrain(MockTrainBackend):
        def train(self, dataset, architecture, config):
            result = super().train(dataset, architecture, config)
            return result.model_copy(update={"weights_path": architecture.name})

    class StubInfer:
        def infer(self, weights_path, dataset):
            labels = [0, 1, 2, 0, 1, 2]
            predictions = [1, 2, 0, 1, 2, 0]
            if weights_path == second:
                predictions[:3] = labels[:3]
            return InferResult(
                run_id=weights_path,
                num_samples=len(labels),
                num_classes=len(dataset.class_names),
                predictions=predictions,
                true_labels=labels,
                accuracy=first_accuracy if weights_path == first else 0.5,
            )

    out = tmp_path / "round3.json"
    if first_accuracy is not None:
        out.write_bytes(b"previous report")
    monkeypatch.setattr(script, "_ref", lambda root, classes: dataset)
    monkeypatch.setattr(script, "ROUND3", script.ROUND3[:2])
    monkeypatch.setattr(_torch_backends, "TorchTrainBackend", lambda **kwargs: StubTrain())
    monkeypatch.setattr(_torch_backends, "TorchInferBackend", StubInfer)
    monkeypatch.setattr("dlens.agents._architecture_search._params_m", lambda spec: 0.1)
    monkeypatch.setattr("sys.argv", [
        "finish_broader_search.py", "--stage", "round3", "--data-root", str(tmp_path),
        "--out", str(out),
    ])

    if first_accuracy is None:
        with pytest.raises(ValueError, match=f"Missing validation accuracy for {first}"):
            asyncio.run(script.main())
        assert not out.exists()
        return

    assert asyncio.run(script.main()) == 0
    raw = out.read_text(encoding="utf-8")
    report = json.loads(raw)
    assert "NaN" not in raw
    assert [row["val_accuracy"] for row in report["results"]] == [0.0, 0.5]
    assert report["round3_winner"] == second
    # No time was ever recorded for this candidate, so its entry can't give one (#940).
    (deferred,) = report["deferred"]
    assert deferred["name"] == "equivariant_c4_wider"
    assert deferred["reason"] == (
        "never evaluated: the original run stopped after 7 of 10 epochs, with no recorded time"
    )


@pytest.mark.parametrize("stage", ["tune", "round3"])
def test_main_refuses_to_overwrite_input(stage, input_and_alias, tmp_path, monkeypatch, capsys):
    source, out = input_and_alias
    before = source.read_bytes()
    monkeypatch.setattr(script, "_ref", lambda *args: pytest.fail("dataset loaded"))
    monkeypatch.setattr("sys.argv", [
        "finish_broader_search.py", "--stage", stage, "--data-root", str(tmp_path),
        "--test-root", str(tmp_path), "--round3-json", str(source), "--out", str(out),
    ])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())
    assert exc.value.code == 2
    assert "--out and --round3-json must be different files" in capsys.readouterr().err
    assert source.read_bytes() == before


@pytest.mark.parametrize(
    "decision, accuracy, best_family, changed",
    [
        # Switching to a named preset clears the CNN's sizes and updates the name.
        ({"architecture": {"family": "resnet", "name": "resnet18"}}, {"cnn": 0.8, "resnet": 0.9}, "resnet", True),
        ({"architecture": {"family": "resnet", "name": "resnet18"}}, {"cnn": 0.9, "resnet": 0.8}, "cnn", False),
        ({"training": {"augment": True}}, {"cnn": 0.8, "resnet": 0.9}, "cnn", False),
    ],
    ids=["switch-wins", "switch-loses", "training-only"],
)
def test_tune_records_the_architecture_behind_the_test_numbers(
    tmp_path, monkeypatch, decision, accuracy, best_family, changed
):
    # The tune output named only the starting `winner`, so when the planner
    # switched the architecture the test numbers belonged to an unnamed model.
    from dlens.agents._scripted_planner import make_scripted_planner_model
    from dlens.schemas._downstream import TrainResult

    n = 30
    trained = []

    class FakeTrain:
        def __init__(self, output_root, seed):
            self.root = tmp_path / "runs"
            self.root.mkdir(exist_ok=True)

        def train(self, dataset, arch, cfg):
            trained.append(arch.family.value)
            path = self.root / f"run{len(trained)}.txt"
            path.write_text(str(accuracy[arch.family.value]))
            return TrainResult(run_id=str(len(trained)), weights_path=str(path),
                               backend="fake", num_classes=3,
                               metrics={"train_accuracy": 1.0})

    class FakeInfer:
        def infer(self, weights_path, dataset):
            k = round(float(open(weights_path).read()) * n)
            y = [i % 3 for i in range(n)]
            p = [t if i < k else (t + 1) % 3 for i, t in enumerate(y)]
            return InferResult(run_id="i", num_samples=n, num_classes=3, predictions=p,
                               true_labels=y, accuracy=k / n, backend="fake")

    dataset = DatasetRef(root=str(tmp_path), class_names=["no_sub", "cdm", "axion"],
                         image_shape=(150, 150), num_samples=n)
    action = "design_model" if "architecture" in decision else "train"
    monkeypatch.setattr(script, "_ref", lambda root, classes: dataset)
    monkeypatch.setattr(_torch_backends, "TorchTrainBackend", FakeTrain)
    monkeypatch.setattr(_torch_backends, "TorchInferBackend", FakeInfer)
    monkeypatch.setattr("dlens.config.build_llm", lambda model_id=None: make_scripted_planner_model(
        [{"action": action, "rationale": "scripted", "updated_params": decision}]))
    out_path = tmp_path / "tune.json"
    monkeypatch.setattr("sys.argv", [
        "finish_broader_search.py", "--stage", "tune", "--data-root", str(tmp_path),
        "--test-root", str(tmp_path), "--tune-iterations", "3", "--out", str(out_path),
    ])

    assert asyncio.run(script.main()) == 0
    out = json.loads(out_path.read_text())

    assert trained[0] == "cnn" and len(trained) == 2
    assert out["winner"]["name"] == script.INCUMBENT[0]
    assert out["winner"]["family"] == "cnn"
    assert out["best_architecture"] == ("resnet18" if changed else script.INCUMBENT[0])
    assert out["best_architecture_spec"]["family"] == best_family
    assert out["architecture_changed"] is changed
    # The reported test numbers are those of the model named above.
    assert out["test"]["test_accuracy"] == accuracy[best_family]
    if not changed:
        assert out["best_architecture_spec"] == out["winner"]


@pytest.mark.parametrize(
    "case, error",
    [
        ("unfinished", "round3_winner"),
        ("wrong-stage", "expected round3 output"),
        ("foreign", "resnet_s3_w128"),
        ("complete", None),
        ("incumbent", None),
    ],
)
def test_tune_checks_round3_before_training(tmp_path, monkeypatch, case, error):
    rows = [
        {"name": name, "family": family, "val_accuracy": 0.8}
        for name, family, *_ in script.ROUND3
    ]
    rows[1]["val_accuracy"] = 0.85 if case == "incumbent" else 0.95
    report = {"stage": "round3", "round3_winner": rows[1]["name"], "results": rows}
    if case == "unfinished":
        report = {"stage": "round3", "results": rows[:1]}
    elif case == "wrong-stage":
        report = {"stage": "tune", "seed": 0}
    elif case == "foreign":
        # Even a losing candidate must belong to this search.
        rows[0]["name"] = "resnet_s3_w128"

    (tmp_path / "test").mkdir()
    path = tmp_path / "search.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    dataset = DatasetRef(
        root=str(tmp_path), class_names=["no_sub", "cdm", "axion"],
        image_shape=(150, 150), num_samples=6,
    )

    class TuningStarted(Exception):
        pass

    class StubLoop:
        def __init__(self, **kwargs):
            pass

        async def run(self, *, architecture, **kwargs):
            raise TuningStarted(architecture.name)

    monkeypatch.setattr(script, "_ref", lambda root, classes: dataset)
    monkeypatch.setattr("dlens.config.build_llm", lambda model_id: None)
    monkeypatch.setattr("dlens.agents._experiment_loop.ExperimentLoop", StubLoop)
    monkeypatch.setattr("sys.argv", [
        "finish_broader_search.py", "--stage", "tune", "--data-root", str(tmp_path),
        "--test-root", str(tmp_path / "test"), "--round3-json", str(path),
        "--out", str(tmp_path / "tune.json"),
    ])

    if error:
        with pytest.raises(SystemExit) as exc:
            asyncio.run(script.main())
        assert str(path) in str(exc.value)
        assert error in str(exc.value)
    else:
        with pytest.raises(TuningStarted) as started:
            asyncio.run(script.main())
        assert str(started.value) == (script.INCUMBENT[0] if case == "incumbent" else rows[1]["name"])


@pytest.mark.parametrize(
    "flag, value, message",
    [
        ("--candidate-epochs", "0", "--candidate-epochs: must be between 1 and 1000"),
        ("--candidate-epochs", "1001", "--candidate-epochs: must be between 1 and 1000"),
        ("--tune-epochs", "0", "--tune-epochs: must be between 1 and 1000"),
        ("--tune-epochs", "1001", "--tune-epochs: must be between 1 and 1000"),
        ("--tune-iterations", "0", "--tune-iterations: must be at least 1"),
        ("--classes", "", "--classes must contain unique, nonempty class names"),
        ("--classes", "no_sub,,cdm", "--classes must contain unique, nonempty class names"),
        ("--classes", "no_sub,cdm,no_sub", "--classes must contain unique, nonempty class names"),
    ],
)
def test_invalid_arguments_fail_before_work(
    monkeypatch, tmp_path, capsys, flag, value, message
):
    """Invalid numeric and class arguments stop before data processing."""
    out = tmp_path / "output.json"
    class DatasetCheckReached(Exception):
        pass

    import dlens.tools._training as training_mod

    def stop_at_dataset_check(*args, **kwargs):
        raise DatasetCheckReached

    monkeypatch.setattr(
        training_mod, "require_distinct_dirs", stop_at_dataset_check
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "finish_broader_search.py",
            "--stage",
            "round3",
            "--data-root",
            str(tmp_path),
            "--out",
            str(out),
            flag,
            value,
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(script.main())

    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    "stage, flag, value",
    [
        ("round3", "--candidate-epochs", "1"),
        ("round3", "--candidate-epochs", "1000"),
        ("tune", "--tune-epochs", "1"),
        ("tune", "--tune-epochs", "1000"),
        ("tune", "--tune-iterations", "1"),
    ],
)
def test_valid_numeric_boundaries_pass_validation(
    monkeypatch, tmp_path, stage, flag, value
):
    """Valid numeric boundaries pass CLI validation before data processing."""

    class DatasetCheckReached(Exception):
        pass

    import dlens.tools._training as training_mod

    def stop_after_validation(*args, **kwargs):
        raise DatasetCheckReached

    test_root = tmp_path / "test"
    test_root.mkdir()

    monkeypatch.setattr(
        training_mod, "require_distinct_dirs", stop_after_validation
    )

    argv = [
        "finish_broader_search.py",
        "--stage", stage,
        "--data-root", str(tmp_path),
        "--out", str(tmp_path / "output.json"),
        flag, value,
    ]
    if stage == "tune":
        argv.extend(["--test-root", str(test_root)])

    monkeypatch.setattr("sys.argv", argv)

    with pytest.raises(DatasetCheckReached):
        asyncio.run(script.main())


def _tuning_state(architecture, accuracies):
    from dlens.schemas._downstream import AnalysisResult, TrainResult
    from dlens.schemas._experiment import ExperimentRun, ExperimentState

    runs = []
    for i, acc in enumerate(accuracies):
        runs.append(ExperimentRun(
            iteration=i, architecture=architecture,
            train_result=TrainResult(run_id=str(i), weights_path=f"w{i}.pt",
                                     backend="fake", num_classes=3,
                                     metrics={"train_accuracy": 1.0}),
            infer_result=InferResult(
                run_id=str(i), num_samples=3, num_classes=3,
                predictions=[0, 1, 2], probabilities=[[1.0, 0.0, 0.0]] * 3,
                true_labels=[0, 1, 2], accuracy=acc, backend="fake"),
            analysis_result=AnalysisResult(
                accuracy=acc or 0.0, macro_auc=None,
                confusion_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                per_class={}, summary="fake"),
        ))
    return ExperimentState(hypothesis="tune", runs=runs)


def _run_tune_failure(tmp_path, monkeypatch, loop_run, infer=None, ref=None):
    """Drive --stage tune with a stub loop; return (exit, out, partial, ref_roots)."""
    (tmp_path / "test").mkdir(exist_ok=True)
    dataset = DatasetRef(root=str(tmp_path), class_names=["no_sub", "cdm", "axion"],
                         image_shape=(150, 150), num_samples=6)
    ref_roots = []

    def recording_ref(root, classes):
        ref_roots.append(root)
        if ref is not None:
            return ref(root, classes, dataset)
        return dataset

    class StubLoop:
        def __init__(self, **kwargs):
            pass

        async def run(self, *, architecture, **kwargs):
            return await loop_run(architecture)

    class StubInfer:
        def infer(self, weights_path, dataset):
            if infer is not None:
                return infer(weights_path, dataset)
            raise AssertionError("test evaluation must not run")

    monkeypatch.setattr(script, "_ref", recording_ref)
    monkeypatch.setattr(_torch_backends, "TorchTrainBackend", lambda **kw: object())
    monkeypatch.setattr(_torch_backends, "TorchInferBackend", StubInfer)
    monkeypatch.setattr("dlens.config.build_llm", lambda model_id=None: None)
    monkeypatch.setattr("dlens.agents._experiment_loop.ExperimentLoop", StubLoop)
    out = tmp_path / "tune.json"
    out.write_bytes(b"previous completed result")
    monkeypatch.setattr("sys.argv", [
        "finish_broader_search.py", "--stage", "tune", "--data-root", str(tmp_path),
        "--test-root", str(tmp_path / "test"), "--seed", "1", "--out", str(out),
    ])
    return asyncio.run(script.main()), out, tmp_path / "tune.partial.json", ref_roots


@pytest.mark.parametrize(
    "case, accuracies, error_type, original, traceback_expected",
    [
        ("planner-call-1", [0.8], "PlannerCallError", ConnectionError, False),
        ("planner-call-2", [0.9, 0.8], "PlannerCallError", ConnectionError, False),
        ("second-run-training", [0.8], "RunFailedError", RuntimeError, True),
    ],
)
def test_tune_loop_failure_saves_partial(
    tmp_path, monkeypatch, capsys, case, accuracies, error_type, original,
    traceback_expected,
):
    from dlens.agents import _experiment_loop as loop_mod

    async def fail(architecture):
        state = _tuning_state(architecture, accuracies)
        raise getattr(loop_mod, error_type)(
            "loop failed", state=state) from original("original failure")

    code, out, partial, ref_roots = _run_tune_failure(tmp_path, monkeypatch, fail)
    assert code == 1
    assert out.read_bytes() == b"previous completed result"
    # The held-out test folder is never read on a loop failure.
    assert str(tmp_path / "test") not in ref_roots
    saved = json.loads(partial.read_text())
    assert saved["stage"] == "tune" and saved["seed"] == 1
    assert saved["winner"]["name"] == script.INCUMBENT[0]
    assert saved["search_val_accuracy"] == script.INCUMBENT[4]
    assert saved["completed"] is False
    assert saved["error_class"] == original.__name__
    assert saved["best_iteration"] == accuracies.index(max(accuracies))
    assert len(saved["tuning"]["runs"]) == len(accuracies)
    raw = partial.read_text()
    for leaked in ("predictions", "probabilities", "true_labels"):
        assert leaked not in raw
    err = capsys.readouterr().err
    # A local error prints its traceback (here just the chained original, which
    # has no frames of its own); a planner call error prints none of it.
    assert ("original failure" in err) is traceback_expected


@pytest.mark.parametrize("where", ["test-folder", "test-evaluation"])
def test_tune_post_tuning_failure_saves_all_runs(tmp_path, monkeypatch, capsys, where):
    async def succeed(architecture):
        return _tuning_state(architecture, [0.8, 0.9])

    def bad_ref(root, classes, dataset):
        if root == str(tmp_path / "test"):
            raise ValueError("no images for class axion")
        return dataset

    def bad_infer(weights_path, dataset):
        raise RuntimeError("test evaluation failed")

    code, out, partial, ref_roots = _run_tune_failure(
        tmp_path, monkeypatch, succeed,
        infer=bad_infer if where == "test-evaluation" else None,
        ref=bad_ref if where == "test-folder" else None,
    )
    assert code == 1
    assert out.read_bytes() == b"previous completed result"
    saved = json.loads(partial.read_text())
    assert saved["completed"] is False
    assert saved["error_class"] == (
        "ValueError" if where == "test-folder" else "RuntimeError")
    assert saved["best_iteration"] == 1
    assert len(saved["tuning"]["runs"]) == 2
    raw = partial.read_text()
    for leaked in ("predictions", "probabilities", "true_labels"):
        assert leaked not in raw
    assert "Traceback" in capsys.readouterr().err


def test_tune_first_training_failure_stays_as_is(tmp_path, monkeypatch):
    # No finished run exists, so nothing is lost and no partial is written.
    async def fail(architecture):
        raise RuntimeError("first training failed")

    with pytest.raises(RuntimeError, match="first training failed"):
        _run_tune_failure(tmp_path, monkeypatch, fail)
    assert (tmp_path / "tune.json").read_bytes() == b"previous completed result"
    assert not (tmp_path / "tune.partial.json").exists()
