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
