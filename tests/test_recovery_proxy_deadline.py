"""_RecordingTrainBackend must forward deadline/_output_root (#893)."""

from __future__ import annotations

import time
import types

from dlens.agents._architecture_search import ArchitectureSearch
from dlens.schemas._downstream import DatasetRef
from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig
from dlens.tools._inference import MockInferBackend
from scripts.run_recovery_search_comparison import _RecordingTrainBackend


class _RecordingFakeBackend:
    """Fake inner backend recording deadline kwargs and _output_root."""

    def __init__(self, output_root):
        self._output_root = output_root
        self.calls = []

    def train(self, dataset, architecture, config, **kwargs):
        self.calls.append(
            {
                "name": architecture.name,
                "epochs": config.epochs,
                "kwargs": kwargs,
                "output_root": self._output_root,
            }
        )
        return types.SimpleNamespace(
            weights_path=f"{self._output_root}/{architecture.name}@{config.epochs}",
            metrics={},
        )


def _spec(name="cand_a"):
    return ArchitectureSpec(name=name, family="cnn", input_shape=(150, 150))


def _dataset():
    return DatasetRef(root="unused", class_names=["no_sub", "cdm", "axion"],
                      image_shape=(150, 150))


def test_proxy_forwards_deadline_and_output_root_and_skips_probe_recording(tmp_path):
    runs_root = str(tmp_path / "runs")
    inner = _RecordingFakeBackend(runs_root)
    proxy = _RecordingTrainBackend(inner)
    # Generator/judge are never called here; passing stubs keeps the test
    # offline (the defaults build a real LLM client, needing credentials).
    search = ArchitectureSearch(
        generator=types.SimpleNamespace(),
        judge=types.SimpleNamespace(),
        train_backend=proxy,
        infer_backend=MockInferBackend(),
        time_cap_s=60.0,
        probe_cost=True,
    )
    spec = _spec()
    dataset = _dataset()

    # Probe: deadline reaches inner, writes under temp dir, root restored,
    # and the probe checkpoint is not recorded.
    before = time.monotonic()
    search._probe_candidates([spec], dataset, {}, rnd=1)
    assert len(inner.calls) == 1
    probe_call = inner.calls[0]
    assert probe_call["epochs"] == 1
    assert before + 60.0 <= probe_call["kwargs"]["deadline"] <= time.monotonic() + 60.0
    assert "dlens_probe_" in probe_call["output_root"]
    assert inner._output_root == runs_root
    assert proxy._output_root == runs_root
    assert proxy.weights_by_key == {}
    assert proxy.last_weights_by_name == {}

    # Rung call through _train_with_cap: deadline forwarded, recorded.
    cfg = TrainingConfig(loss="cross_entropy", epochs=4, batch_size=32)
    deadline = time.monotonic() + 60.0
    search._train_with_cap(dataset, spec, cfg, deadline)
    assert inner.calls[1]["kwargs"] == {"deadline": deadline}
    assert inner.calls[1]["output_root"] == runs_root
    assert proxy.weights_by_key == {("cand_a", 4): f"{runs_root}/cand_a@4"}
    assert proxy.last_weights_by_name == {"cand_a": f"{runs_root}/cand_a@4"}

    # No deadline set: inner is called without the kwarg at all.
    search._train_with_cap(dataset, spec, cfg, None)
    assert inner.calls[2]["kwargs"] == {}


def test_proxy_does_not_record_timed_out_training(tmp_path):
    runs_root = str(tmp_path / "runs")
    inner = _RecordingFakeBackend(runs_root)
    proxy = _RecordingTrainBackend(inner)
    spec = _spec()
    dataset = _dataset()
    cfg = TrainingConfig(loss="cross_entropy", epochs=4, batch_size=32)

    # Finished training (no timed_out key) is recorded.
    proxy.train(dataset, spec, cfg)
    finished = f"{runs_root}/cand_a@4"
    assert proxy.weights_by_key == {("cand_a", 4): finished}
    assert proxy.last_weights_by_name == {"cand_a": finished}

    # A timed-out retrain at the same budget must not replace it.
    inner.train = lambda *a, **k: types.SimpleNamespace(
        weights_path=f"{runs_root}/cand_a@4-timeout",
        metrics={"timed_out": 1.0},
    )
    proxy.train(dataset, spec, cfg)
    assert proxy.weights_by_key == {("cand_a", 4): finished}
    assert proxy.last_weights_by_name == {"cand_a": finished}

    # timed_out=0.0 is a finished run and is recorded again.
    inner.train = lambda *a, **k: types.SimpleNamespace(
        weights_path=f"{runs_root}/cand_a@4-rerun",
        metrics={"timed_out": 0.0},
    )
    proxy.train(dataset, spec, cfg)
    assert proxy.weights_by_key == {("cand_a", 4): f"{runs_root}/cand_a@4-rerun"}
    assert proxy.last_weights_by_name == {"cand_a": f"{runs_root}/cand_a@4-rerun"}
