
"""Home-directory expansion regressions for nine CLI path flags (#1020)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import dlens.agents._architecture_search as search_module
import dlens.agents._models as models_module
from scripts import (
    finish_broader_search,
    run_ai_scientist,
    run_classification,
    run_experiment_loop,
    run_judge_reliability,
    run_multi_seed,
    run_paper_experiment,
    run_search_validity,
    run_two_stage_eval,
)

from dlens.tools import _torch_backends

class _ReachedRef(Exception):
    """Stop execution after startup validation reaches dataset loading."""


class _ReachedBackend(Exception):
    """Stop execution after the paper runner validates --test-root."""


class _ReachedOutput(Exception):
    """Stop execution after finish_broader_search creates its output parent."""


@pytest.fixture
def home_and_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    cwd = tmp_path / "work"
    home.mkdir()
    cwd.mkdir()

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(cwd)
    return home, cwd


def _make_dataset(root: Path, *splits: str) -> None:
    for split in splits:
        directory = root / split
        directory.mkdir(parents=True)
        for name in ("no_sub", "cdm", "axion"):
            np.save(directory / f"{name}_0.npy", np.zeros((150, 150), dtype="float32"))


def _stop_at_ref(*args, **kwargs):
    raise _ReachedRef


def _dataset_ref(root: Path):
    from dlens.schemas._downstream import DatasetRef

    return DatasetRef(
        root=str(root),
        class_names=["no_sub", "cdm", "axion"],
        image_shape=(150, 150),
        num_samples=3,
    )


@pytest.mark.parametrize(
    "module, flag, needs_test_root",
    [
        (run_classification, "--data-root", False),
        (run_ai_scientist, "--data-root", False),
        (run_paper_experiment, "--data-root", True),
    ],
    ids=["classification-data-root", "ai-scientist-data-root", "paper-data-root"],
)
def test_runner_expands_data_root(
    home_and_cwd, monkeypatch, module, flag, needs_test_root
):
    home, _ = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train", "val")
    test_root = home / "test"
    if needs_test_root:
        _make_dataset(test_root, "test")

    monkeypatch.setattr(module, "_ref", _stop_at_ref)
    argv = [Path(module.__file__).name, flag, "~/data"]
    if needs_test_root:
        argv.extend(["--test-root", str(test_root)])
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(_ReachedRef):
        asyncio.run(module.main())


@pytest.mark.parametrize(
    "module, extra_args",
    [
        (run_classification, []),
        (run_ai_scientist, []),
        (run_paper_experiment, ["--test-root", "~/test"]),
    ],
    ids=["classification-out-json", "ai-scientist-out-json", "paper-out-json"],
)
def test_runner_expands_out_json(home_and_cwd, monkeypatch, module, extra_args):
    home, cwd = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train", "val", "test")
    if module is run_paper_experiment:
        (home / "test").mkdir()

    monkeypatch.setattr(module, "_ref", _stop_at_ref)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            Path(module.__file__).name,
            "--data-root", str(data_root),
            *extra_args,
            "--out-json", "~/results/run.json",
        ],
    )

    with pytest.raises(_ReachedRef):
        asyncio.run(module.main())

    assert (home / "results").is_dir()
    assert list(cwd.iterdir()) == []


def test_paper_experiment_expands_test_root(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train", "val")
    _make_dataset(home / "test", "test")

    dataset = _dataset_ref(data_root)
    monkeypatch.setattr(run_paper_experiment, "_ref", lambda *args: dataset)
    monkeypatch.setattr(
        run_paper_experiment, "build_llm",
        lambda: SimpleNamespace(model_name="gpt-5.2"),
    )
    monkeypatch.setattr(
        run_paper_experiment, "_llm_model_id", lambda: "gpt-5.2"
    )
    monkeypatch.setattr(
        run_paper_experiment,
        "ArchitectureGenerator",
        lambda **kwargs: (_ for _ in ()).throw(_ReachedBackend()),
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_paper_experiment.py",
            "--data-root", str(data_root),
            "--test-root", "~/test",
        ],
    )

    with pytest.raises(_ReachedBackend):
        asyncio.run(run_paper_experiment.main())

    assert list(cwd.iterdir()) == []


def test_finish_broader_search_expands_round3_json(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train", "val")
    (home / "round3.json").write_text("{", encoding="utf-8")

    dataset = _dataset_ref(data_root)
    monkeypatch.setattr(finish_broader_search, "_ref", lambda *args: dataset)
    monkeypatch.setattr(
        _torch_backends, "TorchTrainBackend", lambda **kwargs: object()
    )
    monkeypatch.setattr(_torch_backends, "TorchInferBackend", lambda: object())
    monkeypatch.setattr(
        finish_broader_search, "_spec",
        lambda *args: SimpleNamespace(name="stub"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "finish_broader_search.py",
            "--stage", "tune",
            "--data-root", str(data_root),
            "--test-root", str(home / "test"),
            "--round3-json", "~/round3.json",
            "--out", str(home / "output.json"),
        ],
    )
    (home / "test").mkdir()

    with pytest.raises(json.JSONDecodeError):
        asyncio.run(finish_broader_search.main())

    assert list(cwd.iterdir()) == []


def test_finish_broader_search_expands_out(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train", "val")

    dataset = _dataset_ref(data_root)
    monkeypatch.setattr(finish_broader_search, "_ref", lambda *args: dataset)
    monkeypatch.setattr(
        _torch_backends, "TorchTrainBackend",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        _torch_backends, "TorchInferBackend",
        lambda: object(),
    )
    monkeypatch.setattr(
        finish_broader_search,
        "_spec",
        lambda *args, **kwargs: (_ for _ in ()).throw(_ReachedOutput()),
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "finish_broader_search.py",
            "--stage", "round3",
            "--data-root", str(data_root),
            "--out", "~/results/round3.json",
        ],
    )

    with pytest.raises(_ReachedOutput):
        asyncio.run(finish_broader_search.main())

    assert (home / "results").is_dir()
    assert list(cwd.iterdir()) == []

# --- #1173: ten path flags across five more runner scripts -------------------

def test_experiment_loop_expands_data_root(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    _make_dataset(home / "data", "train_small", "val")

    def stop(*args, **kwargs):
        raise _ReachedBackend(kwargs.get("output_root"))

    monkeypatch.setattr(run_experiment_loop, "TorchTrainBackend", stop)
    monkeypatch.setattr(run_experiment_loop, "TorchInferBackend", lambda *a, **kw: None)
    monkeypatch.setattr(
        sys, "argv", ["run_experiment_loop.py", "--data-root=~/data", "--strategy", "random"]
    )

    with pytest.raises(_ReachedBackend) as exc:
        asyncio.run(run_experiment_loop.main())

    assert Path(str(exc.value)).parent == home / "data"
    assert list(cwd.iterdir()) == []


def test_experiment_loop_expands_out_json(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train_small", "val")

    def stop(*args, **kwargs):
        raise _ReachedBackend()

    monkeypatch.setattr(run_experiment_loop, "TorchTrainBackend", stop)
    monkeypatch.setattr(run_experiment_loop, "TorchInferBackend", lambda *a, **kw: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            f"--data-root={data_root}",
            "--strategy", "random",
            "--out-json=~/results/traj.json",
        ],
    )

    with pytest.raises(_ReachedBackend):
        asyncio.run(run_experiment_loop.main())

    assert (home / "results").is_dir()
    assert list(cwd.iterdir()) == []


@pytest.mark.parametrize(
    "flag, filename",
    [
        ("--train-manifest", "train_manifest.json"),
        ("--val-manifest", "val_manifest.json"),
    ],
    ids=["exp-loop-train-manifest", "exp-loop-val-manifest"],
)
def test_experiment_loop_expands_manifests(home_and_cwd, monkeypatch, tmp_path, flag, filename):
    home, cwd = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train_small", "val")
    for path in (data_root / "val").glob("*.npy"):
        np.save(path, np.ones((150, 150), dtype="float32"))
    manifest_file = home / filename
    manifest_file.write_text("{}\n", encoding="utf-8")
    seen: list[str] = []

    def record_manifest(p, fl, manifest_arg, data_ref):
        seen.append(manifest_arg)
        return None

    def stop(*args, **kwargs):
        raise _ReachedBackend()

    monkeypatch.setattr(run_experiment_loop, "_load_matching_manifest", record_manifest)
    monkeypatch.setattr(run_experiment_loop, "TorchTrainBackend", stop)
    monkeypatch.setattr(run_experiment_loop, "TorchInferBackend", lambda *a, **kw: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            f"--data-root={data_root}",
            "--strategy", "random",
            "--write-run-manifest",
            f"--out-json={tmp_path / filename}",
            f"{flag}=~/{filename}",
        ],
    )

    with pytest.raises(_ReachedBackend):
        asyncio.run(run_experiment_loop.main())

    assert [Path(path) for path in seen] == [manifest_file]
    assert list(cwd.iterdir()) == []


@pytest.mark.parametrize(
    "use_tilde_data, use_tilde_test",
    [(True, False), (False, True)],
    ids=["multi-seed-data-root", "multi-seed-test-root"],
)
def test_multi_seed_expands_roots(home_and_cwd, monkeypatch, use_tilde_data, use_tilde_test):
    home, cwd = home_and_cwd
    data_root = home / "data"
    test_root = home / "test"
    _make_dataset(data_root, "train", "val")
    _make_dataset(test_root, "test")
    recorded: dict[str, str] = {}

    async def fake_tune_and_test(**kwargs):
        recorded["test_root"] = str(kwargs.get("test_root", ""))
        raise _ReachedBackend()

    monkeypatch.setattr(run_multi_seed, "build_llm", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(run_multi_seed, "_llm_model_id", lambda *a, **kw: "mock-model", raising=False)
    monkeypatch.setattr(run_multi_seed, "tune_and_test", fake_tune_and_test)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_multi_seed.py",
            f"--data-root={'~/data' if use_tilde_data else data_root}",
            f"--test-root={'~/test' if use_tilde_test else test_root}",
            f"--artifact-root={home / 'artifacts'}",
        ],
    )

    with pytest.raises(_ReachedBackend):
        asyncio.run(run_multi_seed.main())

    assert Path(recorded["test_root"]) == test_root
    assert list(cwd.iterdir()) == []


def test_search_validity_expands_out(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    data_root = home / "data"
    _make_dataset(data_root, "train_small", "val")
    source = home / "source.json"
    source.write_text(
        json.dumps(
            {
                "candidates": [
                    {"name": "cnn_0", "family": "cnn", "depths": [1, 1], "widths": [8, 8]},
                    {"name": "cnn_1", "family": "cnn", "depths": [1, 1], "widths": [8, 16]},
                ],
                "judge_ranking": [0, 1],
                "rounds": [[{"name": "cnn_0", "val_accuracy": 0.5}]],
            }
        ),
        encoding="utf-8",
    )

    def stop(*args, **kwargs):
        raise _ReachedOutput()

    monkeypatch.setattr(_torch_backends.TorchTrainBackend, "train", stop)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_search_validity.py",
            "--mode", "e3b",
            f"--source={source}",
            f"--data-root={data_root}",
            "--epochs", "1",
            "--out=~/sv_out/result.json",
        ],
    )

    with pytest.raises(_ReachedOutput):
        run_search_validity.main()

    assert (home / "sv_out").is_dir()
    assert list(cwd.iterdir()) == []


@pytest.mark.parametrize("flag", ["--out", "--source"], ids=["judge-out", "judge-source"])
def test_judge_reliability_expands_paths(home_and_cwd, monkeypatch, flag):
    home, cwd = home_and_cwd
    names = [f"cnn_{i}" for i in range(10)]
    source = home / "metrics.json"
    source.write_text(
        json.dumps(
            {
                "candidates": [
                    {"name": n, "family": "cnn", "depths": [1, 1], "widths": [8, 8 + i]}
                    for i, n in enumerate(names)
                ],
                "judge_ranking": [],
            }
        ),
        encoding="utf-8",
    )
    out = home / "e2.json"

    class _StubJudge:
        def __init__(self, **kwargs):
            pass

        async def arun(self, prompt):
            return SimpleNamespace(
                output=SimpleNamespace(ranking=list(range(10)), reasoning="")
            )

    monkeypatch.setattr(search_module, "ArchitectureJudge", _StubJudge)
    monkeypatch.setattr(models_module, "OpenAIModel", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_judge_reliability.py",
            f"--out={'~/e2.json' if flag == '--out' else out}",
            "--trials", "1",
            f"--source={'~/metrics.json' if flag == '--source' else source}",
        ],
    )

    assert asyncio.run(run_judge_reliability.main()) == 0
    assert out.is_file()
    assert list(cwd.iterdir()) == []


def test_two_stage_eval_expands_out_dir(home_and_cwd, monkeypatch):
    home, cwd = home_and_cwd
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_two_stage_eval.py",
            "--out-dir=~/two_stage_out",
            "--offline",
            "--prompts", "Model_I_no_sub",
        ],
    )

    assert asyncio.run(run_two_stage_eval.main()) == 0
    assert (home / "two_stage_out").is_dir()
    assert list(cwd.iterdir()) == []
