import asyncio
import importlib.util
import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from dlens.schemas._downstream import DatasetRef
from dlens.tools import _dataset_plan
from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_experiment_loop.py"


class _ReachedRef(RuntimeError):
    pass


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "_test_run_experiment_loop_args", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _distinct_file_hashes(root, class_names):
    """Stand-in per-file hashes that differ per folder, so no copy is reported (#1013)."""
    return {"no_sub_0.npy": sha256(str(root).encode()).hexdigest()}


def _patch_ref(monkeypatch, module, ref_calls):
    def stop_at_ref(*args, **kwargs):
        ref_calls.append((args, kwargs))
        raise _ReachedRef

    monkeypatch.setattr(module, "_ref", stop_at_ref)


def test_out_json_existing_directory_fails_before_ref(monkeypatch, tmp_path, capsys):
    data_root = tmp_path / "data"
    data_root.mkdir()
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--strategy",
            "random",
            "--out-json",
            str(out_dir),
        ],
    )

    module = _load_script()
    ref_calls = []
    _patch_ref(monkeypatch, module, ref_calls)

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert f"argument --out-json: {out_dir} is a directory" in error
    assert "pass a file path" in error
    assert not ref_calls
    assert out_dir.is_dir()
    assert not (out_dir / "experiment_loop_random.json").exists()


@pytest.fixture(params=["custom", "react", "random", "tree"])
def loop_output(request, tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    strategy = "react" if request.param == "custom" else request.param
    argv = ["run_experiment_loop.py", "--data-root", str(data_root), "--strategy", strategy]
    if request.param == "custom":
        out = tmp_path / "nested" / "trajectory.json"
        argv += ["--out-json", str(out)]
    else:
        out = data_root / {
            "react": "experiment_loop_trajectory.json",
            "random": "experiment_loop_random.json",
            "tree": "experiment_loop_tree.json",
        }[strategy]
    return out, argv


@pytest.mark.parametrize("write_manifest", [False, True], ids=["without-manifest", "with-manifest"])
@pytest.mark.parametrize("occupied", ["both", "trajectory", "manifest"])
def test_occupied_output_fails_before_ref(
    monkeypatch, tmp_path, capsys, loop_output, write_manifest, occupied,
):
    out, argv = loop_output
    manifest = out.with_suffix(".run_manifest.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    trajectory_bytes = b'{"completed": true, "runs": []}\n'
    manifest_bytes = json.dumps({
        "stage_records": [{
            "stage": "trajectory", "path": out.name,
            "sha256": sha256(trajectory_bytes).hexdigest(),
        }],
    }).encode("utf-8")
    existing = {}
    if occupied in ("both", "trajectory"):
        existing[out] = trajectory_bytes
    if occupied in ("both", "manifest"):
        existing[manifest] = manifest_bytes
    for path, contents in existing.items():
        path.write_bytes(contents)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    module = _load_script()
    ref_calls = []
    _patch_ref(monkeypatch, module, ref_calls)
    monkeypatch.setattr(sys, "argv", argv + (["--write-run-manifest"] if write_manifest else []))
    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert str(out if out in existing else manifest) in error
    assert "already exists" in error
    assert "new output path" in error
    assert not ref_calls
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("write_manifest", [False, True], ids=["without-manifest", "with-manifest"])
def test_free_output_reaches_ref(monkeypatch, loop_output, write_manifest):
    out, argv = loop_output
    module = _load_script()
    ref_calls = []
    _patch_ref(monkeypatch, module, ref_calls)
    monkeypatch.setattr(sys, "argv", argv + (["--write-run-manifest"] if write_manifest else []))

    with pytest.raises(_ReachedRef):
        asyncio.run(module.main())

    assert len(ref_calls) == 1
    assert not out.exists()
    assert not out.with_suffix(".run_manifest.json").exists()


@pytest.mark.parametrize("epochs", [0, 1001])
def test_epochs_outside_supported_range_fail_before_ref(
    monkeypatch, tmp_path, capsys, epochs
):
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--strategy",
            "random",
            "--epochs",
            str(epochs),
        ],
    )

    module = _load_script()
    ref_calls = []
    _patch_ref(monkeypatch, module, ref_calls)

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert "argument --epochs: must be between 1 and 1000" in error
    assert f"(got {epochs})" in error
    assert not ref_calls
    assert not (data_root / "experiment_loop_random.json").exists()


def test_max_iterations_zero_fails_before_ref(monkeypatch, tmp_path, capsys):
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--strategy",
            "random",
            "--max-iterations",
            "0",
        ],
    )

    module = _load_script()
    ref_calls = []
    _patch_ref(monkeypatch, module, ref_calls)

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())

    assert exc_info.value.code == 2
    assert "--max-iterations must be >= 1" in capsys.readouterr().err
    assert not ref_calls
    assert not (data_root / "experiment_loop_random.json").exists()


def test_mistyped_data_root_fails_without_creating_typo(monkeypatch, tmp_path, capsys):
    typo = tmp_path / "data_typo"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(typo),
            "--strategy",
            "random",
        ],
    )

    module = _load_script()
    ref_calls = []
    _patch_ref(monkeypatch, module, ref_calls)

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())

    assert exc_info.value.code == 2
    assert f"--data-root does not exist or is not a directory: {typo}" in (
        capsys.readouterr().err
    )
    assert not ref_calls
    assert not typo.exists()


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--epochs", "1"),
        ("--epochs", "1000"),
        ("--max-iterations", "1"),
    ],
)
def test_valid_boundaries_reach_ref(monkeypatch, tmp_path, flag, value):
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--strategy",
            "random",
            flag,
            value,
        ],
    )

    module = _load_script()
    ref_calls = []
    _patch_ref(monkeypatch, module, ref_calls)

    with pytest.raises(_ReachedRef):
        asyncio.run(module.main())

    assert len(ref_calls) == 1


def test_planner_api_error_writes_partial_json_and_exits_1(monkeypatch, tmp_path, capsys):
    data_root = tmp_path / "data"
    data_root.mkdir()
    out = tmp_path / "partial.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--out-json",
            str(out),
            "--write-run-manifest",
        ],
    )

    llm_calls = 0

    def rate_limited_llm(messages, info):
        nonlocal llm_calls
        llm_calls += 1
        if llm_calls == 2:
            raise ModelHTTPError(
                status_code=429, model_name="fake", body="secret-request-detail"
            )
        decision = {"action": "train", "rationale": "x", "updated_params": {"dropout": 0.3}}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, decision)])

    module = _load_script()
    monkeypatch.setattr(
        module,
        "_ref",
        lambda path, classes: DatasetRef(
            root=path, class_names=classes, image_shape=(8, 8), num_samples=12
        ),
    )
    monkeypatch.setattr(module, "OpenAIModel", lambda model_name: FunctionModel(rate_limited_llm))
    monkeypatch.setattr(module, "TorchTrainBackend", lambda output_root: MockTrainBackend())
    monkeypatch.setattr(module, "TorchInferBackend", MockInferBackend)
    monkeypatch.setattr(module, "loader_file_sha256s", _distinct_file_hashes)

    assert asyncio.run(module.main()) == 1

    text = out.read_text(encoding="utf-8")
    written = json.loads(text)
    assert written["completed"] is False
    assert written["error_class"] == "ModelHTTPError"
    assert len(written["runs"]) == 2
    guard = written["runs"][-1]["planner_decision"]
    assert guard["source"] == "loop_guard"
    assert guard["rationale"] == "[loop guard] planner call failed (ModelHTTPError)"
    # A run manifest describes a completed run, so none is written.
    assert not out.with_suffix(".run_manifest.json").exists()

    captured = capsys.readouterr()
    assert "TRAJECTORY (2 iterations" in captured.out
    assert "planner call failed (ModelHTTPError)" in captured.err
    assert "secret-request-detail" not in text + captured.out + captured.err


@pytest.mark.parametrize("completed", [True, False], ids=["completed", "incomplete"])
def test_failed_trajectory_write_leaves_no_file_and_allows_rerun(
    monkeypatch, tmp_path, completed
):
    data_root = tmp_path / "data"
    data_root.mkdir()
    out = tmp_path / "trajectory.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--out-json",
            str(out),
            "--strategy",
            "random",
            "--max-iterations",
            "1" if completed else "4",
            "--epochs",
            "1",
        ],
    )

    class OutOfMemoryOnThirdRun(MockTrainBackend):
        calls = 0

        def train(self, dataset, architecture, config):
            self.calls += 1
            if self.calls == 3:
                raise RuntimeError("MPS backend out of memory")
            return super().train(dataset, architecture, config)

    module = _load_script()
    monkeypatch.setattr(
        module,
        "_ref",
        lambda path, classes: DatasetRef(
            root=path, class_names=classes, image_shape=(8, 8), num_samples=12
        ),
    )
    train_backend = MockTrainBackend if completed else OutOfMemoryOnThirdRun
    monkeypatch.setattr(module, "TorchTrainBackend", lambda output_root: train_backend())
    monkeypatch.setattr(module, "TorchInferBackend", MockInferBackend)
    monkeypatch.setattr(module, "loader_file_sha256s", _distinct_file_hashes)

    real_open = open

    def failing_write_open(path, mode="r", *args, **kwargs):
        fh = real_open(path, mode, *args, **kwargs)
        if not str(path).endswith(".tmp"):
            return fh

        class _FailingHandle:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                fh.close()
                return False

            def write(self, text):
                fh.write(text[:10])
                fh.flush()
                raise OSError(28, "No space left on device")

            def __getattr__(self, name):
                return getattr(fh, name)

        return _FailingHandle()

    monkeypatch.setattr(_dataset_plan, "open", failing_write_open, raising=False)
    with pytest.raises(OSError):
        asyncio.run(module.main())
    monkeypatch.delattr(_dataset_plan, "open")

    # No trajectory and no leftover temp file.
    assert not out.exists()
    assert not list(tmp_path.rglob("*.tmp"))

    # The same command can be rerun and writes a complete trajectory.
    result = asyncio.run(module.main())
    assert result == (0 if completed else 1)
    text = out.read_text(encoding="utf-8")
    assert not text.endswith("\n")
    written = json.loads(text)
    assert written["runs"]
    if completed:
        assert "error_class" not in written
    else:
        assert written["completed"] is False
        assert written["error_class"] == "RuntimeError"


@pytest.mark.skipif(
    sys.platform == "win32", reason="RLIMIT_FSIZE is not available on Windows"
)
def test_failed_manifest_write_removes_trajectory_and_allows_rerun(monkeypatch, tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    out = tmp_path / "trajectory.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--out-json",
            str(out),
            "--strategy",
            "random",
            "--max-iterations",
            "1",
            "--epochs",
            "1",
            "--write-run-manifest",
        ],
    )

    module = _load_script()
    monkeypatch.setattr(
        module,
        "_ref",
        lambda path, classes: DatasetRef(
            root=path, class_names=classes, image_shape=(8, 8), num_samples=12
        ),
    )
    monkeypatch.setattr(module, "TorchTrainBackend", lambda output_root: MockTrainBackend())
    monkeypatch.setattr(module, "TorchInferBackend", MockInferBackend)
    monkeypatch.setattr(module, "loader_file_sha256s", _distinct_file_hashes)

    real_write_manifest = module.write_run_manifest

    def fail_write_manifest(manifest, path):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(module, "write_run_manifest", fail_write_manifest)
    with pytest.raises(OSError):
        asyncio.run(module.main())
    monkeypatch.setattr(module, "write_run_manifest", real_write_manifest)

    assert not out.exists()
    assert not out.with_suffix(".run_manifest.json").exists()
    assert not list(tmp_path.rglob("*.tmp"))

    assert asyncio.run(module.main()) == 0
    assert out.exists()
    assert out.with_suffix(".run_manifest.json").exists()


def test_trajectory_write_hits_real_file_size_limit(tmp_path):
    import os
    import subprocess

    data_root = tmp_path / "data"
    data_root.mkdir()
    out = tmp_path / "trajectory.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    child = f"""
import asyncio, importlib.util, resource, sys
from pathlib import Path
from dlens.schemas._downstream import DatasetRef
from dlens.tools._inference import MockInferBackend
from dlens.tools._training import MockTrainBackend

spec = importlib.util.spec_from_file_location("run_experiment_loop_limit", Path({str(SCRIPT_PATH)!r}))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module._ref = lambda path, classes: DatasetRef(
    root=path, class_names=classes, image_shape=(8, 8), num_samples=12
)
module.TorchTrainBackend = lambda output_root: MockTrainBackend()
module.TorchInferBackend = MockInferBackend
sys.argv = [
    "run_experiment_loop.py", "--data-root", {str(data_root)!r},
    "--out-json", {str(out)!r}, "--strategy", "random",
    "--max-iterations", "1", "--epochs", "1",
]
resource.setrlimit(resource.RLIMIT_FSIZE, (256, 256))
asyncio.run(module.main())
"""
    proc = subprocess.run(
        [sys.executable, "-c", child],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Errno 27" in proc.stderr or "Errno 28" in proc.stderr
    assert not out.exists()
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("strategy", ["random", "tree"])
def test_training_error_writes_partial_json_and_exits_1(monkeypatch, tmp_path, capsys, strategy):
    data_root = tmp_path / "data"
    data_root.mkdir()
    out = tmp_path / "partial.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_experiment_loop.py",
            "--data-root",
            str(data_root),
            "--out-json",
            str(out),
            "--strategy",
            strategy,
            "--write-run-manifest",
        ],
    )

    class OutOfMemoryOnThirdRun(MockTrainBackend):
        calls = 0

        def train(self, dataset, architecture, config):
            self.calls += 1
            if self.calls == 3:
                raise RuntimeError("MPS backend out of memory")
            return super().train(dataset, architecture, config)

    module = _load_script()
    monkeypatch.setattr(
        module,
        "_ref",
        lambda path, classes: DatasetRef(
            root=path, class_names=classes, image_shape=(8, 8), num_samples=12
        ),
    )
    monkeypatch.setattr(module, "TorchTrainBackend", lambda output_root: OutOfMemoryOnThirdRun())
    monkeypatch.setattr(module, "TorchInferBackend", MockInferBackend)
    monkeypatch.setattr(module, "loader_file_sha256s", _distinct_file_hashes)

    assert asyncio.run(module.main()) == 1

    text = out.read_text(encoding="utf-8")
    written = json.loads(text)
    assert written["completed"] is False
    assert written["error_class"] == "RuntimeError"
    assert "out of memory" not in text
    assert len(written["runs"]) == 2
    guard = written["runs"][-1]["planner_decision"]
    assert guard["source"] == "loop_guard"
    assert guard["rationale"] == "[loop guard] training failed (RuntimeError)"
    assert guard["planner_decision"]["source"] == f"{strategy}_search"
    if strategy == "tree":
        # The node whose training failed stays unevaluated.
        assert sum(node["evaluated"] for node in written["tree"]) == 2
    # A run manifest describes a completed run, so none is written.
    assert not out.with_suffix(".run_manifest.json").exists()

    captured = capsys.readouterr()
    assert "TRAJECTORY (2 iterations" in captured.out
    assert "training failed (RuntimeError)" in captured.err
    assert "MPS backend out of memory" in captured.err
    assert "out of memory" not in captured.out
