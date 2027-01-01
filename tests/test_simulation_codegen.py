"""V2 simulation code-generation agent — fully offline (LocalSandbox + scripted model)."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import os
import stat
import subprocess
import sys
import tempfile
import threading
import warnings

import numpy as np
import pytest
from pydantic_ai.models.test import TestModel

import dlens.agents._simulation_codegen as codegen_module
from dlens.agents._scripted_codegen import make_scripted_codegen_model
from dlens.agents._simulation_codegen import DEFAULT_CODEGEN_MODEL, SimulationCodegenAgent, validate_output
from dlens.data import SYNTHETIC_PROMPTS
from dlens.schemas._codegen import CodegenResult, SimSpec
from dlens.tools._sandbox import (
    _MAX_OUTPUT_BYTES,
    DockerSandbox,
    ExecResult,
    LocalSandbox,
    _read_output,
    get_sandbox,
)

_GOOD = (
    "import os\nimport numpy as np\n"
    "np.save(os.environ['DLENS_OUTPUT'], np.arange(64 * 64).reshape(64, 64).astype(float))\n"
)
_NO_OUTPUT = "print('nothing written')\n"


def test_local_sandbox_runs_and_produces_output():
    r = LocalSandbox().run(_GOOD)
    assert r.ok and r.output
    assert np.load(io.BytesIO(r.output)).shape == (64, 64)


def test_local_sandbox_deletes_its_job_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    LocalSandbox().run(_GOOD)
    LocalSandbox().run(_NO_OUTPUT)
    LocalSandbox().run("import sys; sys.exit(3)\n")
    assert list(tmp_path.iterdir()) == []


def test_validate_output_pass_and_fail():
    good = validate_output(LocalSandbox().run(_GOOD))
    assert good.passed and good.image_shape == (64, 64)
    assert all(good.checks.values())

    bad = validate_output(LocalSandbox().run(_NO_OUTPUT))
    assert not bad.passed
    assert bad.checks["produced_output"] is False


def test_validate_output_carries_provenance():
    from dlens.tools._sandbox import ExecResult, SandboxProvenance

    prov = SandboxProvenance(
        image_id="sha256:test-image",
        lenstronomy_version="1.9.2",
        numpy_version="1.26.4",
        scipy_version="1.13.1",
        astropy_version="5.3.4",
        pyhalo_commit="pyhalo-sha",
        deeplensesim_commit="deeplensesim-sha",
        colossus_version="1.3.9",
    )
    buffer = io.BytesIO()
    np.save(buffer, np.arange(64).reshape(8, 8).astype(float))
    good = ExecResult(ok=True, output=buffer.getvalue(), provenance=prov)
    v = validate_output(good)
    assert v.passed
    assert v.provenance["image_id"] == "sha256:test-image"
    assert v.provenance["lenstronomy_version"] == "1.9.2"

    bad = ExecResult(ok=False, error="boom", provenance=prov)
    v2 = validate_output(bad)
    assert not v2.passed
    assert v2.provenance["image_id"] == "sha256:test-image"


@pytest.mark.parametrize(
    "dtype",
    ["U1", "S1", "bool", "datetime64[D]", "timedelta64[D]", [("value", "f8")]],
    ids=["unicode", "bytes", "boolean", "datetime", "timedelta", "structured"],
)
def test_validate_output_rejects_unsupported_dtypes(dtype):
    image = np.arange(4).reshape(2, 2).astype(dtype)
    buffer = io.BytesIO()
    np.save(buffer, image, allow_pickle=False)

    result = validate_output(ExecResult(ok=True, output=buffer.getvalue()))

    assert not result.passed
    assert result.image_shape == (2, 2)
    assert f"unsupported output dtype {image.dtype}" in result.message


def test_get_sandbox():
    assert get_sandbox("local").name == "local"
    assert isinstance(get_sandbox("docker"), DockerSandbox)
    configured = get_sandbox("docker", image="custom:tag", memory="4g", cpus=2, pids_limit=64)
    assert isinstance(configured, DockerSandbox)
    assert (configured.image, configured.memory, configured.cpus, configured.pids_limit) == (
        "custom:tag", "4g", 2, 64
    )
    with pytest.raises(ValueError):
        get_sandbox("nope")


def test_agent_generate_and_validate_offline():
    agent = SimulationCodegenAgent(model=make_scripted_codegen_model(), sandbox=LocalSandbox())
    res = asyncio.run(agent.generate_and_validate(SimSpec(description="Model I, no substructure")))
    assert isinstance(res, CodegenResult)
    assert res.ok and res.validation.passed
    assert res.attempts == 1
    assert res.validation.image_shape == (64, 64)
    # The model's reasoning is carried through to the final result (framework convention).
    assert res.reasoning == "scripted offline program"


@pytest.mark.parametrize(
    ("model_arg", "expected_model"),
    [(None, DEFAULT_CODEGEN_MODEL), ("gpt-test-model", "gpt-test-model")],
    ids=["default-model", "explicit-model"],
)
def test_live_demo_prints_the_model_it_uses(monkeypatch, capsys, model_arg, expected_model):
    import dlens.agents._simulation_codegen as codegen
    import dlens.agents._models as models

    spec = importlib.util.spec_from_file_location(
        "simulation_codegen_demo", "scripts/simulation_codegen_demo.py"
    )
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)

    built_models = []

    def fake_openai_model(model_name="gpt-4o-mini"):
        built_models.append(model_name)
        return TestModel()

    async def stop_after_agent_is_built(self, spec):
        raise SystemExit(0)

    monkeypatch.setattr(codegen, "OpenAIModel", fake_openai_model)
    monkeypatch.setattr(models, "OpenAIModel", fake_openai_model)
    monkeypatch.setattr(demo, "get_sandbox", lambda name: LocalSandbox())
    monkeypatch.setattr(SimulationCodegenAgent, "generate_and_validate", stop_after_agent_is_built)
    monkeypatch.setattr(
        sys,
        "argv",
        ["simulation_codegen_demo.py", "--live"]
        + (["--model", model_arg] if model_arg else []),
    )

    with pytest.raises(SystemExit):
        asyncio.run(demo.main())

    output = capsys.readouterr().out
    assert f"Mode: LIVE — OpenAI {expected_model} + Docker sandbox" in output
    assert built_models == [expected_model]


def test_agent_retries_then_succeeds():
    agent = SimulationCodegenAgent(
        model=make_scripted_codegen_model(fail_first=True), sandbox=LocalSandbox(), max_retries=3
    )
    res = asyncio.run(agent.generate_and_validate(SimSpec(description="x")))
    assert res.ok and res.attempts == 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param(
            "Traceback (most recent call last):\n"
            '  File "prog.py", line 3, in <module>\n'
            "\tindented with a tab\n"
            "ValueError: plain failure\n",
            "Traceback (most recent call last):\n"
            '  File "prog.py", line 3, in <module>\n'
            "\tindented with a tab\n"
            "ValueError: plain failure\n",
            id="plain-traceback-unchanged",
        ),
        pytest.param(
            "\x1b[1;31mWARNING\x1b[0m\x1b[2Kdone\r\nnext\n",
            "WARNINGdone\nnext\n",
            id="csi-and-carriage-return",
        ),
        pytest.param(
            "a\x1b]8;;http://example.invalid\x07link\x1b]8;;\x07b\x1b]0;title",
            "alinkb",
            id="osc-terminated-and-unterminated",
        ),
        pytest.param(
            "a\x1b7\x1bPz$rg\x1b\\b\x1b(Bascii\x1bc!",
            "abascii!",
            id="dcs-and-other-esc-sequences",
        ),
        pytest.param(
            "a\x1bPpayload\x9ckeep",
            "akeep",
            id="dcs-terminated-by-c1-string-terminator",
        ),
        pytest.param(
            "a\x9b31mred\x9b0mb\x9dhttp://example.invalid\x07c",
            "aredbc",
            id="c1-csi-and-osc",
        ),
        pytest.param(
            "a\rb\x00c\vd\fe\x7ff\x85g\th\ni\xa0j",
            "abcdefg\th\ni\xa0j",
            id="controls-except-tab-and-newline",
        ),
        pytest.param("abc\x1b[31", "abc", id="unterminated-csi-at-end"),
        pytest.param("abc\x1b", "abc", id="lone-escape-at-end"),
        pytest.param("\x1b[" * 5000 + "31mred", "red", id="repeated-incomplete-csi"),
        pytest.param(
            "line1\x1b]0;t\nValueError: boom",
            "line1\nValueError: boom",
            id="unterminated-osc-keeps-following-lines",
        ),
        pytest.param(
            "x\x1b_Gdata\nKEEP",
            "x\nKEEP",
            id="unterminated-dcs-keeps-following-lines",
        ),
        pytest.param(
            "a\x1b[31\nValueError: boom\n",
            "a\nValueError: boom\n",
            id="csi-aborted-by-newline",
        ),
    ],
)
def test_clean_program_output(raw, expected):
    from dlens.agents._simulation_codegen import _clean_program_output

    assert _clean_program_output(raw) == expected


def _prompt_text(messages):
    chunks = []
    for message in messages:
        for part in getattr(message, "parts", []):
            content = getattr(part, "content", None)
            if isinstance(content, str):
                chunks.append(content)
            elif isinstance(content, (list, tuple)):
                for item in content:
                    text = getattr(item, "content", item)
                    chunks.append(text if isinstance(text, str) else str(text))
            elif content is not None:
                chunks.append(str(content))
    return "\n".join(chunks)


def _capturing_codegen_model(captured, code="pass\n"):
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    def respond(messages, info):
        captured.append(_prompt_text(messages))
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {"reasoning": "scripted", "code": code},
        )])

    return FunctionModel(respond)


class _StubSandbox:
    name = "stub"

    def __init__(self, result):
        self.result = result

    def run(self, code, *, timeout=120.0):
        return self.result


def _retry_prompts(result):
    captured = []
    agent = SimulationCodegenAgent(
        model=_capturing_codegen_model(captured),
        sandbox=_StubSandbox(result),
        max_retries=2,
    )
    res = asyncio.run(agent.generate_and_validate(SimSpec(description="x")))
    assert not res.ok and res.attempts == 2
    assert len(captured) == 2
    return captured


def test_retry_feedback_keeps_tail_of_long_stderr_between_markers():
    frames = "".join(
        f'  File "prog.py", line {i}, in frame_{i}\n    raise ValueError("frame")\n'
        for i in range(40)
    )
    stderr = (
        "\x1b[31mWARNING\x1b[0m something\rprogress 10%\rprogress 20%\n"
        + frames
        + "\x1b[31mWARNING\x1b[0m something\rprogress 10%\rprogress 20%\n"
        + "ValueError: the actual error"
    )
    assert len(stderr) > 2000
    prompts = _retry_prompts(ExecResult(ok=False, stderr=stderr))
    retry = prompts[1]
    assert "\x1b" not in retry
    assert "\r" not in retry
    assert "process failed before producing output" in retry
    header = "--- program stderr (last 2000 characters) ---"
    end = "--- end of program stderr ---"
    assert header in retry and end in retry
    assert retry.count("WARNING") == 1
    assert retry.index(header) < retry.index("WARNING somethingprogress 10%progress 20%") < retry.index(end)
    segment = retry.split(header + "\n", 1)[1].split("\n" + end, 1)[0]
    assert len(segment) == 2000
    assert segment.endswith("ValueError: the actual error")
    assert "program stderr" not in prompts[0]


def test_retry_feedback_marks_short_stderr_without_a_count():
    prompts = _retry_prompts(ExecResult(ok=False, stderr="short boom\n"))
    retry = prompts[1]
    assert "--- program stderr ---\nshort boom\n--- end of program stderr ---" in retry
    assert "(last 2000 characters)" not in retry
    assert "process failed before producing output" in retry


def test_retry_feedback_without_program_output_has_no_empty_block():
    prompts = _retry_prompts(ExecResult(ok=False, stderr="", error=None))
    retry = prompts[1]
    assert (
        "The previous attempt failed validation:\n"
        "process failed before producing output\nFix the code."
    ) in retry
    assert "program stderr" not in retry
    assert "program error" not in retry


def test_retry_feedback_cleans_error_fallback_and_labels_it():
    prompts = _retry_prompts(
        ExecResult(ok=False, stderr="", error="docker not found\x1b[31m!\n")
    )
    retry = prompts[1]
    assert "\x1b" not in retry
    assert "--- program error ---\ndocker not found!\n--- end of program error ---" in retry


def test_agent_fails_after_max_retries():
    agent = SimulationCodegenAgent(
        model=make_scripted_codegen_model(code=_NO_OUTPUT), sandbox=LocalSandbox(), max_retries=2
    )
    res = asyncio.run(agent.generate_and_validate(SimSpec(description="x")))
    assert not res.ok and res.attempts == 2 and not res.validation.passed
    assert res.reasoning  # reasoning is carried even when validation fails


@pytest.mark.parametrize(
    "bad", [0, -1, True, 1.5, 2.0, float("nan"), float("inf"), "2", None]
)
def test_agent_rejects_max_retries_below_one(bad):
    # A misconfigured retry budget must fail loudly at construction, not later
    # as a "no attempt made" generation failure.
    with pytest.raises(ValueError, match=r"max_retries must be an integer >= 1, got"):
        SimulationCodegenAgent(
            model=make_scripted_codegen_model(), sandbox=LocalSandbox(), max_retries=bad
        )


def test_agent_rejects_max_retries_before_building_the_default_model():
    # The check runs first: with no model or sandbox injected, a bad value must
    # raise ValueError rather than touching OpenAI or Docker setup.
    with pytest.raises(ValueError, match="max_retries must be an integer >= 1"):
        SimulationCodegenAgent(max_retries=0)


@pytest.mark.parametrize("good", [1, 3])
def test_agent_accepts_valid_max_retries(good):
    agent = SimulationCodegenAgent(
        model=make_scripted_codegen_model(), sandbox=LocalSandbox(), max_retries=good
    )
    assert agent.max_retries == good


def test_synthetic_prompts():
    assert len(SYNTHETIC_PROMPTS) == 9
    for p in SYNTHETIC_PROMPTS:
        assert {"name", "model", "substructure", "description"} <= set(p)
        assert p["model"] in {"Model_I", "Model_II", "Model_III"}
        assert p["substructure"] in {"no_sub", "cdm", "axion"}

def test_validate_output_size_check():
    r = LocalSandbox().run(_GOOD)  # writes a 64x64 image
    ok = validate_output(r, expected_shape=(64, 64))
    assert ok.passed and ok.checks["matches_requested_size"] is True
    bad = validate_output(r, expected_shape=(150, 150))
    assert not bad.passed
    assert bad.checks["matches_requested_size"] is False
    # the message is the retry feedback, so it names both shapes
    assert bad.message == (
        "failed checks: matches_requested_size (expected shape (150, 150), got (64, 64))"
    )
    # without an expected shape the check is absent (structural checks only)
    assert "matches_requested_size" not in validate_output(r).checks
def test_exit_zero_but_no_output_reports_ran_true():
    # A script that exits 0 but writes nothing must be reported as "ran" with no
    # output — not as a process failure (that wrong signal used to reach the
    # retry prompt).
    r = LocalSandbox().run(_NO_OUTPUT)
    assert r.ok is True and r.returncode == 0 and r.output is None
    v = validate_output(r)
    assert not v.passed
    assert v.checks["ran"] is True
    assert v.checks["produced_output"] is False
    assert "wrote no output" in v.message


def test_nonzero_exit_reports_ran_false():
    r = LocalSandbox().run("import sys; sys.exit(3)\n")
    assert r.ok is False and r.returncode == 3
    v = validate_output(r)
    assert not v.passed
    assert v.checks["ran"] is False
    assert "exited with code 3" in v.message


def test_execresult_returncode_defaults_to_sentinel():
    from dlens.tools._sandbox import ExecResult

    # No subprocess ran (docker missing / timeout): returncode must not look like
    # a successful exit.
    assert ExecResult(ok=False).returncode == -1


def test_docker_job_root_defaults_under_home(monkeypatch, tmp_path):
    from dlens.tools._sandbox import _docker_job_root

    # $HOME is shared with the Docker VM by Colima and Docker Desktop; /var/folders isn't.
    monkeypatch.delenv("DLENS_SANDBOX_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    root = _docker_job_root()
    assert root == str(tmp_path / ".cache" / "dlens" / "sandbox")
    assert os.path.isdir(root)

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path / "shared"))
    assert _docker_job_root() == str(tmp_path / "shared")


def _fake_completed_process(cmd, returncode, *, stdout="", stderr="", kwargs=None):
    """CompletedProcess for a fake Docker run under host-side capture redirection.

    The capped sandbox passes binary file handles as ``stdout``/``stderr`` instead
    of capturing pipes, so fakes write their fake output into those handles and
    return a process without streams. When no handles are passed (the old pipe
    interface), the fake output is returned as strings instead, which keeps these
    fakes working against the old sandbox while the new tests run red.
    """
    kwargs = kwargs or {}
    if kwargs.get("stdout") is not None or kwargs.get("stderr") is not None:
        for key, text in (("stdout", stdout), ("stderr", stderr)):
            handle = kwargs.get(key)
            if handle is not None and text and hasattr(handle, "write"):
                handle.write(text.encode("utf-8"))
                handle.flush()
        return subprocess.CompletedProcess(cmd, returncode)
    return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)


def _fake_docker_run(seen):
    """Stand-in for image inspection and `docker run`."""

    def run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout='[{"Id":"sha256:test-image","Config":{"Labels":{'
                '"org.dlens.lenstronomy.version":"1.9.2",'
                '"org.dlens.numpy.version":"1.26.4",'
                '"org.dlens.scipy.version":"1.13.1",'
                '"org.dlens.astropy.version":"5.3.4",'
                '"org.dlens.pyhalo.commit":"pyhalo-sha",'
                '"org.dlens.deeplensesim.commit":"deeplensesim-sha",'
                '"org.dlens.colossus.version":"1.3.9"}}}]',
                stderr="",
            )
        job_dir = cmd[cmd.index("-v") + 1].removesuffix(":/work")
        seen["job_dir"] = job_dir
        seen["prog_written"] = os.path.exists(os.path.join(job_dir, "prog.py"))
        np.save(os.path.join(job_dir, "output.npy"), np.arange(64.0).reshape(8, 8))
        return _fake_completed_process(cmd, 0, kwargs=kwargs)

    return run


def test_docker_sandbox_mounts_a_job_dir_under_the_job_root(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    seen = {}
    monkeypatch.setattr(_sandbox.subprocess, "run", _fake_docker_run(seen))
    r = DockerSandbox().run(_GOOD)
    assert r.ok
    assert r.provenance.image_id == "sha256:test-image"
    assert r.provenance.lenstronomy_version == "1.9.2"
    assert r.provenance.numpy_version == "1.26.4"
    assert r.provenance.scipy_version == "1.13.1"
    assert r.provenance.astropy_version == "5.3.4"
    assert r.provenance.pyhalo_commit == "pyhalo-sha"
    assert r.provenance.deeplensesim_commit == "deeplensesim-sha"
    assert r.provenance.colossus_version == "1.3.9"
    assert os.path.dirname(seen["job_dir"]) == str(tmp_path)
    assert seen["prog_written"]
    # The image comes back in memory and the job dir is gone.
    assert np.load(io.BytesIO(r.output)).shape == (8, 8)
    assert validate_output(r).passed
    assert list(tmp_path.iterdir()) == []


def test_docker_sandbox_pulls_missing_remote_image(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1:3] == ["image", "inspect"] and calls.count(
            ["docker", "image", "inspect", "remote:tag"]
        ) == 1:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="Error response from daemon: No such image: remote:tag"
            )
        if cmd[1] == "pull":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout='[{"Id":"sha256:pulled-image","Config":{"Labels":null}}]', stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    result = DockerSandbox("remote:tag").run("pass\n")

    assert result.ok
    assert result.provenance.image_id == "sha256:pulled-image"
    assert [cmd[1] for cmd in calls] == ["image", "pull", "image", "run"]


def test_docker_sandbox_stops_after_one_pull_retry(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "pull":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="Error response from daemon: No such image: ghost:tag"
        )

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    result = DockerSandbox("ghost:tag").run("pass\n")

    assert not result.ok
    assert "No such image" in result.error
    assert [cmd[1] for cmd in calls] == ["image", "pull", "image"]


def test_docker_sandbox_sets_isolation_flags(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    seen = {}
    base_run = _fake_docker_run(seen)

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return base_run(cmd, **kwargs)
        seen["cmd"] = cmd
        return base_run(cmd, **kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox().run(_GOOD)
    assert r.ok
    for flag in ("--network=none", "--memory=2g", "--cpus=1", "--pids-limit=256"):
        assert flag in seen["cmd"]
    assert "sha256:test-image" in seen["cmd"]


def test_docker_sandbox_configuration_precedence_and_limits(monkeypatch):
    monkeypatch.setenv("DLENS_SANDBOX_IMAGE", "from-env:tag")
    monkeypatch.setenv("DLENS_SANDBOX_MEMORY", "3g")
    monkeypatch.setenv("DLENS_SANDBOX_CPUS", "2.5")
    monkeypatch.setenv("DLENS_SANDBOX_PIDS_LIMIT", "128")

    configured = DockerSandbox()
    assert (configured.image, configured.memory, configured.cpus, configured.pids_limit) == (
        "from-env:tag", "3g", 2.5, 128
    )
    explicit = DockerSandbox("explicit:tag", memory="4g", cpus=4, pids_limit=64)
    assert (explicit.image, explicit.memory, explicit.cpus, explicit.pids_limit) == (
        "explicit:tag", "4g", 4, 64
    )


def test_docker_sandbox_empty_env_values_fall_back_to_defaults(monkeypatch):
    for var in (
        "DLENS_SANDBOX_IMAGE",
        "DLENS_SANDBOX_MEMORY",
        "DLENS_SANDBOX_CPUS",
        "DLENS_SANDBOX_PIDS_LIMIT",
    ):
        monkeypatch.setenv(var, "")
    sandbox = DockerSandbox()
    assert (sandbox.image, sandbox.memory, sandbox.cpus, sandbox.pids_limit) == (
        "dlens-lenstronomy:latest", "2g", 1, 256
    )


@pytest.mark.parametrize(
    "kwargs", [{"cpus": 0}, {"cpus": float("inf")}, {"pids_limit": 0}, {"memory": ""}]
)
def test_docker_sandbox_rejects_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        DockerSandbox(**kwargs)


def test_docker_sandbox_reports_missing_docker_binary(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))

    def raise_not_found(cmd, **kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(_sandbox.subprocess, "run", raise_not_found)
    r = DockerSandbox().run(_GOOD)
    assert not r.ok
    assert r.returncode == -1
    assert r.output is None
    assert r.error == "docker not found on PATH"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_docker_sandbox_lets_the_container_user_run_the_program(monkeypatch, tmp_path):
    """#420: the job dir is 0700 and owned by the host user, but the image runs as
    uid 10001. It must be able to read prog.py and write the output, and nothing else."""
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    modes = {}

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        job_dir = cmd[cmd.index("-v") + 1].removesuffix(":/work")
        for name in (".", "prog.py", "output.npy"):
            modes[name] = stat.S_IMODE(os.stat(os.path.join(job_dir, name)).st_mode)
        modes["output_size"] = os.path.getsize(os.path.join(job_dir, "output.npy"))
        return _fake_completed_process(cmd, 0, kwargs=kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    DockerSandbox().run(_GOOD)
    # Others may pass through the dir but not list it or create files in it.
    assert modes["."] == 0o711
    assert modes["prog.py"] == 0o644
    assert modes["output.npy"] == 0o666
    assert modes["output_size"] == 0
    assert list(tmp_path.iterdir()) == []


def test_docker_sandbox_reports_no_output_when_the_program_writes_none(monkeypatch, tmp_path):
    """The output file is made before the run, so an empty one still means no output."""
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        return _fake_completed_process(cmd, 0, kwargs=kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox().run("print(1)\n")
    assert r.ok
    assert r.output is None
    assert not validate_output(r).passed

def test_local_sandbox_replaces_non_utf8_output():
    code = "import sys; sys.stderr.buffer.write(b'warning: \\xff\\n')\n"
    r = LocalSandbox().run(code, timeout=30)
    assert r.ok
    assert "warning:" in r.stderr
    assert "\ufffd" in r.stderr


def test_local_sandbox_sets_utf8_output_encoding():
    r = LocalSandbox().run('import os; print(os.environ["PYTHONIOENCODING"])\n', timeout=30)
    assert r.ok, r.stderr
    assert r.stdout == "utf-8\n"


def test_local_sandbox_keeps_non_ascii_output():
    # Without PYTHONIOENCODING this fails only on Windows, where output defaults to cp1252.
    r = LocalSandbox().run('print("θ → é")\n', timeout=30)
    assert r.ok, r.stderr
    assert r.stdout == "θ → é\n"


def test_docker_sandbox_replaces_non_utf8_output(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    real_run = subprocess.run

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        return real_run(
            [sys.executable, "-c", "import sys; sys.stderr.buffer.write(b'warning: \\xff\\n')"],
            **kwargs,
        )

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox().run("pass\n", timeout=30)
    assert r.ok
    assert "warning:" in r.stderr
    assert "\ufffd" in r.stderr


# Generated programs often carry non-ASCII comments ("θ_E", "—"; the codegen prompt
# itself uses em dashes). "θ" is not in cp1252, so writing it raises; "—" is, as
# byte 0x97, which Python then rejects when it reads the file back as UTF-8 source.
_NON_ASCII_PROGRAMS = [
    pytest.param("# Einstein radius θ_E = 1.2 arcsec\n" + _GOOD, id="theta-not-in-cp1252"),
    pytest.param("# SIE lens — main deflector\n" + _GOOD, id="em-dash-in-cp1252"),
]


def _cp1252_default_open(monkeypatch):
    """Make ``open()`` in the sandbox module default to cp1252, as it does on Windows.

    Linux and macOS default to UTF-8, which would hide the bug; patching only the
    module's name keeps pytest and the child interpreter unaffected.
    """
    import builtins

    from dlens.tools import _sandbox

    def cp1252_open(file, mode="r", *args, encoding=None, **kwargs):
        if "b" not in mode and encoding is None:
            encoding = "cp1252"
        return builtins.open(file, mode, *args, encoding=encoding, **kwargs)

    monkeypatch.setattr(_sandbox, "open", cp1252_open, raising=False)


@pytest.mark.parametrize("code", _NON_ASCII_PROGRAMS)
def test_local_sandbox_writes_the_program_as_utf8(monkeypatch, code):
    _cp1252_default_open(monkeypatch)
    r = LocalSandbox().run(code, timeout=30)
    assert r.ok, r.stderr
    assert validate_output(r).passed


@pytest.mark.parametrize("code", _NON_ASCII_PROGRAMS)
def test_docker_sandbox_writes_the_program_as_utf8(monkeypatch, tmp_path, code):
    from dlens.tools import _sandbox

    _cp1252_default_open(monkeypatch)
    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    real_run = subprocess.run

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        # Run the bind-mounted prog.py with a host Python, which, like the
        # container's, reads source as UTF-8.
        job_dir = cmd[cmd.index("-v") + 1].removesuffix(":/work")
        env = {**os.environ, "DLENS_OUTPUT": os.path.join(job_dir, "output.npy")}
        return real_run(
            [sys.executable, os.path.join(job_dir, "prog.py")], env=env, cwd=job_dir, **kwargs
        )

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox().run(code, timeout=30)
    assert r.ok, r.stderr
    assert validate_output(r).passed


def _require_symlink_support(tmp_path):
    probe_target = tmp_path / "probe_target"
    probe_target.write_text("ok")
    probe_link = tmp_path / "probe_link"
    try:
        os.symlink(probe_target, probe_link)
    except OSError as exc:
        pytest.skip(f"symlinks not permitted here: {exc}")


def test_local_sandbox_rejects_symlink_output(tmp_path):
    _require_symlink_support(tmp_path)
    canary = tmp_path / "host_canary.txt"
    canary.write_text("HOST_CANARY_BYTES")

    r = LocalSandbox().run(f"import os\nos.symlink({str(canary)!r}, os.environ['DLENS_OUTPUT'])\n")
    assert r.ok
    assert r.output is None

    v = validate_output(r)
    assert not v.passed
    assert v.checks["produced_output"] is False


def test_docker_sandbox_rejects_symlink_output(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    _require_symlink_support(tmp_path)
    canary = tmp_path / "host_canary.txt"
    canary.write_text("HOST_CANARY_BYTES")
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(jobs))

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        job_dir = cmd[cmd.index("-v") + 1].removesuffix(":/work")
        # The container can't replace the pre-made output file (#420), but keep the
        # host-side guard covered in case it ever can.
        out = os.path.join(job_dir, "output.npy")
        if os.path.lexists(out):
            os.remove(out)
        os.symlink(canary, out)
        return _fake_completed_process(cmd, 0, kwargs=kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox().run("pass\n")
    assert r.ok
    assert r.output is None
    assert list(jobs.iterdir()) == []


def test_local_sandbox_ignores_dangling_symlink_output(tmp_path):
    _require_symlink_support(tmp_path)
    missing = tmp_path / "does_not_exist"

    r = LocalSandbox().run(f"import os\nos.symlink({str(missing)!r}, os.environ['DLENS_OUTPUT'])\n")
    assert r.ok
    assert r.output is None


def test_local_sandbox_ignores_directory_output():
    r = LocalSandbox().run("import os\nos.mkdir(os.environ['DLENS_OUTPUT'])\n")
    assert r.ok
    assert r.output is None

    v = validate_output(r)
    assert not v.passed
    assert v.checks["produced_output"] is False


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo requires POSIX")
def test_local_sandbox_ignores_fifo_output():
    r = LocalSandbox().run("import os\nos.mkfifo(os.environ['DLENS_OUTPUT'])\n", timeout=5)
    assert r.ok
    assert r.output is None


def test_read_output_returns_small_file_bytes(tmp_path, monkeypatch):
    from dlens.tools._sandbox import _read_output

    monkeypatch.setattr("dlens.tools._sandbox._MAX_OUTPUT_BYTES", 16)
    path = tmp_path / "output.npy"
    path.write_bytes(b"x" * 16)
    assert _read_output(str(path)) == b"x" * 16


def test_read_output_rejects_file_over_cap(tmp_path, monkeypatch):
    from dlens.tools._sandbox import _read_output

    monkeypatch.setattr("dlens.tools._sandbox._MAX_OUTPUT_BYTES", 16)
    path = tmp_path / "output.npy"
    path.write_bytes(b"x" * 17)
    assert _read_output(str(path)) is None


def test_local_sandbox_treats_oversized_output_as_missing(monkeypatch):
    monkeypatch.setattr("dlens.tools._sandbox._MAX_OUTPUT_BYTES", 1024)
    code = (
        "import os\n"
        "with open(os.environ['DLENS_OUTPUT'], 'wb') as f:\n"
        "    f.write(b'x' * 2048)\n"
    )
    r = LocalSandbox().run(code)
    assert r.ok
    assert r.output is None

    v = validate_output(r)
    assert not v.passed
    assert v.checks["produced_output"] is False
    assert "exceeds" in v.message and "limit" in v.message


def test_read_output_rejects_sparse_file_over_limit(tmp_path):
    path = tmp_path / "out.npy"
    with path.open("wb") as fh:
        fh.truncate(_MAX_OUTPUT_BYTES + 1)  # sparse: instantly over the real cap
    assert _read_output(str(path)) is None


# Must match _TRUNCATED_OUTPUT_MARKER in dlens.tools._sandbox; kept as a literal
# here to pin the user-visible wording that lands in retry feedback.
_EXPECTED_TRUNCATION_MARKER = "\n... [truncated: middle omitted] ...\n"
_OVERSIZED_STDOUT = "OUTHEAD-" + "o" * 4000 + "p" * 4000 + "out-tail-end\n"
_OVERSIZED_STDERR = "ERRHEAD-" + "e" * 4000 + "f" * 4000 + "\nlast-line-marker\n"
_OVERSIZED_STREAM_PROGRAM = (
    f"import sys\nsys.stdout.write({_OVERSIZED_STDOUT!r})\nsys.stderr.write({_OVERSIZED_STDERR!r})\n"
)


def test_local_sandbox_caps_oversized_stdout_and_stderr(monkeypatch):
    monkeypatch.setattr("dlens.tools._sandbox._MAX_STREAM_BYTES", 4096)
    r = LocalSandbox().run(_OVERSIZED_STREAM_PROGRAM)
    assert r.ok, r.stderr[-500:]
    assert r.stdout == _OVERSIZED_STDOUT[:2048] + _EXPECTED_TRUNCATION_MARKER + _OVERSIZED_STDOUT[-2048:]
    assert r.stderr == _OVERSIZED_STDERR[:2048] + _EXPECTED_TRUNCATION_MARKER + _OVERSIZED_STDERR[-2048:]
    assert len(r.stdout) <= 4096 + len(_EXPECTED_TRUNCATION_MARKER)
    assert len(r.stderr) <= 4096 + len(_EXPECTED_TRUNCATION_MARKER)
    # Retry feedback reads the first 2000 chars of stderr and two scripts read
    # its last line, so both ends must survive truncation.
    assert r.stderr.startswith(_OVERSIZED_STDERR[:2000])
    assert r.stderr.strip().splitlines()[-1] == "last-line-marker"
    assert "o" * 4000 not in r.stdout


def test_docker_sandbox_caps_oversized_stdout_and_stderr(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    monkeypatch.setattr("dlens.tools._sandbox._MAX_STREAM_BYTES", 4096)
    real_run = subprocess.run

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        # Run the bind-mounted prog.py with a host Python, forwarding the
        # caller's capture handles through to the real subprocess.
        job_dir = cmd[cmd.index("-v") + 1].removesuffix(":/work")
        env = {**os.environ, "DLENS_OUTPUT": os.path.join(job_dir, "output.npy")}
        return real_run(
            [sys.executable, os.path.join(job_dir, "prog.py")], env=env, cwd=job_dir, **kwargs
        )

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox().run(_OVERSIZED_STREAM_PROGRAM)
    assert r.ok, r.stderr[-500:]
    assert r.stdout == _OVERSIZED_STDOUT[:2048] + _EXPECTED_TRUNCATION_MARKER + _OVERSIZED_STDOUT[-2048:]
    assert r.stderr == _OVERSIZED_STDERR[:2048] + _EXPECTED_TRUNCATION_MARKER + _OVERSIZED_STDERR[-2048:]
    assert len(r.stdout) <= 4096 + len(_EXPECTED_TRUNCATION_MARKER)
    assert len(r.stderr) <= 4096 + len(_EXPECTED_TRUNCATION_MARKER)
    assert r.stderr.startswith(_OVERSIZED_STDERR[:2000])
    assert r.stderr.strip().splitlines()[-1] == "last-line-marker"
    assert "o" * 4000 not in r.stdout


def test_local_sandbox_returns_under_cap_streams_unchanged(monkeypatch):
    monkeypatch.setattr("dlens.tools._sandbox._MAX_STREAM_BYTES", 64)
    code = "import sys\nsys.stdout.buffer.write(b'out-line\\n')\nsys.stderr.buffer.write(b'err \\xff line\\n')\n"
    r = LocalSandbox().run(code)
    assert r.ok
    assert r.stdout == "out-line\n"
    assert r.stderr == "err \ufffd line\n"
    assert _EXPECTED_TRUNCATION_MARKER not in r.stdout
    assert _EXPECTED_TRUNCATION_MARKER not in r.stderr


def test_docker_sandbox_returns_under_cap_streams_unchanged(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    monkeypatch.setattr("dlens.tools._sandbox._MAX_STREAM_BYTES", 64)
    real_run = subprocess.run

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        job_dir = cmd[cmd.index("-v") + 1].removesuffix(":/work")
        env = {**os.environ, "DLENS_OUTPUT": os.path.join(job_dir, "output.npy")}
        return real_run(
            [sys.executable, os.path.join(job_dir, "prog.py")], env=env, cwd=job_dir, **kwargs
        )

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    code = "import sys\nsys.stdout.buffer.write(b'out-line\\n')\nsys.stderr.buffer.write(b'err \\xff line\\n')\n"
    r = DockerSandbox().run(code)
    assert r.ok
    assert r.stdout == "out-line\n"
    assert r.stderr == "err \ufffd line\n"
    assert _EXPECTED_TRUNCATION_MARKER not in r.stdout
    assert _EXPECTED_TRUNCATION_MARKER not in r.stderr


def test_validate_output_rejects_npz_archive():
    r = LocalSandbox().run(
        "import os, numpy as np\n"
        "with open(os.environ['DLENS_OUTPUT'], 'wb') as f:\n"
        "    np.savez(f, a=np.arange(16).reshape(4, 4))\n"
    )
    assert r.ok and r.output is not None

    v = validate_output(r)
    assert not v.passed
    assert v.checks["produced_output"] is True
    assert v.checks["is_2d"] is False
    assert v.image_shape is None
    assert "NpzFile" in v.message


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (np.int8, [[-100, 100], [0, 1]]),
        (np.int16, [[-32768, 32767], [0, 1]]),
        (np.int32, [[-(2**31), 2**31 - 1], [0, 1]]),
        (np.int64, [[-(2**62), 2**62], [0, 1]]),
        (np.int64, [[2**62, 2**62 + 1], [2**62, 2**62]]),
        (np.uint8, [[0, 255], [1, 2]]),
        (np.float64, [[-1e308, 1e308], [0.0, 1.0]]),
    ],
    ids=[
        "int8-wide",
        "int16-wide",
        "int32-wide",
        "int64-wide",
        "int64-high-precision",
        "uint8-wide",
        "float64-wide",
    ],
)
def test_validate_output_handles_wide_ranges_without_overflow(dtype, values):
    arr = np.array(values, dtype=dtype)
    buffer = io.BytesIO()
    np.save(buffer, arr, allow_pickle=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        v = validate_output(ExecResult(ok=True, output=buffer.getvalue()))

    overflow_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert overflow_warnings == []
    assert v.passed
    assert v.checks["non_trivial"] is True


def test_validate_output_rejects_constant_integer_array():
    arr = np.ones((4, 4), dtype=np.int8)
    buffer = io.BytesIO()
    np.save(buffer, arr, allow_pickle=False)

    v = validate_output(ExecResult(ok=True, output=buffer.getvalue()))
    assert not v.passed
    assert v.checks["finite"] is True
    assert v.checks["non_trivial"] is False


def test_validate_output_rejects_complex_dtype():
    arr = np.array([[1 + 2j, 3 + 4j], [0j, 1j]], dtype=np.complex64)
    buffer = io.BytesIO()
    np.save(buffer, arr, allow_pickle=False)

    v = validate_output(ExecResult(ok=True, output=buffer.getvalue()))
    assert not v.passed
    assert f"unsupported output dtype {arr.dtype}" in v.message
def test_local_sandbox_timeout():
    r = LocalSandbox().run("import time; time.sleep(5)\n", timeout=0.2)
    assert not r.ok
    assert r.returncode == -1
    assert r.error == "timed out after 0.2s"
    assert not validate_output(r).passed


def test_docker_sandbox_reports_in_container_timeout(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    seen = {}

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        if cmd[:3] == ["docker", "rm", "-f"]:
            seen["cleanup_cmd"] = cmd
            return _fake_completed_process(cmd, 0, kwargs=kwargs)
        seen["run_cmd"] = cmd
        return _fake_completed_process(cmd, 124, kwargs=kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox().run("import time; time.sleep(5)\n", timeout=1)
    assert not r.ok
    assert r.returncode == 124
    assert r.error == "timed out after 1s"
    container_name = seen["run_cmd"][seen["run_cmd"].index("--name") + 1]
    assert seen["cleanup_cmd"] == ["docker", "rm", "-f", container_name]


@pytest.mark.parametrize(
    ("init_kwargs", "expected_memory"),
    [({}, "2g"), ({"memory": "8g"}, "8g")],
    ids=["default-memory", "configured-memory"],
)
def test_docker_sandbox_reports_sigkill(monkeypatch, tmp_path, init_kwargs, expected_memory):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    seen = {}

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        if cmd[:3] == ["docker", "rm", "-f"]:
            seen["cleanup_cmd"] = cmd
            return _fake_completed_process(cmd, 0, kwargs=kwargs)
        seen["run_cmd"] = cmd
        return _fake_completed_process(cmd, 137, kwargs=kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox(**init_kwargs).run("x = [0] * 10**9\n", timeout=1)
    assert not r.ok
    assert r.returncode == 137
    assert r.error == (
        "killed (exit code 137, possibly out of memory; "
        f"the container is limited to {expected_memory})"
    )
    container_name = seen["run_cmd"][seen["run_cmd"].index("--name") + 1]
    assert seen["cleanup_cmd"] == ["docker", "rm", "-f", container_name]


@pytest.mark.parametrize(
    ("timeout", "expected_limit"),
    [(0.5, "1"), (1.0, "1"), (1.2, "2")],
)
def test_docker_sandbox_rounds_container_timeout_up(
    monkeypatch, tmp_path, timeout, expected_limit
):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    seen = {}

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        seen["cmd"] = cmd
        return _fake_completed_process(cmd, 2, stderr="boom", kwargs=kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox().run("pass\n", timeout=timeout)
    i = seen["cmd"].index("timeout")
    assert seen["cmd"][i : i + 4] == ["timeout", "-k", "5", expected_limit]
    assert not r.ok
    assert r.returncode == 2
    assert r.stderr == "boom"
    assert r.error == "docker run exited with code 2"


_INVALID_TIMEOUTS = [
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="inf"),
    pytest.param(float("-inf"), id="minus-inf"),
    pytest.param(0, id="zero"),
    pytest.param(-1, id="negative"),
    pytest.param(None, id="none"),
    pytest.param("5", id="string"),
    pytest.param(True, id="bool"),
]


@pytest.mark.parametrize("timeout", _INVALID_TIMEOUTS)
def test_local_sandbox_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="positive finite"):
        LocalSandbox().run("pass\n", timeout=timeout)


@pytest.mark.parametrize("timeout", _INVALID_TIMEOUTS)
def test_docker_sandbox_rejects_invalid_timeout(monkeypatch, tmp_path, timeout):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["called"] = True
        return _fake_completed_process(cmd, 0, kwargs=kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="positive finite"):
        DockerSandbox().run("pass\n", timeout=timeout)
    assert not seen.get("called")


def test_docker_sandbox_removes_container_after_host_timeout(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    seen = {}

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        if cmd[:3] == ["docker", "rm", "-f"]:
            seen["cleanup_cmd"] = cmd
            return _fake_completed_process(cmd, 0, kwargs=kwargs)
        seen["run_cmd"] = cmd
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox().run("pass\n", timeout=1)
    assert not r.ok
    assert r.returncode == -1
    assert r.error == "timed out after 1s"
    container_name = seen["run_cmd"][seen["run_cmd"].index("--name") + 1]
    assert seen["cleanup_cmd"] == ["docker", "rm", "-f", container_name]


@pytest.mark.skipif(os.name != "posix", reason="RLIMIT_FSIZE preexec requires POSIX")
def test_local_sandbox_stops_program_exceeding_capture_file_cap(monkeypatch):
    monkeypatch.setattr("dlens.tools._sandbox._MAX_CAPTURE_FILE_BYTES", 4096)
    code = "for _ in range(1000):\n    print('x' * 100)\n"
    r = LocalSandbox().run(code, timeout=30)
    assert not r.ok
    assert r.returncode != 0


@pytest.mark.skipif(os.name != "posix", reason="RLIMIT_FSIZE preexec requires POSIX")
def test_docker_sandbox_passes_capture_file_limit_hook(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    seen = {}

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        seen["kwargs"] = kwargs
        return _fake_completed_process(cmd, 0, kwargs=kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox().run("pass\n")
    assert r.ok
    assert callable(seen["kwargs"].get("preexec_fn"))


def test_docker_sandbox_removes_container_when_host_process_dies_by_signal(
    monkeypatch, tmp_path
):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    seen = {}

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        if cmd[:3] == ["docker", "rm", "-f"]:
            seen["cleanup_cmd"] = cmd
            return _fake_completed_process(cmd, 0, kwargs=kwargs)
        seen["run_cmd"] = cmd
        return _fake_completed_process(cmd, -25, kwargs=kwargs)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox().run("pass\n", timeout=1)
    assert not r.ok
    assert r.returncode == -25
    assert r.error == "docker run exited with code -25"
    container_name = seen["run_cmd"][seen["run_cmd"].index("--name") + 1]
    assert seen["cleanup_cmd"] == ["docker", "rm", "-f", container_name]


def test_docker_sandbox_ignores_container_cleanup_failure(monkeypatch, tmp_path):
    from dlens.tools import _sandbox

    monkeypatch.setenv("DLENS_SANDBOX_DIR", str(tmp_path))
    seen = {}

    def fake_run(cmd, **kwargs):
        if cmd[1:3] == ["image", "inspect"]:
            return _fake_docker_run({})(cmd, **kwargs)
        if cmd[:3] == ["docker", "rm", "-f"]:
            seen["cleanup_cmd"] = cmd
            raise OSError("docker rm failed")
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)
    r = DockerSandbox().run("pass\n", timeout=1)
    assert not r.ok
    assert r.returncode == -1
    assert r.error == "timed out after 1s"
    assert seen["cleanup_cmd"][:3] == ["docker", "rm", "-f"]


@pytest.mark.parametrize("bad", [0, -5, float("nan"), float("inf"), True])
def test_agent_rejects_invalid_timeout_at_construction(bad):
    # An invalid timeout must fail up front, before any (paid) model call.
    captured = []
    with pytest.raises(ValueError, match="timeout must be a positive finite number"):
        SimulationCodegenAgent(
            model=_capturing_codegen_model(captured), sandbox=LocalSandbox(), timeout=bad
        )
    assert captured == []


def test_agent_rejects_timeout_before_building_the_default_model(monkeypatch):
    def must_not_build(*args, **kwargs):
        raise AssertionError("built the default model or sandbox before checking timeout")

    monkeypatch.setattr(codegen_module, "OpenAIModel", must_not_build)
    monkeypatch.setattr(codegen_module, "get_sandbox", must_not_build)
    with pytest.raises(ValueError, match="timeout must be a positive finite number"):
        SimulationCodegenAgent(timeout=0)


def test_agent_accepts_valid_timeout():
    agent = SimulationCodegenAgent(
        model=make_scripted_codegen_model(), sandbox=LocalSandbox(), timeout=0.5
    )
    assert agent.timeout == 0.5


def _stack_exec_result(arr: np.ndarray) -> ExecResult:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return ExecResult(ok=True, returncode=0, output=buf.getvalue())


def _non_trivial_stack(n: int = 2, h: int = 16, w: int = 16) -> np.ndarray:
    return np.stack(
        [np.arange(h * w, dtype=np.float64).reshape(h, w) + i for i in range(n)],
        axis=0,
    )


def test_validate_output_keeps_2d_default_and_accepts_opt_in_stack():
    stack = _non_trivial_stack(n=2, h=16, w=16)
    res = _stack_exec_result(stack)

    default_v = validate_output(res)
    assert not default_v.passed
    assert default_v.checks["is_2d"] is False

    stack_v = validate_output(res, allow_stack=True)
    assert stack_v.passed
    assert stack_v.checks["is_3d_stack"] is True
    assert stack_v.image_shape == (2, 16, 16)

    exact_v = validate_output(
        res, expected_shape=(16, 16), allow_stack=True, expected_count=2
    )
    assert exact_v.passed
    assert exact_v.checks["matches_requested_size"] is True

    shape_only_v = validate_output(res, expected_shape=(16, 16), allow_stack=True)
    assert shape_only_v.passed

    count_only_v = validate_output(res, allow_stack=True, expected_count=2)
    assert count_only_v.passed


def test_validate_output_stack_failure_cases():
    # Wrong count
    bad_count = validate_output(
        _stack_exec_result(_non_trivial_stack(n=3, h=16, w=16)),
        expected_shape=(16, 16),
        allow_stack=True,
        expected_count=2,
    )
    assert not bad_count.passed
    assert bad_count.checks["matches_requested_size"] is False
    assert "expected shape (2, 16, 16)" in bad_count.message

    # Wrong spatial size (non-square catches swapped H/W)
    bad_hw = validate_output(
        _stack_exec_result(_non_trivial_stack(n=2, h=12, w=16)),
        expected_shape=(16, 12),
        allow_stack=True,
    )
    assert not bad_hw.passed
    assert "expected shape (N, 16, 12)" in bad_hw.message

    # Wrong count when expected_shape is omitted
    bad_n = validate_output(
        _stack_exec_result(_non_trivial_stack(n=3, h=12, w=12)),
        allow_stack=True,
        expected_count=2,
    )
    assert not bad_n.passed
    assert "expected shape (2, H, W)" in bad_n.message

    # 2-D array rejected in stack mode (including when shape & count are passed)
    two_d = validate_output(
        _stack_exec_result(np.arange(16 * 16, dtype=np.float64).reshape(16, 16)),
        expected_shape=(16, 16),
        allow_stack=True,
        expected_count=1,
    )
    assert not two_d.passed
    assert two_d.checks["is_3d_stack"] is False
    assert two_d.checks["matches_requested_size"] is False

    # 4-D array rejected in stack mode
    four_d = validate_output(
        _stack_exec_result(np.arange(2 * 1 * 4 * 4, dtype=np.float64).reshape(2, 1, 4, 4)),
        allow_stack=True,
    )
    assert not four_d.passed
    assert four_d.checks["is_3d_stack"] is False

    # Unsupported dtype rejected in stack mode
    bool_stack = validate_output(
        _stack_exec_result(np.ones((2, 16, 16), dtype=bool)),
        allow_stack=True,
    )
    assert not bool_stack.passed
    assert "unsupported output dtype" in bool_stack.message

    # Empty batch and zero spatial dimension rejected in stack mode
    empty = validate_output(
        _stack_exec_result(np.zeros((0, 16, 16), dtype=np.float64)),
        allow_stack=True,
    )
    assert not empty.passed
    assert empty.checks["is_3d_stack"] is False
    assert empty.checks["non_trivial"] is False

    zero_hw = validate_output(
        _stack_exec_result(np.zeros((2, 0, 16), dtype=np.float64)),
        allow_stack=True,
    )
    assert not zero_hw.passed
    assert zero_hw.checks["is_3d_stack"] is False
    assert zero_hw.checks["non_trivial"] is False

    # One blank slice fails per-slice non_trivial check
    one_blank = _non_trivial_stack(n=2, h=16, w=16)
    one_blank[1] = 0.0
    blank_v = validate_output(_stack_exec_result(one_blank), allow_stack=True)
    assert not blank_v.passed
    assert blank_v.checks["non_trivial"] is False

    # Non-finite value in second slice fails finite check
    with_nan = _non_trivial_stack(n=2, h=16, w=16)
    with_nan[1, 2, 3] = np.nan
    nan_v = validate_output(_stack_exec_result(with_nan), allow_stack=True)
    assert not nan_v.passed
    assert nan_v.checks["finite"] is False


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"allow_stack": False, "expected_count": 2}, "expected_count requires allow_stack=True"),
        ({"allow_stack": True, "expected_count": 0}, "positive integer"),
        ({"allow_stack": True, "expected_count": -1}, "positive integer"),
        ({"allow_stack": True, "expected_count": True}, "positive integer"),
    ],
)
def test_validate_output_rejects_invalid_stack_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        validate_output(_stack_exec_result(_non_trivial_stack()), **kwargs)


def test_local_sandbox_seeded_stack_round_trip():
    code = (
        "import os, numpy as np\n"
        "base = int(os.environ['DLENS_SEED'])\n"
        "start = int(os.environ['DLENS_INDEX'])\n"
        "imgs = [\n"
        "    np.random.default_rng(np.random.SeedSequence([base, start + i]).generate_state(4))\n"
        "    .normal(size=(16, 16))\n"
        "    for i in range(3)\n"
        "]\n"
        "np.save(os.environ['DLENS_OUTPUT'], np.stack(imgs, axis=0))\n"
    )
    sb = LocalSandbox()
    r1 = sb.run(code, timeout=10, seed=42, index=10)
    r2 = sb.run(code, timeout=10, seed=42, index=10)
    v1 = validate_output(r1, expected_shape=(16, 16), allow_stack=True, expected_count=3)
    assert v1.passed
    a1 = np.load(io.BytesIO(r1.output), allow_pickle=False)
    a2 = np.load(io.BytesIO(r2.output), allow_pickle=False)
    assert np.array_equal(a1, a2)
    assert not np.array_equal(a1[0], a1[1])


def test_event_loop_keeps_running_while_the_sandbox_runs():
    started, other_task_ran = threading.Event(), threading.Event()
    timeouts = []

    class WaitingSandbox:
        name = "waiting"

        def run(self, code, *, timeout=120.0):
            timeouts.append(timeout)
            started.set()
            # Set in time only if another task gets a turn while the script runs.
            if other_task_ran.wait(timeout=2):
                return ExecResult(ok=False, error="script failed")
            return ExecResult(ok=False, error="event loop was blocked")

    async def other_task():
        while not started.is_set():
            await asyncio.sleep(0.01)
        other_task_ran.set()

    async def scenario():
        agent = SimulationCodegenAgent(
            model=_capturing_codegen_model([]), sandbox=WaitingSandbox(),
            max_retries=1, timeout=45.0,
        )
        result, _ = await asyncio.gather(
            agent.generate_and_validate(SimSpec(description="x")), other_task()
        )
        return result

    res = asyncio.run(scenario())
    assert res.validation.message == "script failed"
    assert timeouts == [45.0]
