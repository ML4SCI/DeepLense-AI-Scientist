from __future__ import annotations

import os
import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dlens.tools._sandbox import ExecResult
from scripts import model_comparison_eval


def test_published_model_comparison_results_points_to_docs_artifact() -> None:
    assert model_comparison_eval.PUBLISHED_MODEL_COMPARISON_RESULTS == (
        Path(__file__).resolve().parents[1] / "docs" / "model_comparison_results.json"
    )


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--max-retries", "0"),
        ("--max-retries", "-1"),
        ("--timeout", "0"),
        ("--timeout", "-1"),
        ("--timeout", "nan"),
        ("--timeout", "inf"),
        ("--timeout", "-inf"),
    ],
)
def test_invalid_numeric_flags_exit_before_sandbox_or_model_construction(
    flag: str,
    value: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "nested" / "results.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "model_comparison_eval.py",
            "--models",
            "gpt-5.2",
            "--out",
            str(out),
            f"{flag}={value}",
        ],
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "get_sandbox",
        lambda *_args, **_kwargs: pytest.fail("Sandbox must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "build_model",
        lambda *_args, **_kwargs: pytest.fail("Model must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "SimulationCodegenAgent",
        lambda **_kwargs: pytest.fail("Agent must not be constructed"),
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(model_comparison_eval.main())

    assert exc.value.code == 2
    assert f"argument {flag}" in capsys.readouterr().err
    assert not out.parent.exists()


def test_valid_numeric_flags_run_normally(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    seen: dict[str, object] = {}

    class FakeAgent:
        def __init__(self, *, model, sandbox, max_retries):
            seen["agent_max_retries"] = max_retries

    async def fake_eval_prompt(agent, spec, max_retries, timeout, approx_shape=None):
        seen.setdefault("calls", []).append((max_retries, timeout, approx_shape))
        return {"ok": True, "n_attempts": 1, "attempts": []}

    out = tmp_path / "results.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "model_comparison_eval.py",
            "--models",
            "gpt-5.2",
            "--max-retries",
            "2",
            "--timeout",
            "1.5",
            "--out",
            str(out),
        ],
    )
    monkeypatch.setattr(model_comparison_eval, "get_sandbox", lambda *_args: object())
    monkeypatch.setattr(model_comparison_eval, "build_model", lambda *_args: object())
    monkeypatch.setattr(model_comparison_eval, "SimulationCodegenAgent", FakeAgent)
    monkeypatch.setattr(model_comparison_eval, "eval_prompt", fake_eval_prompt)

    assert asyncio.run(model_comparison_eval.main()) == 0
    assert seen["agent_max_retries"] == 2
    assert seen["calls"] == [
        (2, 1.5, prompt["approx_shape"])
        for prompt in model_comparison_eval.SYNTHETIC_PROMPTS
    ]
    assert out.exists()
    assert json.loads(out.read_text())["size_check"] == {
        "approx_tolerance": 0.2,
        "numpix_min": 16,
        "numpix_max": 1024,
    }


def test_missing_out_exits_before_sandbox_or_model_construction(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["model_comparison_eval.py", "--models", "gpt-5.2"],
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "get_sandbox",
        lambda *_args, **_kwargs: pytest.fail("Sandbox must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "build_model",
        lambda *_args, **_kwargs: pytest.fail("Model must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "SimulationCodegenAgent",
        lambda **_kwargs: pytest.fail("Agent must not be constructed"),
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(model_comparison_eval.main())

    assert exc.value.code == 2
    assert "the following arguments are required: --out" in capsys.readouterr().err


@pytest.mark.parametrize("use_symlink", [False, True])
def test_published_output_path_is_rejected(
    use_symlink: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    published = tmp_path / "docs" / "model_comparison_results.json"
    published.parent.mkdir()
    original_bytes = b'{"published": true}\n'
    published.write_bytes(original_bytes)

    if use_symlink:
        out = tmp_path / "published-link.json"
        try:
            out.symlink_to(published)
        except OSError as exc:
            pytest.skip(f"symlinks not supported here: {exc}")
    else:
        out = published

    monkeypatch.setattr(
        model_comparison_eval,
        "PUBLISHED_MODEL_COMPARISON_RESULTS",
        published,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "model_comparison_eval.py",
            "--models",
            "gpt-5.2",
            "--out",
            str(out),
        ],
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "get_sandbox",
        lambda *_args, **_kwargs: pytest.fail("Sandbox must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "build_model",
        lambda *_args, **_kwargs: pytest.fail("Model must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "SimulationCodegenAgent",
        lambda **_kwargs: pytest.fail("Agent must not be constructed"),
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(model_comparison_eval.main())

    assert exc.value.code == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert published.read_bytes() == original_bytes

def test_published_output_path_rejects_hard_link(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    published = tmp_path / "docs" / "model_comparison_results.json"
    published.parent.mkdir()
    original_bytes = b'{"published": true}\n'
    published.write_bytes(original_bytes)

    alias = tmp_path / "published-hardlink.json"
    try:
        os.link(published, alias)
    except OSError as exc:
        pytest.skip(f"hard links not supported here: {exc}")

    monkeypatch.setattr(
        model_comparison_eval,
        "PUBLISHED_MODEL_COMPARISON_RESULTS",
        published,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "model_comparison_eval.py",
            "--models",
            "gpt-5.2",
            "--out",
            str(alias),
        ],
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "get_sandbox",
        lambda *_args, **_kwargs: pytest.fail("Sandbox must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "build_model",
        lambda *_args, **_kwargs: pytest.fail("Model must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "SimulationCodegenAgent",
        lambda **_kwargs: pytest.fail("Agent must not be constructed"),
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(model_comparison_eval.main())

    assert exc.value.code == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert published.read_bytes() == original_bytes


def test_published_output_path_rejects_different_case_on_case_insensitive_fs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    published = tmp_path / "docs" / "model_comparison_results.json"
    published.parent.mkdir()
    original_bytes = b'{"published": true}\n'
    published.write_bytes(original_bytes)

    probe = tmp_path / "probe.txt"
    probe.write_text("probe", encoding="utf-8")

    if not (tmp_path / "PROBE.TXT").exists():
        pytest.skip("filesystem is case-sensitive")

    alias = published.parent / "MODEL_COMPARISON_RESULTS.JSON"

    monkeypatch.setattr(
        model_comparison_eval,
        "PUBLISHED_MODEL_COMPARISON_RESULTS",
        published,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "model_comparison_eval.py",
            "--models",
            "gpt-5.2",
            "--out",
            str(alias),
        ],
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "get_sandbox",
        lambda *_args, **_kwargs: pytest.fail("Sandbox must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "build_model",
        lambda *_args, **_kwargs: pytest.fail("Model must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "SimulationCodegenAgent",
        lambda **_kwargs: pytest.fail("Agent must not be constructed"),
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(model_comparison_eval.main())

    assert exc.value.code == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert published.read_bytes() == original_bytes

@pytest.mark.parametrize(
    ("models", "error_message"),
    [
        ("", "at least one"),
        (",", "at least one"),
        ("gpt-5.2,gpt-5.2", "duplicate"),
    ],
)
def test_invalid_model_lists_exit_before_sandbox_or_model_construction(
    models: str,
    error_message: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "nested" / "results.json"

    monkeypatch.setattr(
        "sys.argv",
        [
            "model_comparison_eval.py",
            "--models",
            models,
            "--out",
            str(out),
        ],
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "get_sandbox",
        lambda *_args, **_kwargs: pytest.fail("Sandbox must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "build_model",
        lambda *_args, **_kwargs: pytest.fail("Model must not be created"),
    )
    monkeypatch.setattr(
        model_comparison_eval,
        "SimulationCodegenAgent",
        lambda **_kwargs: pytest.fail("Agent must not be constructed"),
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(model_comparison_eval.main())

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "argument --models" in error
    assert error_message in error
    assert not out.parent.exists()


class _Sandbox:
    def __init__(self, result):
        self._result = result

    def run(self, code, timeout):
        return self._result


class _Agent:
    def __init__(self, result):
        self.sandbox = _Sandbox(result)

    async def generate(self, spec, last_error=None):
        return SimpleNamespace(output=SimpleNamespace(code="pass"))


def _failed_attempt_error(stderr: str, error: str = "process exited with code 1") -> str:
    result = ExecResult(ok=False, returncode=1, stderr=stderr, error=error)
    rec = asyncio.run(
        model_comparison_eval.eval_prompt(_Agent(result), spec=None, max_retries=1, timeout=1.0)
    )
    assert rec["ok"] is False
    assert rec["n_attempts"] == 1
    return rec["attempts"][0]["error"]


@pytest.mark.parametrize("stderr", ["\n", "   \n\t\n  "])
def test_blank_stderr_records_the_validation_message_alone(stderr: str) -> None:
    assert _failed_attempt_error(stderr) == "process exited with code 1"


def test_traceback_keeps_the_last_line_after_the_message() -> None:
    stderr = "Traceback (most recent call last):\n  File \"x.py\", line 1\nValueError: boom\n"
    assert _failed_attempt_error(stderr) == "process exited with code 1 | ValueError: boom"


def _image_result(shape: tuple[int, int]) -> ExecResult:
    height, width = shape
    array = np.arange(height * width, dtype=np.float32).reshape(shape)
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return ExecResult(ok=True, output=buf.getvalue())


class _SequenceSandbox:
    def __init__(self, results: list[ExecResult]) -> None:
        self._results = results
        self._index = 0

    def run(self, code, timeout):
        result = self._results[self._index]
        self._index += 1
        return result


class _ResultAgent:
    def __init__(self, *results: ExecResult) -> None:
        self.sandbox = _SequenceSandbox(list(results))
        self.last_errors: list[str | None] = []

    async def generate(self, spec, last_error=None):
        self.last_errors.append(last_error)
        return SimpleNamespace(output=SimpleNamespace(code="pass"))


def test_synthetic_prompts_declare_approximate_shapes() -> None:
    shapes = {prompt["model"]: prompt["approx_shape"] for prompt in model_comparison_eval.SYNTHETIC_PROMPTS}
    assert shapes == {
        "Model_I": (150, 150),
        "Model_II": (64, 64),
        "Model_III": None,
    }


@pytest.mark.parametrize(
    ("approx_shape", "image_shape", "expected_range", "ok"),
    [
        ((150, 150), (8, 8), "120-180", False),
        ((150, 150), (150, 8), "120-180", False),
        ((150, 150), (120, 120), "120-180", True),
        ((150, 150), (180, 180), "120-180", True),
        ((150, 150), (119, 119), "120-180", False),
        ((150, 150), (181, 181), "120-180", False),
        ((64, 64), (8, 8), "52-76", False),
        ((64, 64), (52, 52), "52-76", True),
        ((64, 64), (76, 76), "52-76", True),
        ((64, 64), (51, 51), "52-76", False),
        ((64, 64), (77, 77), "52-76", False),
        (None, (8, 8), "16-1024", False),
        (None, (15, 15), "16-1024", False),
        (None, (16, 16), "16-1024", True),
        (None, (100, 100), "16-1024", True),
        (None, (1024, 1024), "16-1024", True),
        (None, (1025, 1025), "16-1024", False),
    ],
)
def test_eval_prompt_enforces_approximate_size(
    approx_shape: tuple[int, int] | None,
    image_shape: tuple[int, int],
    expected_range: str,
    ok: bool,
) -> None:
    agent = _ResultAgent(_image_result(image_shape))

    rec = asyncio.run(
        model_comparison_eval.eval_prompt(
            agent, spec=None, max_retries=1, timeout=1.0, approx_shape=approx_shape
        )
    )

    assert rec["ok"] is ok
    attempt = rec["attempts"][0]
    assert attempt["validated"] is ok
    if ok:
        assert rec["image_shape"] == image_shape
    else:
        assert attempt["image_shape"] == image_shape
        assert expected_range in attempt["error"]
        assert str(image_shape) in attempt["error"]


def test_wrong_size_failure_feeds_range_back_for_next_attempt() -> None:
    agent = _ResultAgent(_image_result((8, 8)), _image_result((150, 150)))

    rec = asyncio.run(
        model_comparison_eval.eval_prompt(
            agent, spec=None, max_retries=2, timeout=1.0, approx_shape=(150, 150)
        )
    )

    assert rec["ok"] is True
    assert rec["n_attempts"] == 2
    assert rec["image_shape"] == (150, 150)
    first, second = rec["attempts"]
    assert first["validated"] is False
    assert first["image_shape"] == (8, 8)
    assert "120-180" in first["error"]
    assert "(8, 8)" in first["error"]
    assert second["validated"] is True
    assert agent.last_errors == [None, first["error"]]


def test_published_model_comparison_passes_stay_accepted() -> None:
    data = json.loads(
        model_comparison_eval.PUBLISHED_MODEL_COMPARISON_RESULTS.read_text()
    )
    approx_by_name = {
        prompt["name"]: prompt["approx_shape"]
        for prompt in model_comparison_eval.SYNTHETIC_PROMPTS
    }
    checked = 0
    for prompts in data["models"].values():
        for name, rec in prompts.items():
            if rec["ok"]:
                checked += 1
                assert (
                    model_comparison_eval._size_error(
                        tuple(rec["image_shape"]), approx_by_name[name]
                    )
                    is None
                )
    assert checked == 17
