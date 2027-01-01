"""Early --data-root directory validation in the three classification runners (#828)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from scripts import run_ai_scientist, run_classification, run_paper_experiment

RUNNERS = [
    (run_classification, False),
    (run_ai_scientist, False),
    (run_paper_experiment, True),
]
IDS = ["classification", "ai_scientist", "paper"]


class _RefReached(Exception):
    """Sentinel raised by stubbed _ref() once startup validation succeeds."""


def _build_argv(
    module,
    data_root: Path,
    *,
    test_root: Path | None = None,
    out_json: Path | None = None,
) -> list[str]:
    argv = [Path(module.__file__).name, "--data-root", str(data_root)]
    if test_root is not None:
        argv.extend(["--test-root", str(test_root)])
    if out_json is not None:
        argv.extend(["--out-json", str(out_json)])
    return argv


@pytest.mark.parametrize(
    "use_explicit_out_json", [False, True], ids=["default_out", "explicit_out"]
)
@pytest.mark.parametrize("runner", RUNNERS, ids=IDS)
def test_runner_rejects_missing_data_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    runner: tuple[object, bool],
    use_explicit_out_json: bool,
) -> None:
    module, needs_test_root = runner
    missing_root = tmp_path / "missing_data"
    test_root = tmp_path / "test_root"
    if needs_test_root:
        test_root.mkdir()
    explicit_out = (
        tmp_path / "explicit_parent" / "out.json" if use_explicit_out_json else None
    )

    def fail_if_called(*args, **kwargs):
        pytest.fail("_ref must not be called when --data-root is missing")

    monkeypatch.setattr(module, "_ref", fail_if_called)
    monkeypatch.setattr(
        sys,
        "argv",
        _build_argv(
            module,
            missing_root,
            test_root=test_root if needs_test_root else None,
            out_json=explicit_out,
        ),
    )

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())

    assert exc_info.value.code == 2
    assert (
        f"--data-root does not exist or is not a directory: {missing_root}"
        in capsys.readouterr().err
    )
    assert not missing_root.exists()
    if explicit_out is not None:
        assert not explicit_out.parent.exists()


@pytest.mark.parametrize(
    "use_explicit_out_json", [False, True], ids=["default_out", "explicit_out"]
)
@pytest.mark.parametrize("runner", RUNNERS, ids=IDS)
def test_runner_rejects_file_as_data_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    runner: tuple[object, bool],
    use_explicit_out_json: bool,
) -> None:
    module, needs_test_root = runner
    file_root = tmp_path / "not_a_dir"
    file_root.write_text("not a directory", encoding="utf-8")
    test_root = tmp_path / "test_root"
    if needs_test_root:
        test_root.mkdir()
    explicit_out = (
        tmp_path / "explicit_parent" / "out.json" if use_explicit_out_json else None
    )

    def fail_if_called(*args, **kwargs):
        pytest.fail("_ref must not be called when --data-root is a file")

    monkeypatch.setattr(module, "_ref", fail_if_called)
    monkeypatch.setattr(
        sys,
        "argv",
        _build_argv(
            module,
            file_root,
            test_root=test_root if needs_test_root else None,
            out_json=explicit_out,
        ),
    )

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(module.main())

    assert exc_info.value.code == 2
    assert (
        f"--data-root does not exist or is not a directory: {file_root}"
        in capsys.readouterr().err
    )
    assert file_root.is_file()
    if explicit_out is not None:
        assert not explicit_out.parent.exists()


@pytest.mark.parametrize("runner", RUNNERS, ids=IDS)
def test_runner_accepts_existing_data_root_and_reaches_ref(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: tuple[object, bool],
) -> None:
    module, needs_test_root = runner
    data_root = tmp_path / "data"
    data_root.mkdir()
    test_root = tmp_path / "test_root"
    if needs_test_root:
        test_root.mkdir()

    def stop_at_ref(root, classes):
        raise _RefReached(root)

    monkeypatch.setattr(module, "_ref", stop_at_ref)
    monkeypatch.setattr(
        sys,
        "argv",
        _build_argv(
            module,
            data_root,
            test_root=test_root if needs_test_root else None,
        ),
    )

    with pytest.raises(_RefReached):
        asyncio.run(module.main())
