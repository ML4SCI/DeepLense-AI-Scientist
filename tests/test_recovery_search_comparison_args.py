from __future__ import annotations

import argparse
from pathlib import Path
import json
import pytest

from scripts import run_recovery_search_comparison as script

REPO = Path(script.__file__).resolve().parents[1]
SOURCE = str(REPO / "docs" / "paper_run.json")


def _base_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--source",
        SOURCE,
        "--data-root",
        str(tmp_path),
        "--out",
        str(tmp_path / "out.json"),
        *extra,
    ]


# --- _guard_output_path() checks (never call main() on a real docs/ file) ---


def test_guard_allows_new_docs_file_with_allow_docs_new() -> None:
    parser = argparse.ArgumentParser(prog="run_recovery_search_comparison.py")
    new_docs_path = REPO / "docs" / "no_such_new_file.json"
    # Should return cleanly without raising SystemExit.
    script._guard_output_path(
        parser,
        "--out",
        str(new_docs_path),
        allow_docs_new=True,
    )


def test_guard_refuses_existing_docs_file_even_with_overwrite(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = argparse.ArgumentParser(prog="run_recovery_search_comparison.py")
    existing_docs_file = REPO / "docs" / "paper_run.json"
    with pytest.raises(SystemExit) as exc_info:
        script._guard_output_path(
            parser,
            "--out",
            str(existing_docs_file),
            allow_docs_new=True,
            overwrite=True,
        )
    assert exc_info.value.code == 2
    assert "refusing to overwrite existing file" in capsys.readouterr().err


def test_guard_allows_overwrite_outside_docs(tmp_path: Path) -> None:
    parser = argparse.ArgumentParser(prog="run_recovery_search_comparison.py")
    existing = tmp_path / "old.json"
    existing.write_text("{}", encoding="utf-8")
    # Should return cleanly without raising SystemExit.
    script._guard_output_path(
        parser,
        "--out",
        str(existing),
        overwrite=True,
    )


# --- _run_resummarize() check ---


def test_resummarize_missing_file_exits_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = Path("no_such_dir") / "saved.json"
    args = [
        "--data-root",
        str(tmp_path),
        "--out",
        str(tmp_path / "out.json"),
        "--resummarize",
        str(missing),
    ]
    with pytest.raises(SystemExit) as exc_info:
        script.main(args)
    assert exc_info.value.code == 2
    assert f"--resummarize file does not exist: {missing}" in capsys.readouterr().err


# --- main() startup validation checks ---


@pytest.mark.parametrize(
    ("extra_args", "expected_msg"),
    [
        (["--data-root", ""], "--data-root is required unless --resummarize is set"),
        (["--seed", "-1"], "--seed must be nonnegative"),
        (["--candidate-epochs", "0"], "--candidate-epochs must be >= 1"),
        (
            ["--max-rounds", "2"],
            "paired comparison only supports --max-rounds 1 so both arms see the same pool",
        ),
        (
            ["--recheck-top-n", "0", "--recheck-epochs", "8"],
            "--recheck-epochs requires --recheck-top-n > 0",
        ),
        (
            ["--classes", "no_sub,,axion"],
            "--classes must contain unique, nonempty class names",
        ),
        (
            ["--classes", "no_sub,cdm,cdm"],
            "--classes must contain unique, nonempty class names",
        ),
    ],
)
def test_main_rejects_invalid_startup_args(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
    expected_msg: str,
) -> None:
    args = _base_args(tmp_path, *extra_args)
    if "--data-root" in extra_args:
        # Remove the default --data-root from _base_args so "" is actually used.
        idx = args.index("--data-root")
        del args[idx : idx + 2]

    with pytest.raises(SystemExit) as exc_info:
        script.main(args)
    assert exc_info.value.code == 2
    assert expected_msg in capsys.readouterr().err


def test_main_accepts_candidate_epochs_1_edge(tmp_path: Path) -> None:
    # Should pass startup checks and fail only when reading the empty data root.
    with pytest.raises(ValueError, match="No .npy samples found"):
        script.main(_base_args(tmp_path, "--candidate-epochs", "1"))


def test_main_defaults_recheck_epochs_to_twice_candidate_epochs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dlens.tools._torch_backends as torch_backends
    from tests import test_recovery_search_comparison_script as existing

    existing._write_tiny_dataset(tmp_path, splits=("train_small", "val", "test"))
    source = tmp_path / "source.json"
    existing._write_source_json(source)
    out_json = tmp_path / "comparison.json"

    monkeypatch.setattr(torch_backends, "TorchTrainBackend", existing._EpochAwareStubTrain)
    monkeypatch.setattr(torch_backends, "TorchInferBackend", existing._SplitAndBudgetStubInfer)

    rc = script.main(
        [
            "--source",
            str(source),
            "--data-root",
            str(tmp_path),
            "--train-dir",
            "train_small",
            "--val-dir",
            "val",
            "--test-dir",
            "test",
            "--top-k",
            "1",
            "--candidate-epochs",
            "4",
            "--explore-k",
            "2",
            "--halving-rungs",
            "2,4",
            "--recheck-top-n",
            "2",
            "--out",
            str(out_json),
        ]
    )

    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["config"]["recheck_epochs"] == 8


@pytest.mark.parametrize("mode", ["source", "resummarize"])
@pytest.mark.parametrize("alias", ["same", "dot", "parent", "existing", "hardlink"])
def test_main_rejects_colliding_output_paths(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    alias: str,
) -> None:
    out = tmp_path / "report.json"
    md_out = str(out)
    original = b"existing report\x00\n"
    overwrite = alias in {"existing", "hardlink"}
    if overwrite:
        out.write_bytes(original)
    if alias == "dot":
        # Keep the literal ./ in the CLI string rather than normalizing it with Path.
        md_out = f"{tmp_path}/./report.json"
    elif alias == "parent":
        (tmp_path / "sub").mkdir()
        md_out = f"{tmp_path}/sub/../report.json"
    elif alias == "hardlink":
        link = tmp_path / "report.md"
        try:
            link.hardlink_to(out)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"hard links are not supported: {exc}")
        md_out = str(link)

    args = ["--out", str(out), "--md-out", md_out]
    if mode == "source":
        args += ["--source", SOURCE, "--data-root", str(tmp_path)]
    else:
        args += ["--resummarize", str(REPO / "docs" / "recovery_search_comparison.json")]
    if overwrite:
        args.append("--overwrite")

    with pytest.raises(SystemExit) as exc_info:
        script.main(args)
    assert exc_info.value.code == 2
    assert "--out and --md-out must point to different files" in capsys.readouterr().err
    if overwrite:
        assert out.read_bytes() == original
        assert Path(md_out).read_bytes() == original
    else:
        assert not out.exists()
        assert not Path(md_out).exists()


@pytest.mark.parametrize(
    ("extra_args", "expected_msg"),
    [
        (["--n-candidates", "0"], "num_candidates must be an integer >= 1"),
        (["--top-k", "0"], "top_k must be an integer >= 1"),
        (["--recheck-epochs", "1001"], "recheck_epochs must be <= 1000"),
        (["--halving-rungs", "2,1001"], "halving_rungs entries must be <= 1000"),
        (["--halving-rungs", "4,2"], "halving_rungs must be strictly increasing"),
        (["--halving-eta", "1"], "halving_eta must be an integer >= 2"),
        (["--explore-k", "-1"], "explore_k must be an integer >= 0"),
        (["--time-cap-s", "0"], "time_cap_s must be a positive finite number"),
        (["--recheck-top-n", "-1"], "recheck_top_n must be >= 0"),
        (
            ["--halving-rungs", "2,4", "--recheck-epochs", "2"],
            "recheck_epochs (2) must be >= search final budget (4)",
        ),
    ],
)
def test_main_rejects_invalid_search_args_before_data_or_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
    expected_msg: str,
) -> None:
    import dlens.agents._architecture_search as arch_search
    import dlens.tools._torch_backends as torch_backends
    import dlens.tools._training as training

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid search args must fail before data, hashing, model, or training calls")

    monkeypatch.setattr(training, "require_distinct_dirs", unexpected)
    monkeypatch.setattr(training, "build_dataset_ref", unexpected)
    monkeypatch.setattr(script, "_dir_filelist_sha256", unexpected)
    monkeypatch.setattr(arch_search, "ArchitectureGenerator", unexpected)
    monkeypatch.setattr(arch_search, "ArchitectureJudge", unexpected)
    monkeypatch.setattr(torch_backends, "TorchTrainBackend", unexpected)

    with pytest.raises(SystemExit) as exc_info:
        script.main(_base_args(tmp_path, *extra_args))

    assert exc_info.value.code == 2
    assert expected_msg in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra_args", "expected_msg"),
    [
        (["--n-candidates", "0"], "num_candidates must be an integer >= 1"),
        (["--top-k", "0"], "top_k must be an integer >= 1"),
    ],
)
def test_live_llm_rejects_invalid_search_args_without_constructing_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
    expected_msg: str,
) -> None:
    import dlens.agents._architecture_search as arch_search
    import dlens.tools._torch_backends as torch_backends
    import dlens.tools._training as training

    def unexpected(*args, **kwargs):
        pytest.fail("--live-llm must not touch data or build model clients for invalid search args")

    monkeypatch.setattr(training, "require_distinct_dirs", unexpected)
    monkeypatch.setattr(training, "build_dataset_ref", unexpected)
    monkeypatch.setattr(script, "_dir_filelist_sha256", unexpected)
    monkeypatch.setattr(arch_search, "ArchitectureGenerator", unexpected)
    monkeypatch.setattr(arch_search, "ArchitectureJudge", unexpected)
    monkeypatch.setattr(torch_backends, "TorchTrainBackend", unexpected)

    args = [
        "--live-llm",
        "--data-root",
        str(tmp_path),
        "--out",
        str(tmp_path / "out.json"),
        *extra_args,
    ]
    with pytest.raises(SystemExit) as exc_info:
        script.main(args)

    assert exc_info.value.code == 2
    assert expected_msg in capsys.readouterr().err


def test_main_accepts_max_epochs_1000_boundary(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No .npy samples found"):
        script.main(
            _base_args(
                tmp_path,
                "--candidate-epochs",
                "1000",
                "--halving-rungs",
                "500,1000",
                "--recheck-epochs",
                "1000",
            )
        )


@pytest.mark.parametrize(
    ("out_flag", "in_flag"),
    [
        ("--out", "--source"),
        ("--out", "--e4-json"),
        ("--out", "--e3b-json"),
        ("--md-out", "--source"),
        ("--md-out", "--resummarize"),
        ("--md-out", "--e4-json"),
        ("--md-out", "--e3b-json"),
    ],
)
def test_main_refuses_to_overwrite_input(
    out_flag: str,
    in_flag: str,
    input_and_alias,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source, out = input_and_alias
    before = source.read_bytes()
    other_out = tmp_path / ("other_report.md" if out_flag == "--out" else "other_report.json")
    argv = [
        "--out",
        str(out if out_flag == "--out" else other_out),
        "--overwrite",
        in_flag,
        str(source),
    ]
    if out_flag == "--md-out":
        argv.extend(["--md-out", str(out)])
    if in_flag in ("--e4-json", "--e3b-json"):
        argv.extend(["--resummarize", str(REPO / "docs" / "recovery_search_comparison.json")])

    with pytest.raises(SystemExit) as exc:
        script.main(argv)

    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"{out_flag} and {in_flag} must be different files" in err
    assert source.read_bytes() == before


def test_main_allows_resummarize_in_place_with_overwrite(tmp_path: Path) -> None:
    saved = tmp_path / "report.json"
    saved.write_bytes((REPO / "docs" / "recovery_search_comparison.json").read_bytes())
    before = json.loads(saved.read_text(encoding="utf-8"))

    rc = script.main(["--resummarize", str(saved), "--out", str(saved), "--overwrite"])

    assert rc == 0
    after = json.loads(saved.read_text(encoding="utf-8"))
    for key in ("baseline", "recovery", "winner_eval_details"):
        assert after[key] == before[key]


# --- output path with a non-directory parent ---


@pytest.mark.parametrize("flag", ["--out", "--md-out"])
def test_guard_rejects_parent_that_is_a_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    parser = argparse.ArgumentParser(prog="run_recovery_search_comparison.py")
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    out = blocker / "report.json"

    with pytest.raises(SystemExit) as exc_info:
        script._guard_output_path(parser, flag, str(out))

    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert flag in err
    assert f"parent of {out.resolve()} ({blocker.resolve()}) is not a directory" in err


def test_guard_rejects_nested_path_below_file_ancestor(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = argparse.ArgumentParser(prog="run_recovery_search_comparison.py")
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    out = blocker / "missing" / "report.json"

    with pytest.raises(SystemExit) as exc_info:
        script._guard_output_path(parser, "--out", str(out))

    assert exc_info.value.code == 2
    assert "is not a directory" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["source", "resummarize"])
@pytest.mark.parametrize("flag", ["--out", "--md-out"])
def test_main_rejects_file_parent_before_data_or_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    flag: str,
) -> None:
    import dlens.agents._architecture_search as arch_search
    import dlens.tools._torch_backends as torch_backends
    import dlens.tools._training as training

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid output path must fail before data, hashing, model, or training calls")

    monkeypatch.setattr(training, "require_distinct_dirs", unexpected)
    monkeypatch.setattr(training, "build_dataset_ref", unexpected)
    monkeypatch.setattr(script, "_dir_filelist_sha256", unexpected)
    monkeypatch.setattr(arch_search, "ArchitectureGenerator", unexpected)
    monkeypatch.setattr(arch_search, "ArchitectureJudge", unexpected)
    monkeypatch.setattr(torch_backends, "TorchTrainBackend", unexpected)

    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    bad_out = blocker / "report.json"
    if flag == "--out":
        good_out = tmp_path / "good.md"
        args = ["--out", str(bad_out), "--md-out", str(good_out)]
    else:
        good_out = tmp_path / "good.json"
        args = ["--out", str(good_out), "--md-out", str(bad_out)]
    if mode == "source":
        args += ["--source", SOURCE, "--data-root", str(tmp_path)]
    else:
        args += ["--resummarize", str(REPO / "docs" / "recovery_search_comparison.json")]

    with pytest.raises(SystemExit) as exc_info:
        script.main(args)

    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert flag in err
    assert "is not a directory" in err
    assert not bad_out.exists()
    assert not good_out.exists()
