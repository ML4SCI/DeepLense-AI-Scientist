"""Offline tests for checkpoint error-overlap analysis."""

import errno
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.analyze_error_overlap import (
    Checkpoint,
    check_alignment,
    compare_checkpoints,
    compute_overlap,
    load_checkpoint,
    main,
    summarize_overlap,
)


@pytest.mark.parametrize(
    ("a", "b", "observed", "expected", "excess_pp"),
    [
        ([1, 1, 0, 0], [1, 1, 0, 0], 2, 1.0, 25.0),
        ([1, 1, 0, 0], [0, 0, 1, 1], 0, 1.0, -25.0),
        ([1, 1, 0, 0], [0, 1, 1, 0], 1, 1.0, 0.0),
        ([0, 0, 0, 0], [1, 1, 0, 0], 0, 0.0, 0.0),
        ([1, 0, 0, 0], [1, 1, 1, 0], 1, 0.75, 6.25),
    ],
)
def test_compute_overlap(a, b, observed, expected, excess_pp):
    result = compute_overlap(
        np.array(a, dtype=bool),
        np.array(b, dtype=bool),
    )

    assert result["observed"] == observed
    assert result["expected"] == pytest.approx(expected)
    assert result["excess_pp"] == pytest.approx(excess_pp)


def make_payload(seed=0):
    """Build a synthetic validation artifact with one tied prediction."""
    names = ["no_sub", "cdm", "axion"]
    labels = np.repeat(np.arange(3), 1200)
    probs = np.eye(3)[labels]

    # Preserve a valid saved prediction that differs from argmax.
    probs[seed] = [0.5, 0.5, 0.0]
    predictions = labels.copy()
    predictions[seed] = 1

    filenames = [f"{names[y]}_{i}.npy" for i, y in enumerate(labels)]

    return {
        "run_metadata": {"seed": seed},
        "schema_version": 2,
        "dataset": {"split": "validation", "class_names": names},
        "sample_filenames": filenames,
        "true_labels": labels.tolist(),
        "predictions": predictions.tolist(),
        "probabilities": probs.tolist(),
    }


def test_checkpoint_alignment_and_ties(tmp_path):
    payload = make_payload()
    filenames = payload["sample_filenames"]

    path = tmp_path / "val_probabilities.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    original = load_checkpoint(path)
    assert np.flatnonzero(original.errors).tolist() == [0]

    # Swapping two images of the same class must fail alignment.
    filenames[1], filenames[2] = filenames[2], filenames[1]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="filenames or order"):
        check_alignment(original, load_checkpoint(path))


def test_compare_checkpoints():
    labels = np.repeat(np.arange(3), 5)
    names = tuple(f"image_{i}" for i in range(15))
    checkpoints = {}

    for run in ("A", "B"):
        for seed in range(5):
            errors = np.arange(15) == seed
            checkpoints[run, seed] = Checkpoint(names, labels, errors)

    rows = compare_checkpoints(checkpoints)

    assert len(rows) == 45
    assert len({frozenset((r["a"], r["b"])) for r in rows}) == 45
    assert sum(r["group"] == "within_set" for r in rows) == 20
    assert sum(r["group"] == "matching_seed" for r in rows) == 5
    assert sum(r["group"] == "different_seed" for r in rows) == 20

    for row in rows:
        run_a, seed_a = row["a"]
        run_b, seed_b = row["b"]

        assert (row["group"] == "within_set") == (run_a == run_b)
        assert (row["group"] == "matching_seed") == (
            run_a != run_b and seed_a == seed_b
        )

        expected = 16 if row["group"] == "matching_seed" else -4
        assert row["per_class"]["no_sub"]["excess_pp"] == pytest.approx(expected)
        assert row["score_pp"] == pytest.approx(expected / 3)

    del checkpoints["B", 4]
    with pytest.raises(ValueError, match="seeds"):
        compare_checkpoints(checkpoints)


def test_summarize_overlap():
    checkpoint = Checkpoint(
        ("a", "b", "c"),
        np.arange(3),
        np.zeros(3, dtype=bool),
    )

    rows = compare_checkpoints(
        {(run, seed): checkpoint for run in ("A", "B") for seed in range(5)}
    )

    # Use distinct scores to detect accidental inclusion of within-set pairs.
    for row in rows:
        if row["group"] == "within_set":
            row["score_pp"] = 20.0
        elif row["group"] == "matching_seed":
            row["score_pp"] = float(row["a"][1])
        else:
            row["score_pp"] = row["b"][1] - 3.5

    summary = summarize_overlap(rows)

    assert summary["matching_by_seed_pp"] == {i: float(i) for i in range(5)}
    assert summary["matching_mean_pp"] == 2.0
    assert summary["different_mean_pp"] == -1.5
    assert summary["contrast_pp"] == 3.5


@pytest.fixture
def cli_args(tmp_path):
    args = []
    root = Path(__file__).resolve().parents[1] / "docs" / "model1_measured_run"

    # Read checkpoint identities independently of the summary loader under test.
    for run, folder in (("a", root / "checkpoint_comparison"), ("b", root)):
        args.append(f"--set-{run}")

        for seed in range(5):
            report = folder / f"seed{seed}" / "val_calibration.json"
            metadata = json.loads(report.read_bytes())["provenance"]["run_metadata"]

            path = tmp_path / f"{run}{seed}.json"
            payload = make_payload(seed)
            payload["run_metadata"]["checkpoint_sha256"] = metadata["checkpoint_sha256"]

            path.write_text(json.dumps(payload), encoding="utf-8")
            args.append(str(path))

    return args


def test_cli_report(cli_args, tmp_path):
    output = tmp_path / "report.json"
    main([*cli_args, "--output", str(output)])

    report = json.loads(output.read_text(encoding="utf-8"))

    assert len(report["pairs"]) == 45

    # Matching seeds share one extra miss across 3,600 images.
    assert report["summary"]["contrast_pp"] == pytest.approx(100 / 3600)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("swapped", "Expected seed 0"),
        ("wrong_run", "Unexpected checkpoint"),
        ("duplicate", "distinct prediction paths"),
    ],
)
def test_cli_rejects_bad_inputs(cli_args, tmp_path, capsys, case, message):
    output = tmp_path / "report.json"

    if case == "wrong_run":
        cli_args[1], cli_args[7] = cli_args[7], cli_args[1]
    elif case == "duplicate":
        cli_args[7] = cli_args[1]
    else:
        cli_args[1], cli_args[2] = cli_args[2], cli_args[1]

    with pytest.raises(SystemExit) as exc:
        main([*cli_args, "--output", str(output)])

    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()


def test_pair_score_uses_each_class_baseline():
    labels = np.repeat(np.arange(3), 4)
    names = tuple(f"img_{i}" for i in range(12))

    a = np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0], dtype=bool)
    b = np.array([1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0], dtype=bool)

    checkpoints = {
        (run, seed): Checkpoint(names, labels, errors)
        for run, errors in (("A", a), ("B", b))
        for seed in range(5)
    }

    rows = compare_checkpoints(checkpoints)
    pair = next(r for r in rows if r["a"] == ("A", 0) and r["b"] == ("B", 0))

    scores = {k: v["excess_pp"] for k, v in pair["per_class"].items()}

    assert scores == pytest.approx({"no_sub": 25, "cdm": -25, "axion": 6.25})
    assert pair["score_pp"] == pytest.approx(6.25 / 3)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("bad_labels", "list of true labels"),
        ("holdout", "validation artifact"),
        ("missing_predictions", "Missing saved predictions"),
        ("duplicate_image", "duplicate"),
        ("short_class", "1,200 validation images per class"),
    ],
)
def test_rejects_invalid_artifacts(tmp_path, case, message):
    payload = make_payload()

    if case == "bad_labels":
        payload["true_labels"] = 1
    elif case == "holdout":
        payload["dataset"]["split"] = "holdout"
    elif case == "missing_predictions":
        del payload["predictions"]
    elif case == "duplicate_image":
        payload["sample_filenames"][1] = payload["sample_filenames"][0]
    elif case == "short_class":
        for key in ("sample_filenames", "true_labels", "predictions", "probabilities"):
            payload[key].pop()

    path = tmp_path / "val_probabilities.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_checkpoint(path)


def test_cli_preserves_existing_report(cli_args, tmp_path):
    output = tmp_path / "report.json"
    output.write_text("original", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        main([*cli_args, "--output", str(output)])

    assert exc.value.code == 2
    assert output.read_text(encoding="utf-8") == "original"


@pytest.mark.parametrize(
    "failure",
    ["disk_full", "interrupt", "close", "cleanup_denied"],
)
def test_cli_report_write_failure(cli_args, tmp_path, monkeypatch, capsys, failure):
    output = tmp_path / "report.json"
    args = [*cli_args, "--output", str(output)]
    original_open = Path.open

    def open_with_failure(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        if path != output:
            return stream

        write, close = stream.write, stream.close

        def partial_write(text):
            write(text[:10])
            stream.flush()

            if failure == "interrupt":
                raise KeyboardInterrupt

            raise OSError(errno.ENOSPC, "simulated disk full")

        def failed_close():
            close()
            raise OSError(errno.ENOSPC, "simulated disk full")

        if failure == "close":
            stream.close = failed_close
        else:
            stream.write = partial_write

        return stream

    def deny_cleanup(path, **kwargs):
        assert path == output
        raise PermissionError("simulated cleanup denied")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_with_failure)

        if failure == "cleanup_denied":
            patch.setattr(Path, "unlink", deny_cleanup)

        if failure == "interrupt":
            with pytest.raises(KeyboardInterrupt):
                main(args)
        else:
            with pytest.raises(SystemExit) as exc:
                main(args)
            assert exc.value.code == 2

    stderr = capsys.readouterr().err
    if failure != "interrupt":
        assert "simulated disk full" in stderr

    if failure == "cleanup_denied":
        assert "simulated cleanup denied" in stderr
        assert output.exists()
        return

    assert not output.exists()

    main(args)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert len(report["pairs"]) == 45
