import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "audit_dataset_splits.py"


def write_file(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        check=False,
    )


def test_cli_detects_cross_split_duplicates(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "validation"

    write_file(train / "image1.npy", b"same-content")
    write_file(val / "image2.npy", b"same-content")

    result = run_cli(
        "--split",
        f"train={train}",
        "--split",
        f"validation={val}",
    )

    assert result.returncode == 0
    assert "Cross-split duplicates" in result.stdout
    assert "image1.npy" in result.stdout
    assert "image2.npy" in result.stdout


def test_cli_failure_flag_returns_nonzero(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "validation"

    write_file(train / "image.npy", b"same-content")
    write_file(val / "image.npy", b"same-content")

    result = run_cli(
        "--split",
        f"train={train}",
        "--split",
        f"validation={val}",
        "--fail-on-cross-split-duplicates",
    )

    assert result.returncode == 1
    assert "Cross-split duplicates" in result.stdout


def test_cli_clean_dataset_returns_zero(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "validation"

    write_file(train / "image1.npy", b"train-content")
    write_file(val / "image2.npy", b"validation-content")

    result = run_cli(
        "--split",
        f"train={train}",
        "--split",
        f"validation={val}",
        "--fail-on-cross-split-duplicates",
    )

    assert result.returncode == 0
    assert "No duplicate" in result.stdout
    assert "Scanned .npy files:" in result.stdout
    assert "train: 1" in result.stdout
    assert "validation: 1" in result.stdout


def test_cli_rejects_duplicate_split_names(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "validation"
    train.mkdir()
    val.mkdir()

    result = run_cli(
        "--split",
        f"train={train}",
        "--split",
        f"train={val}",
    )

    assert result.returncode != 0
    assert "Duplicate split name" in result.stderr


def test_cli_requires_two_splits(tmp_path):
    train = tmp_path / "train"
    train.mkdir()

    result = run_cli("--split", f"train={train}")

    assert result.returncode != 0
    assert "At least two" in result.stderr


def test_cli_within_split_duplicates_return_zero_with_failure_flag(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "validation"

    write_file(train / "a.npy", b"same-content")
    write_file(train / "b.npy", b"same-content")
    write_file(val / "c.npy", b"different-content")

    result = run_cli(
        "--split",
        f"train={train}",
        "--split",
        f"validation={val}",
        "--fail-on-cross-split-duplicates",
    )

    assert result.returncode == 0
    assert "Within-split duplicates" in result.stdout
    assert "Cross-split duplicates" not in result.stdout


def test_cli_missing_directory_returns_two(tmp_path):
    train = tmp_path / "train"
    missing = tmp_path / "missing"

    write_file(train / "a.npy", b"train-content")

    result = run_cli(
        "--split",
        f"train={train}",
        "--split",
        f"validation={missing}",
    )

    assert result.returncode == 2
    assert "does not exist" in result.stderr


def test_cli_empty_split_returns_two(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "validation"

    write_file(train / "a.npy", b"train-content")
    val.mkdir()

    result = run_cli(
        "--split",
        f"train={train}",
        "--split",
        f"validation={val}",
    )

    assert result.returncode == 2
    assert "No .npy files found" in result.stderr


def test_cli_overlapping_directories_return_two(tmp_path):
    train = tmp_path / "train"
    val = train / "validation"

    write_file(train / "a.npy", b"train-content")
    write_file(val / "b.npy", b"validation-content")

    result = run_cli(
        "--split",
        f"train={train}",
        "--split",
        f"validation={val}",
    )

    assert result.returncode == 2
    assert "identical or nested" in result.stderr


def test_cli_cross_split_symlink_returns_two(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    write_file(train / "a.npy", b"train-content")
    write_file(val / "b.npy", b"val-content")

    link = train / "link"
    try:
        link.symlink_to(val, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not supported in this environment")

    result = run_cli(
        "--split",
        f"train={train}",
        "--split",
        f"val={val}",
    )

    assert result.returncode == 2
    assert "Error: split 'train' reaches into split 'val' through train/link" in result.stderr


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows strips trailing spaces from directory names",
)
def test_cli_preserves_trailing_space_in_directory_path(tmp_path):
    train = tmp_path / "train"
    clean_val = tmp_path / "val"
    trailing_space_val = tmp_path / "val "

    write_file(train / "image.npy", b"same-content")
    write_file(clean_val / "clean.npy", b"different-content")
    write_file(trailing_space_val / "image.npy", b"same-content")

    result = run_cli(
        "--split",
        f"train={train}",
        "--split",
        f"val={trailing_space_val}",
        "--fail-on-cross-split-duplicates",
    )

    assert result.returncode == 1
    assert "Cross-split duplicates" in result.stdout
    assert "image.npy" in result.stdout


def test_cli_rejects_blank_directory_argument(tmp_path):
    train = tmp_path / "train"
    train.mkdir()

    result = run_cli(
        "--split",
        f"train={train}",
        "--split",
        "val= ",
    )

    assert result.returncode == 2
    assert "Both split name and directory must be provided." in result.stderr
