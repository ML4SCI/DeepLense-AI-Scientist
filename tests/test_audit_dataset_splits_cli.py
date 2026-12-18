
import subprocess
import sys
from pathlib import Path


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
        "--split", f"train={train}",
        "--split", f"validation={val}",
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
        "--split", f"train={train}",
        "--split", f"validation={val}",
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
        "--split", f"train={train}",
        "--split", f"validation={val}",
        "--fail-on-cross-split-duplicates",
    )

    assert result.returncode == 0
    assert "No duplicate" in result.stdout


def test_cli_rejects_duplicate_split_names(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "validation"
    train.mkdir()
    val.mkdir()

    result = run_cli(
        "--split", f"train={train}",
        "--split", f"train={val}",
    )

    assert result.returncode != 0
    assert "Duplicate split name" in result.stderr


def test_cli_requires_two_splits(tmp_path):
    train = tmp_path / "train"
    train.mkdir()

    result = run_cli("--split", f"train={train}")

    assert result.returncode != 0
    assert "At least two" in result.stderr
