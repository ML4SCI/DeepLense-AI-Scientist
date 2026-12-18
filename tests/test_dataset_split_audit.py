
from pathlib import Path

import pytest

from dlens.tools._dataset_split_audit import audit_dataset_splits


def write_file(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def test_no_duplicates(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "image1.npy", b"train-image")
    write_file(val / "image2.npy", b"val-image")

    report = audit_dataset_splits({
        "train": train,
        "validation": val,
    })

    assert report["within_split_duplicates"] == []
    assert report["cross_split_duplicates"] == []


def test_within_split_duplicates(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "image1.npy", b"same-image")
    write_file(train / "image2.npy", b"same-image")
    write_file(val / "image3.npy", b"different-image")

    report = audit_dataset_splits({
        "train": train,
        "validation": val,
    })

    duplicates = report["within_split_duplicates"]

    assert len(duplicates) == 1
    assert duplicates[0]["split"] == "train"
    assert duplicates[0]["paths"] == ["image1.npy", "image2.npy"]


def test_cross_split_duplicates(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "image1.npy", b"same-image")
    write_file(val / "image2.npy", b"same-image")

    report = audit_dataset_splits({
        "train": train,
        "validation": val,
    })

    duplicates = report["cross_split_duplicates"]

    assert len(duplicates) == 1
    assert duplicates[0]["files"] == [
        {"split": "train", "path": "image1.npy"},
        {"split": "validation", "path": "image2.npy"},
    ]


def test_multiple_duplicate_groups(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "a.npy", b"image-a")
    write_file(val / "b.npy", b"image-a")

    write_file(train / "c.npy", b"image-b")
    write_file(val / "d.npy", b"image-b")

    report = audit_dataset_splits({
        "train": train,
        "validation": val,
    })

    assert len(report["cross_split_duplicates"]) == 2


def test_missing_directory(tmp_path):
    train = tmp_path / "train"
    missing = tmp_path / "missing"

    train.mkdir()

    with pytest.raises(ValueError, match="does not exist"):
        audit_dataset_splits({
            "train": train,
            "validation": missing,
        })


def test_requires_two_splits(tmp_path):
    train = tmp_path / "train"
    train.mkdir()

    with pytest.raises(ValueError, match="At least two"):
        audit_dataset_splits({"train": train})


def test_nested_files_use_relative_paths(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "class_a" / "image.npy", b"same-image")
    write_file(val / "class_b" / "image.npy", b"same-image")

    report = audit_dataset_splits({
        "train": train,
        "validation": val,
    })

    files = report["cross_split_duplicates"][0]["files"]

    assert files == [
        {"split": "train", "path": "class_a/image.npy"},
        {"split": "validation", "path": "class_b/image.npy"},
    ]
