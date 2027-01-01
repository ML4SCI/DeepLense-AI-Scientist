from pathlib import Path
import numpy as np
import pytest
import os

from dlens.tools._dataset_split_audit import audit_dataset_splits


def write_file(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def test_no_duplicates(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "image1.npy", b"train-image")
    write_file(val / "image2.npy", b"val-image")

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    assert report["within_split_duplicates"] == []
    assert report["cross_split_duplicates"] == []


def test_within_split_duplicates(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "image1.npy", b"same-image")
    write_file(train / "image2.npy", b"same-image")
    write_file(val / "image3.npy", b"different-image")

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    duplicates = report["within_split_duplicates"]

    assert len(duplicates) == 1
    assert duplicates[0]["split"] == "train"
    assert duplicates[0]["paths"] == ["image1.npy", "image2.npy"]


def test_cross_split_duplicates(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "image1.npy", b"same-image")
    write_file(val / "image2.npy", b"same-image")

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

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

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    assert len(report["cross_split_duplicates"]) == 2


def test_missing_directory(tmp_path):
    train = tmp_path / "train"
    missing = tmp_path / "missing"

    train.mkdir()

    with pytest.raises(ValueError, match="does not exist"):
        audit_dataset_splits(
            {
                "train": train,
                "validation": missing,
            }
        )


def test_requires_two_splits(tmp_path):
    train = tmp_path / "train"
    train.mkdir()

    with pytest.raises(ValueError, match="At least two"):
        audit_dataset_splits({"train": train})


@pytest.mark.parametrize("blank_name", ["", " "])
def test_blank_split_name_raises_error(tmp_path, blank_name):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "a.npy", b"train")
    write_file(val / "b.npy", b"validation")

    with pytest.raises(ValueError, match="Split names must be nonempty"):
        audit_dataset_splits(
            {
                blank_name: train,
                "validation": val,
            }
        )


def test_nested_files_use_relative_paths(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "class_a" / "image.npy", b"same-image")
    write_file(val / "class_b" / "image.npy", b"same-image")

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    files = report["cross_split_duplicates"][0]["files"]

    assert files == [
        {"split": "train", "path": "class_a/image.npy"},
        {"split": "validation", "path": "class_b/image.npy"},
    ]


def test_within_split_only_duplicates_have_empty_cross_split_result(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "a.npy", b"same-image")
    write_file(train / "b.npy", b"same-image")
    write_file(val / "c.npy", b"different-image")

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    assert len(report["within_split_duplicates"]) == 1
    assert report["cross_split_duplicates"] == []


def test_multiple_copies_across_splits_include_all_files(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "a.npy", b"same-image")
    write_file(train / "b.npy", b"same-image")
    write_file(val / "c.npy", b"same-image")

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    duplicates = report["cross_split_duplicates"]

    assert len(duplicates) == 1
    assert duplicates[0]["files"] == [
        {"split": "train", "path": "a.npy"},
        {"split": "train", "path": "b.npy"},
        {"split": "validation", "path": "c.npy"},
    ]


def test_different_numpy_values_are_not_duplicates(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    train.mkdir()
    val.mkdir()

    np.save(train / "a.npy", np.array([1, 2, 3], dtype=np.float32))
    np.save(val / "b.npy", np.array([4, 5, 6], dtype=np.float32))

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    assert report["within_split_duplicates"] == []
    assert report["cross_split_duplicates"] == []


def test_audit_does_not_modify_input_files(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "a.npy", b"same-image")
    write_file(train / "b.npy", b"same-image")
    write_file(val / "c.npy", b"same-image")

    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }

    audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    after = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }

    assert before == after


def test_scanned_file_counts(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "a.npy", b"one")
    write_file(train / "b.npy", b"two")
    write_file(val / "c.npy", b"three")

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    assert report["scanned_files"] == {
        "train": 2,
        "validation": 1,
    }


def test_empty_split_raises_error(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    train.mkdir()
    write_file(val / "a.npy", b"valid")

    with pytest.raises(ValueError, match="No .npy files found"):
        audit_dataset_splits(
            {
                "train": train,
                "validation": val,
            }
        )


def test_non_directory_path_raises_error(tmp_path):
    train = tmp_path / "train"
    val_file = tmp_path / "val.npy"

    write_file(train / "a.npy", b"valid")
    write_file(val_file, b"not a directory")

    with pytest.raises(ValueError, match="not a directory"):
        audit_dataset_splits(
            {
                "train": train,
                "validation": val_file,
            }
        )


def test_identical_split_directories_are_rejected(tmp_path):
    train = tmp_path / "train"

    write_file(train / "a.npy", b"valid")

    with pytest.raises(ValueError, match="identical or nested"):
        audit_dataset_splits(
            {
                "train": train,
                "validation": train,
            }
        )


def test_nested_split_directories_are_rejected(tmp_path):
    train = tmp_path / "train"
    val = train / "val"

    write_file(train / "a.npy", b"train")
    write_file(val / "b.npy", b"validation")

    with pytest.raises(ValueError, match="identical or nested"):
        audit_dataset_splits(
            {
                "train": train,
                "validation": val,
            }
        )


def test_symlinked_directory_is_scanned(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    external = tmp_path / "external"

    write_file(external / "a.npy", b"same-image")
    write_file(val / "b.npy", b"same-image")

    train.mkdir()
    linked_directory = train / "linked_class"

    try:
        linked_directory.symlink_to(external, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks are not supported")

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    assert len(report["cross_split_duplicates"]) == 1
    assert report["cross_split_duplicates"][0]["files"] == [
        {"split": "train", "path": "linked_class/a.npy"},
        {"split": "validation", "path": "b.npy"},
    ]


def test_dangling_npy_symlink_raises_error(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "a.npy", b"valid")
    write_file(val / "b.npy", b"valid")

    dangling = train / "missing.npy"

    try:
        dangling.symlink_to(train / "does_not_exist.npy")
    except OSError:
        pytest.skip("File symlinks are not supported")

    with pytest.raises(ValueError, match="Dangling .npy symlink"):
        audit_dataset_splits(
            {
                "train": train,
                "validation": val,
            }
        )


def test_symlink_directory_loop_does_not_recurse_forever(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "a.npy", b"train")
    write_file(val / "b.npy", b"validation")

    loop = train / "loop"

    try:
        loop.symlink_to(train, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks are not supported")

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    assert report["scanned_files"] == {
        "train": 1,
        "validation": 1,
    }


def test_unreadable_subdirectory_raises_error(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    unreadable = train / "no_lenses"

    write_file(train / "a.npy", b"train")
    write_file(unreadable / "b.npy", b"hidden")
    write_file(val / "c.npy", b"validation")

    original_mode = unreadable.stat().st_mode & 0o777

    try:
        os.chmod(unreadable, 0)

        if os.access(unreadable, os.R_OK):
            pytest.skip("Current user can still read permission-restricted directory")

        with pytest.raises(OSError):
            audit_dataset_splits(
                {
                    "train": train,
                    "validation": val,
                }
            )
    finally:
        os.chmod(unreadable, original_mode)


def test_symlink_directory_into_other_split_raises(tmp_path: Path) -> None:
    train = tmp_path / "train"
    val = tmp_path / "val"
    train.mkdir()
    val.mkdir()
    np.save(train / "a.npy", np.zeros((2, 2)))
    np.save(val / "b.npy", np.ones((2, 2)))

    link = train / "link"
    try:
        link.symlink_to(val, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not supported in this environment")

    with pytest.raises(ValueError) as exc_info:
        audit_dataset_splits({"train": train, "val": val})
    assert str(exc_info.value) == "split 'train' reaches into split 'val' through train/link"


def test_symlink_npy_file_into_other_split_raises(tmp_path: Path) -> None:
    train = tmp_path / "train"
    val = tmp_path / "val"
    train.mkdir()
    val.mkdir()
    np.save(train / "a.npy", np.zeros((2, 2)))
    target = val / "b.npy"
    np.save(target, np.ones((2, 2)))

    link = train / "x.npy"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are not supported in this environment")

    with pytest.raises(ValueError) as exc_info:
        audit_dataset_splits({"train": train, "val": val})
    assert str(exc_info.value) == "split 'train' reaches into split 'val' through train/x.npy"


def test_symlink_to_parent_directory_holding_both_splits_raises(tmp_path: Path) -> None:
    train = tmp_path / "train"
    val = tmp_path / "val"
    train.mkdir()
    val.mkdir()
    np.save(train / "a.npy", np.zeros((2, 2)))
    np.save(val / "b.npy", np.ones((2, 2)))

    link = train / "up"
    try:
        link.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not supported in this environment")

    with pytest.raises(ValueError) as exc_info:
        audit_dataset_splits({"train": train, "val": val})
    assert str(exc_info.value) == "split 'train' reaches into split 'val' through train/up"


def test_uppercase_npy_extension_is_ignored(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "a.npy", b"train")
    write_file(train / "A.NPY", b"ignored")
    write_file(val / "b.npy", b"validation")

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    assert report["scanned_files"] == {
        "train": 1,
        "validation": 1,
    }


def test_same_non_npy_file_in_both_splits_is_ignored(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"

    write_file(train / "a.npy", b"train")
    write_file(val / "b.npy", b"validation")
    write_file(train / "README.txt", b"same-notes")
    write_file(val / "README.txt", b"same-notes")

    report = audit_dataset_splits(
        {
            "train": train,
            "validation": val,
        }
    )

    assert report["scanned_files"] == {
        "train": 1,
        "validation": 1,
    }
    assert report["cross_split_duplicates"] == []
