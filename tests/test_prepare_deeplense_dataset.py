import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_deeplense_dataset.py"


def run(src, out, frac="0.2", seed="0", *, classes="no_sub", dry_run=False):
    return subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--src",
            src,
            "--out",
            out,
            "--classes",
            classes,
            "--val-frac",
            frac,
            "--seed",
            seed,
            *(["--dry-run"] if dry_run else []),
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def snapshot(out):
    return {
        f.relative_to(out): (f.stat().st_dev, f.stat().st_ino)
        for f in out.rglob("*.npy")
    }


@pytest.mark.parametrize(("frac", "seed"), [("0.2", "0"), ("0.4", "0"), ("0.2", "1")])
def test_fresh_split_and_rejected_rerun(tmp_path, frac, seed):
    files = [tmp_path / f"no_sub_{i}.npy" for i in range(10)]
    for f in files:
        f.touch()
    out = tmp_path / "out"
    result = run(tmp_path, out)
    assert result.returncode == 0, result.stderr
    assert "8 train / 2 val" in result.stdout
    random.Random(0).shuffle(files)
    for split, sources in (("val", files[:2]), ("train", files[2:])):
        for i, source in enumerate(sources):
            assert source.samefile(out / split / f"no_sub_{i:05d}.npy")
    original = snapshot(out)
    assert len(set(original.values())) == 10
    result = run(tmp_path, out, frac, seed)
    assert result.returncode != 0
    assert "fresh output directory" in result.stderr
    assert snapshot(out) == original


def test_existing_partial_split(tmp_path):
    for i in range(5):
        (tmp_path / f"no_sub_{i}.npy").touch()
    out = tmp_path / "out"
    (out / "train").mkdir(parents=True)
    assert run(tmp_path, out).returncode != 0
    assert list(out.rglob("*")) == [out / "train"]


@pytest.mark.parametrize("dry_run", [False, True])
def test_alias_across_splits(tmp_path, dry_run):
    source = tmp_path / "no_sub_0.npy"
    source.touch()
    os.link(source, tmp_path / "no_sub_1.npy")
    out = tmp_path / "out"
    result = run(tmp_path, out, "0.5", dry_run=dry_run)
    assert result.returncode != 0
    assert "both train and val" in result.stderr
    assert not out.exists()


def test_dry_run_counts_match_real_split_without_creating_output(tmp_path):
    for cls, count in (("no_sub", 10), ("cdm", 8)):
        for i in range(count):
            (tmp_path / f"{cls}_{i}.npy").touch()
    out = tmp_path / "new-parent" / "out"
    options = {"classes": "no_sub,cdm", "frac": "0.25", "seed": "7"}

    preview = run(tmp_path, out, **options, dry_run=True)
    assert preview.returncode == 0, preview.stderr
    assert "does not exist" in preview.stdout
    assert not out.parent.exists()

    result = run(tmp_path, out, **options)
    assert result.returncode == 0, result.stderr
    assert preview.stdout.splitlines()[:-1] == result.stdout.splitlines()[:-1] == [
        "no_sub: 8 train / 2 val",
        "cdm: 6 train / 2 val",
    ]
    assert not preview.stderr
    assert not result.stderr


def test_dry_run_reports_existing_output_without_changing_it(tmp_path):
    for i in range(5):
        (tmp_path / f"no_sub_{i}.npy").touch()
    out = tmp_path / "out"
    out.mkdir()
    marker = out / "existing.txt"
    marker.write_text("keep me", encoding="utf-8")

    preview = run(tmp_path, out, dry_run=True)

    assert preview.returncode == 0, preview.stderr
    assert "no_sub: 4 train / 1 val" in preview.stdout
    assert "already exists" in preview.stdout
    assert list(out.iterdir()) == [marker]
    assert marker.read_text(encoding="utf-8") == "keep me"


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(
    ("frac", "count", "train", "val"),
    [("0.2", 3, 3, 0), ("0.5", 1, 1, 0), ("0.05", 10, 10, 0),
     ("0", 10, 10, 0), ("1", 10, 0, 10)],
)
def test_rejects_empty_split_before_writing(tmp_path, dry_run, frac, count, train, val):
    for i in range(count):
        (tmp_path / f"cdm_{i}.npy").touch()
    classes = "cdm"
    if frac == "0.2":
        # A valid first class must not leave a partial output.
        for i in range(5):
            (tmp_path / f"no_sub_{i}.npy").touch()
        classes = "no_sub,cdm"
    out = tmp_path / "nested/out"
    result = run(tmp_path, out, frac, classes=classes, dry_run=dry_run)
    assert result.returncode == 2
    assert "cdm" in result.stderr
    assert f"{train} train / {val} val" in result.stderr
    assert not out.parent.exists()


@pytest.mark.parametrize(
    ("classes_arg", "files_by_class", "val_frac"),
    [
        ("a,a_b", {"a": ["a_0.npy", "a_1.npy"], "a_b": ["a_b_0.npy", "a_b_1.npy"]}, "0.5"),
        ("a_b,a", {"a": ["a_0.npy", "a_1.npy"], "a_b": ["a_b_0.npy", "a_b_1.npy"]}, "0.5"),
        (
            "a,a_b,a_b_c",
            {
                "a": ["a_0.npy", "a_1.npy"],
                "a_b": ["a_b_0.npy", "a_b_1.npy"],
                "a_b_c": ["a_b_c_0.npy", "a_b_c_1.npy"],
            },
            "0.5",
        ),
        (
            "a,a_b",
            {"a": ["a_image.npy", "a_extra.npy"], "a_b": ["a_b_sim.npy", "a_b_extra.npy"]},
            "0.5",
        ),
        ("A,a_b", {"A": ["A_0.npy", "A_1.npy"], "a_b": ["a_b_0.npy", "a_b_1.npy"]}, "0.5"),
    ],
    ids=["prefix-order", "reversed-order", "three-prefixes", "nonnumeric-suffix", "case-norm"],
)
def test_class_prefix_collision_assigns_longest_prefix(
    tmp_path, classes_arg, files_by_class, val_frac
):
    src = tmp_path / "raw"
    src.mkdir()
    expected_inodes = {}
    for cls, names in files_by_class.items():
        for name in names:
            p = src / name
            p.write_bytes(cls.encode())
            expected_inodes[(p.stat().st_dev, p.stat().st_ino)] = cls

    out = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--src",
            src,
            "--out",
            out,
            "--classes",
            classes_arg,
            "--val-frac",
            val_frac,
            "--seed",
            "0",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    linked = list(out.rglob("*.npy"))
    total_expected = sum(len(names) for names in files_by_class.values())
    assert len(linked) == total_expected
    seen_inodes = set()
    for link in linked:
        st = link.stat()
        inode = (st.st_dev, st.st_ino)
        seen_inodes.add(inode)
        assigned_cls = expected_inodes[inode]
        assert link.name.startswith(f"{assigned_cls}_"), (
            f"{link.name} was mislabeled as {link.name.rsplit('_', 1)[0]} "
            f"instead of {assigned_cls}"
        )
    assert len(seen_inodes) == total_expected


def test_prefix_only_match_does_not_satisfy_shorter_class(tmp_path):
    src = tmp_path / "raw"
    src.mkdir()
    (src / "a_b_0.npy").touch()
    out = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--src",
            src,
            "--out",
            out,
            "--classes",
            "a,a_b",
            "--val-frac",
            "0.5",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "No files for class 'a'" in result.stderr
    assert not out.exists()


@pytest.mark.parametrize(
    ("literal_name", "sibling_name"),
    [
        ("raw[1]", "raw1"),
        pytest.param(
            "raw*set",
            "rawXset",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="Windows does not allow '*' in directory names",
            ),
        ),
        pytest.param(
            "raw?set",
            "rawXset",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="Windows does not allow '?' in directory names",
            ),
        ),
    ],
)
def test_src_with_glob_metacharacters_does_not_read_sibling(
    tmp_path, literal_name, sibling_name
):
    literal_src = tmp_path / literal_name
    sibling_src = tmp_path / sibling_name
    literal_src.mkdir()
    sibling_src.mkdir()
    lit_file = literal_src / "no_sub_0.npy"
    lit_file.write_bytes(b"literal")
    (literal_src / "no_sub_1.npy").touch()
    (sibling_src / "no_sub_0.npy").write_bytes(b"sibling")

    out = tmp_path / "out"
    result = run(literal_src, out, frac="0.5")
    assert result.returncode == 0, result.stderr
    linked = list(out.rglob("*.npy"))
    assert len(linked) == 2
    assert any(lit_file.samefile(link) for link in linked)


def test_overlap_with_validation_keeps_source_labels_separate(tmp_path):
    src = tmp_path / "raw"
    src.mkdir()
    sources = {}
    for cls in ("a", "a_b"):
        for i in range(2):
            source = src / f"{cls}_{i}.npy"
            source.touch()
            sources[source] = cls

    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, SCRIPT, "--src", src, "--out", out,
         "--classes", "a,a_b", "--val-frac", "0.5", "--seed", "1"],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert len(list(out.rglob("*.npy"))) == 4
    for cls in ("a", "a_b"):
        for split in ("train", "val"):
            link = out / split / f"{cls}_00000.npy"
            assert link.exists()
            assert sum(link.samefile(source) for source, label in sources.items()
                       if label == cls) == 1
    assert len({(link.stat().st_dev, link.stat().st_ino)
                for link in out.rglob("*.npy")}) == 4


def test_genuine_alias_across_classes_and_splits_is_rejected(tmp_path):
    src = tmp_path / "raw"
    src.mkdir()
    first = src / "a_0.npy"
    first.touch()
    (src / "a_1.npy").touch()
    os.link(first, src / "a_b_0.npy")
    (src / "a_b_1.npy").touch()
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, SCRIPT, "--src", src, "--out", out,
         "--classes", "a,a_b", "--val-frac", "0.5", "--seed", "4"],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "would appear in both train and val" in result.stderr
    assert not out.exists()


def test_literal_class_name_does_not_read_glob_sibling(tmp_path):
    src = tmp_path / "raw"
    src.mkdir()
    literal = src / "a[1]_image.npy"
    literal.touch()
    (src / "a[1]_other.npy").touch()
    (src / "a1_image.npy").touch()
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, SCRIPT, "--src", src, "--out", out,
         "--classes", "a[1]", "--val-frac", "0.5", "--seed", "0"],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    linked = list(out.rglob("*.npy"))
    assert len(linked) == 2
    assert any(literal.samefile(link) for link in linked)


def test_classes_with_spaces_after_commas(tmp_path):
    src = tmp_path / "raw"
    src.mkdir()
    (src / "no_sub_0.npy").touch()
    (src / "cdm_0.npy").touch()
    (src / "no_sub_1.npy").touch()
    (src / "cdm_1.npy").touch()
    out = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--src",
            src,
            "--out",
            out,
            "--classes",
            "no_sub, cdm",
            "--val-frac",
            "0.5",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in (out / "train").iterdir()) == [
        "cdm_00000.npy",
        "no_sub_00000.npy",
    ]


@pytest.mark.parametrize(
    ("count", "frac", "expected"),
    [(100, "0.29", 29), (100, "0.57", 57), (200, "0.58", 116),
     (180, "0.35", 63), (9, "0.2", 1)],
)
def test_validation_count_floors_decimal_product(tmp_path, count, frac, expected):
    for i in range(count):
        (tmp_path / f"no_sub_{i}.npy").touch()
    out = tmp_path / "out"
    for dry_run in (True, False):
        result = run(tmp_path, out, frac, dry_run=dry_run)
        assert result.returncode == 0, result.stderr
        assert f"no_sub: {count - expected} train / {expected} val" in result.stdout
    assert len(list((out / "val").glob("*.npy"))) == expected
    assert len(list((out / "train").glob("*.npy"))) == count - expected
