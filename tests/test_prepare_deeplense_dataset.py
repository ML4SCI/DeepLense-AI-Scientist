import errno
import importlib.util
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
    result = run(tmp_path, out)
    assert result.returncode != 0
    assert "fresh output directory" in result.stderr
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
    ("counts", "frac", "invalid"),
    [
        (
            {"no_sub": 20, "cdm": 3},
            "0.2",
            ["'cdm': 3 train / 0 val"],
        ),
        (
            {"no_sub": 1, "cdm": 10},
            "0.2",
            ["'no_sub': 1 train / 0 val"],
        ),
        (
            {"no_sub": 10, "cdm": 8},
            "0",
            [
                "'no_sub': 10 train / 0 val",
                "'cdm': 8 train / 0 val",
            ],
        ),
        (
            {"no_sub": 10, "cdm": 8},
            "1",
            [
                "'no_sub': 0 train / 10 val",
                "'cdm': 0 train / 8 val",
            ],
        ),
    ],
    ids=[
        "small-class",
        "one-file-class",
        "zero-val-frac",
        "one-val-frac",
    ],
)
def test_rejects_empty_train_or_validation_split(
    tmp_path, dry_run, counts, frac, invalid
):
    for cls, count in counts.items():
        for i in range(count):
            (tmp_path / f"{cls}_{i}.npy").touch()

    out = tmp_path / "new-parent" / "out"
    result = run(
        tmp_path,
        out,
        frac,
        classes=",".join(counts),
        dry_run=dry_run,
    )

    assert result.returncode == 2
    for message in invalid:
        assert message in result.stderr
    assert not out.parent.exists()


def test_reports_missing_and_empty_split_classes_together(tmp_path):
    for i in range(3):
        (tmp_path / f"cdm_{i}.npy").touch()

    out = tmp_path / "new-parent" / "out"
    result = run(tmp_path, out, classes="no_sub,cdm")

    assert result.returncode == 2
    assert "No files for class 'no_sub'" in result.stderr
    assert "'cdm': 3 train / 0 val" in result.stderr
    assert not out.parent.exists()


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("frac", ["-0.5", "-0.01", "1.01", "1.5"])
def test_rejects_out_of_range_val_frac(tmp_path, dry_run, frac):
    src = tmp_path / "raw"
    src.mkdir()
    for i in range(10):
        (src / f"no_sub_{i}.npy").touch()

    out = tmp_path / "new-parent" / "out"
    result = run(src, out, frac=frac, dry_run=dry_run)

    assert result.returncode == 2
    assert "--val-frac must be between 0 and 1" in result.stderr
    assert not out.parent.exists()


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(
    "classes",
    ["no_sub,no_sub", "no_sub, no_sub", "no_sub,cdm,no_sub"],
)
def test_rejects_duplicate_class_names(tmp_path, dry_run, classes):
    src = tmp_path / "raw"
    src.mkdir()
    for cls in ("no_sub", "cdm"):
        for i in range(10):
            (src / f"{cls}_{i}.npy").touch()

    out = tmp_path / "new-parent" / "out"
    result = run(src, out, classes=classes, dry_run=dry_run)

    assert result.returncode == 2
    assert "--classes must contain unique, nonempty class names" in result.stderr
    assert not out.parent.exists()


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("classes", ["", "no_sub,", ",no_sub", "no_sub, ,cdm"])
def test_rejects_empty_class_names(tmp_path, dry_run, classes):
    src = tmp_path / "raw"
    src.mkdir()
    for prefix in ("no_sub", "cdm", ""):
        for i in range(10):
            (src / f"{prefix}_{i}.npy").touch()

    out = tmp_path / "new-parent" / "out"
    result = run(src, out, classes=classes, dry_run=dry_run)

    assert result.returncode == 2
    assert "--classes must contain unique, nonempty class names" in result.stderr
    assert not out.parent.exists()


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(
    "classes",
    ["../no_sub", "./no_sub", "sub/no_sub", "no_sub/", "."],
)
def test_rejects_non_plain_class_names(tmp_path, dry_run, classes):
    src = tmp_path / "raw"
    sub = src / "sub"
    sub.mkdir(parents=True)
    for folder in (tmp_path, src, sub):
        for i in range(10):
            (folder / f"no_sub_{i}.npy").touch()

    out = tmp_path / "new-parent" / "out"
    result = run(src, out, classes=classes, dry_run=dry_run)

    assert result.returncode == 2
    assert "--classes must contain unique, nonempty class names" in result.stderr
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
        (
            "A,a_b",
            {"A": ["A_0.npy", "A_1.npy"], "a_b": ["a_b_0.npy", "a_b_1.npy"]},
            "0.5",
        ),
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
    (src / "a_b_1.npy").touch()
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, SCRIPT, "--src", src, "--out", out,
         "--classes", "a,a_b", "--val-frac", "0.5"],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 2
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
    lit_files = []
    for i in range(2):
        lit_file = literal_src / f"no_sub_{i}.npy"
        lit_file.write_bytes(b"literal")
        lit_files.append(lit_file)
    (sibling_src / "no_sub_0.npy").write_bytes(b"sibling")

    out = tmp_path / "out"
    result = run(literal_src, out, frac="0.5")
    assert result.returncode == 0, result.stderr
    linked = list(out.rglob("*.npy"))
    assert len(linked) == 2
    assert {(link.stat().st_dev, link.stat().st_ino) for link in linked} == {
        (lit_file.stat().st_dev, lit_file.stat().st_ino) for lit_file in lit_files
    }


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
    literals = [src / "a[1]_image.npy", src / "a[1]_extra.npy"]
    for literal in literals:
        literal.touch()
    (src / "a1_image.npy").touch()
    (src / "a1_extra.npy").touch()
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, SCRIPT, "--src", src, "--out", out,
         "--classes", "a[1]", "--val-frac", "0.5", "--seed", "0"],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    linked = list(out.rglob("*.npy"))
    assert len(linked) == 2
    assert {(link.stat().st_dev, link.stat().st_ino) for link in linked} == {
        (literal.stat().st_dev, literal.stat().st_ino) for literal in literals
    }


def test_classes_with_spaces_after_commas(tmp_path):
    src = tmp_path / "raw"
    src.mkdir()
    for cls in ("no_sub", "cdm"):
        for i in range(2):
            (src / f"{cls}_{i}.npy").touch()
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
    assert sorted(p.name for p in (out / "val").iterdir()) == [
        "cdm_00000.npy",
        "no_sub_00000.npy",
    ]


def test_val_count_is_not_cut_short_by_float_rounding(tmp_path):
    # 100 * 0.29 is 28.999999999999996 in floating point, which int() truncates to 28.
    src = tmp_path / "src"
    src.mkdir()
    for i in range(100):
        (src / f"no_sub_{i}.npy").touch()
    out = tmp_path / "out"
    result = run(src, out, frac="0.29")
    assert result.returncode == 0, result.stderr
    assert "no_sub: 71 train / 29 val" in result.stdout
    assert len(list((out / "val").glob("*.npy"))) == 29


def load_script():
    spec = importlib.util.spec_from_file_location("prepare_deeplense_dataset", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_main(monkeypatch, src, out):
    argv = [str(SCRIPT), "--src", str(src), "--out", str(out),
            "--classes", "no_sub", "--val-frac", "0.2"]
    monkeypatch.setattr(sys, "argv", argv)
    load_script().main()


def fail_link_on_call(n, error_number):
    real_link = os.link
    calls = []

    def fake_link(src, dst, *args, **kwargs):
        calls.append(dst)
        if len(calls) == n:
            raise OSError(
                error_number, os.strerror(error_number), str(src), None, str(dst)
            )
        return real_link(src, dst, *args, **kwargs)

    return fake_link


def fail_mkdir_for(path, error_number):
    real_mkdir = Path.mkdir

    def fake_mkdir(self, *args, **kwargs):
        if self == path:
            raise OSError(error_number, os.strerror(error_number), str(self))
        return real_mkdir(self, *args, **kwargs)

    return fake_mkdir


@pytest.mark.parametrize(
    ("target", "make_fault", "failed_path", "error_number"),
    [
        pytest.param(
            (os, "link"),
            lambda out, error_number: fail_link_on_call(1, error_number),
            Path("val", "no_sub_00000.npy"),
            errno.EXDEV,
            id="link-exdev-first",
        ),
        pytest.param(
            (os, "link"),
            lambda out, error_number: fail_link_on_call(4, error_number),
            Path("train", "no_sub_00001.npy"),
            errno.EPERM,
            id="link-eperm-after-three",
        ),
        pytest.param(
            (Path, "mkdir"),
            lambda out, error_number: fail_mkdir_for(out / "val", error_number),
            Path("val"),
            errno.ENOSPC,
            id="mkdir-val",
        ),
        pytest.param(
            (Path, "mkdir"),
            lambda out, error_number: fail_mkdir_for(out / "train", error_number),
            Path("train"),
            errno.ENOSPC,
            id="mkdir-train",
        ),
    ],
)
def test_failed_output_is_removed_and_rerun_succeeds(
    tmp_path, monkeypatch, capsys, target, make_fault, failed_path, error_number
):
    src = tmp_path / "raw"
    src.mkdir()
    sources = [src / f"no_sub_{i}.npy" for i in range(10)]
    for source in sources:
        source.write_bytes(b"data")
    out = tmp_path / "parent" / "out"

    with monkeypatch.context() as m:
        m.setattr(*target, make_fault(out, error_number))
        with pytest.raises(SystemExit) as excinfo:
            run_main(m, src, out)

    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert str(out / failed_path) in err
    assert os.strerror(error_number) in err
    assert ("same filesystem as --src" in err) == (error_number == errno.EXDEV)
    assert not out.exists()
    assert out.parent.is_dir()
    for source in sources:
        assert source.read_bytes() == b"data"
        assert source.stat().st_nlink == 1

    run_main(monkeypatch, src, out)
    assert "done ->" in capsys.readouterr().out
    assert len(list((out / "train").glob("*.npy"))) == 8
    assert len(list((out / "val").glob("*.npy"))) == 2
    source_identities = {(s.stat().st_dev, s.stat().st_ino) for s in sources}
    linked = snapshot(out)
    assert len(linked) == len(sources)
    assert set(linked.values()) == source_identities


def test_existing_output_is_refused_in_process_and_left_unchanged(
    tmp_path, monkeypatch, capsys
):
    src = tmp_path / "raw"
    src.mkdir()
    for i in range(5):
        (src / f"no_sub_{i}.npy").touch()
    out = tmp_path / "out"
    (out / "train").mkdir(parents=True)
    os.link(src / "no_sub_0.npy", out / "train" / "no_sub_00000.npy")
    marker = out / "existing.txt"
    marker.write_text("keep me", encoding="utf-8")
    original = snapshot(out)
    entries = sorted(out.rglob("*"))

    with pytest.raises(SystemExit) as excinfo:
        run_main(monkeypatch, src, out)

    assert excinfo.value.code == 2
    assert "fresh output directory" in capsys.readouterr().err
    assert snapshot(out) == original
    assert sorted(out.rglob("*")) == entries
    assert marker.read_text(encoding="utf-8") == "keep me"
