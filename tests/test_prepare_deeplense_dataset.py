import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_deeplense_dataset.py"


def run(src, out, frac="0.2", seed="0"):
    return subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--src",
            src,
            "--out",
            out,
            "--classes",
            "no_sub",
            "--val-frac",
            frac,
            "--seed",
            seed,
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
    (tmp_path / "no_sub_0.npy").touch()
    out = tmp_path / "out"
    (out / "train").mkdir(parents=True)
    assert run(tmp_path, out).returncode != 0
    assert list(out.rglob("*")) == [out / "train"]


def test_alias_across_splits(tmp_path):
    source = tmp_path / "no_sub_0.npy"
    source.touch()
    os.link(source, tmp_path / "no_sub_1.npy")
    out = tmp_path / "out"
    result = run(tmp_path, out, "0.5")
    assert "both train and val" in result.stderr
    assert not out.exists()
