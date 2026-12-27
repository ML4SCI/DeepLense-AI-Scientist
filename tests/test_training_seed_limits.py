"""Reject oversized training seeds before starting any scientific run."""

import argparse
import asyncio

import pytest

MAX_SEED = 2**64 - 1


@pytest.mark.parametrize("raw", [str(2**64), str(2**65), f"0,{2**64}"])
def test_distribution_shift_rejects_large_seeds(raw, tmp_path, monkeypatch):
    from scripts import eval_model1_distribution_shift as script

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid seed must be rejected before checking device or evaluating")

    monkeypatch.setattr(script, "check_device", unexpected)
    monkeypatch.setattr(script, "run_evaluation", unexpected)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="unsigned 64-bit integers"):
        script.main([
            str(out), "--train-dir", str(tmp_path / "train"),
            "--benchmark-dir", str(tmp_path / "benchmark"), "--seeds", raw,
        ])
    assert not out.exists()


def test_distribution_shift_accepts_max_seed(tmp_path, monkeypatch):
    from scripts import eval_model1_distribution_shift as script

    class ReachedEvaluation(Exception):
        pass

    def stop_at_evaluation(**kwargs):
        assert kwargs["seeds"] == [0, MAX_SEED]
        raise ReachedEvaluation

    monkeypatch.setattr(script, "check_device", lambda *_: None)
    monkeypatch.setattr(script, "run_evaluation", stop_at_evaluation)
    with pytest.raises(ReachedEvaluation):
        script.main([
            str(tmp_path / "out"), "--train-dir", str(tmp_path / "train"),
            "--benchmark-dir", str(tmp_path / "benchmark"), "--seeds", f"0,{MAX_SEED}",
        ])


@pytest.mark.parametrize("raw", [str(2**64), str(2**65), f"0,{2**64}"])
def test_calibration_rejects_large_seeds(raw, tmp_path, monkeypatch, capsys):
    from scripts import run_model1_calibration_seeds as script

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid seed must be rejected before checking device or running")

    monkeypatch.setattr(script, "check_device", unexpected)
    monkeypatch.setattr(script, "run", unexpected)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        script.main([
            "--raw-root", str(tmp_path / "raw"), "--train-dir", str(tmp_path / "train"),
            "--out-dir", str(out), "--seeds", raw,
        ])
    assert exc.value.code == 2
    assert "unsigned 64-bit integers" in capsys.readouterr().err
    assert not out.exists()


def test_calibration_accepts_max_seed():
    from scripts import run_model1_calibration_seeds as script

    assert script.parse_seeds(f"0,{MAX_SEED}") == [0, MAX_SEED]
    with pytest.raises(argparse.ArgumentTypeError):
        script.parse_seeds("-1")


@pytest.mark.parametrize("stage", ["round3", "tune"])
@pytest.mark.parametrize("seed", [2**64, 2**65, MAX_SEED])
def test_finish_search_seed_bound(stage, seed, tmp_path, monkeypatch, capsys):
    from scripts import finish_broader_search as script

    out = tmp_path / "out.json"
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    # A subsequent independent check stops valid seeds before any data or training.
    monkeypatch.setattr("sys.argv", [
        "finish_broader_search.py", "--stage", stage, "--data-root", str(tmp_path),
        "--test-root", str(test_dir), "--out", str(out),
        "--seed", str(seed), "--classes", "duplicate,duplicate",
    ])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())
    assert exc.value.code == 2
    message = capsys.readouterr().err
    if seed == MAX_SEED:
        assert "--classes must contain unique" in message
    else:
        assert "unsigned 64-bit integer" in message
    assert not out.exists()


@pytest.mark.parametrize("seed", [2**64, 2**65, MAX_SEED])
def test_search_validity_seed_bound(seed, tmp_path, monkeypatch, capsys):
    from scripts import run_search_validity as script

    out = tmp_path / "out.json"
    monkeypatch.setattr("sys.argv", [
        "run_search_validity.py", "--mode", "e3b", "--source", str(tmp_path / "source.json"),
        "--data-root", str(tmp_path), "--epochs", "1", "--out", str(out),
        "--seed", str(seed), "--classes", "duplicate,duplicate",
    ])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 2
    message = capsys.readouterr().err
    if seed == MAX_SEED:
        assert "--classes must contain unique" in message
    else:
        assert "unsigned 64-bit integer" in message
    assert not out.exists()


@pytest.mark.parametrize("seed", [2**64, 2**65, MAX_SEED])
def test_recovery_comparison_seed_bound(seed, tmp_path, capsys):
    from scripts import run_recovery_search_comparison as script

    out = tmp_path / "out.json"
    with pytest.raises(SystemExit) as exc:
        script.main([
            "--source", str(tmp_path / "source.json"),
            "--data-root", str(tmp_path),
            "--out", str(out),
            "--seed", str(seed),
            "--classes", "duplicate,duplicate",
        ])
    assert exc.value.code == 2
    message = capsys.readouterr().err
    if seed == MAX_SEED:
        assert "--classes must contain unique" in message
    else:
        assert "unsigned 64-bit integer" in message
    assert not out.exists()


@pytest.mark.parametrize("seed", [2**64, 2**65, MAX_SEED])
def test_saliency_sanity_seed_bound(seed, tmp_path, monkeypatch, capsys):
    from scripts import run_saliency as script

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid sanity seed must be rejected before running saliency")

    monkeypatch.setattr(script, "run", unexpected)
    monkeypatch.setattr(script, "check_device", lambda *_: None)
    ckpt = tmp_path / "model.pt"
    out_file = tmp_path / "not_a_dir"
    out_file.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        script.main([
            "--checkpoint", str(ckpt),
            "--image-dir", str(tmp_path / "images"),
            "--ring-radius-arcsec", "1.0",
            "--output", str(out_file),
            "--sanity-seed", str(seed),
        ])
    assert exc.value.code == 2
    message = capsys.readouterr().err
    if seed == MAX_SEED:
        assert "--output must be a directory" in message
    else:
        assert "unsigned 64-bit integer" in message
    assert out_file.read_text(encoding="utf-8") == "x"
