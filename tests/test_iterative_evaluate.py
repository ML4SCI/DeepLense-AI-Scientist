"""Baseline evaluation must use the validation split recorded by its checkpoint."""

import csv
import importlib.util
import json
import sys
import warnings
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch


BASELINE = Path(__file__).resolve().parents[1] / "baselines" / "atal_gupta"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def evaluator(monkeypatch):
    for name in ("iterative_model", "iterative_train"):
        monkeypatch.setitem(sys.modules, name, _load_module(name, BASELINE / f"{name}.py"))
    return _load_module("iterative_evaluate", BASELINE / "iterative_evaluate.py")


@pytest.mark.parametrize(
    "case,recorded_ids,current_ids",
    [
        ("replaced", ["a", "b"], ["a", "replacement"]),
        ("extra", ["a", "b"], ["a", "b", "c"]),
        ("missing", ["a", "b"], ["a"]),
        ("reordered", ["b", "a"], ["a", "b"]),
        ("unchanged", ["a", "b"], ["a", "b"]),
        ("legacy", None, ["a", "b"]),
        ("malformed", None, ["a", "b"]),
    ],
    ids=["replaced", "extra", "missing", "reordered", "unchanged", "legacy", "malformed"],
)
def test_evaluator_checks_selected_checkpoint_ids(
    evaluator, tmp_path, monkeypatch, capsys, case, recorded_ids, current_ids
):
    splits, output = tmp_path / "splits", tmp_path / "baseline"
    for kind in ("LR", "HR"):
        folder = splits / "val" / kind
        folder.mkdir(parents=True)
        size, value = (8, 0.0) if kind == "LR" else (16, 1.0)
        for sample_id in current_ids:
            np.save(folder / f"{sample_id}.npy", np.full((size, size), value, dtype=np.float32))
    output.mkdir()
    config = {"epochs": 1, "base_width": 8, "timesteps": 16, "seed": 7,
              "train_pairs": 1, "checkpoint_val_pairs": 1}
    checkpoint = {"config": config, "epoch": 1, "model": {}}
    if case != "legacy":
        checkpoint["validation_sample_ids"] = recorded_ids
    # Deliberately make last.pt match the supplied data, not the selected model:
    # consulting last.pt for split identity would incorrectly accept the mismatch.
    torch.save({**checkpoint, "validation_sample_ids": current_ids}, output / "last.pt")
    torch.save(checkpoint, output / "selected.pt")
    (output / "history.jsonl").write_text('{"epoch":1,"train_batches":1}\n')
    (output / "validation_per_image.csv").write_bytes(b"previous validation CSV\n")
    (output / "baseline_summary.json").write_text('{"previous":true}\n')
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    build = Mock(side_effect=lambda _: torch.nn.Identity())
    predict = Mock(side_effect=lambda model, lr, hr, **kwargs: hr.clone())
    monkeypatch.setattr(evaluator, "SimpleUnet", build)
    monkeypatch.setattr(evaluator, "predict_pair", predict)
    monkeypatch.setattr(sys, "argv", [
        "iterative_evaluate.py", "--splits-root", str(splits), "--out-dir", str(output),
        "--checkpoint", str(output / "selected.pt"), "--device", "cpu",
    ])

    if case not in ("unchanged", "legacy"):
        with pytest.raises(SystemExit) as raised:
            evaluator.main()
        assert raised.value.code == 2
        message = ("invalid validation sample IDs" if case == "malformed"
                   else "different validation sample IDs")
        assert message in capsys.readouterr().err
        build.assert_not_called()
        predict.assert_not_called()
        assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            evaluator.main()
        split_warnings = [w for w in caught if "validation split cannot be verified" in str(w.message)]
        assert len(split_warnings) == (1 if case == "legacy" else 0)
        assert predict.call_count == len(current_ids)
        assert [call.kwargs["seed"] for call in predict.call_args_list] == [7, 8]
        with (output / "validation_per_image.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        assert [row["sample_id"] for row in rows] == current_ids
        assert all(float(row["model_psnr_db"]) == 150.0 for row in rows)
        summary = json.loads((output / "baseline_summary.json").read_text())
        assert summary["validation_pairs"] == len(current_ids)
        assert summary["model_validation"] == {"psnr_db": 150.0, "ssim": 1.0}
        for name in ("selected.pt", "last.pt", "history.jsonl"):
            assert (output / name).read_bytes() == before[name]
