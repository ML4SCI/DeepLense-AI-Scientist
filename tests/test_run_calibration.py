"""Offline CLI tests for scripts/run_calibration.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import run_calibration


def _collect_dict_keys(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(k)
            keys.update(_collect_dict_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_dict_keys(item))
    return keys


def _write_probabilities_artifact(
    path: Path,
    *,
    schema_version: int = 2,
    split: str = "validation",
    n_samples: int = 45,
    seed: int = 13,
) -> Path:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, size=n_samples)
    logits = rng.normal(0.0, 0.7, size=(n_samples, 3))
    logits[np.arange(n_samples), labels] += 1.4
    logits *= 2.5  # Overconfident so temperature scaling has room to adjust
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    classes = ["no_sub", "cdm", "axion"]
    payload: dict = {
        "schema_version": schema_version,
        "run_metadata": {
            "training_run_id": "train_abc",
            "inference_run_id": "infer_def",
            "inference_backend": "torch",
            "model": "stub-gpt",
        },
        "dataset": {
            "split": split,
            "num_samples": n_samples,
            "num_classes": 3,
            "class_names": classes,
            "class_to_index": {c: i for i, c in enumerate(classes)},
            "image_shape": [32, 32],
        },
        "sample_indices": list(range(n_samples)),
        "probabilities": probs.tolist(),
        "predictions": probs.argmax(axis=1).tolist(),
        "true_labels": labels.tolist(),
    }
    if schema_version == 2:
        payload["sample_filenames"] = [
            f"{classes[int(labels[i])]}_{i:03d}.npy" for i in range(n_samples)
        ]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_default_calibration_output_path_rules():
    assert run_calibration.default_calibration_output_path("pipeline_results_probabilities.json") == Path(
        "pipeline_results_calibration.json"
    )
    assert run_calibration.default_calibration_output_path("experiment_probabilities.json") == Path(
        "experiment_calibration.json"
    )
    assert run_calibration.default_calibration_output_path("/tmp/run/custom.json") == Path(
        "/tmp/run/custom_calibration.json"
    )


def test_run_calibration_default_writes_sibling_and_preserves_source(tmp_path: Path, capsys):
    prob_path = _write_probabilities_artifact(tmp_path / "pipeline_results_probabilities.json", schema_version=2)
    original_bytes = prob_path.read_bytes()

    rc = run_calibration.main(
        [
            "--probabilities-json",
            str(prob_path),
            "--bootstrap-replicates",
            "100",
            "--seed",
            "0",
        ]
    )
    assert rc == 0
    assert prob_path.read_bytes() == original_bytes

    out_path = tmp_path / "pipeline_results_calibration.json"
    assert out_path.exists()
    report = json.loads(out_path.read_text(encoding="utf-8"))

    assert report["report_type"] == "calibration"
    assert report["summary"]["ece_definition"] == "top_label_ece"
    assert report["summary"]["brier_formula"] == "mean_i sum_c (p_ic - y_ic)^2"
    assert len(report["reliability_diagram"]["bins"]) == 10
    assert report["temperature_scaling"] == {"enabled": False}
    assert report["bootstrap"]["available"] is True
    assert report["bootstrap"]["n_replicates"] == 100
    assert report["bootstrap"]["seed"] == 0
    assert len(report["provenance"]["sample_filenames"]) == 45
    assert "probabilities" not in _collect_dict_keys(report)
    assert "predictions" not in _collect_dict_keys(report)
    assert "true_labels" not in _collect_dict_keys(report)

    captured = capsys.readouterr().out
    assert "calibration ->" in captured
    assert "ECE (10b):" in captured
    assert f"ECE note: {report['bootstrap']['ece_note']}" in captured


def test_run_calibration_v1_omits_sample_filenames_and_custom_out(tmp_path: Path):
    prob_path = _write_probabilities_artifact(tmp_path / "legacy_probabilities.json", schema_version=1)
    custom_out = tmp_path / "nested" / "report.json"

    rc = run_calibration.main(
        [
            "--probabilities-json",
            str(prob_path),
            "--out",
            str(custom_out),
            "--bootstrap-replicates",
            "50",
            "--seed",
            "4",
        ]
    )
    assert rc == 0
    assert custom_out.exists()
    assert not (tmp_path / "legacy_calibration.json").exists()

    report = json.loads(custom_out.read_text(encoding="utf-8"))
    assert report["provenance"]["source_schema_version"] == 1
    assert "sample_filenames" not in report["provenance"]


def test_run_calibration_fit_temperature_and_seed_reproducibility(tmp_path: Path, capsys):
    prob_path = _write_probabilities_artifact(tmp_path / "val_probabilities.json", schema_version=2)
    out1 = tmp_path / "cal1.json"
    out2 = tmp_path / "cal2.json"

    args = [
        "--probabilities-json",
        str(prob_path),
        "--fit-temperature",
        "--bootstrap-replicates",
        "40",
        "--seed",
        "12",
    ]
    assert run_calibration.main([*args, "--out", str(out1)]) == 0
    captured = capsys.readouterr().out
    assert "temperature scaling:" in captured
    assert "in-sample" in captured

    assert run_calibration.main([*args, "--out", str(out2)]) == 0
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")

    report = json.loads(out1.read_text(encoding="utf-8"))
    ts = report["temperature_scaling"]
    assert ts["enabled"] is True
    assert ts["available"] is True
    assert ts["in_sample"] is True
    assert ts["post_scaling"]["nll"] <= ts["pre_scaling"]["nll"]
    assert report["bootstrap"]["post_scaling"]["in_sample"] is True
    assert report["bootstrap"]["post_scaling"]["refitted_per_replicate"] is True


def test_run_calibration_cli_surfaces_boundary_warning_and_insufficient_sample_guard(
    tmp_path: Path,
    capsys,
):
    # 1. Boundary fit warning visible in both report JSON and CLI stdout
    n = 30
    classes = ["no_sub", "cdm", "axion"]
    labels = [i % 3 for i in range(n)]
    perfect_probs = []
    for lbl in labels:
        row = [0.05, 0.05, 0.05]
        row[lbl] = 0.90
        perfect_probs.append(row)
    perfect_path = tmp_path / "perfect_probabilities.json"
    perfect_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset": {
                    "split": "validation",
                    "num_samples": n,
                    "num_classes": 3,
                    "class_names": classes,
                    "class_to_index": {c: i for i, c in enumerate(classes)},
                    "image_shape": [32, 32],
                },
                "sample_indices": list(range(n)),
                "sample_filenames": [f"{classes[lbl]}_{i:03d}.npy" for i, lbl in enumerate(labels)],
                "probabilities": perfect_probs,
                "predictions": labels,
                "true_labels": labels,
            }
        ),
        encoding="utf-8",
    )
    assert run_calibration.main(
        [
            "--probabilities-json",
            str(perfect_path),
            "--fit-temperature",
            "--bootstrap-replicates",
            "20",
            "--seed",
            "0",
        ]
    ) == 0
    stdout_low = capsys.readouterr().out
    assert "temperature warning [temperature_lower_bound]:" in stdout_low
    low_report = json.loads((tmp_path / "perfect_calibration.json").read_text(encoding="utf-8"))
    assert low_report["temperature_scaling"]["boundary_hit"] == "lower"
    assert low_report["temperature_scaling"]["warnings"][0]["code"] == "temperature_lower_bound"
    assert low_report["bootstrap"]["post_scaling"]["in_sample"] is True

    # 2. Below MIN_TEMPERATURE_FIT_SAMPLES -> CLI reports unavailable cleanly instead of spurious T
    small_path = _write_probabilities_artifact(
        tmp_path / "small_probabilities.json",
        schema_version=2,
        n_samples=12,
    )
    assert run_calibration.main(
        [
            "--probabilities-json",
            str(small_path),
            "--fit-temperature",
            "--bootstrap-replicates",
            "20",
            "--seed",
            "0",
        ]
    ) == 0
    stdout_small = capsys.readouterr().out
    assert "temperature scaling: unavailable" in stdout_small
    small_report = json.loads((tmp_path / "small_calibration.json").read_text(encoding="utf-8"))
    assert small_report["temperature_scaling"]["available"] is False
    assert small_report["temperature_scaling"]["temperature"] is None
    assert small_report["bootstrap"]["post_scaling"]["available"] is False
    assert small_report["bootstrap"]["post_scaling"]["in_sample"] is True


def test_run_calibration_refuses_temperature_scaling_on_non_validation_split(tmp_path: Path):
    prob_path = _write_probabilities_artifact(
        tmp_path / "test_probabilities.json", schema_version=2, split="test"
    )
    out_path = tmp_path / "test_calibration.json"
    with pytest.raises(ValueError, match="validation split"):
        run_calibration.main(
            [
                "--probabilities-json",
                str(prob_path),
                "--out",
                str(out_path),
                "--fit-temperature",
            ]
        )
    assert not out_path.exists()


def test_run_calibration_rejects_same_output_path_and_negative_replicates(tmp_path: Path):
    prob_path = _write_probabilities_artifact(tmp_path / "p_probabilities.json")
    with pytest.raises(ValueError, match="must differ"):
        run_calibration.main(["--probabilities-json", str(prob_path), "--out", str(prob_path)])

    with pytest.raises(SystemExit):
        run_calibration.main(["--probabilities-json", str(prob_path), "--bootstrap-replicates", "-1"])


@pytest.mark.parametrize("alias_kind", ["hard_link", "case_alias"])
def test_run_calibration_rejects_output_alias_before_loading_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias_kind: str,
):
    prob_path = _write_probabilities_artifact(tmp_path / "probs.json")
    original_bytes = prob_path.read_bytes()
    if alias_kind == "hard_link":
        out_path = tmp_path / "report.json"
        try:
            out_path.hardlink_to(prob_path)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"hard links unavailable: {exc}")
    else:
        out_path = prob_path.with_name(prob_path.name.upper())
        if not out_path.exists():
            pytest.skip("filesystem is case-sensitive")
    assert out_path.samefile(prob_path)

    def unexpected_work(*args, **kwargs):
        pytest.fail("output alias must be rejected before loading or computing")

    monkeypatch.setattr(run_calibration, "load_probabilities_artifact", unexpected_work)
    monkeypatch.setattr(run_calibration, "build_calibration_report", unexpected_work)
    with pytest.raises(
        ValueError,
        match=r"^Output calibration report path must differ from --probabilities-json\.$",
    ):
        run_calibration.main([
            "--probabilities-json", str(prob_path), "--out", str(out_path),
            "--bootstrap-replicates", "0",
        ])
    assert prob_path.read_bytes() == original_bytes
    assert out_path.read_bytes() == original_bytes
    assert out_path.samefile(prob_path)


@pytest.mark.parametrize("existing_output", [False, True])
def test_run_calibration_separate_output_preserves_source(tmp_path: Path, existing_output: bool):
    prob_path = _write_probabilities_artifact(tmp_path / "probs.json")
    original_bytes = prob_path.read_bytes()
    out_path = tmp_path / "report.json"
    if existing_output:
        out_path.write_text('{"old_report": true}', encoding="utf-8")
        assert not out_path.samefile(prob_path)

    assert run_calibration.main([
        "--probabilities-json", str(prob_path), "--out", str(out_path),
        "--bootstrap-replicates", "0",
    ]) == 0
    assert prob_path.read_bytes() == original_bytes
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["report_type"] == "calibration"
    assert report["summary"]["num_samples"] == 45


def test_run_calibration_help():
    help_text = run_calibration.build_parser().format_help()
    assert "--probabilities-json" in help_text
    assert "--out" in help_text
    assert "--fit-temperature" in help_text
    assert "--bootstrap-replicates" in help_text
    assert "--seed" in help_text


@pytest.mark.parametrize("extra_args", [[], ["--bootstrap-replicates", "0"]])
def test_run_calibration_rejects_negative_seed(tmp_path: Path, capsys, extra_args: list[str]):
    prob_path = _write_probabilities_artifact(tmp_path / "p_probabilities.json")
    out_path = tmp_path / "p_calibration.json"
    with pytest.raises(SystemExit) as exc_info:
        run_calibration.main(
            [
                "--probabilities-json",
                str(prob_path),
                "--out",
                str(out_path),
                "--seed",
                "-1",
                *extra_args,
            ]
        )
    assert exc_info.value.code == 2
    assert "--seed must be >= 0" in capsys.readouterr().err
    assert not out_path.exists()


def test_run_calibration_rejects_predictions_that_contradict_probabilities(tmp_path: Path):
    prob_path = _write_probabilities_artifact(tmp_path / "p_probabilities.json")
    payload = json.loads(prob_path.read_text(encoding="utf-8"))
    payload["predictions"][0] = (payload["predictions"][0] + 1) % 3
    prob_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="below the row maximum"):
        run_calibration.main(["--probabilities-json", str(prob_path)])
    assert not (tmp_path / "p_calibration.json").exists()


def test_run_calibration_nan_metadata_keeps_existing_report(tmp_path: Path):
    prob_path = _write_probabilities_artifact(tmp_path / "run_probabilities.json")
    payload = json.loads(prob_path.read_text(encoding="utf-8"))
    payload["run_metadata"]["training_loss"] = float("nan")
    prob_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    out_path = tmp_path / "run_calibration.json"
    out_path.write_text('{"previous": true}\n', encoding="utf-8")

    with pytest.raises(ValueError):
        run_calibration.main(
            ["--probabilities-json", str(prob_path), "--out", str(out_path)]
        )

    assert out_path.read_text(encoding="utf-8") == '{"previous": true}\n'
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "run_calibration.json",
        "run_probabilities.json",
    ]


def test_run_calibration_input_named_like_a_temporary_file_is_preserved(tmp_path: Path):
    prob_path = _write_probabilities_artifact(tmp_path / "r.json.tmp")
    original_bytes = prob_path.read_bytes()

    out_path = tmp_path / "r.json"
    rc = run_calibration.main(
        ["--probabilities-json", str(prob_path), "--out", str(out_path)]
    )

    assert rc == 0
    assert prob_path.read_bytes() == original_bytes
    assert out_path.exists()
