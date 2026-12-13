"""Validation membership checks for SR campaign resume and prior history."""

import csv
import json
import sys
import unittest
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run_sr_scientist as runner


class SRResumeIDsTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root / "results"
        self.baseline = self.root / "baseline"
        self.baseline.mkdir()
        self.ids = ["a", "b", "c", "d", "e"]
        self.command = [
            "run_sr_scientist.py", "--splits-root", str(self.root),
            "--out-dir", str(self.out), "--baseline-dir", str(self.baseline),
            "--proposal-rounds", "1", "--device", "cpu",
        ]
        self.state_path = self.out / "sr_scientist_state.json"
        self.csv_path = self.out / "bicubic_val_per_image.csv"
        self._write_baseline()
        patches = self.enterContext(ExitStack())
        patches.enter_context(patch.object(
            runner, "SRPairDataset",
            return_value=SimpleNamespace(_pairs=[(None, None, "train")])))
        patches.enter_context(patch.object(runner, "DataLoader", return_value=object()))
        patches.enter_context(patch.object(runner, "_evaluate", side_effect=self._evaluate))
        patches.enter_context(patch.object(runner, "render_comparison"))
        self.trainer = patches.enter_context(patch.object(runner, "_run", side_effect=self._run))
        with patch.object(sys, "argv", self.command):
            runner.main()
        self.trainer.reset_mock()

    def _evaluate(self, model, loader, device, max_pairs):
        rows = [{"sample_id": sample_id, "psnr_db": 20.0, "ssim": 0.6}
                for sample_id in self.ids[:max_pairs]]
        return rows, {"psnr_db": {"mean": 20.0}, "ssim": {"mean": 0.6}}

    @staticmethod
    def _write_scores(path: Path, ids: list[str]) -> None:
        with path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("sample_id", "psnr_db", "ssim"))
            writer.writerows((sample_id, 20.0, 0.6) for sample_id in ids)

    def _write_baseline(self) -> None:
        summary = {"metric_policy": runner.METRIC_POLICY, "normalization": "none",
                   "model": "Iterative Auto Encoder", "validation_pairs": len(self.ids),
                   "model_validation": {"psnr_db": 30.0, "ssim": 0.8}}
        (self.baseline / "baseline_summary.json").write_text(json.dumps(summary))
        with (self.baseline / "validation_per_image.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("sample_id", "bicubic_psnr_db", "bicubic_ssim",
                             "model_psnr_db", "model_ssim"))
            writer.writerows((sample_id, 20.0, 0.6, 30.0, 0.8) for sample_id in self.ids)

    def _run(self, spec, **kwargs):
        folder = kwargs["output"] / kwargs["run_id"]
        folder.mkdir()
        (folder / "model.pt").write_bytes(b"weights")
        self._write_scores(folder / "val_per_image.csv", self.ids[:kwargs["max_val_pairs"]])
        result = {"id": kwargs["run_id"], "architecture": asdict(spec),
                  "stage": "search", "parameters": 100, "psnr_db": 20.0, "ssim": 0.6}
        (folder / "run.json").write_text(json.dumps(result))
        return result

    def _legacy_state(self) -> None:
        state = json.loads(self.state_path.read_text())
        state.pop("validation_sample_ids", None)
        self.state_path.write_text(json.dumps(state))

    def _resume(self) -> None:
        with patch.object(sys, "argv", self.command + ["--resume"]):
            runner.main()

    def _assert_rejected_without_writes(self, message: str) -> None:
        before = {p.relative_to(self.out): p.read_bytes()
                  for p in self.out.rglob("*") if p.is_file()}
        with self.assertRaisesRegex(ValueError, message):
            self._resume()
        after = {p.relative_to(self.out): p.read_bytes()
                 for p in self.out.rglob("*") if p.is_file()}
        self.assertEqual(after, before)
        self.trainer.assert_not_called()

    def test_fresh_campaign_saves_ordered_ids_and_unchanged_resume_works(self) -> None:
        self.assertEqual(json.loads(self.state_path.read_text())["validation_sample_ids"], self.ids)
        self._resume()
        self.assertEqual(json.loads(self.state_path.read_text())["validation_sample_ids"], self.ids)
        self.trainer.assert_not_called()

    def test_changed_unplotted_id_is_rejected_before_writing(self) -> None:
        state = json.loads(self.state_path.read_text())
        self.assertEqual(state["visualizations"]["sample_ids"], ["a", "b", "d", "e"])
        self.ids[2] = "cc"
        self._write_baseline()
        self._assert_rejected_without_writes("different validation sample IDs")

    def test_reordered_ids_are_rejected(self) -> None:
        self.ids.reverse()
        self._write_baseline()
        self._assert_rejected_without_writes("different validation sample IDs")

    def test_fresh_campaign_records_only_scored_validation_subset(self) -> None:
        out = self.root / "limited"
        command = list(self.command)
        command[command.index("--out-dir") + 1] = str(out)
        with patch.object(sys, "argv", command + ["--max-val-pairs", "2"]):
            runner.main()
        state = json.loads((out / "sr_scientist_state.json").read_text())
        self.assertEqual(state["validation_sample_ids"], ["a", "b"])
        self.assertEqual(state["baseline_pairs"], 2)

    def _run_with_prior_history(self, prior: Path, out: Path) -> None:
        command = self.command.copy()
        command[command.index("--out-dir") + 1] = str(out)
        with patch.object(sys, "argv", command + ["--prior-run-json", str(prior)]):
            runner.main()

    def test_prior_history_rejects_changed_or_reordered_validation_ids(self) -> None:
        prior = self.out / "sr_scientist_run.json"
        original_ids = self.ids.copy()
        for name, ids in (
            ("changed", ["v", "w", "x", "y", "z"]),
            ("reordered", original_ids[::-1]),
        ):
            with self.subTest(name=name):
                self.ids = ids
                self._write_baseline()
                out = self.root / name
                with self.assertRaisesRegex(ValueError, "different validation sample IDs or order"):
                    self._run_with_prior_history(prior, out)
                self.assertFalse(out.exists())
                self.trainer.assert_not_called()

    def test_prior_history_accepts_matching_validation_ids(self) -> None:
        prior = self.out / "sr_scientist_run.json"
        out = self.root / "with-prior"
        self._run_with_prior_history(prior, out)
        state = json.loads((out / "sr_scientist_state.json").read_text())
        self.assertEqual(state["prior_history"],
                         [{**run, "id": "prior:" + run["id"]}
                          for run in json.loads(prior.read_text())["runs"]])

    def test_prior_history_warns_and_imports_when_legacy_ids_are_missing(self) -> None:
        record = json.loads((self.out / "sr_scientist_run.json").read_text())
        del record["validation_sample_ids"]
        prior = self.root / "legacy-prior.json"
        prior.write_text(json.dumps(record))
        out = self.root / "with-legacy-prior"

        with self.assertWarnsRegex(UserWarning, "Cannot verify the validation split"):
            self._run_with_prior_history(prior, out)

        state = json.loads((out / "sr_scientist_state.json").read_text())
        self.assertEqual(state["prior_history"],
                         [{**run, "id": "prior:" + run["id"]} for run in record["runs"]])

    def _prior_with_resume_link(self) -> Path:
        record = json.loads((self.out / "sr_scientist_run.json").read_text())
        record["runs"][1]["resumed_from"] = record["runs"][0]["id"]
        prior = self.root / "prior-with-link.json"
        prior.write_text(json.dumps(record))
        return prior

    def _assert_prior_ids_are_separate(self, state: dict) -> None:
        prior_ids = [run["id"] for run in state["prior_history"]]
        self.assertTrue(all(run_id.startswith("prior:") for run_id in prior_ids))
        self.assertEqual(len(set(prior_ids)), len(prior_ids))
        self.assertFalse(set(prior_ids) & {run["id"] for run in state["runs"]})
        links = [run["resumed_from"] for run in state["prior_history"] if run.get("resumed_from")]
        self.assertEqual(links, ["prior:round_01_screen_01"])
        self.assertTrue(set(links) <= set(prior_ids))

    def test_prior_runs_get_ids_of_their_own(self) -> None:
        out = self.root / "with-prior"
        self._run_with_prior_history(self._prior_with_resume_link(), out)
        state = json.loads((out / "sr_scientist_state.json").read_text())
        self.assertEqual({run["id"] for run in state["runs"]},
                         {run["id"].removeprefix("prior:") for run in state["prior_history"]})
        self._assert_prior_ids_are_separate(state)

    def test_campaign_saved_before_prior_prefix_is_prefixed_on_resume(self) -> None:
        out = self.root / "with-prior"
        self._run_with_prior_history(self._prior_with_resume_link(), out)
        state_path = out / "sr_scientist_state.json"
        state = json.loads(state_path.read_text())
        for run in state["prior_history"]:
            run["id"] = run["id"].removeprefix("prior:")
            if run.get("resumed_from"):
                run["resumed_from"] = run["resumed_from"].removeprefix("prior:")
        state_path.write_text(json.dumps(state))
        self.trainer.reset_mock()
        command = self.command.copy()
        command[command.index("--out-dir") + 1] = str(out)
        with patch.object(sys, "argv", command + ["--resume"]):
            runner.main()
        self._assert_prior_ids_are_separate(json.loads(state_path.read_text()))
        self.trainer.assert_not_called()

    def test_legacy_matching_artifacts_are_migrated(self) -> None:
        self._legacy_state()
        csv_before = self.csv_path.read_bytes()
        self._resume()
        state = json.loads(self.state_path.read_text())
        self.assertEqual(state["validation_sample_ids"], self.ids)
        self.assertEqual(state["state_version"], 2)
        self.assertEqual(self.csv_path.read_bytes(), csv_before)
        self.trainer.assert_not_called()

    def test_legacy_moved_campaign_uses_current_output_paths(self) -> None:
        self._legacy_state()
        moved = self.root / "moved-results"
        self.out.rename(moved)
        self.out = moved
        self.state_path = moved / "sr_scientist_state.json"
        self.command[self.command.index("--out-dir") + 1] = str(moved)
        self._resume()
        state = json.loads(self.state_path.read_text())
        self.assertEqual(state["validation_sample_ids"], self.ids)
        self.assertTrue(all(Path(run["checkpoint"]).parent.parent == moved
                            for run in state["runs"]))
        self.trainer.assert_not_called()

    def test_legacy_changed_unplotted_id_is_rejected(self) -> None:
        self._legacy_state()
        self.ids[2] = "cc"
        self._write_baseline()
        self._assert_rejected_without_writes("different validation sample IDs")

    def test_legacy_missing_bicubic_csv_is_rejected(self) -> None:
        self._legacy_state()
        self.csv_path.unlink()
        self._assert_rejected_without_writes("cannot verify legacy validation sample IDs")

    def test_legacy_malformed_bicubic_csv_is_rejected(self) -> None:
        self._legacy_state()
        self.csv_path.write_text("wrong_column\na\nb\nc\nd\ne\n")
        self._assert_rejected_without_writes("cannot verify legacy validation sample IDs")

    def test_legacy_conflicting_candidate_csv_is_rejected(self) -> None:
        self._legacy_state()
        self._write_scores(self.out / "round_01_screen_01" / "val_per_image.csv",
                           ["a", "b", "cc", "d", "e"])
        self._assert_rejected_without_writes("different validation sample IDs")

    def test_legacy_unrecorded_completed_trial_is_checked(self) -> None:
        self._legacy_state()
        folder = self.out / "round_02_screen_01"
        folder.mkdir()
        (folder / "run.json").write_text("{}")
        (folder / "model.pt").write_bytes(b"weights")
        self._write_scores(folder / "val_per_image.csv", ["a", "b", "cc", "d", "e"])
        self._assert_rejected_without_writes("different validation sample IDs")
