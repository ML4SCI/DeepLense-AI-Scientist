"""Regression tests for SR Scientist report rendering."""

import unittest

from scripts.report_sr_scientist import render


class ReportTests(unittest.TestCase):
    def test_missing_or_empty_train_loss_uses_dash(self) -> None:
        record = {
            "config": {"train_split": "train", "search_epochs": 1, "use_llm": False},
            "baseline_pairs": 1,
            "test_split_used": False,
            "selection_rule": "both metrics",
            "baseline": {"psnr_db": 30.0, "ssim": 0.8},
            "runs": [],
        }
        run = {
            "id": "screen_01",
            "architecture": {"family": "cnn", "width": 8, "depth": 1},
            "parameters": 100,
            "epochs": 1,
            "learning_rate": 0.001,
            "loss_l1_weight": 1.0,
            "augment": False,
            "train_seconds": 0.0,
            "psnr_db": 31.0,
            "ssim": 0.81,
            "validation": {
                "psnr_db": {"mean": 31.0, "std": 0.0},
                "ssim": {"mean": 0.81, "std": 0.0},
            },
        }
        for loss_history, expected in ((None, "—"), ([], "—"), ([0.0], "0.00000")):
            with self.subTest(loss_history=loss_history):
                current = run.copy()
                if loss_history is not None:
                    current["train_loss"] = loss_history
                record["runs"] = [current]
                row = next(
                    line
                    for line in render(record).splitlines()
                    if line.startswith("| screen_01 |")
                )
                columns = [column.strip() for column in row.strip("|").split("|")]
                self.assertEqual(columns[8], "—")  # steps_this_stage fallback
                self.assertEqual(columns[13], expected)


if __name__ == "__main__":
    unittest.main()
