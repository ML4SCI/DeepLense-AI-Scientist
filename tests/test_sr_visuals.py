"""Validation comparisons use fixed examples and completed checkpoints."""

import csv
import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageFont

from dlens.sr_models import SRArchitecture, build_sr_model
from dlens.sr_visuals import display_font, display_tile, fixed_sample_ids, render_comparison
from scripts.report_sr_scientist import main, render


class _TinyDataset:
    def __init__(self):
        self._pairs = [(None, None, "sample_1"), (None, None, "sample_2")]

    def __getitem__(self, index):
        lr = torch.full((1, 15, 15), 0.4 + index * 0.1)
        hr = torch.full((1, 30, 30), 0.4 + index * 0.1)
        return lr, hr, self._pairs[index][2]


def _write_scores(path: Path):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("sample_id", "psnr_db", "ssim"))
        writer.writeheader()
        writer.writerow({"sample_id": "sample_1", "psnr_db": 30, "ssim": 0.8})
        writer.writerow({"sample_id": "sample_2", "psnr_db": 31, "ssim": 0.9})


class VisualTests(unittest.TestCase):
    def test_display_tile_clips_and_rounds(self):
        array = np.array([[-1.0, 0.25], [0.5, 2.0]])
        tile = display_tile(array, 2)
        self.assertEqual(tile.mode, "RGB")
        self.assertEqual(np.asarray(tile)[..., 0].tolist(), [[0, 64], [128, 255]])

        edges = np.array([[-0.01, 0.0], [1.0, 1.01]])
        self.assertEqual(
            np.asarray(display_tile(edges, 2))[..., 0].tolist(),
            [[0, 0], [255, 255]],
        )

    def test_display_tile_applies_sqrt_stretch_after_clipping(self):
        array = np.array([[-1.0, 0.25], [0.5, 2.0]])
        tile = display_tile(array, 2, sqrt_stretch=True)
        self.assertEqual(np.asarray(tile)[..., 0].tolist(), [[0, 128], [180, 255]])

    def test_display_tile_resizes_with_nearest_neighbour(self):
        checker = np.array([[0.0, 1.0], [1.0, 0.0]])
        tile = display_tile(checker, 4)
        self.assertEqual(
            np.asarray(tile)[..., 0].tolist(),
            [
                [0, 0, 255, 255],
                [0, 0, 255, 255],
                [255, 255, 0, 0],
                [255, 255, 0, 0],
            ],
        )

    def test_display_font_fallback_honours_requested_size(self):
        real_truetype = ImageFont.truetype

        def truetype_without_dejavu(font=None, *args, **kwargs):
            if font == "DejaVuSans.ttf":
                raise OSError("DejaVuSans.ttf not available")
            return real_truetype(font, *args, **kwargs)

        with patch.object(ImageFont, "truetype", truetype_without_dejavu):
            self.assertEqual(display_font(18).size, 18)
            self.assertEqual(display_font(12).size, 12)

    def test_display_font_fallback_without_sized_load_default(self):
        real_truetype = ImageFont.truetype
        real_load_default = ImageFont.load_default

        def truetype_without_dejavu(font=None, *args, **kwargs):
            if font == "DejaVuSans.ttf":
                raise OSError("DejaVuSans.ttf not available")
            return real_truetype(font, *args, **kwargs)

        def load_default_without_size(size=None):
            if size is not None:
                raise TypeError("load_default() got an unexpected keyword argument 'size'")
            return real_load_default()

        with (
            patch.object(ImageFont, "truetype", truetype_without_dejavu),
            patch.object(ImageFont, "load_default", load_default_without_size),
        ):
            self.assertIsNotNone(display_font(18))

    def test_fixed_ids_and_rendered_comparison(self):
        self.assertEqual(fixed_sample_ids([str(i) for i in range(7)]),
                         ["0", "2", "4", "6"])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            spec = SRArchitecture("cnn", width=8, depth=1, image_size=15)
            checkpoint = root / "model.pt"
            torch.save({"model": build_sr_model(spec).state_dict()}, checkpoint)
            scores = root / "scores.csv"
            _write_scores(scores)
            run = {"id": "round_01_screen_01", "architecture": asdict(spec),
                   "checkpoint": str(checkpoint), "per_image_csv": str(scores)}
            output = root / "visualizations" / "screening.png"
            render_comparison(_TinyDataset(), ["sample_1", "sample_2"],
                              [run], scores, output, torch.device("cpu"), "Screening")
            with Image.open(output) as image:
                self.assertEqual(image.size, (4 * 184, 104 + 2 * 210))
            self.assertFalse((output.parent / "screening.png.tmp").exists())

    def test_report_separates_lineage_and_training_time_from_lists(self):
        def run(run_id, stage, psnr, resumed_from=None):
            return {
                "id": run_id, "stage": stage, "resumed_from": resumed_from,
                "architecture": {"family": "cnn", "width": 32, "depth": 2},
                "parameters": 100, "epochs": 2, "epochs_this_stage": 1,
                "learning_rate": 3e-4, "loss_l1_weight": 1.0, "augment": False,
                "train_loss": [0.01], "psnr_db": psnr, "ssim": 0.85,
                "checkpoint": f"{run_id}/model.pt",
                "validation": {"psnr_db": {"mean": psnr, "std": 0.0},
                               "ssim": {"mean": 0.85, "std": 0.0}},
            }

        winner = "round_01_promote_round_01_screen_01_base"
        record = {
            "status": "complete",
            "config": {"train_split": "train", "search_epochs": 1,
                       "use_llm": False},
            "baseline_pairs": 1, "test_split_used": False,
            "selection_rule": "rule", "baseline": {"psnr_db": 30.0, "ssim": 0.8},
            "runs": [run("round_01_screen_01", "search", 31.0),
                     run(winner, "promotion", 31.5,
                         resumed_from="round_01_screen_01")],
            "selection_cycles": [{
                "cycle": 1, "selected_id": winner, "tuning_ids": [],
                "promotion_source_ids": ["round_01_screen_01"],
                "judge_final": [{"id": winner, "psnr_db": 31.5, "ssim": 0.85,
                                 "selection_order": 1,
                                 "reason": "Selected at this stage."}],
            }],
            "promoted_ids": [winner], "family_best_ids": {"cnn": winner},
            "total_train_seconds": 12.5, "total_optimizer_steps": 40,
            "selected_id": winner,
        }

        report = render(record)
        self.assertIn(
            "Selected at this stage.\n\n## Run lineage\n\n- Promoted runs:",
            report,
        )
        self.assertIn("\n\nTotal training time: 12.5 seconds;", report)

    def test_report_links_saved_plots(self):
        # Render needs setup fields but no completed runs for this report excerpt.
        record = {"config": {"train_split": "train", "search_epochs": 5,
                             "use_llm": False},
                  "baseline_pairs": 2, "test_split_used": False,
                  "selection_rule": "both metrics", "baseline": {"psnr_db": 30, "ssim": .8},
                  "runs": [], "visualizations": {
                      "sample_ids": ["sample_1"],
                      "rounds": {"1": {"screening": "visualizations/round_01_screening.png"}},
                      "final": "visualizations/round_winners.png"}}
        report = render(record)
        self.assertIn("![Round 1 screening](visualizations/round_01_screening.png)", report)
        self.assertIn("![Final round winners](visualizations/round_winners.png)", report)

    def test_report_writes_utf8_on_windows_default_encoding(self):
        record = {
            "config": {
                "train_split": "train",
                "search_epochs": 10,
                "use_llm": False,
            },
            "baseline_pairs": 1,
            "test_split_used": False,
            "selection_rule": "deterministic",
            "baseline": {"psnr_db": 30.0, "ssim": 0.8},
            "runs": [],
            "selection_cycles": [
                {
                    "cycle": 1,
                    "selected_id": None,
                    "promotion_source_ids": [],
                    "tuning_ids": [],
                    "candidates": [
                        {
                            "screened_id": "candidate_1",
                            "tuning_decisions": [
                                {
                                    "run_id": "tuning_1",
                                    "source": "deterministic",
                                    "config_before": {"augment": False},
                                    "config_after": {"augment": True},
                                    "reasoning": "Improved configuration.",
                                }
                            ],
                        }
                    ],
                }
            ],
        }

        with TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            run_json = tmp_path / "run.json"
            run_json.write_text(json.dumps(record), encoding="utf-8")

            original_write_text = Path.write_text

            def write_text_with_cp1252_default(
                path, data, encoding=None, errors=None, newline=None
            ):
                return original_write_text(
                    path,
                    data,
                    encoding=encoding or "cp1252",
                    errors=errors,
                    newline=newline,
                )

            with (
                patch.object(
                    Path, "write_text", write_text_with_cp1252_default
                ),
                patch.object(sys, "argv", ["report_sr_scientist", str(run_json)]),
            ):
                main()

            report_path = tmp_path / "SR_EXPERIMENT_REPORT.md"
            report = report_path.read_text(encoding="utf-8")

            self.assertIn("augment: False → True", report)

    def test_report_says_how_many_batch_proposals_came_from_the_llm(self):
        def batch(round_number, **extra):
            proposals = [{"id": f"round_{round_number:02d}_screen_{i:02d}", "loss_id": "l1",
                          "architecture": {"family": "cnn", "width": 8 * i, "depth": 1},
                          "psnr_db": 30.0, "ssim": 0.8, "reasoning": f"reason {i}"}
                         for i in range(1, 6)]
            return {"round": round_number, "winner_before_id": None, "source": "llm",
                    "proposals": proposals, "selected_candidate_ids": [],
                    "winner_after_id": None, "reasoning": "batch", "rejected": [], **extra}

        record = {"config": {"train_split": "train", "search_epochs": 5, "use_llm": True},
                  "baseline_pairs": 2, "test_split_used": False,
                  "selection_rule": "both metrics", "baseline": {"psnr_db": 30, "ssim": .8},
                  "runs": [], "proposal_rounds": [
                      batch(1, origins=["llm"] * 3 + ["deterministic"] * 2),
                      batch(2)]}  # a log written before origins were recorded
        report = render(record)
        self.assertIn("Round 1: previous winner `none`; LLM proposed 3 of 5 models; "
                      "2 filled deterministically after rejections.", report)
        self.assertIn("Round 2: previous winner `none`; llm proposed 5 models together.", report)
        # Only the round line changes; each proposal's line reads as before.
        self.assertEqual(report.count("SSIM 0.800000. Planner reason: reason 1"), 2)

if __name__ == "__main__":
    unittest.main()
