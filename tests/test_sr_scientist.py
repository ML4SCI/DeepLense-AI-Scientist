"""SR candidate buildability and two-metric selection rules."""

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import torch
from torch import nn
from torch.utils.data import DataLoader
from pydantic_ai.models.test import TestModel

from dlens.agents._sr_scientist import (
    SRGenerator,
    SRCandidate,
    SREpochPlanner,
    SRJudge,
    SRPlanner,
    _sr_model_settings,
    planner_context,
    proposal_context,
)
from dlens.sr_baseline import METRIC_POLICY
from dlens.sr_losses import (
    ALL_LOSSES,
    DIFFUSION_LOSSES,
    RECONSTRUCTION_LOSSES,
    allowed_losses,
    reconstruction_loss,
    validate_loss,
)
from dlens.sr_models import FAMILIES, SRArchitecture, build_sr_model
from dlens.sr_selection import rank_runs, rank_with_fallback, ranking_details
from dlens.sr_training import SRTrainer
from scripts.report_sr_scientist import render
from scripts.run_sr_scientist import (
    PROPOSALS_PER_ROUND,
    _apply_llm_change,
    _epoch_budget,
    _best_per_family,
    _best_round_winner,
    _complete_selection_cycle,
    _judge_select,
    _judge_table,
    _next_architecture,
    _next_config,
    _promotion_sources,
    _proposal_batch,
    _rejection_reason,
    _restore_state,
    _run,
    _tuning_config,
    _write_state,
    main,
)



class SRScientistTests(unittest.TestCase):

    def test_llm_output_cap_reaches_all_sr_agents(self) -> None:
        with (
            patch.dict(os.environ, {"DLENS_MODEL_MAX_TOKENS": "4096"}),
            patch(
                "dlens.agents._sr_scientist.build_model_from_env",
                return_value=TestModel(),
            ),
        ):
            for agent_type in (SRGenerator, SRPlanner, SREpochPlanner, SRJudge):
                with self.subTest(agent=agent_type.__name__):
                    self.assertEqual(
                        agent_type().model_settings,
                        {"max_tokens": 4096},
                    )

    def test_apply_llm_change_rejects_invalid_proposals(self) -> None:
        config = {
            "family": "cnn",
            "augment": False,
            "learning_rate": 1e-3,
            "width": 32,
            "epochs": 10,
            "loss_id": "l1_mse",
            "loss_l1_weight": 0.1,
        }

        invalid_decisions = [
            ("augment", "yes", "augment must be boolean"),
            ("learning_rate", 1e-7, "learning_rate must be in"),
            ("learning_rate", 2e-2, "learning_rate must be in"),
            ("width", 7, "width must be an integer"),
            ("width", 129, "width must be an integer"),
            ("epochs", 0, "epochs must be an integer"),
            ("epochs", 101, "epochs must be an integer"),
            ("unknown_knob", 10, "unsupported knob"),
            ("augment", False, "planner proposed no change"),
        ]

        for knob, value, message in invalid_decisions:
            with self.subTest(knob=knob, value=value):
                decision = SimpleNamespace(knob=knob, value=value)

                with self.assertRaisesRegex(ValueError, message):
                    _apply_llm_change(config, decision)

        diffusion_config = {**config, "family": "sr3"}
        decision = SimpleNamespace(knob="loss_l1_weight", value=0.5)

        with self.assertRaisesRegex(
            ValueError, "does not apply to diffusion"
        ):
            _apply_llm_change(diffusion_config, decision)

    def test_apply_llm_change_does_not_mutate_original_config(self) -> None:
        config = {
            "family": "cnn",
            "augment": False,
            "learning_rate": 1e-3,
            "width": 32,
            "epochs": 10,
            "loss_id": "l1_mse",
            "loss_l1_weight": 0.1,
        }

        decision = SimpleNamespace(knob="augment", value=True)
        result = _apply_llm_change(config, decision)

        self.assertTrue(result["augment"])
        self.assertFalse(config["augment"])

    def test_epoch_budget_rejects_invalid_llm_responses(self) -> None:
        invalid_responses = [
            (
                SimpleNamespace(
                    epochs=2.5,
                    reasoning="Valid explanation",
                ),
                "epoch planner returned",
            ),
            (
                SimpleNamespace(epochs=5, reasoning="   "),
                "no rationale",
            ),
        ]

        for answer, message in invalid_responses:
            with self.subTest(answer=answer):
                with patch(
                    "dlens.agents._sr_scientist.SREpochPlanner"
                ) as planner:
                    planner.return_value.decide = AsyncMock(
                        return_value=answer
                    )

                    with self.assertRaisesRegex(ValueError, message):
                        _epoch_budget(
                            "screening",
                            {},
                            {},
                            [],
                            (1, 10),
                            True,
                        )

    def test_llm_judge_rejects_invalid_selection_responses(self) -> None:
        baseline = {"psnr_db": 30.0, "ssim": 0.8}

        candidates = [
            {
                "id": "a",
                "architecture": {"family": "cnn"},
                "psnr_db": 32.0,
                "ssim": 0.84,
                "parameters": 100,
            },
            {
                "id": "b",
                "architecture": {"family": "vit"},
                "psnr_db": 31.5,
                "ssim": 0.83,
                "parameters": 200,
            },
        ]

        valid_reasons = {
            "a": "Strong validation performance",
            "b": "Good validation performance",
        }

        invalid_responses = [
            (
                ["a"],
                valid_reasons,
                "Valid overall reasoning",
                "invalid or below-baseline IDs",
            ),
            (
                ["a", "a"],
                valid_reasons,
                "Valid overall reasoning",
                "invalid or below-baseline IDs",
            ),
            (
                ["a", "b"],
                {"a": "Strong validation performance"},
                "Valid overall reasoning",
                "did not explain every eligible candidate",
            ),
            (
                ["a", "b"],
                {"a": "   ", "b": "Good validation performance"},
                "Valid overall reasoning",
                "did not explain every eligible candidate",
            ),
            (
                ["a", "b"],
                valid_reasons,
                "   ",
                "no overall rationale",
            ),
        ]

        for selected_ids, reasons, reasoning, message in invalid_responses:
            answer = SimpleNamespace(
                selected_ids=selected_ids,
                candidate_reasons=reasons,
                reasoning=reasoning,
            )

            with self.subTest(
                message=message,
                selected_ids=selected_ids,
            ):
                with patch(
                    "dlens.agents._sr_scientist.SRJudge"
                ) as judge:
                    judge.return_value.decide = AsyncMock(
                        return_value=answer
                    )

                    with self.assertRaisesRegex(ValueError, message):
                        _judge_select(
                            candidates,
                            baseline,
                            2,
                            "screening",
                            True,
                        )

    def test_sr_model_settings_blank_and_invalid_values(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "DLENS_MODEL_MAX_TOKENS"}
        with patch.dict(os.environ, env, clear=True):
            self.assertIsNone(_sr_model_settings())
        for blank in ("", "   "):
            with self.subTest(blank=blank), patch.dict(
                os.environ, {"DLENS_MODEL_MAX_TOKENS": blank}
            ):
                self.assertIsNone(_sr_model_settings())
        with patch.dict(os.environ, {"DLENS_MODEL_MAX_TOKENS": " 4096 "}):
            self.assertEqual(_sr_model_settings(), {"max_tokens": 4096})
        for invalid in ("0", "-1", "abc"):
            with self.subTest(invalid=invalid), patch.dict(
                os.environ, {"DLENS_MODEL_MAX_TOKENS": invalid}
            ):
                with self.assertRaisesRegex(
                    ValueError, "DLENS_MODEL_MAX_TOKENS must be a positive integer"
                ):
                    _sr_model_settings()

    def test_loss_menu_has_finite_gradients_and_family_guards(self) -> None:
        target = torch.rand(1, 1, 16, 16)
        for loss_id in RECONSTRUCTION_LOSSES:
            with self.subTest(loss_id=loss_id):
                prediction = torch.rand_like(target, requires_grad=True)
                loss = reconstruction_loss(prediction, target, loss_id)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(allowed_losses("sr3"), DIFFUSION_LOSSES)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            validate_loss("sr3", "l1_perceptual")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            validate_loss("cnn", "l1_perceptual")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            validate_loss("cnn", "l1_adversarial")

    def test_planner_validates_loss_choice(self) -> None:
        config = {"family": "cnn", "loss_id": "l1", "loss_l1_weight": 1.0}
        changed = _apply_llm_change(config, SimpleNamespace(knob="loss_id", value="l1_edge"))
        self.assertEqual(changed["loss_id"], "l1_edge")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            _apply_llm_change(config, SimpleNamespace(knob="loss_id", value="noise_mse"))

    def test_all_supported_families_produce_trainable_hr_images(self) -> None:
        x = torch.rand(1, 1, 15, 15)
        for family in FAMILIES:
            with self.subTest(family=family):
                model = build_sr_model(SRArchitecture(
                    family, width=8, depth=1, patch=5, image_size=15))
                result = model(x)
                self.assertEqual(tuple(result.shape), (1, 1, 30, 30))
                result.mean().backward()
                self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_token_families_reject_an_input_grid_other_than_image_size(self) -> None:
        for family in ("vit", "mlpmixer", "hybrid"):
            model = build_sr_model(SRArchitecture(
                family, width=8, depth=1, patch=5, image_size=75))
            with self.subTest(family=family, size=64):
                with self.assertRaisesRegex(
                    ValueError,
                    rf"{family} was built for image_size=75 \(15x15 patch grid with patch=5\), "
                    r"got a 64x64 input \(13x13 grid\)",
                ):
                    model(torch.rand(1, 1, 64, 64))
            # 71-74 pad to the same 15x15 grid as 75, so they keep working.
            for size in (71, 74, 75):
                with self.subTest(family=family, size=size):
                    result = model(torch.rand(1, 1, size, size))
                    self.assertEqual(tuple(result.shape), (1, 1, 2 * size, 2 * size))

    def test_srcnn_refines_the_upscaled_image(self) -> None:
        model = build_sr_model(SRArchitecture("srcnn", width=16, depth=2))
        convolutions = [layer for layer in model.features.modules()
                        if isinstance(layer, nn.Conv2d)]
        self.assertEqual([layer.kernel_size for layer in convolutions],
                         [(9, 9), (1, 1), (1, 1), (5, 5)])
        seen_shapes = []
        handle = convolutions[0].register_forward_hook(
            lambda _module, inputs, _output: seen_shapes.append(tuple(inputs[0].shape)))
        try:
            prediction = model(torch.rand(2, 1, 11, 13))
        finally:
            handle.remove()
        self.assertEqual(seen_shapes, [(2, 1, 22, 26)])
        self.assertEqual(tuple(prediction.shape), (2, 1, 22, 26))

    def test_llm_schema_uses_supported_families_and_losses(self) -> None:
        fields = SRCandidate.model_json_schema()["properties"]
        self.assertEqual(set(fields["family"]["enum"]), set(FAMILIES))
        self.assertEqual(set(fields["loss_id"]["enum"]), set(ALL_LOSSES))

    def test_sr3_validation_is_independent_of_batch_position(self) -> None:
        torch.manual_seed(42)
        model = build_sr_model(SRArchitecture("sr3", width=8, depth=1)).eval()
        lr = torch.rand(2, 1, 8, 8)
        with torch.inference_mode():
            batched = model(lr)
            separate = model(lr[1:])
        torch.testing.assert_close(batched[1:], separate, rtol=1e-5, atol=2e-4)

    def test_special_training_objectives_complete_a_step(self) -> None:
        lr = torch.rand(1, 1, 15, 15)
        hr = torch.rand(1, 1, 30, 30)
        for family, objective in (("edsr", "reconstruction_l1_mse"),
                                  ("realesrgan", "reconstruction_plus_adversarial"),
                                  ("sr3", "conditional_noise_mse")):
            with self.subTest(family=family):
                spec = SRArchitecture(family, width=8, depth=1, image_size=15)
                model = build_sr_model(spec)
                trainer = SRTrainer(model, spec, 3e-4, torch.device("cpu"))
                self.assertEqual(trainer.objective, objective)
                self.assertTrue(torch.isfinite(torch.tensor(trainer.step(lr, hr, 1.0))))
                if family == "realesrgan":
                    self.assertIn("discriminator", trainer.checkpoint_extra())
                    state = {"model": model.state_dict(), **trainer.training_state()}
                    restored = SRTrainer(build_sr_model(spec), spec, 1e-4,
                                         torch.device("cpu"))
                    restored.load_training_state(state)
                    restored.set_learning_rate(1.5e-4)
                    self.assertEqual(restored.optimizer.param_groups[0]["lr"], 1.5e-4)
                    self.assertEqual(restored.discriminator_optimizer.param_groups[0]["lr"], 1.5e-4)
                    self.assertTrue(restored.optimizer.state)
                    self.assertTrue(restored.discriminator_optimizer.state)
                if family == "sr3":
                    model.eval()
                    with torch.inference_mode():
                        self.assertTrue(torch.equal(model(lr), model(lr)))

    def test_both_metrics_must_exceed_bicubic(self) -> None:
        runs = [
            {"id": "psnr_only", "psnr_db": 32.0, "ssim": 0.79, "parameters": 10},
            {"id": "both", "psnr_db": 31.0, "ssim": 0.81, "parameters": 20},
        ]
        baseline = {"psnr_db": 30.0, "ssim": 0.80}
        self.assertEqual([r["id"] for r in rank_runs(runs, baseline)], ["both"])
        self.assertFalse(ranking_details(runs, baseline)[0]["passes_baseline"])

    def test_equal_rank_sums_choose_smaller_model(self) -> None:
        runs = [
            {"id": "a", "psnr_db": 31.0, "ssim": 0.83, "parameters": 100},
            {"id": "b", "psnr_db": 30.5, "ssim": 0.85, "parameters": 50},
        ]
        self.assertEqual(rank_runs(runs, {"psnr_db": 30.0, "ssim": 0.8})[0]["id"], "b")

    def test_family_best_keeps_one_checkpoint_per_family(self) -> None:
        runs = [
            {"id": "cnn_1", "architecture": {"family": "cnn"}, "psnr_db": 31.0,
             "ssim": 0.82, "parameters": 100},
            {"id": "cnn_2", "architecture": {"family": "cnn"}, "psnr_db": 32.0,
             "ssim": 0.83, "parameters": 100},
            {"id": "vit_1", "architecture": {"family": "vit"}, "psnr_db": 29.0,
             "ssim": 0.79, "parameters": 200},
        ]
        best = _best_per_family(runs, {"psnr_db": 30.0, "ssim": 0.8})
        self.assertEqual([run["id"] for run in best], ["cnn_2", "vit_1"])

    def test_runs_sharing_an_id_keep_their_own_ranks(self) -> None:
        """A prior run with this campaign's ID must not take over its rank (#290)."""
        def run(run_id, width, depth, psnr, ssim, params, family="cnn"):
            return {"id": run_id, "parameters": params, "psnr_db": psnr, "ssim": ssim,
                    "loss_id": "l1", "architecture": {"family": family, "width": width,
                                                      "depth": depth, "patch": 5,
                                                      "image_size": 15}}

        baseline = {"psnr_db": 30.0, "ssim": 0.80}
        prior = [run("round_01_screen_01", 16, 1, 30.5, 0.81, 100)]
        current = [run("round_01_screen_01", 64, 3, 33.0, 0.86, 300),
                   run("round_01_screen_02", 32, 2, 31.0, 0.82, 200),
                   run("round_01_screen_03", 32, 2, 34.0, 0.87, 200, family="resnet")]
        history = prior + current
        cnn = [run for run in history if run["architecture"]["family"] == "cnn"]

        self.assertEqual([r["architecture"]["width"] for r in rank_with_fallback(cnn, baseline)],
                         [64, 32, 16])
        self.assertEqual([detail["rank_sum"] for detail in ranking_details(cnn, baseline)],
                         [6, 2, 4])
        best = {r["architecture"]["family"]: r for r in _best_per_family(history, baseline)}
        self.assertIs(best["cnn"], current[0])
        specs, _ = _proposal_batch(history, current[2], baseline, ["resnet", "cnn"],
                                   2, 15, 32, 2, False)
        self.assertEqual([(s.width, s.depth) for s in specs if s.family == "cnn"],
                         [(64, 4), (128, 4)])

    def test_failed_tuning_change_does_not_accumulate_on_next_attempt(self) -> None:
        winner = {"architecture": {"family": "cnn", "width": 32, "depth": 2},
                  "learning_rate": 1.5e-4, "loss_l1_weight": 1.0,
                  "augment": False, "stage": "promotion", "epochs_this_stage": 5}
        scores = {"psnr_db": 31.0, "ssim": 0.82}
        first = _next_config(_tuning_config(winner, 4), scores, scores, 1)
        self.assertEqual(first["loss_id"], "l1")
        second = _next_config(_tuning_config(winner, 4), scores, scores, 2)
        self.assertTrue(second["augment"])
        self.assertEqual(second["loss_id"], "l1_mse")
        self.assertEqual(second["loss_l1_weight"], 1.0)
        self.assertEqual(second["learning_rate"], 1.5e-4)

    def test_planner_sees_previous_round_and_current_best(self) -> None:
        best = {"id": "promote_cnn_base", "stage": "promotion",
                "architecture": {"family": "cnn", "width": 32, "depth": 2},
                "psnr_db": 31.0, "ssim": 0.82, "parameters": 100,
                "learning_rate": 3e-4, "loss_l1_weight": 1.0,
                "augment": False, "epochs": 10, "train_loss": [0.02]}
        previous = {**best, "id": "tune_01", "stage": "tuning",
                    "psnr_db": 30.5, "ssim": 0.81, "train_loss": [0.03],
                    "resumed_from": best["id"]}
        context = planner_context([best, previous], _tuning_config(best, 4),
                                  best, {"psnr_db": 30.0, "ssim": 0.8})
        self.assertEqual(context["previous_round"]["id"], "tune_01")
        self.assertEqual(context["current_best"]["id"], "promote_cnn_base")
        self.assertEqual(context["previous_round"]["resumed_from"], "promote_cnn_base")
        self.assertEqual(context["current_config"]["learning_rate"], 3e-4)

    def test_ten_architecture_proposals_use_updated_measured_history(self) -> None:
        baseline = {"psnr_db": 30.0, "ssim": 0.8}
        history = [{"id": "search_cnn",
                    "architecture": {"family": "cnn", "width": 32, "depth": 2,
                                     "patch": 5, "image_size": 15},
                    "psnr_db": 31.0, "ssim": 0.82, "parameters": 100}]
        signatures = set()
        for round_number in range(1, 11):
            best = _best_per_family(history, baseline)[0]
            context = proposal_context(history, best, baseline, ["cnn"], round_number, [])
            self.assertEqual(context["previous_cycle_winner"]["id"], best["id"])
            self.assertEqual(context["latest_measured_run"]["id"], history[-1]["id"])
            spec = _next_architecture(history, baseline, ["cnn"], 15)
            signature = (spec.family, spec.width, spec.depth)
            self.assertNotIn(signature, signatures)
            signatures.add(signature)
            history.append({"id": f"proposal_{round_number:02d}",
                            "architecture": {"family": spec.family, "width": spec.width,
                                             "depth": spec.depth, "patch": spec.patch,
                                             "image_size": spec.image_size},
                            "psnr_db": 31.0 + round_number / 100,
                            "ssim": 0.82 + round_number / 1000,
                            "parameters": 100 + round_number})
        self.assertEqual(len(signatures), 10)

    def test_fallback_proposal_starts_from_previous_cycle_winner(self) -> None:
        baseline = {"psnr_db": 30.0, "ssim": 0.8}
        runs = [
            {"id": "cnn", "architecture": {"family": "cnn", "width": 32,
                                           "depth": 2}, "psnr_db": 32.0,
             "ssim": 0.85, "parameters": 100},
            {"id": "vit", "architecture": {"family": "vit", "width": 32,
                                           "depth": 2}, "psnr_db": 31.0,
             "ssim": 0.82, "parameters": 100},
        ]
        proposal = _next_architecture(runs, baseline, ["cnn", "vit"], 15, runs[1])
        self.assertEqual(proposal.family, "vit")
        context = proposal_context(runs, runs[1], baseline, ["cnn", "vit"],
                                   1, [], winner_selected=False)
        self.assertIsNone(context["previous_cycle_winner"])
        self.assertEqual(context["previous_cycle_leader"]["id"], "vit")

    def test_selection_cycle_finishes_before_next_proposal_context(self) -> None:
        architecture = {"family": "cnn", "width": 8, "depth": 1,
                        "patch": 5, "image_size": 15}
        seed = {"id": "search_cnn", "architecture": architecture,
                "psnr_db": 31.0, "ssim": 0.81, "parameters": 100,
                "learning_rate": 3e-4, "loss_l1_weight": 1.0,
                "augment": False, "epochs_this_stage": 5, "stage": "search"}
        runs = [seed]
        args = SimpleNamespace(promotion_epochs=5, special_promotion_multiplier=2,
                               out_dir=Path("/tmp"), batch_size=1,
                               max_train_batches=1, max_val_pairs=1, seed=42,
                               tune_epochs=4, max_tuning_runs=1, patience=3,
                               use_llm=False, lr_size=15)

        def fake_run(spec, **kwargs):
            return {**seed, "id": kwargs["run_id"], "stage": kwargs["stage"],
                    "psnr_db": 32.0 if kwargs["stage"] == "tuning" else 31.5,
                    "ssim": 0.82 if kwargs["stage"] == "tuning" else 0.815,
                    "resumed_from": kwargs["resume_from"]["id"] if kwargs["resume_from"] else None}

        with patch("scripts.run_sr_scientist._run", side_effect=fake_run):
            cycle = _complete_selection_cycle(
                runs, [seed], cycle_number=0, train_set=None, val_loader=None,
                device=torch.device("cpu"), args=args,
                baseline={"psnr_db": 30.0, "ssim": 0.8},
                prior_runs=[], llm_log={})
        self.assertEqual(len(cycle["promoted_ids"]), 2)
        self.assertEqual(len(cycle["tuning_ids"]), 1)
        self.assertEqual(cycle["selected_id"], "round_00_tune_search_cnn_01")
        winner = next(run for run in runs if run["id"] == cycle["selected_id"])
        context = proposal_context(runs, winner, {"psnr_db": 30.0, "ssim": 0.8},
                                   ["cnn"], 1, [], winner_selected=True)
        self.assertEqual(context["previous_cycle_winner"]["id"], cycle["selected_id"])
        self.assertEqual(context["latest_measured_run"]["id"], cycle["tuning_ids"][-1])

    def _generator_context(self, history: list[dict], winner: dict | None, baseline: dict,
                           round_number: int, **kwargs) -> dict:
        """The JSON the SR generator receives when _proposal_batch plans a round."""
        seen = []

        async def capture(agent, prompt, *args, **kw):
            seen.append(json.loads(prompt))
            raise RuntimeError("context captured")

        with (patch("dlens.agents._sr_scientist.build_model_from_env",
                    return_value=TestModel()),
              patch.object(SRGenerator, "arun", capture),
              self.assertRaisesRegex(RuntimeError, "context captured")):
            _proposal_batch(history, winner, baseline, ["cnn", "edsr", "vit"],
                            round_number, 15, 32, 2, True, **kwargs)
        return seen[0]

    def test_generator_current_best_is_the_best_round_winner_so_far(self) -> None:
        baseline = {"psnr_db": 30.0, "ssim": 0.8}

        def run(run_id: str, width: int, psnr: float, ssim: float) -> dict:
            return {"id": run_id, "loss_id": "l1", "psnr_db": psnr, "ssim": ssim,
                    "parameters": 100,
                    "architecture": {"family": "cnn", "width": width, "depth": 1,
                                     "patch": 5, "image_size": 15}}

        # Round 1's winner is the best; round 2 selects nothing; round 3 selects a
        # model that passes the baseline but scores lower.
        strong = run("round_01_winner", 64, 33.0, 0.90)
        weak = run("round_03_winner", 16, 30.7, 0.81)
        cycles = [{"selected_id": strong["id"]}, {"selected_id": None},
                  {"selected_id": weak["id"]}]
        best = _best_round_winner(cycles, {r["id"]: r for r in (strong, weak)}, baseline)
        self.assertEqual(best["id"], "round_01_winner")
        context = self._generator_context([strong, weak], weak, baseline, 4,
                                          leader=weak, current_best=best)
        self.assertEqual(context["current_best"]["id"], "round_01_winner")
        self.assertEqual(context["current_best"]["psnr_db"], 33.0)
        self.assertEqual(context["previous_cycle_winner"]["id"], "round_03_winner")

    def test_round_without_a_winner_keeps_a_leader_for_the_generator(self) -> None:
        architecture = {"family": "cnn", "width": 8, "depth": 1,
                        "patch": 5, "image_size": 15}
        seed = {"id": "round_01_screen_01", "architecture": architecture,
                "psnr_db": 31.0, "ssim": 0.81, "parameters": 100,
                "learning_rate": 3e-4, "loss_l1_weight": 1.0,
                "augment": False, "epochs_this_stage": 5, "stage": "search"}
        weaker = {**seed, "id": "round_01_screen_02", "psnr_db": 30.0, "ssim": 0.80}
        args = SimpleNamespace(promotion_epochs=5, special_promotion_multiplier=2,
                               out_dir=Path("/tmp"), batch_size=1,
                               max_train_batches=1, max_val_pairs=1, seed=42,
                               tune_epochs=4, max_tuning_runs=1, patience=3,
                               use_llm=False, lr_size=15)
        baseline = {"psnr_db": 40.0, "ssim": 0.95}  # no run passes it

        def fake_run(spec, **kwargs):
            return {**seed, "id": kwargs["run_id"], "stage": kwargs["stage"],
                    "psnr_db": 32.0 if kwargs["stage"] == "tuning" else 31.5,
                    "ssim": 0.82 if kwargs["stage"] == "tuning" else 0.815,
                    "resumed_from": kwargs["resume_from"]["id"] if kwargs["resume_from"] else None}

        def cycle_for(promotion_sources: list[dict]) -> tuple[dict, list[dict]]:
            runs = [weaker, seed]
            with patch("scripts.run_sr_scientist._run", side_effect=fake_run):
                cycle = _complete_selection_cycle(
                    runs, promotion_sources, cycle_number=1, train_set=None,
                    val_loader=None, device=torch.device("cpu"), args=args,
                    baseline=baseline, prior_runs=[], llm_log={}, screened=[weaker, seed])
            return cycle, runs

        # Default: nothing passed the baseline at screening, so nothing was promoted.
        # The leader is the best screened run.
        cycle, runs = cycle_for([])
        self.assertIsNone(cycle["selected_id"])
        self.assertEqual(cycle["leader_id"], "round_01_screen_01")
        # Promoted and tuned, still below the baseline: the best of all the round's runs.
        promoted_cycle, _ = cycle_for([seed])
        self.assertIsNone(promoted_cycle["selected_id"])
        self.assertEqual(promoted_cycle["leader_id"], "round_01_tune_round_01_screen_01_01")

        leader = next(run for run in runs if run["id"] == cycle["leader_id"])
        context = self._generator_context(runs, None, baseline, 2, leader=leader,
                                          current_best=None)
        self.assertIsNone(context["previous_cycle_winner"])
        self.assertEqual(context["previous_cycle_leader"]["id"], "round_01_screen_01")
        self.assertIsNone(context["current_best"])

    def test_batch_proposes_five_before_screening_and_selects_three_models(self) -> None:
        baseline = {"psnr_db": 30.0, "ssim": 0.8}
        first_context = proposal_context([], None, baseline, list(FAMILIES),
                                         1, [], winner_selected=False)
        self.assertIsNone(first_context["previous_cycle_winner"])
        self.assertIsNone(first_context["previous_cycle_leader"])
        specs, log = _proposal_batch([], None, baseline, list(FAMILIES),
                                     1, 15, 8, 1, False)
        signatures = [(spec.family, spec.width, spec.depth) for spec in specs]
        self.assertEqual(len(signatures), 5)
        self.assertEqual(len(set(signatures)), 5)
        self.assertEqual(log["source"], "deterministic")
        self.assertEqual(len(log["loss_ids"]), 5)
        for spec, loss_id in zip(specs, log["loss_ids"]):
            self.assertIn(loss_id, allowed_losses(spec.family))
        screened = [{"id": f"screen_{index:02d}",
                     "architecture": {"family": spec.family, "width": spec.width,
                                      "depth": spec.depth},
                     "psnr_db": 30.0 + index / 10, "ssim": 0.8 + index / 100,
                     "parameters": 100}
                    for index, spec in enumerate(specs, start=1)]
        selected = _promotion_sources(screened, baseline, 3)
        self.assertEqual(len(selected), 3)
        self.assertEqual({run["id"] for run in selected},
                         {f"screen_{index:02d}" for index in range(3, 6)})
        next_specs, _ = _proposal_batch(screened, selected[0], baseline,
                                       list(FAMILIES), 2, 15, 8, 1, False)
        self.assertEqual(len(next_specs), 5)
        self.assertEqual(next_specs[0].family, selected[0]["architecture"]["family"])
        self.assertFalse(set(signatures) & {
            (spec.family, spec.width, spec.depth) for spec in next_specs})

    def test_generator_assigns_separate_screening_epoch_budgets(self) -> None:
        families = ["cnn", "srcnn", "resnet", "vit", "hybrid"]
        proposed = [SimpleNamespace(family=family, width=32, depth=2,
                                    loss_id=allowed_losses(family)[0],
                                    screening_epochs=2 + index,
                                    reasoning="Architecture-specific compute budget")
                    for index, family in enumerate(families)]
        answer = SimpleNamespace(candidates=proposed, reasoning="Diverse architectures")
        with patch("dlens.agents._sr_scientist.SRGenerator") as generator:
            generator.return_value.propose_batch = AsyncMock(return_value=answer)
            specs, log = _proposal_batch([], None, {"psnr_db": 30.0, "ssim": 0.8},
                                         families, 1, 15, 32, 2, True,
                                         screening_epoch_bounds=(2, 6))
        self.assertEqual(len(specs), 5)
        self.assertEqual(log["screening_epochs"], [2, 3, 4, 5, 6])

    def test_batch_rejects_same_architecture_with_a_different_loss(self) -> None:
        def candidate(family, loss_id):
            return SimpleNamespace(family=family, width=32, depth=2, loss_id=loss_id,
                                   screening_epochs=6, reasoning="Proposed by the LLM")
        proposed = [candidate("srcnn", "l1"), candidate("srcnn", "mse"),
                    candidate("cnn", "l1"), candidate("resnet", "l1"),
                    candidate("vit", "l1")]
        answer = SimpleNamespace(candidates=proposed, reasoning="Diverse architectures")
        families = ["cnn", "srcnn", "resnet", "vit", "hybrid"]
        with patch("dlens.agents._sr_scientist.SRGenerator") as generator:
            generator.return_value.propose_batch = AsyncMock(return_value=answer)
            specs, log = _proposal_batch([], None, {"psnr_db": 30.0, "ssim": 0.8},
                                         families, 1, 15, 32, 2, True,
                                         screening_epoch_bounds=(2, 6))
        signatures = [(spec.family, spec.width, spec.depth) for spec in specs]
        self.assertEqual(len(signatures), 5)
        self.assertEqual(len(set(signatures)), 5)
        self.assertEqual([item["architecture"] for item in log["rejected"]],
                         [("srcnn", 32, 2)])
        self.assertEqual(log["rejected"][0]["loss_id"], "mse")
        self.assertEqual(len(log["loss_ids"]), 5)

    def test_rejection_reason_names_each_cause(self) -> None:
        families = ["cnn", "srcnn", "vit"]
        measured = {("cnn", 32, 2, "l1")}
        reserved = {("srcnn", 32, 2, "l1")}

        def reason(family, width=16, loss_id="l1", epochs=5):
            candidate = SimpleNamespace(family=family, width=width, depth=2, loss_id=loss_id)
            return _rejection_reason(candidate, epochs, families, measured, reserved, (1, 10))

        self.assertIsNone(reason("vit"))
        self.assertEqual(reason("edsr"), "family_not_allowed")
        self.assertEqual(reason("cnn", width=32), "already_measured")
        self.assertEqual(reason("srcnn", width=32, loss_id="mse"), "duplicate_in_batch")
        self.assertEqual(reason("vit", loss_id="noise_mse"), "loss_not_allowed")
        self.assertEqual(reason("vit", epochs=0), "epochs_out_of_bounds")
        self.assertEqual(reason("vit", epochs=5.0), "epochs_out_of_bounds")

    def test_batch_records_which_proposals_came_from_the_llm(self) -> None:
        baseline = {"psnr_db": 30.0, "ssim": 0.8}
        families = ["cnn", "srcnn", "resnet", "vit", "edsr"]
        measured = {"id": "round_01_screen_01", "loss_id": "l1", "psnr_db": 31.0,
                    "ssim": 0.82, "parameters": 100,
                    "architecture": {"family": "cnn", "width": 32, "depth": 2,
                                     "patch": 5, "image_size": 15}}

        def candidate(family, epochs=5):
            return SimpleNamespace(family=family, width=32, depth=2, loss_id="l1",
                                   screening_epochs=epochs, reasoning="Proposed by the LLM")

        # The 4th repeats the measured configuration; the 5th asks for 0 epochs.
        answer = SimpleNamespace(reasoning="Diverse architectures", candidates=[
            candidate("srcnn"), candidate("resnet"), candidate("vit"),
            candidate("cnn"), candidate("edsr", epochs=0)])
        with patch("dlens.agents._sr_scientist.SRGenerator") as generator:
            generator.return_value.propose_batch = AsyncMock(return_value=answer)
            specs, log = _proposal_batch([measured], measured, baseline, families,
                                         2, 15, 32, 2, True, screening_epoch_bounds=(1, 10))
        self.assertEqual(len(specs), 5)
        self.assertEqual(log["source"], "llm")
        self.assertEqual(log["origins"], ["llm"] * 3 + ["deterministic"] * 2)
        self.assertEqual([item["reason"] for item in log["rejected"]],
                         ["already_measured", "epochs_out_of_bounds"])
        self.assertEqual(len(log["candidate_reasons"]), len(log["origins"]))

        _, deterministic = _proposal_batch([measured], measured, baseline, families,
                                           2, 15, 32, 2, False)
        self.assertEqual(deterministic["origins"], ["deterministic"] * 5)

    def test_epoch_planner_validates_promotion_and_tuning_budgets(self) -> None:
        candidate = {"id": "model", "architecture": {"family": "edsr"},
                     "psnr_db": 31.0, "ssim": 0.75}
        baseline = {"psnr_db": 34.0, "ssim": 0.82}
        answer = SimpleNamespace(epochs=13, reasoning="Needs more training")
        with patch("dlens.agents._sr_scientist.SREpochPlanner") as planner:
            planner.return_value.decide = AsyncMock(return_value=answer)
            promotion = _epoch_budget("promotion", candidate, baseline, [], (10, 25), True)
            self.assertEqual(promotion["epochs"], 13)
            answer.epochs = 26
            with self.assertRaisesRegex(ValueError, "expected \\[10, 25\\]"):
                _epoch_budget("promotion", candidate, baseline, [], (10, 25), True)
            answer.epochs = 42
            tuning = _epoch_budget("tuning", candidate, baseline, [], (30, 50), True)
            self.assertEqual(tuning["epochs"], 42)

    def test_first_tuning_run_uses_planned_epochs(self) -> None:
        source = {"id": "screen_a", "architecture": {"family": "cnn", "width": 8,
                  "depth": 1, "patch": 5, "image_size": 15},
                  "psnr_db": 31.0, "ssim": 0.81, "parameters": 100,
                  "learning_rate": 3e-4, "loss_l1_weight": 1.0,
                  "loss_id": "l1", "augment": False, "epochs_this_stage": 3,
                  "stage": "search"}
        args = SimpleNamespace(promotion_epochs=25, min_promotion_epochs=10,
                               special_promotion_multiplier=1, out_dir=Path("/tmp"),
                               batch_size=1, max_train_batches=1, max_val_pairs=1,
                               seed=42, tune_epochs=50, min_tune_epochs=30,
                               max_tuning_runs=1, patience=3, use_llm=True, lr_size=15)
        calls = []
        def fake_run(spec, **kwargs):
            calls.append((kwargs["stage"], kwargs["epochs"]))
            return {**source, "id": kwargs["run_id"], "stage": kwargs["stage"],
                    "epochs_this_stage": kwargs["epochs"],
                    "psnr_db": 32.0, "ssim": 0.83}
        budgets = {}
        with patch("scripts.run_sr_scientist._epoch_budget",
                   side_effect=lambda stage, *rest: {"source": "llm",
                       "epochs": 13 if stage == "promotion" else 42,
                       "reasoning": "Measured architecture needs this budget"}):
            cycle = _complete_selection_cycle(
                [source], [source], cycle_number=1, train_set=None,
                val_loader=None, device=torch.device("cpu"), args=args,
                baseline={"psnr_db": 30.0, "ssim": 0.8}, prior_runs=[],
                llm_log={}, run_trial=fake_run, epoch_decisions=budgets)
        self.assertEqual(calls, [("promotion", 13), ("promotion", 13), ("tuning", 42)])
        self.assertEqual(len(cycle["epoch_decisions"]), 2)

    def test_every_selected_model_gets_its_own_tuning_budget(self) -> None:
        baseline = {"psnr_db": 30.0, "ssim": 0.8}
        screened = [
            {"id": f"screen_{index:02d}",
             "architecture": {"family": "cnn", "width": 8 * index,
                              "depth": 1, "patch": 5, "image_size": 15},
             "psnr_db": 30.0 + index / 10, "ssim": 0.8 + index / 100,
             "parameters": 100 + index, "learning_rate": 3e-4,
             "loss_l1_weight": 1.0, "augment": False,
             "epochs_this_stage": 5, "stage": "search"}
            for index in range(1, 4)]
        self.assertEqual(len(_promotion_sources(screened, baseline, 3)), 3)
        args = SimpleNamespace(promotion_epochs=5, special_promotion_multiplier=2,
                               out_dir=Path("/tmp"), batch_size=1,
                               max_train_batches=1, max_val_pairs=1, seed=42,
                               tune_epochs=4, max_tuning_runs=2, patience=3,
                               use_llm=False, lr_size=15)

        def fake_run(spec, **kwargs):
            parent = kwargs["resume_from"]
            return {**parent, "id": kwargs["run_id"], "stage": kwargs["stage"],
                    "architecture": {"family": spec.family, "width": spec.width,
                                     "depth": spec.depth, "patch": spec.patch,
                                     "image_size": spec.image_size},
                    "psnr_db": parent["psnr_db"] + 0.01,
                    "ssim": parent["ssim"] + 0.001,
                    "epochs_this_stage": kwargs["epochs"],
                    "resumed_from": parent["id"]}

        with patch("scripts.run_sr_scientist._run", side_effect=fake_run):
            cycle = _complete_selection_cycle(
                list(screened), screened, cycle_number=1, train_set=None,
                val_loader=None, device=torch.device("cpu"), args=args,
                baseline=baseline, prior_runs=[], llm_log={},
                final_judge=lambda candidates: {
                    "source": "llm", "inputs": {},
                    "selected_ids": [candidates[0]["id"]],
                    "candidate_reasons": {item["id"]: "Validated evidence"
                                          for item in candidates},
                    "reasoning": "Select the first eligible candidate"})
        self.assertEqual(len(cycle["candidates"]), 3)
        self.assertEqual(len(cycle["promoted_ids"]), 6)
        self.assertEqual(len(cycle["tuning_ids"]), 6)
        self.assertTrue(all(len(item["tuning_ids"]) == 2
                            for item in cycle["candidates"]))
        self.assertEqual(cycle["selected_id"], cycle["candidates"][0]["best_id"])
        self.assertEqual(cycle["judge_final_decision"]["source"], "llm")

    def _screened_leader_cycle(self, max_tuning_runs: int, **cycle_kwargs) -> tuple[dict, list]:
        """Run a selection cycle where every continued run scores below the screened model."""
        source = {"id": "round_01_screen_01", "stage": "search", "parameters": 100,
                  "architecture": {"family": "cnn", "width": 32, "depth": 2,
                                   "patch": 5, "image_size": 15},
                  "psnr_db": 31.0, "ssim": 0.82, "learning_rate": 3e-4,
                  "loss_l1_weight": 1.0, "loss_id": "l1", "augment": False,
                  "epochs": 10, "epochs_this_stage": 10}
        args = SimpleNamespace(promotion_epochs=30, min_promotion_epochs=1,
                               special_promotion_multiplier=1, tune_epochs=30,
                               min_tune_epochs=1, max_tuning_runs=max_tuning_runs,
                               patience=10, out_dir=Path("/tmp"), batch_size=4,
                               max_train_batches=None, max_val_pairs=None, seed=42,
                               use_llm=False, lr_size=15)
        trained = []

        def fake_run(spec, **kwargs):
            resume = kwargs["resume_from"]
            trained.append({"run_id": kwargs["run_id"],
                            "setup": (resume["id"] if resume else None, spec.width, spec.depth,
                                      kwargs["learning_rate"], kwargs["loss_id"],
                                      kwargs["loss_l1_weight"], kwargs["augment"],
                                      kwargs["epochs"], kwargs["seed"])})
            return {**source, "id": kwargs["run_id"], "stage": kwargs["stage"],
                    "architecture": asdict(spec), "psnr_db": 30.9, "ssim": 0.81,
                    "learning_rate": kwargs["learning_rate"], "augment": kwargs["augment"],
                    "epochs_this_stage": kwargs["epochs"],
                    "resumed_from": resume["id"] if resume else None}

        if "run_trial" in cycle_kwargs:
            cycle_kwargs["run_trial"] = cycle_kwargs["run_trial"](fake_run)
        with patch("scripts.run_sr_scientist._run", side_effect=fake_run):
            cycle = _complete_selection_cycle(
                [source], [source], cycle_number=1, train_set=None, val_loader=None,
                device=torch.device("cpu"), args=args,
                baseline={"psnr_db": 30.0, "ssim": 0.8}, prior_runs=[], llm_log={},
                **cycle_kwargs)
        return cycle, trained

    def test_tuning_uses_promotion_results_instead_of_repeating_them(self) -> None:
        cycle, trained = self._screened_leader_cycle(max_tuning_runs=2)
        promote = "round_01_promote_round_01_screen_01"
        self.assertEqual([run["run_id"] for run in trained], [f"{promote}_base", f"{promote}_half"])
        decisions = cycle["candidates"][0]["tuning_decisions"]
        self.assertEqual([decision["reused_run_id"] for decision in decisions],
                         [f"{promote}_base", f"{promote}_half"])
        self.assertEqual([decision["result_scores"]["psnr_db"] for decision in decisions],
                         [30.9, 30.9])
        self.assertEqual(cycle["tuning_ids"], [])
        self.assertEqual(cycle["selected_id"], "round_01_screen_01")

    def test_screened_leader_never_trains_the_same_setup_twice(self) -> None:
        cycle, trained = self._screened_leader_cycle(max_tuning_runs=5)
        setups = [run["setup"] for run in trained]
        self.assertEqual(len(setups), len(set(setups)))
        tuned = [run["run_id"] for run in trained if "_tune_" in run["run_id"]]
        self.assertEqual(tuned, cycle["tuning_ids"])
        self.assertTrue(tuned)
        self.assertEqual(len(cycle["candidates"][0]["tuning_decisions"]), 5)

    def test_resumed_tuning_replays_stored_decisions(self) -> None:
        decisions = {}
        saved = {}

        def caching(fake_run):
            def run_trial(spec, **kwargs):
                if kwargs["run_id"] not in saved:
                    saved[kwargs["run_id"]] = fake_run(spec, **kwargs)
                return saved[kwargs["run_id"]]
            return run_trial

        self._screened_leader_cycle(max_tuning_runs=2, run_trial=caching,
                                    decision_store=decisions)
        stored = json.loads(json.dumps(decisions))
        _, trained = self._screened_leader_cycle(max_tuning_runs=2, run_trial=caching,
                                                 decision_store=decisions)
        self.assertEqual(trained, [])
        self.assertEqual(decisions, stored)

        # Decisions saved before reuse existed are replayed as they were: the step trains.
        for decision in decisions.values():
            del decision["reused_run_id"]
        _, trained = self._screened_leader_cycle(max_tuning_runs=2, run_trial=caching,
                                                 decision_store=decisions)
        self.assertEqual([run["run_id"] for run in trained],
                         sorted(stored))

    def _reranked_cycle(self, decisions):
        # The second tuning run pushes the base promotion down in PSNR,
        # leaving the first tuning run alone in front on rank sum.
        scores = iter([(31.4, .817), (31.2, .819), (31.9, .816),
                       (31.8, .815), (31.5, .818)])
        measured = []

        def scripted(fake_run):
            def run_trial(spec, **kwargs):
                if not measured:
                    measured.append(kwargs["resume_from"])
                run = fake_run(spec, **kwargs)
                run["psnr_db"], run["ssim"] = next(scores)
                measured.append(run)
                return run
            return run_trial

        cycle, _ = self._screened_leader_cycle(
            3, run_trial=scripted, decision_store=decisions)
        return cycle["candidates"][0], measured

    def test_tuning_follows_earlier_run_that_moves_into_first_place(self) -> None:
        candidate, _ = self._reranked_cycle({})
        steps = candidate["tuning_decisions"]
        self.assertEqual(steps[2]["resumed_from"], steps[0]["run_id"])
        self.assertFalse(steps[0]["became_candidate_best"])
        self.assertFalse(steps[1]["became_candidate_best"])
        self.assertEqual(candidate["best_id"], steps[0]["run_id"])

    def test_each_tuning_decision_uses_the_leader_before_that_step(self) -> None:
        candidate, measured = self._reranked_cycle({})
        baseline = {"psnr_db": 30.0, "ssim": 0.8}
        for i, step in enumerate(candidate["tuning_decisions"], start=3):
            leader = rank_with_fallback(measured[:i], baseline)[0]
            self.assertEqual(step["best_before_id"], leader["id"])
            self.assertEqual(step["best_before_scores"],
                             {key: leader[key] for key in ("psnr_db", "ssim")})

    def test_replay_honors_checkpoint_saved_before_reranking_fix(self) -> None:
        decisions = {}
        candidate, _ = self._reranked_cycle(decisions)
        first, _, last = candidate["tuning_decisions"]
        # Simulate a legacy decision persisted before its training started.
        last["best_before_id"] = first["best_before_id"]
        last["best_before_scores"] = first["best_before_scores"]
        last.pop("resumed_from")
        replayed, _ = self._reranked_cycle(decisions)
        self.assertEqual(replayed["tuning_decisions"][-1]["resumed_from"],
                         first["best_before_id"])

    def test_replay_rejects_unknown_checkpoint(self) -> None:
        decisions = {}
        candidate, _ = self._reranked_cycle(decisions)
        candidate["tuning_decisions"][-1]["best_before_id"] = "missing"
        with self.assertRaisesRegex(ValueError, "unknown checkpoint missing"):
            self._reranked_cycle(decisions)

    def test_judge_audit_explains_baseline_and_selection(self) -> None:
        baseline = {"psnr_db": 30.0, "ssim": 0.8}
        candidates = [
            {"id": "a", "architecture": {"family": "cnn"}, "psnr_db": 31.0,
             "ssim": 0.79, "parameters": 10},
            {"id": "b", "architecture": {"family": "vit"}, "psnr_db": 30.5,
             "ssim": 0.82, "parameters": 20},
        ]
        rows = _judge_table(candidates, baseline, ["b"])
        self.assertFalse(rows[0]["passes_baseline"])
        self.assertTrue(rows[1]["passes_baseline"])
        self.assertTrue(rows[1]["selected"])
        self.assertIn("SSIM <= baseline", rows[0]["reason"])
        self.assertIn("Selected", rows[1]["reason"])

    def test_deterministic_judge_reasons_match_selection_stage(self) -> None:
        baseline = {"psnr_db": 30.0, "ssim": 0.8}
        candidates = [
            {
                "id": "a",
                "architecture": {"family": "cnn"},
                "psnr_db": 32.0,
                "ssim": 0.84,
                "parameters": 100
            },
            {
                "id": "b",
                "architecture": {"family": "vit"},
                "psnr_db": 31.5,
                "ssim": 0.83,
                "parameters": 200
            },
        ]

        final = _judge_select(candidates, baseline, 1, "round_final", False)
        selected_id = final["selected_ids"][0]
        runner_up_id = next(
            run["id"] for run in candidates if run["id"] != selected_id
        )

        self.assertEqual(
            final["candidate_reasons"][selected_id],
            "Selected as this round's winner by validation rank.",
        )
        self.assertEqual(
            final["candidate_reasons"][runner_up_id],
            "Ranked below this round's winner by validation rank.",
        )
        self.assertFalse(any(
            "additional training" in reason or "promotion" in reason
            for reason in final["candidate_reasons"].values()
        ))

        screening = _judge_select(candidates, baseline, 1, "screening", False)
        screening_selected_id = screening["selected_ids"][0]
        screening_runner_up_id = next(
            run["id"] for run in candidates
            if run["id"] != screening_selected_id
        )

        self.assertEqual(
            screening["candidate_reasons"][screening_selected_id],
            "Selected for additional training by validation rank.",
        )
        self.assertEqual(
            screening["candidate_reasons"][screening_runner_up_id],
            "Outside the requested promotion rank cutoff.",
        )

    def test_llm_judge_cannot_select_below_baseline_or_invent_ids(self) -> None:
        baseline = {"psnr_db": 30.0, "ssim": 0.8}
        candidates = [
            {"id": f"model_{i}", "architecture": {"family": "cnn"},
             "psnr_db": 31.0 + i / 10, "ssim": 0.81 + i / 100,
             "parameters": 100, "stage": "search"}
            for i in range(7)]
        candidates.append({"id": "failed", "architecture": {"family": "vit"},
                           "psnr_db": 31.0, "ssim": 0.8, "parameters": 200})
        reasons = {run["id"]: "Measured validation evidence" for run in candidates[:-1]}
        answer = SimpleNamespace(selected_ids=[f"model_{i}" for i in range(1, 4)],
                                 candidate_reasons=reasons, reasoning="Three strongest fits")
        with patch("dlens.agents._sr_scientist.SRJudge") as judge:
            judge.return_value.decide = AsyncMock(return_value=answer)
            result = _judge_select(candidates, baseline, 3, "screening", True)
            self.assertEqual(result["source"], "llm")
            self.assertNotIn("failed", result["selected_ids"])
            self.assertEqual(len(result["inputs"]["rejected_candidates"]), 1)
            evidence = judge.return_value.decide.call_args.args[0]
            self.assertEqual(len(evidence["eligible_candidates"]), 7)
            answer.selected_ids = ["failed"] + answer.selected_ids[1:]
            with self.assertRaisesRegex(ValueError, "below-baseline IDs"):
                _judge_select(candidates, baseline, 3, "screening", True)
            answer.selected_ids = ["model_0"]
            final = _judge_select(candidates, baseline, 1, "round_final", True)
            self.assertEqual(final["selected_ids"], ["model_0"])

    def test_no_model_passes_baseline_so_judge_skips_tuning(self) -> None:
        baseline = {"psnr_db": 30.0, "ssim": 0.8}
        candidates = [{"id": "failed", "architecture": {"family": "cnn"},
                       "psnr_db": 30.0, "ssim": 0.9, "parameters": 100}]
        self.assertEqual(_promotion_sources(candidates, baseline, 3), [])
        with patch("dlens.agents._sr_scientist.SRJudge") as judge:
            result = _judge_select(candidates, baseline, 3, "screening", True)
            judge.assert_not_called()
        self.assertEqual(result["selected_ids"], [])
        self.assertEqual(result["source"], "baseline_gate")
        cycle = _complete_selection_cycle(
            [], [], cycle_number=1, train_set=None, val_loader=None,
            device=torch.device("cpu"), args=SimpleNamespace(),
            baseline=baseline, prior_runs=[], llm_log={})
        self.assertIsNone(cycle["selected_id"])
        self.assertEqual(cycle["promoted_ids"], [])

    def test_exploratory_screening_promotes_below_baseline_but_final_gate_remains(self) -> None:
        baseline = {"psnr_db": 34.0, "ssim": 0.82}
        candidates = [
            {"id": "a", "architecture": {"family": "edsr"}, "psnr_db": 32.3,
             "ssim": 0.78, "parameters": 100},
            {"id": "b", "architecture": {"family": "rcan"}, "psnr_db": 31.5,
             "ssim": 0.75, "parameters": 100},
        ]
        screening = _judge_select(candidates, baseline, 2, "screening", False,
                                  allow_underbaseline_promotion=True)
        self.assertEqual(screening["selected_ids"], ["a", "b"])
        self.assertEqual(screening["inputs"]["rejected_candidates"], [])
        table = _judge_table(candidates, baseline, screening["selected_ids"],
                             screening["candidate_reasons"], exploratory=True)
        self.assertTrue(all(row["selected"] and not row["passes_baseline"] for row in table))
        self.assertIn("may train further", table[0]["reason"])
        answer = SimpleNamespace(selected_ids=["b", "a"],
                                 candidate_reasons={"a": "Strong PSNR", "b": "Diverse family"},
                                 reasoning="Both warrant longer training")
        with patch("dlens.agents._sr_scientist.SRJudge") as judge:
            judge.return_value.decide = AsyncMock(return_value=answer)
            llm_screening = _judge_select(candidates, baseline, 2, "screening", True,
                                          allow_underbaseline_promotion=True)
        self.assertEqual(llm_screening["selected_ids"], ["b", "a"])
        final = _judge_select(candidates, baseline, 1, "round_final", False,
                              allow_underbaseline_promotion=True)
        self.assertEqual(final["selected_ids"], [])

    def test_all_rejected_round_completes_without_promotion(self) -> None:
        class Pairs:
            def __init__(self) -> None:
                self._pairs = [(None, None, "one")]

        def fake_run(spec, **kwargs):
            folder = kwargs["output"] / kwargs["run_id"]
            folder.mkdir(parents=True)
            (folder / "model.pt").write_bytes(b"weights")
            (folder / "val_per_image.csv").write_text("sample_id,psnr_db,ssim\none,29,0.7\n")
            return {"id": kwargs["run_id"], "architecture": asdict(spec),
                    "stage": "search", "parameters": 100,
                    "psnr_db": 29.0, "ssim": 0.7}

        baseline_rows = [{"sample_id": "one", "psnr_db": 28.0, "ssim": 0.6}]
        baseline_stats = {"psnr_db": {"mean": 28.0}, "ssim": {"mean": 0.6}}
        with TemporaryDirectory() as directory:
            out = Path(directory) / "results"
            command = ["run_sr_scientist.py", "--splits-root", directory,
                       "--out-dir", str(out), "--baseline-dir", directory, "--proposal-rounds", "1"]
            with (patch("scripts.run_sr_scientist.SRPairDataset", return_value=Pairs()),
                  patch("scripts.run_sr_scientist.DataLoader", return_value=object()),
                  patch("scripts.run_sr_scientist._evaluate",
                        return_value=(baseline_rows, baseline_stats)),
                  patch("scripts.run_sr_scientist.load_baseline",
                        return_value=({"psnr_db": 30.0, "ssim": 0.8},
                                      {"name": "Iterative Auto Encoder"})),
                  patch("scripts.run_sr_scientist.render_comparison"),
                  patch("scripts.run_sr_scientist._run", side_effect=fake_run) as trainer,
                  patch.object(sys, "argv", command)):
                main()
                self.assertEqual(trainer.call_count, 5)
            state = json.loads((out / "sr_scientist_state.json").read_text())
            self.assertEqual(state["status"], "complete")
            self.assertIsNone(state["selected_id"])
            self.assertEqual(state["selection_cycles"][0]["promotion_source_ids"], [])
            self.assertTrue(all(not run["passes_baseline"] for run in state["runs"]))
            self.assertEqual(
                (out / "bicubic_val_per_image.csv").read_text(),
                "sample_id,psnr_db,ssim\none,28.0,0.6\n",
            )

    def test_rejected_non_resume_run_preserves_existing_bicubic_csv(self) -> None:
        class Pairs:
            _pairs = [(None, None, "train")]

        baseline_rows = [{"sample_id": "val", "psnr_db": 28.0, "ssim": 0.6}]
        baseline_stats = {"psnr_db": {"mean": 28.0}, "ssim": {"mean": 0.6}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "results"
            out.mkdir()
            (out / "sr_scientist_state.json").write_text("{}")
            csv_path = out / "bicubic_val_per_image.csv"
            original_csv = b"sample_id,psnr_db,ssim\r\nold,31.0,0.82\r\n"
            csv_path.write_bytes(original_csv)
            command = ["run_sr_scientist.py", "--splits-root", str(root),
                       "--out-dir", str(out), "--baseline-dir", str(root)]

            with (patch("scripts.run_sr_scientist.SRPairDataset", return_value=Pairs()),
                  patch("scripts.run_sr_scientist.DataLoader", return_value=object()),
                  patch("scripts.run_sr_scientist._evaluate",
                        return_value=(baseline_rows, baseline_stats)),
                  patch("scripts.run_sr_scientist.load_baseline",
                        return_value=({"psnr_db": 30.0, "ssim": 0.8},
                                      {"name": "Iterative Auto Encoder"})),
                  patch.object(sys, "argv", command),
                  self.assertRaises(SystemExit) as raised):
                main()

            self.assertEqual(raised.exception.code, 2)
            self.assertEqual(csv_path.read_bytes(), original_csv)

    def test_fresh_start_rejects_trial_artifacts_before_loading_data(self) -> None:
        for complete in (False, True):
            with self.subTest(complete_trial=complete), TemporaryDirectory() as directory:
                root = Path(directory)
                out = root / "results"
                trial = out / "round_01_screen_01"
                trial.mkdir(parents=True)
                # The preflight must not parse old records to decide whether the
                # directory is safe, even if an interrupted export is incomplete.
                (trial / "run.json").write_text("{}")
                if complete:
                    (trial / "model.pt").write_bytes(b"old weights")
                    (trial / "val_per_image.csv").write_text("sample_id,psnr_db,ssim\none,99,1\n")
                (out / "bicubic_val_per_image.csv").write_bytes(b"old bicubic scores\n")
                before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
                command = ["run_sr_scientist.py", "--splits-root", str(root),
                           "--out-dir", str(out), "--baseline-dir", str(root)]
                stderr = io.StringIO()
                with (patch("scripts.run_sr_scientist.SRPairDataset",
                            side_effect=AssertionError("must reject before loading data")) as dataset,
                      patch("scripts.run_sr_scientist._evaluate") as evaluate,
                      patch("scripts.run_sr_scientist._run") as train,
                      patch.object(sys, "argv", command), redirect_stderr(stderr),
                      self.assertRaises(SystemExit) as raised):
                    main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(str(trial / "run.json"), stderr.getvalue())
                self.assertIn("clean output directory", stderr.getvalue())
                dataset.assert_not_called()
                evaluate.assert_not_called()
                train.assert_not_called()
                self.assertFalse((out / "sr_scientist_state.json").exists())
                after = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
                self.assertEqual(after, before)

    def test_resume_recovers_completed_trial_not_yet_recorded_in_state(self) -> None:
        class Pairs:
            _pairs = [(None, None, "one")]

        interrupted = False

        def fake_run(spec, **kwargs):
            nonlocal interrupted
            folder = kwargs["output"] / kwargs["run_id"]
            folder.mkdir(parents=True)
            checkpoint = folder / "model.pt"
            per_image = folder / "val_per_image.csv"
            checkpoint.write_bytes(b"weights")
            per_image.write_text("sample_id,psnr_db,ssim\none,29,0.7\n")
            result = {"id": kwargs["run_id"], "architecture": asdict(spec),
                      "stage": kwargs["stage"], "epochs_this_stage": kwargs["epochs"],
                      "learning_rate": kwargs["learning_rate"], "loss_id": kwargs["loss_id"],
                      "loss_l1_weight": kwargs["loss_l1_weight"], "augment": kwargs["augment"],
                      "resumed_from": None, "parameters": 100, "psnr_db": 29.0, "ssim": 0.7,
                      "checkpoint": str(checkpoint), "per_image_csv": str(per_image)}
            (folder / "run.json").write_text(json.dumps(result))
            if not interrupted:
                interrupted = True
                raise RuntimeError("interrupted after exporting the completed trial")
            return result

        baseline_rows = [{"sample_id": "one", "psnr_db": 28.0, "ssim": 0.6}]
        baseline_stats = {"psnr_db": {"mean": 28.0}, "ssim": {"mean": 0.6}}
        with TemporaryDirectory() as directory:
            out = Path(directory) / "results"
            out.mkdir()  # An existing empty directory is valid for a fresh campaign.
            command = ["run_sr_scientist.py", "--splits-root", directory,
                       "--out-dir", str(out), "--baseline-dir", directory,
                       "--proposal-rounds", "1", "--device", "cpu"]
            with (patch("scripts.run_sr_scientist.SRPairDataset", return_value=Pairs()),
                  patch("scripts.run_sr_scientist.DataLoader", return_value=object()),
                  patch("scripts.run_sr_scientist._evaluate",
                        return_value=(baseline_rows, baseline_stats)),
                  patch("scripts.run_sr_scientist.load_baseline",
                        return_value=({"psnr_db": 30.0, "ssim": 0.8},
                                      {"name": "Iterative Auto Encoder"})),
                  patch("scripts.run_sr_scientist.render_comparison"),
                  patch("scripts.run_sr_scientist._run", side_effect=fake_run) as trainer):
                with (patch.object(sys, "argv", command),
                      self.assertRaisesRegex(RuntimeError, "interrupted after exporting")):
                    main()
                trial_id = "round_01_screen_01"
                state_path = out / "sr_scientist_state.json"
                state = json.loads(state_path.read_text())
                self.assertEqual(state["runs"], [])
                self.assertEqual(state["active_round"]["screened_ids"], [])
                trial = out / trial_id
                artifacts = {p.name: p.read_bytes() for p in trial.iterdir()}
                self.assertEqual(set(artifacts), {"run.json", "model.pt", "val_per_image.csv"})
                with patch.object(sys, "argv", command + ["--resume"]):
                    main()
                state = json.loads(state_path.read_text())
                self.assertEqual(state["status"], "complete")
                self.assertEqual(len(state["runs"]), PROPOSALS_PER_ROUND)
                recovered = [run for run in state["runs"] if run["id"] == trial_id]
                self.assertEqual(len(recovered), 1)
                self.assertEqual(recovered[0]["psnr_db"], 29.0)
                self.assertEqual(recovered[0]["ssim"], 0.7)
                trained_ids = [call.kwargs["run_id"] for call in trainer.call_args_list]
                self.assertEqual(trained_ids.count(trial_id), 1)
                self.assertEqual(trainer.call_count, PROPOSALS_PER_ROUND)
                self.assertEqual({p.name: p.read_bytes() for p in trial.iterdir()}, artifacts)

    def test_resume_rejects_recovered_trial_with_different_id(self) -> None:
        class Pairs:
            _pairs = [(None, None, "one")]

        interrupted = False

        def fake_run(spec, **kwargs):
            nonlocal interrupted
            folder = kwargs["output"] / kwargs["run_id"]
            folder.mkdir(parents=True)
            checkpoint = folder / "model.pt"
            per_image = folder / "val_per_image.csv"
            checkpoint.write_bytes(b"weights")
            per_image.write_text("sample_id,psnr_db,ssim\none,29,0.7\n")
            result = {"id": kwargs["run_id"], "architecture": asdict(spec),
                      "stage": kwargs["stage"], "epochs_this_stage": kwargs["epochs"],
                      "learning_rate": kwargs["learning_rate"], "loss_id": kwargs["loss_id"],
                      "loss_l1_weight": kwargs["loss_l1_weight"], "augment": kwargs["augment"],
                      "resumed_from": None, "parameters": 100, "psnr_db": 29.0, "ssim": 0.7,
                      "checkpoint": str(checkpoint), "per_image_csv": str(per_image)}
            (folder / "run.json").write_text(json.dumps(result))
            if not interrupted:
                interrupted = True
                raise RuntimeError("interrupted after exporting the completed trial")
            return result

        baseline_rows = [{"sample_id": "one", "psnr_db": 28.0, "ssim": 0.6}]
        baseline_stats = {"psnr_db": {"mean": 28.0}, "ssim": {"mean": 0.6}}
        with TemporaryDirectory() as directory:
            out = Path(directory) / "results"
            out.mkdir()
            command = ["run_sr_scientist.py", "--splits-root", directory,
                       "--out-dir", str(out), "--baseline-dir", directory,
                       "--proposal-rounds", "1", "--device", "cpu"]
            with (patch("scripts.run_sr_scientist.SRPairDataset", return_value=Pairs()),
                  patch("scripts.run_sr_scientist.DataLoader", return_value=object()),
                  patch("scripts.run_sr_scientist._evaluate",
                        return_value=(baseline_rows, baseline_stats)),
                  patch("scripts.run_sr_scientist.load_baseline",
                        return_value=({"psnr_db": 30.0, "ssim": 0.8},
                                      {"name": "Iterative Auto Encoder"})),
                  patch("scripts.run_sr_scientist.render_comparison"),
                  patch("scripts.run_sr_scientist._run", side_effect=fake_run) as trainer):
                with (patch.object(sys, "argv", command),
                      self.assertRaisesRegex(RuntimeError, "interrupted after exporting")):
                    main()
                trial_id = "round_01_screen_01"
                trial_path = out / trial_id / "run.json"
                record = json.loads(trial_path.read_text())
                record["id"] = "round_01_screen_99"
                trial_path.write_text(json.dumps(record))
                with (patch.object(sys, "argv", command + ["--resume"]),
                      self.assertRaisesRegex(
                          ValueError,
                          "completed run round_01_screen_01 differs from resume plan")):
                    main()
                self.assertEqual(trainer.call_count, 1)
                state = json.loads((out / "sr_scientist_state.json").read_text())
                self.assertEqual(state["runs"], [])

    def test_non_finite_or_non_positive_learning_rate_exits_before_loading_data(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "results"
            for rate in ("nan", "inf", "-inf", "0", "-0.001"):
                with self.subTest(learning_rate=rate):
                    command = [
                        "run_sr_scientist.py",
                        "--splits-root",
                        str(root),
                        "--out-dir",
                        str(out),
                        "--baseline-dir",
                        str(root),
                        f"--learning-rate={rate}",
                    ]
                    stderr = io.StringIO()
                    with (
                        patch(
                            "scripts.run_sr_scientist.SRPairDataset",
                            side_effect=AssertionError("dataset should not be read"),
                        ),
                        patch.object(sys, "argv", command),
                        redirect_stderr(stderr),
                        self.assertRaises(SystemExit) as raised,
                    ):
                        main()
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn(
                        "--learning-rate must be a finite positive number",
                        stderr.getvalue(),
                    )

    def test_invalid_width_exits_before_loading_data(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "results"

            for width in (1, 7):
                with self.subTest(width=width):
                    command = [
                        "run_sr_scientist.py",
                        "--splits-root",
                        str(root),
                        "--out-dir",
                        str(out),
                        "--baseline-dir",
                        str(root),
                        f"--width={width}",
                    ]

                    stderr = io.StringIO()

                    with (
                        patch(
                            "scripts.run_sr_scientist.SRPairDataset",
                            side_effect=AssertionError("dataset should not be read"),
                        ),
                        patch.object(sys, "argv", command),
                        redirect_stderr(stderr),
                        self.assertRaises(SystemExit) as raised,
                    ):
                        main()

                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn(
                        "--width must be at least 8",
                        stderr.getvalue(),
                    )
                    self.assertFalse(out.exists())

    def test_rejected_resume_preserves_existing_bicubic_csv(self) -> None:
        class Pairs:
            _pairs = [(None, None, "train")]

        baseline_rows = [{"sample_id": "val", "psnr_db": 28.0, "ssim": 0.6}]
        baseline_stats = {"psnr_db": {"mean": 28.0}, "ssim": {"mean": 0.6}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "results"
            out.mkdir()
            (out / "sr_scientist_state.json").write_text(json.dumps({
                "state_version": 2,
                "config": {"proposals_per_round": PROPOSALS_PER_ROUND},
                "metric_policy": METRIC_POLICY,
                "baseline_pairs": 2,
            }))
            csv_path = out / "bicubic_val_per_image.csv"
            original_csv = b"sample_id,psnr_db,ssim\r\nold-1,31.0,0.82\r\nold-2,32.0,0.83\r\n"
            csv_path.write_bytes(original_csv)
            command = ["run_sr_scientist.py", "--splits-root", str(root),
                       "--out-dir", str(out), "--baseline-dir", str(root),
                       "--resume", "--max-val-pairs", "1"]

            with (patch("scripts.run_sr_scientist.SRPairDataset", return_value=Pairs()),
                  patch("scripts.run_sr_scientist.DataLoader", return_value=object()),
                  patch("scripts.run_sr_scientist._evaluate",
                        return_value=(baseline_rows, baseline_stats)),
                  patch("scripts.run_sr_scientist.load_baseline",
                        return_value=({"psnr_db": 30.0, "ssim": 0.8},
                                      {"name": "Iterative Auto Encoder"})),
                  patch.object(sys, "argv", command),
                  self.assertRaisesRegex(ValueError, "different validation policy or pair count")):
                main()

            self.assertEqual(csv_path.read_bytes(), original_csv)

    def test_resume_state_rewrites_checkpoint_paths_and_legacy_srcnn_name(self) -> None:
        from scripts.run_sr_scientist import _RESUME_CONFIG_KEYS

        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / "old"
            new = root / "new"
            new.mkdir()
            (new / "trial").mkdir()
            (new / "trial" / "model.pt").write_bytes(b"checkpoint")
            (new / "trial" / "val_per_image.csv").write_text("sample_id\n")
            settings = {key: 1 for key in _RESUME_CONFIG_KEYS}
            settings["families"] = ["srcnn"]
            args = SimpleNamespace(**settings, out_dir=new, proposal_rounds=10)
            state = {"state_version": 2, "metric_policy": METRIC_POLICY,
                "baseline_pairs": 1, "baseline_name": "Iterative Auto Encoder",
                "baseline": {"psnr_db": 30.0, "ssim": 0.8},
                "training_sample_ids": ["one"], "validation_sample_ids": ["val-one"],
                "config": {**settings, "families": ["scnn"], "proposal_rounds": 10,
                                                     "proposals_per_round": 5},
                "active_round": {"specs": [{"family": "scnn"}]},
                "selection_cycles": [],
                "runs": [{"id": "trial", "architecture": {"family": "scnn"},
                          "checkpoint": str(old / "trial" / "model.pt"),
                          "per_image_csv": str(old / "trial" / "val_per_image.csv")}]}
            path = new / "sr_scientist_state.json"
            _write_state(path, state)
            restored = _restore_state(path, args, state["baseline"], 1,
                                      "Iterative Auto Encoder", ["one"], ["val-one"])
            self.assertEqual(restored["runs"][0]["checkpoint"],
                             str(new / "trial" / "model.pt"))
            self.assertEqual(restored["config"]["families"], ["srcnn"])
            self.assertEqual(restored["runs"][0]["architecture"]["family"], "srcnn")
            self.assertEqual(restored["active_round"]["specs"][0]["family"], "srcnn")
            self.assertEqual(SRArchitecture("scnn").family, "srcnn")
            with self.assertRaisesRegex(ValueError, "training sample IDs"):
                _restore_state(path, args, state["baseline"], 1,
                               "Iterative Auto Encoder", ["different"], ["val-one"])

    def test_restore_state_rejects_run_ids_that_are_not_single_components(self) -> None:
        from scripts.run_sr_scientist import _RESUME_CONFIG_KEYS

        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "new"
            out.mkdir()
            (out / "trial").mkdir()
            (out / "trial" / "model.pt").write_bytes(b"checkpoint")
            (out / "trial" / "val_per_image.csv").write_text("sample_id\n")
            settings = {key: 1 for key in _RESUME_CONFIG_KEYS}
            settings["families"] = ["srcnn"]
            args = SimpleNamespace(**settings, out_dir=out, proposal_rounds=10)
            baseline = {"psnr_db": 30.0, "ssim": 0.8}

            def state_for(run: dict) -> Path:
                state = {"state_version": 2, "metric_policy": METRIC_POLICY,
                         "baseline_pairs": 1, "baseline_name": "Iterative Auto Encoder",
                         "baseline": baseline,
                         "training_sample_ids": ["one"], "validation_sample_ids": ["val-one"],
                         "config": {**settings, "families": ["scnn"], "proposal_rounds": 10,
                                    "proposals_per_round": 5},
                         "selection_cycles": [], "runs": [run]}
                path = out / "sr_scientist_state.json"
                _write_state(path, state)
                return path

            def restore(path: Path) -> dict:
                return _restore_state(path, args, baseline, 1,
                                      "Iterative Auto Encoder", ["one"], ["val-one"])

            valid = {"id": "trial", "resumed_from": None}
            restored = restore(state_for(valid))
            self.assertEqual(restored["runs"][0]["id"], "trial")

            for bad_id in ("../evil", "a/b", "..\\evil", "/absolute/evil", "", ".", "..",
                           ".. ", ".. .", "...", ". ", "evil.", "evil "):
                with self.subTest(run_id=bad_id):
                    with self.assertRaises(ValueError) as raised:
                        restore(state_for({**valid, "id": bad_id}))
                    self.assertIn(repr(bad_id), str(raised.exception))

            with self.subTest(resumed_from="../evil"):
                with self.assertRaises(ValueError) as raised:
                    restore(state_for({**valid, "resumed_from": "../evil"}))
                self.assertIn(repr("../evil"), str(raised.exception))

    def test_one_round_then_resume_uses_previous_winner_without_retraining(self) -> None:
        class Pairs:
            def __init__(self) -> None:
                self._pairs = [(None, None, "one")]

        interrupted = {"once": True}

        def fake_run(spec, **kwargs):
            run_id = kwargs["run_id"]
            if run_id == "round_02_screen_04" and interrupted["once"]:
                interrupted["once"] = False
                raise RuntimeError("simulated session interruption")
            folder = kwargs["output"] / run_id
            folder.mkdir(parents=True)
            checkpoint = folder / "model.pt"
            per_image = folder / "val_per_image.csv"
            checkpoint.write_bytes(b"weights")
            per_image.write_text("sample_id,psnr_db,ssim\none,31,0.81\n")
            score = 31 + (int(run_id.split("_")[1]) / 10)
            result = {"id": run_id, "architecture": asdict(spec),
                      "stage": kwargs["stage"], "parameters": 100,
                      "psnr_db": score, "ssim": 0.81 + score / 1000,
                      "epochs": kwargs["epochs"],
                      "epochs_this_stage": kwargs["epochs"],
                      "learning_rate": kwargs["learning_rate"],
                      "loss_l1_weight": kwargs["loss_l1_weight"],
                      "augment": kwargs["augment"],
                      "resumed_from": (kwargs["resume_from"]["id"]
                                       if kwargs.get("resume_from") else None),
                      "checkpoint": str(checkpoint), "per_image_csv": str(per_image),
                      "train_seconds": 0.01, "steps_this_stage": 1,
                      "train_loss": [0.01],
                      "validation": {"psnr_db": {"mean": score, "std": 0.0},
                                     "ssim": {"mean": 0.81 + score / 1000,
                                              "std": 0.0}}}
            (folder / "run.json").write_text(json.dumps(result))
            return result

        baseline_rows = [{"sample_id": "one", "psnr_db": 29.0, "ssim": 0.7}]
        baseline_stats = {"psnr_db": {"mean": 29.0}, "ssim": {"mean": 0.7}}
        with TemporaryDirectory() as directory:
            out = Path(directory) / "results"
            command = ["run_sr_scientist.py", "--splits-root", directory,
                       "--out-dir", str(out), "--baseline-dir", directory, "--proposal-rounds", "2",
                       "--rounds-this-run", "1", "--max-tuning-runs", "1"]
            with (patch("scripts.run_sr_scientist.SRPairDataset", return_value=Pairs()),
                  patch("scripts.run_sr_scientist.DataLoader", return_value=object()),
                  patch("scripts.run_sr_scientist._evaluate",
                        return_value=(baseline_rows, baseline_stats)),
                  patch("scripts.run_sr_scientist.load_baseline",
                        return_value=({"psnr_db": 30.0, "ssim": 0.8},
                                      {"name": "Iterative Auto Encoder"})),
                  patch("scripts.run_sr_scientist.render_comparison"),
                  patch("scripts.run_sr_scientist._run", side_effect=fake_run) as trainer):
                with patch.object(sys, "argv", command):
                    main()
                first_state = json.loads((out / "sr_scientist_state.json").read_text())
                self.assertEqual(first_state["rounds_completed"], 1)
                self.assertEqual(first_state["status"], "ready_to_resume")
                expected_bicubic_csv = "sample_id,psnr_db,ssim\none,29.0,0.7\n"
                self.assertEqual((out / "bicubic_val_per_image.csv").read_text(),
                                 expected_bicubic_csv)
                self.assertEqual(trainer.call_count, 14)
                with (patch.object(sys, "argv", command + ["--resume"]),
                      self.assertRaisesRegex(RuntimeError, "session interruption")):
                    main()
                interrupted_state = json.loads((out / "sr_scientist_state.json").read_text())
                self.assertEqual(interrupted_state["rounds_completed"], 1)
                self.assertEqual(len(interrupted_state["active_round"]["screened_ids"]), 3)
                self.assertIn("Planner reason:", render(interrupted_state))
                with patch.object(sys, "argv", command + ["--resume"]):
                    main()
                second_state = json.loads((out / "sr_scientist_state.json").read_text())
                self.assertEqual(second_state["rounds_completed"], 2)
                self.assertEqual(second_state["status"], "complete")
                self.assertEqual((out / "bicubic_val_per_image.csv").read_text(),
                                 expected_bicubic_csv)
                self.assertEqual(trainer.call_count, 29)
                self.assertEqual(second_state["proposal_rounds"][1]["winner_before_id"],
                                 first_state["selection_cycles"][0]["selected_id"])
                report = render(second_state)
                self.assertIn("How evidence was collected", report)
                self.assertIn("Screening judge compared all 5 models", report)
                self.assertIn("Final comparison across round winners", report)

    def test_run_continues_checkpoint_and_counts_additional_steps(self) -> None:
        import numpy as np
        from dlens.data.sr_dataset import SRPairDataset
        from dlens.schemas._super_resolution import SRDatasetRef

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                (root / split / "LR").mkdir(parents=True)
                (root / split / "HR").mkdir(parents=True)
                for idx in range(4):
                    lr = np.random.default_rng(idx).random((1, 15, 15)).astype(np.float32)
                    hr = np.repeat(np.repeat(lr, 2, axis=-2), 2, axis=-1)
                    np.save(root / split / "LR" / f"sample_{idx}.npy", lr)
                    np.save(root / split / "HR" / f"sample_{idx}.npy", hr)

            train_set = SRPairDataset(SRDatasetRef(
                root=str(root / "train"), lr_shape=(15, 15), hr_shape=(30, 30),
                scale_factor=2, channels=1, num_samples=4,
            ))
            val_loader = DataLoader(SRPairDataset(SRDatasetRef(
                root=str(root / "val"), lr_shape=(15, 15), hr_shape=(30, 30),
                scale_factor=2, channels=1, num_samples=4,
            ), augment=False), batch_size=2, shuffle=False)

            for family, loss_id, augment in (
                ("cnn", "l1_edge", False),
                ("cnn", "l1_edge", True),
                ("sr3", "noise_mse", True),
            ):
                with self.subTest(family=family, loss_id=loss_id, augment=augment):
                    out_dir = root / f"runs_{family}_{int(augment)}"
                    kwargs = {
                        "train_set": train_set, "val_loader": val_loader,
                        "device": torch.device("cpu"), "output": out_dir, "epochs": 1,
                        "batch_size": 2, "learning_rate": 3e-4, "loss_l1_weight": 1.0,
                        "loss_id": loss_id, "augment": augment,
                        "max_train_batches": 2, "max_val_pairs": 4, "seed": 42,
                    }
                    spec = SRArchitecture(family, width=8, depth=1, image_size=15)
                    first = _run(spec, run_id="screen", **kwargs)
                    second = _run(spec, run_id="continue", stage="promotion",
                                  resume_from=first, **kwargs)
                    uninterrupted = _run(spec, run_id="two_epochs", **{**kwargs, "epochs": 2})
                    self.assertEqual(second["resumed_from"], "screen")
                    self.assertEqual(second["epochs"], 2)
                    self.assertEqual(second["optimizer_steps"], 4)
                    self.assertEqual(second["steps_this_stage"], 2)
                    checkpoint = torch.load(second["checkpoint"], weights_only=True)
                    self.assertEqual(checkpoint["epochs"], 2)
                    self.assertEqual(checkpoint["loss_config"]["loss_id"], loss_id)
                    self.assertIn("optimizer", checkpoint)
                    self.assertEqual(
                        len(checkpoint["optimizer"]["state"]),
                        len(torch.load(first["checkpoint"], weights_only=True)["optimizer"]["state"]),
                    )
                    direct = torch.load(uninterrupted["checkpoint"], weights_only=True)
                    for name, tensor in checkpoint["model"].items():
                        self.assertTrue(torch.equal(tensor, direct["model"][name]), name)

    def test_checkpoint_extra_does_not_move_discriminator(self) -> None:
        spec = SRArchitecture("realesrgan", width=8, depth=1, image_size=15)
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            with self.subTest(device=device.type):
                torch.manual_seed(42)
                trainer = SRTrainer(build_sr_model(spec).to(device), spec, 3e-4, device)
                disc = trainer.discriminator
                before = next(disc.parameters()).device

                def fail():
                    raise AssertionError("discriminator.cpu() moves the live model")
                disc.cpu = fail  # the old code path; state must be copied per-tensor
                extra = trainer.checkpoint_extra()["discriminator"]

                self.assertEqual(next(disc.parameters()).device, before)
                for key, value in disc.state_dict().items():
                    self.assertEqual(extra[key].device.type, "cpu")
                    self.assertTrue(torch.equal(extra[key], value.cpu()))

                expected = {key: tensor.clone() for key, tensor in extra.items()}
                lr = torch.rand(1, 1, 15, 15, device=device)
                hr = torch.rand(1, 1, 30, 30, device=device)
                trainer.step(lr, hr, 1.0)

                self.assertEqual(next(disc.parameters()).device, before)
                self.assertTrue(
                    any(not torch.equal(expected[key], value.cpu())
                        for key, value in disc.state_dict().items())
                )
                for key, tensor in extra.items():
                    self.assertEqual(tensor.device.type, "cpu")
                    self.assertTrue(torch.equal(tensor, expected[key]))

    def test_epoch_loss_weights_short_last_batch(self) -> None:
        import numpy as np
        from dlens.data.sr_dataset import SRPairDataset
        from dlens.schemas._super_resolution import SRDatasetRef

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                (root / split / "LR").mkdir(parents=True)
                (root / split / "HR").mkdir(parents=True)
                for idx in range(5):
                    lr = np.random.default_rng(idx).random((1, 15, 15)).astype(np.float32)
                    hr = np.repeat(np.repeat(lr, 2, axis=-2), 2, axis=-1)
                    np.save(root / split / "LR" / f"sample_{idx}.npy", lr)
                    np.save(root / split / "HR" / f"sample_{idx}.npy", hr)
            ref = {"lr_shape": (15, 15), "hr_shape": (30, 30), "scale_factor": 2,
                   "channels": 1, "num_samples": 5}
            train_set = SRPairDataset(SRDatasetRef(root=str(root / "train"), **ref))
            val_loader = DataLoader(SRPairDataset(SRDatasetRef(root=str(root / "val"), **ref),
                                                  augment=False), batch_size=2)

            # 5 samples, batch_size 2: batches of 2, 2 and 1. The lone sample is hard.
            def step(lr, hr, weight):
                return 4.0 if lr.shape[0] == 1 else 1.0

            with patch.object(SRTrainer, "step", side_effect=step):
                result = _run(
                    SRArchitecture("cnn", width=8, depth=1, image_size=15),
                    train_set=train_set, val_loader=val_loader,
                    device=torch.device("cpu"), output=root / "runs", epochs=1,
                    batch_size=2, learning_rate=3e-4, loss_l1_weight=1.0, augment=False,
                    max_train_batches=None, max_val_pairs=5, seed=42, run_id="short_last")

        # (1*2 + 1*2 + 4*1) / 5 samples, not (1 + 1 + 4) / 3 batches
        self.assertAlmostEqual(result["train_loss"][0], 1.6)


if __name__ == "__main__":
    unittest.main()
