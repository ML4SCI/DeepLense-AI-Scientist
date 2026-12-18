"""Numerical checks for super-resolution image metrics."""

from __future__ import annotations

import math
import unittest

import torch

from dlens.sr_metrics import (
    evaluate_batches,
    psnr_per_image,
    score_images,
    ssim_per_image,
    summarize_scores,
)


class SRMetricsTests(unittest.TestCase):
    def test_score_images_rejects_mismatched_sample_ids(self) -> None:
        images = torch.zeros((2, 1, 16, 16))
        for ids in (["a"], ["a", "b", "c"]):
            message = f"{len(ids)} sample IDs for 2 images"
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, message):
                score_images(images, images, ids)

    def test_score_images_preserves_sample_order(self) -> None:
        images = torch.zeros((2, 1, 16, 16))
        rows = score_images(images, images, ["b", "a"])
        self.assertEqual([row["sample_id"] for row in rows], ["b", "a"])

    def test_psnr_known_errors(self) -> None:
        target = torch.zeros((2, 1, 16, 16))
        prediction = torch.stack((torch.ones((1, 16, 16)),
                                  torch.full((1, 16, 16), 0.5)))
        scores = psnr_per_image(prediction, target)
        self.assertAlmostEqual(float(scores[0]), 0.0, places=6)
        self.assertAlmostEqual(float(scores[1]), 20 * math.log10(2), places=6)

    def test_psnr_extreme_data_range_stays_finite(self) -> None:
        target = torch.zeros((1, 1, 16, 16))
        prediction = torch.ones_like(target)
        # MSE is 1, so PSNR is 20 * log10(data_range): 4000 dB and -4000 dB.
        for data_range, expected in ((1e200, 4000.0), (1e-200, -4000.0)):
            score = psnr_per_image(prediction, target, data_range=data_range)
            self.assertAlmostEqual(float(score[0]), expected, places=6)
        self.assertTrue(torch.isinf(psnr_per_image(target, target, data_range=1e200)).all())

    def test_identical_images(self) -> None:
        image = torch.rand((2, 1, 16, 16), generator=torch.Generator().manual_seed(7))
        self.assertTrue(torch.isinf(psnr_per_image(image, image)).all())
        torch.testing.assert_close(ssim_per_image(image, image), torch.ones(2), atol=1e-5, rtol=0)

    def test_exact_matches_have_finite_validation_scores(self) -> None:
        lr = torch.zeros(2, 1, 8, 8)
        hr = torch.zeros(2, 1, 16, 16)
        batches = evaluate_batches([(lr, hr, ["first", "second"])], torch.device("cpu"),
                                   max_pairs=1, include_mse=True)
        [(_, _, _, rows)] = batches
        self.assertEqual(rows, [{"sample_id": "first", "psnr_db": 150.0, "ssim": 1.0, "mse": 0.0}])
        self.assertEqual(summarize_scores(rows)["psnr_db"], {"mean": 150.0, "std": 0.0})

    def test_ssim_decreases_when_structure_changes(self) -> None:
        image = torch.zeros((1, 1, 16, 16))
        image[:, :, 4:12, 4:12] = 1
        shifted = torch.roll(image, shifts=3, dims=-1)
        score = ssim_per_image(shifted, image)
        self.assertLess(float(score[0]), 1.0)

    def test_rejects_non_finite_or_non_positive_data_range(self) -> None:
        image = torch.zeros((1, 1, 16, 16))
        prediction = image + 0.5

        invalid_values = (
            float("nan"),
            float("inf"),
            float("-inf"),
            0.0,
            -1.0,
        )
        metrics = (psnr_per_image, ssim_per_image)

        for metric in metrics:
            for data_range in invalid_values:
                with self.subTest(metric=metric.__name__, data_range=data_range):
                    with self.assertRaisesRegex(ValueError, "data_range"):
                        metric(prediction, image, data_range=data_range)

    def test_rejects_mismatch_and_small_images(self) -> None:
        image = torch.zeros((1, 1, 16, 16))
        with self.assertRaisesRegex(ValueError, "same NCHW shape"):
            psnr_per_image(image, image[:, :, :8, :8])
        with self.assertRaisesRegex(ValueError, "at least as large"):
            ssim_per_image(image[:, :, :8, :8], image[:, :, :8, :8])

    def test_ssim_rejects_non_finite_or_non_positive_sigma(self) -> None:
        image = torch.zeros((1, 1, 16, 16), dtype=torch.float32)
        for sigma in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
            with self.subTest(sigma=sigma), self.assertRaisesRegex(ValueError, "sigma"):
                ssim_per_image(image, image, sigma=sigma)

    def test_ssim_rejects_non_finite_gaussian_window(self) -> None:
        image = torch.zeros((1, 1, 16, 16), dtype=torch.float32)
        # This sigma is finite and positive, but the float32 denominator rounds
        # to zero, so the Gaussian's central weight evaluates 0 / 0.
        with self.assertRaisesRegex(ValueError, "Gaussian window"):
            ssim_per_image(image, image, sigma=1e-23)

    def test_ssim_accepts_valid_sigma(self) -> None:
        image = torch.rand((2, 1, 16, 16), generator=torch.Generator().manual_seed(7))
        for sigma in (0.5, 1.5, 2.0):
            with self.subTest(sigma=sigma):
                torch.testing.assert_close(
                    ssim_per_image(image, image, sigma=sigma), torch.ones(2),
                    atol=1e-5, rtol=0,
                )

    def test_ssim_promotes_input_dtypes(self) -> None:
        # Integer inputs should be promoted to float64.
        target = torch.zeros((1, 1, 16, 16), dtype=torch.int64)
        prediction = torch.ones_like(target)

        score = ssim_per_image(prediction, target)
        self.assertEqual(score.dtype, torch.float64)

        # Boolean inputs should be promoted to float64.
        target_bool = torch.zeros((1, 1, 16, 16), dtype=torch.bool)
        prediction_bool = torch.ones_like(target_bool)

        score = ssim_per_image(prediction_bool, target_bool)
        self.assertEqual(score.dtype, torch.float64)

        # Mixed floating inputs should use the promoted dtype.
        target32 = torch.zeros((1, 1, 16, 16), dtype=torch.float32)
        prediction64 = torch.ones((1, 1, 16, 16), dtype=torch.float64)

        score = ssim_per_image(prediction64, target32)
        self.assertEqual(score.dtype, torch.float64)

        # Float32 inputs should remain float32.
        image = torch.rand((1, 1, 16, 16), dtype=torch.float32)
        score = ssim_per_image(image, image)
        self.assertEqual(score.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
