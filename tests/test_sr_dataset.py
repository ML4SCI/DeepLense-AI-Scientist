"""Checks for paired super-resolution data loading."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from pydantic import ValidationError
from torch.utils.data import DataLoader

from dlens.data.sr_dataset import SRPairDataset
from dlens.schemas._super_resolution import SRDatasetRef
from dlens.sr_models import SRArchitecture, build_sr_model


class SRDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "LR").mkdir()
        (self.root / "HR").mkdir()
        self.ref = SRDatasetRef(
            root=str(self.root), lr_shape=(2, 2), hr_shape=(4, 4),
            scale_factor=2, channels=1, num_samples=1,
        )

    def write_pair(self, lr: np.ndarray, name: str = "sample1") -> None:
        hr = np.repeat(np.repeat(lr, 2, axis=-2), 2, axis=-1)
        np.save(self.root / "LR" / f"{name}.npy", lr)
        np.save(self.root / "HR" / f"{name}.npy", hr)

    def test_loads_matching_pair_without_clipping(self) -> None:
        lr = np.array([[[-0.1, 0.2], [0.8, 1.1]]], dtype=np.float64)
        self.write_pair(lr)
        ds = SRPairDataset(self.ref)
        low, high, sample_id = ds[0]
        self.assertEqual(sample_id, "sample1")
        self.assertEqual((len(ds), low.shape, high.shape), (1, (1, 2, 2), (1, 4, 4)))
        self.assertEqual(low.dtype, torch.float32)
        self.assertAlmostEqual(float(low.min()), -0.1)
        self.assertAlmostEqual(float(low.max()), 1.1)
        np.testing.assert_allclose(high.numpy()[0, ::2, ::2], low.numpy()[0])

    def test_batches_pairs_and_ids(self) -> None:
        self.write_pair(np.ones((1, 2, 2)), "sample1")
        self.write_pair(np.zeros((1, 2, 2)), "sample2")
        ref = self.ref.model_copy(update={"num_samples": 2})
        low, high, ids = next(iter(DataLoader(SRPairDataset(ref), batch_size=2)))
        self.assertEqual(low.shape, (2, 1, 2, 2))
        self.assertEqual(high.shape, (2, 1, 4, 4))
        self.assertEqual(ids, ("sample1", "sample2"))

    def test_rejects_missing_partner(self) -> None:
        np.save(self.root / "LR" / "sample1.npy", np.zeros((1, 2, 2)))
        with self.assertRaisesRegex(ValueError, "missing HR"):
            SRPairDataset(self.ref)

    def test_split_path_accepts_different_pair_sizes(self) -> None:
        self.write_pair(np.ones((2, 3)), "a")
        self.write_pair(np.zeros((1, 4, 5)), "b")
        dataset = SRPairDataset(self.root)
        self.assertEqual(
            [(tuple(lr.shape), tuple(hr.shape), sample_id) for lr, hr, sample_id in dataset],
            [((1, 2, 3), (1, 4, 6), "a"), ((1, 4, 5), (1, 8, 10), "b")],
        )

    def test_split_path_rejects_non_x2_pairs_when_read(self) -> None:
        self.write_pair(np.zeros((2, 3)))
        np.save(self.root / "HR" / "sample1.npy", np.zeros((4, 5)))
        dataset = SRPairDataset(self.root)
        with self.assertRaisesRegex(ValueError, "expected shape"):
            dataset[0]

    def test_rejects_bad_shape_and_scale(self) -> None:
        self.write_pair(np.zeros((1, 2, 2)))
        np.save(self.root / "HR" / "sample1.npy", np.zeros((1, 5, 5)))
        with self.assertRaisesRegex(ValueError, "expected shape"):
            SRPairDataset(self.ref)
        with self.assertRaises(ValidationError):
            SRDatasetRef(
                root=str(self.root), lr_shape=(2, 2), hr_shape=(5, 5), scale_factor=2
            )

    def test_rejects_nonfinite_pixels_when_read(self) -> None:
        lr = np.zeros((1, 2, 2))
        lr[0, 0, 0] = np.nan
        self.write_pair(lr)
        ds = SRPairDataset(self.ref)
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            ds[0]

    def test_rejects_pixels_that_overflow_float32_when_read(self) -> None:
        for folder, shape in (("LR", (2, 2)), ("HR", (4, 4))):
            with self.subTest(folder=folder):
                self.write_pair(np.zeros((2, 2)))
                path = self.root / folder / "sample1.npy"
                image = np.zeros(shape, dtype=np.float64)
                image[0, 0] = 1e40
                np.save(path, image)

                ds = SRPairDataset(self.ref)
                with self.assertRaisesRegex(ValueError, "NaN or infinity") as error:
                    ds[0]
                self.assertIn(str(path), str(error.exception))

    def test_random_transform_keeps_pair_aligned(self) -> None:
        self.write_pair(np.array([[[1, 2], [3, 4]]], dtype=np.float32))
        ds = SRPairDataset(self.ref, augment=True)
        for _ in range(20):
            low, high, _ = ds[0]
            down = high.reshape(1, 2, 2, 2, 2).mean(dim=(2, 4))
            torch.testing.assert_close(low, down)

    def test_rejects_unsupported_scale_factor_and_channels(self) -> None:
        with self.assertRaisesRegex((ValueError, ValidationError), "scale_factor"):
            SRDatasetRef(
                root=str(self.root),
                lr_shape=(2, 2),
                hr_shape=(8, 8),
                scale_factor=4,
                channels=1,
            )
        with self.assertRaisesRegex((ValueError, ValidationError), "channels"):
            SRDatasetRef(
                root=str(self.root),
                lr_shape=(2, 2),
                hr_shape=(4, 4),
                scale_factor=2,
                channels=2,
            )

    def test_non_square_rotation_batches_without_shape_mismatch(self) -> None:
        for idx in range(8):
            self.write_pair(np.zeros((1, 2, 4), dtype=np.float32), f"ns_{idx}")
        ref = SRDatasetRef(
            root=str(self.root),
            lr_shape=(2, 4),
            hr_shape=(4, 8),
            scale_factor=2,
            channels=1,
            num_samples=8,
        )
        torch.manual_seed(1)
        ds = SRPairDataset(ref, augment=True)
        low, high, _ = next(iter(DataLoader(ds, batch_size=8)))
        self.assertEqual(low.shape, (8, 1, 2, 4))
        self.assertEqual(high.shape, (8, 1, 4, 8))

    def test_square_only_families_reject_non_square_input(self) -> None:
        non_square = torch.zeros((1, 1, 12, 9), dtype=torch.float32)
        for family in ("vit", "mlpmixer", "hybrid"):
            model = build_sr_model(
                SRArchitecture(family=family, width=16, depth=1, patch=4, image_size=16)
            ).eval()
            with self.subTest(family=family):
                with self.assertRaisesRegex(ValueError, "square"):
                    with torch.no_grad():
                        model(non_square)

    def test_supported_square_x2_single_channel_unchanged(self) -> None:
        for idx in range(4):
            self.write_pair(np.zeros((1, 16, 16), dtype=np.float32), f"sq_{idx}")
        ref = SRDatasetRef(
            root=str(self.root),
            lr_shape=(16, 16),
            hr_shape=(32, 32),
            scale_factor=2,
            channels=1,
            num_samples=4,
        )
        torch.manual_seed(1)
        ds = SRPairDataset(ref, augment=True)
        low, high, _ = next(iter(DataLoader(ds, batch_size=4)))
        self.assertEqual(low.shape, (4, 1, 16, 16))
        self.assertEqual(high.shape, (4, 1, 32, 32))

        model = build_sr_model(
            SRArchitecture(family="edsr", width=8, depth=1, image_size=16)
        ).eval()
        with torch.no_grad():
            out = model(torch.rand((1, 1, 16, 16), dtype=torch.float32))
        self.assertEqual(out.shape, (1, 1, 32, 32))


if __name__ == "__main__":
    unittest.main()
