"""Reject invalid classification images on both public backend paths."""

import numpy as np
import pytest

from dlens.schemas._downstream import DatasetRef
from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig
from dlens.tools._inference import CentroidInferBackend
from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend
from dlens.tools._training import CentroidTrainBackend


@pytest.mark.parametrize(
    ("backend", "pixel", "packed"),
    [
        ("centroid", np.nan, False),
        ("centroid", np.inf, False),
        ("torch", np.nan, False),
        ("torch", np.inf, False),
        ("torch", 1e40, True),
    ],
)
@pytest.mark.parametrize("stage", ["train", "infer"])
def test_rejects_nonfinite_classification_pixels(tmp_path, backend, pixel, packed, stage):
    arch = ArchitectureSpec(
        name="tiny", family="cnn", input_shape=(16, 16), channels=1,
        num_classes=2, depths=[1, 1], widths=[8, 8],
    )
    config = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=4)
    output_root = tmp_path / "models"
    dataset = DatasetRef(root=str(tmp_path), class_names=["cdm", "axion"], image_shape=(16, 16))
    np.save(tmp_path / "cdm_0.npy", np.zeros((16, 16)))
    bad_file = tmp_path / "axion_0.npy"
    image = np.ones((16, 16))
    np.save(bad_file, image)

    if backend == "torch":
        pytest.importorskip("torch")
        trainer = TorchTrainBackend(output_root=str(output_root), device="cpu")
        infer = TorchInferBackend(device="cpu")
    else:
        trainer = CentroidTrainBackend(output_root=str(output_root))
        infer = CentroidInferBackend()

    if stage == "infer":
        trained = trainer.train(dataset, arch, config)

    image[0, 0] = pixel
    if packed:
        payload = np.empty(2, dtype=object)
        payload[:] = [image, 1e-23]
        np.save(bad_file, payload)
    else:
        np.save(bad_file, image)

    with pytest.raises(ValueError, match=r"axion_0\.npy.*non-finite"):
        if stage == "train":
            trainer.train(dataset, arch, config)
        else:
            infer.infer(trained.weights_path, dataset)

    if stage == "train":
        assert not output_root.exists()
