"""Real torch backends on a tiny dataset (skipped if torch isn't installed)."""

from __future__ import annotations

from pathlib import Path

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlens.schemas._downstream import DatasetRef  # noqa: E402
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig  # noqa: E402
from dlens.tools._analysis import compute_analysis  # noqa: E402
from dlens.tools._inference import get_infer_backend  # noqa: E402
from dlens.tools._torch_backends import (  # noqa: E402
    TorchInferBackend,
    TorchTrainBackend,
    _device,
    _load_images,
    build_model,
    check_device,
)
from dlens.tools._training import get_train_backend  # noqa: E402
from unittest.mock import MagicMock, patch  # noqa: E402


def _tiny_dataset(
    tmp_path: Path, n_per: int = 8, shape=(16, 16), classes: tuple[str, ...] = ("a", "b")
) -> DatasetRef:
    rng = np.random.default_rng(0)
    for label, c in enumerate(classes):
        for i in range(n_per):
            base = np.full(shape, float(label) * 3.0)
            np.save(tmp_path / f"{c}_{i:04d}.npy", (base + rng.normal(0, 0.1, shape)).astype(np.float32))
    return DatasetRef(
        root=str(tmp_path), class_names=list(classes), image_shape=shape, num_samples=n_per * len(classes)
    )

def _noise_dataset(
    tmp_path: Path, n_per: int = 8, shape=(16, 16), classes: tuple[str, ...] = ("a", "b")
) -> DatasetRef:
    rng = np.random.default_rng(0)
    for label, c in enumerate(classes):
        for i in range(n_per):
            image = rng.normal(0, 1.0, shape)
            np.save(tmp_path / f"{c}_{i:04d}.npy", image.astype(np.float32))
    return DatasetRef(
        root=str(tmp_path), class_names=list(classes), image_shape=shape, num_samples=n_per * len(classes)
    )

def test_torch_train_and_infer_roundtrip(tmp_path: Path):
    ds = _tiny_dataset(tmp_path)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=2
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=2, batch_size=8, learning_rate=1e-3)

    tr = TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu").train(ds, arch, cfg)
    assert tr.backend == "torch" and tr.epochs_run == 2
    assert tr.provenance is not None
    assert tr.provenance.device == "cpu"
    assert tr.provenance.seed == 0
    assert tr.provenance.architecture == arch
    assert tr.provenance.training_config == cfg
    assert Path(tr.weights_path).exists()
    assert "train_accuracy" in tr.metrics
    checkpoint = torch.load(tr.weights_path, map_location="cpu", weights_only=False)
    assert checkpoint["provenance"]["device"] == "cpu"
    assert checkpoint["provenance"]["seed"] == 0
    assert checkpoint["provenance"]["architecture"] == arch.model_dump(mode="json")
    assert checkpoint["provenance"]["training_config"] == cfg.model_dump(mode="json")

    ir = TorchInferBackend(device="cpu").infer(tr.weights_path, ds)
    assert ir.backend == "torch"
    assert ir.num_samples == 16 and ir.num_classes == 2
    assert ir.accuracy is not None and 0.0 <= ir.accuracy <= 1.0
    assert len(ir.probabilities) == 16 and len(ir.probabilities[0]) == 2


def test_load_images_root_with_glob_metacharacters(tmp_path: Path):
    # Brackets in the dataset folder name must be matched literally.
    root = tmp_path / "runs[seed=0]"
    root.mkdir()
    ds = _tiny_dataset(root)
    x, y = _load_images(ds)
    assert x.shape == (16, 1, 16, 16)
    assert sorted(set(y.tolist())) == [0, 1]


def test_factories_expose_torch():
    assert get_train_backend("torch").name == "torch"
    assert get_infer_backend("torch").name == "torch"

def test_train_seed_is_configurable_and_reproducible(tmp_path: Path):
    # Multi-seed replication needs the training seed to be a real knob: the same
    # seed must reproduce bit-for-bit, different seeds must actually diverge.
    ds = _tiny_dataset(tmp_path, n_per=16)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=2
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=2, batch_size=8, learning_rate=1e-2)

    def _weights(seed: int, tag: str):
        be = TorchTrainBackend(output_root=str(tmp_path / tag), device="cpu", seed=seed)
        assert be.seed == seed
        tr = be.train(ds, arch, cfg)
        sd = torch.load(tr.weights_path, map_location="cpu", weights_only=True)
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        return torch.cat([v.flatten() for v in sd.values() if hasattr(v, "flatten")])

    a1, a2, b = _weights(0, "s0a"), _weights(0, "s0b"), _weights(1, "s1")
    assert torch.equal(a1, a2), "same seed must reproduce identical weights"
    assert not torch.equal(a1, b), "different seeds must produce different weights"


def test_train_default_seed_is_zero(tmp_path: Path):
    # Default must stay 0 so previously published single-seed runs reproduce.
    assert TorchTrainBackend(output_root=str(tmp_path)).seed == 0


@pytest.mark.parametrize("bad_seed", [-1, True, False, 2.7])
def test_train_rejects_invalid_seed_at_construction(bad_seed):
    with pytest.raises(ValueError, match="seed"):
        TorchTrainBackend(seed=bad_seed)


def test_train_normalizes_numpy_integer_seed_to_plain_int(tmp_path: Path):
    be = TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu", seed=np.int64(3))
    assert be.seed == 3
    assert type(be.seed) is int

    ds = _tiny_dataset(tmp_path, n_per=4)
    arch = ArchitectureSpec(
        name="cnn_seed",
        family=ArchFamily.CNN,
        input_shape=(16, 16),
        channels=1,
        num_classes=2,
        depths=[1, 1],
        widths=[8, 16],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=4, early_stop_patience=0)
    tr = be.train(ds, arch, cfg)
    assert tr.provenance is not None
    assert tr.provenance.seed == 3
    assert type(tr.provenance.seed) is int


def test_train_accepts_large_seed_without_upper_bound():
    be = TorchTrainBackend(seed=2**64, rng_isolation=True)
    assert be.seed == 2**64


def test_train_early_stopping_rejects_single_class(tmp_path: Path):
    np.save(
        tmp_path / "a_0000.npy",
        np.random.default_rng(0).random((16, 16)).astype(np.float32),
    )
    ds = DatasetRef(root=str(tmp_path), class_names=["a"], image_shape=(16, 16), num_samples=1)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=1
    )
    cfg = TrainingConfig(
        loss="cross_entropy",
        epochs=2,
        batch_size=1,
        learning_rate=1e-3,
        early_stop_patience=1,
    )
    with pytest.raises(ValueError, match=r"at least two classes; got 1"):
        TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(ds, arch, cfg)


def test_train_two_samples_without_early_stopping_succeeds(tmp_path: Path):
    ds = _tiny_dataset(tmp_path, n_per=1)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=2
    )
    cfg = TrainingConfig(
        loss="cross_entropy",
        epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        early_stop_patience=0,
    )
    tr = TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(ds, arch, cfg)
    assert tr.epochs_run == 1


def test_torch_infer_checks_class_order(tmp_path: Path):
    from dlens.tools._torch_backends import TorchInferBackend

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    for c, name in enumerate(["no_sub", "cdm", "axion"]):
        for i in range(6):
            img = rng.normal(size=(16, 16)) * 0.1
            img[c * 5 : c * 5 + 5, :] += 3.0
            np.save(data_dir / f"{name}_{i:04d}.npy", img)

    train_ref = DatasetRef(root=str(data_dir), class_names=["no_sub", "cdm", "axion"], image_shape=(16, 16))
    swapped = DatasetRef(root=str(data_dir), class_names=["cdm", "no_sub", "axion"], image_shape=(16, 16))
    arch = ArchitectureSpec(
        name="cnn_tiny", family=ArchFamily.CNN, input_shape=(16, 16),
        num_classes=3, depths=[1, 1], widths=[8, 8],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=2, batch_size=6, learning_rate=3e-3)
    trained = TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(train_ref, arch, cfg)

    infer = TorchInferBackend(device="cpu")
    res = infer.infer(trained.weights_path, train_ref)
    assert res.num_samples == 18

    with pytest.raises(ValueError, match="class_names"):
        infer.infer(trained.weights_path, swapped)


def test_train_resolves_none_num_classes_from_dataset(tmp_path: Path):
    ds = _tiny_dataset(tmp_path, n_per=4, classes=("no_sub", "cdm", "axion"))
    arch = ArchitectureSpec(name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16))
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=4, learning_rate=1e-3)

    tr = TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(ds, arch, cfg)
    assert tr.num_classes == 3
    ckpt = torch.load(tr.weights_path, map_location="cpu", weights_only=True)
    assert ckpt["architecture"]["num_classes"] == 3

    ir = TorchInferBackend(device="cpu").infer(tr.weights_path, ds)
    assert ir.num_classes == 3
    assert len(ir.probabilities[0]) == 3
    ar = compute_analysis(ir, ds.class_names)
    assert set(ar.per_class) == {"no_sub", "cdm", "axion"}


def test_train_rejects_mismatched_num_classes(tmp_path: Path):
    ds = _tiny_dataset(tmp_path, n_per=2)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), num_classes=4
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=4, learning_rate=1e-3)

    with pytest.raises(ValueError) as exc_info:
        TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(ds, arch, cfg)

    msg = str(exc_info.value)
    assert "4" in msg and "2" in msg and "num_classes" in msg
    assert not (tmp_path / "models").exists()


def test_train_rejects_non_single_channel_architecture(tmp_path: Path):
    ds = _tiny_dataset(tmp_path, n_per=2)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=3, num_classes=2
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=4, learning_rate=1e-3)

    with pytest.raises(ValueError) as exc_info:
        TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(ds, arch, cfg)

    msg = str(exc_info.value)
    assert "channels" in msg and "3" in msg
    assert not (tmp_path / "models").exists()


def test_train_accuracy_matches_saved_checkpoint_eval_mode(tmp_path: Path):
    # High dropout + augmentation diverges between training-mode step logits and
    # eval-mode checkpoint inference; train_accuracy must match the saved checkpoint.
    ds = _tiny_dataset(tmp_path, n_per=16)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=2
    )
    cfg = TrainingConfig(
        loss="cross_entropy",
        epochs=3,
        batch_size=8,
        learning_rate=1e-2,
        dropout=0.9,
        augment=True,
        early_stop_patience=0,
    )

    tr = TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu", seed=0).train(ds, arch, cfg)
    ir = TorchInferBackend(device="cpu").infer(tr.weights_path, ds)
    assert tr.metrics["train_accuracy"] == pytest.approx(round(ir.accuracy, 4))


def test_train_accuracy_reflects_restored_checkpoint_with_early_stopping(tmp_path: Path):
    from dlens.tools._torch_backends import _load_images, build_model

    ds = _tiny_dataset(tmp_path, n_per=20)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=2
    )
    cfg = TrainingConfig(
        loss="cross_entropy",
        epochs=4,
        batch_size=8,
        learning_rate=1e-2,
        dropout=0.8,
        augment=True,
        early_stop_patience=1,
    )

    tr = TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu", seed=0).train(ds, arch, cfg)

    ckpt = torch.load(tr.weights_path, map_location="cpu", weights_only=True)
    model = build_model(arch, dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    x, y = _load_images(ds)
    x = (x - ckpt["mean"]) / ckpt["std"]
    idx = np.random.default_rng(0).permutation(len(y))
    keep = idx[max(1, len(y) // 10) :]
    with torch.no_grad():
        preds = model(torch.from_numpy(x[keep])).argmax(1).numpy()
    expected_acc = round(float((preds == y[keep]).mean()), 4)
    assert tr.metrics["train_accuracy"] == pytest.approx(expected_acc)


def test_final_loss_reflects_restored_checkpoint_with_early_stopping(tmp_path: Path, capsys):
    import re

    ds = _noise_dataset(tmp_path, n_per=20)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=2
    )
    cfg = TrainingConfig(
        loss="cross_entropy", epochs=25, batch_size=8, learning_rate=5e-2, early_stop_patience=2
    )

    tr = TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu", seed=0).train(ds, arch, cfg)

    epochs = [
        (int(m[1]), float(m[2]), float(m[3]))
        for m in re.finditer(r"epoch (\d+)/\d+\s+loss=([\d.]+).*holdout=([\d.]+)", capsys.readouterr().out)
    ]
    # Same rule as the trainer: the first epoch whose holdout beats every earlier one by > 1e-4.
    best_epoch, best_loss, best_hold = 0, 0.0, -1.0
    for epoch, loss, hold in epochs:
        if hold > best_hold + 1e-4:
            best_epoch, best_loss, best_hold = epoch, loss, hold

    assert best_loss != pytest.approx(epochs[-1][1], abs=1e-4), "data too easy: restored and last losses match"
    assert tr.epochs_run == len(epochs)
    assert best_epoch < tr.epochs_run, "early stopping should restore an earlier epoch"
    assert tr.metrics["final_loss"] == pytest.approx(best_loss, abs=1e-4)
    assert tr.metrics["final_loss"] != pytest.approx(epochs[-1][1], abs=1e-4)
    assert tr.metrics["best_epoch"] == best_epoch


def test_final_loss_is_last_epoch_without_early_stopping(tmp_path: Path, capsys):
    import re

    ds = _tiny_dataset(tmp_path)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=2
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=3, batch_size=4, early_stop_patience=0)

    tr = TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu", seed=0).train(ds, arch, cfg)

    losses = [float(m[1]) for m in re.finditer(r"loss=([\d.]+)", capsys.readouterr().out)]
    assert tr.epochs_run == 3
    assert "best_epoch" not in tr.metrics
    assert tr.metrics["final_loss"] == pytest.approx(losses[-1], abs=1e-4)


@pytest.mark.parametrize("scale", [1.0, 1e20, float(np.finfo(np.float32).max)])
def test_torch_normalization_preserves_finite_inputs(tmp_path: Path, monkeypatch, scale):
    # Uneven class sizes also exercise overflow during centering at the float32 limit.
    for name, count, value in (("a", 3, scale), ("b", 1, -scale)):
        for i in range(count):
            np.save(tmp_path / f"{name}_{i}.npy", np.full((16, 16), value, dtype=np.float32))
    ds = DatasetRef(root=str(tmp_path), class_names=["a", "b"], image_shape=(16, 16))
    arch = ArchitectureSpec(
        name="tiny_cnn", family=ArchFamily.CNN, input_shape=(16, 16),
        num_classes=2, depths=[1, 1], widths=[8, 8],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=4, early_stop_patience=0)
    images, _ = _load_images(ds)
    reference = images if scale == 1.0 else images.astype(np.float64)
    mean, std = float(reference.mean()), float(reference.std())
    expected = ((reference - mean) / std).astype(np.float32)
    observed = []
    from_numpy = torch.from_numpy

    def capture_inputs(array):
        if array.ndim == 4:
            observed.append(array.copy())
        return from_numpy(array)

    monkeypatch.setattr(torch, "from_numpy", capture_inputs)
    trained = TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(
        ds, arch, cfg
    )
    checkpoint = torch.load(trained.weights_path, map_location="cpu", weights_only=True)
    assert (checkpoint["mean"], checkpoint["std"]) == (mean, std)
    training_inputs = observed[0]
    assert training_inputs.dtype == np.float32
    if scale == 1.0:
        np.testing.assert_array_equal(training_inputs, expected)
    else:
        np.testing.assert_allclose(training_inputs, expected, rtol=1e-6)

    observed.clear()
    result = TorchInferBackend(device="cpu").infer(trained.weights_path, ds)
    assert np.isfinite(result.probabilities).all()
    assert observed[0].dtype == np.float32
    np.testing.assert_array_equal(observed[0], training_inputs)


def _train_and_load_normalization_checkpoint(tmp_path: Path, images: np.ndarray) -> dict:
    image_shape = (8, 8)
    for class_name, image in zip(("a", "b"), images, strict=True):
        np.save(tmp_path / f"{class_name}_0.npy", image)
    ds = DatasetRef(root=str(tmp_path), class_names=["a", "b"], image_shape=image_shape)
    arch = ArchitectureSpec(
        name="tiny_cnn", family=ArchFamily.CNN, input_shape=image_shape,
        num_classes=2, depths=[1, 1], widths=[8, 8],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=2, early_stop_patience=0)
    trained = TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(
        ds, arch, cfg
    )
    return torch.load(trained.weights_path, map_location="cpu", weights_only=True)


def test_torch_normalization_recovers_float32_std_underflow(tmp_path: Path):
    images = np.linspace(-1e-23, 1e-23, 128, dtype=np.float32).reshape(2, 8, 8)
    assert images.std() == 0.0
    expected_std = float(images.std(dtype=np.float64))
    assert expected_std > 0.0

    checkpoint = _train_and_load_normalization_checkpoint(tmp_path, images)

    assert checkpoint["std"] == expected_std


def test_torch_normalization_uses_unit_std_for_constant_images(tmp_path: Path):
    images = np.full((2, 8, 8), 3.0, dtype=np.float32)

    checkpoint = _train_and_load_normalization_checkpoint(tmp_path, images)

    assert checkpoint["std"] == 1.0


def test_torch_normalization_preserves_normal_scale_float32_statistics(tmp_path: Path):
    images = np.linspace(0.1, 1.0, 128, dtype=np.float32).reshape(2, 8, 8)
    expected_mean, expected_std = float(images.mean()), float(images.std())

    checkpoint = _train_and_load_normalization_checkpoint(tmp_path, images)

    assert checkpoint["mean"] == expected_mean
    assert checkpoint["std"] == expected_std


def test_early_stop_normalization_excludes_holdout_and_preserves_no_holdout(tmp_path: Path):
    held = int(np.random.default_rng(0).permutation(10)[0])
    for i in range(10):
        name = "a" if i < 5 else "b"
        np.save(
            tmp_path / f"{name}_{i % 5:04d}.npy",
            np.full((16, 16), 1000.0 if i == held else 0.0, dtype=np.float32),
        )
    ds = DatasetRef(root=str(tmp_path), class_names=["a", "b"], image_shape=(16, 16))
    arch = ArchitectureSpec(
        name="tiny_cnn", family=ArchFamily.CNN, input_shape=(16, 16),
        num_classes=2, depths=[1, 1], widths=[8, 8],
    )

    for patience, expected in ((1, (0.0, 1.0)), (0, (100.0, 300.0))):
        cfg = TrainingConfig(
            loss="cross_entropy", epochs=1, batch_size=4,
            early_stop_patience=patience,
        )
        tr = TorchTrainBackend(
            output_root=str(tmp_path / f"models_{patience}"), device="cpu", seed=0,
        ).train(ds, arch, cfg)
        ckpt = torch.load(tr.weights_path, map_location="cpu", weights_only=True)
        assert (ckpt["mean"], ckpt["std"]) == pytest.approx(expected)


def test_early_stop_uses_seeded_holdout_and_training_statistics(tmp_path: Path, monkeypatch):
    for i in range(10):
        name = "a" if i < 5 else "b"
        np.save(tmp_path / f"{name}_{i % 5:04d}.npy",
                np.full((16, 16), float(i), dtype=np.float32))
    ds = DatasetRef(root=str(tmp_path), class_names=["a", "b"], image_shape=(16, 16))
    arch = ArchitectureSpec(
        name="tiny_cnn", family=ArchFamily.CNN, input_shape=(16, 16),
        num_classes=2, depths=[1, 1], widths=[8, 8],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=4,
                         early_stop_patience=1)
    observed_images, observed_labels = [], []
    original_from_numpy = torch.from_numpy

    def capture_holdout(array):
        # _eval_acc converts the one-image holdout and its label to tensors.
        if array.ndim == 4 and len(array) == 1:
            observed_images.append(array.copy())
        elif array.ndim == 1 and len(array) == 1:
            observed_labels.append(array.copy())
        return original_from_numpy(array)

    monkeypatch.setattr(torch, "from_numpy", capture_holdout)
    tr = TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu", seed=0).train(
        ds, arch, cfg
    )
    ckpt = torch.load(tr.weights_path, map_location="cpu", weights_only=True)

    held = int(np.random.default_rng(0).permutation(10)[0])
    retained = np.delete(np.arange(10, dtype=np.float32), held)
    expected_mean = float(retained.mean())
    expected_std = float(retained.std())
    assert ckpt["mean"] == pytest.approx(expected_mean)
    assert ckpt["std"] == pytest.approx(expected_std)
    assert len(observed_images) == len(observed_labels) == 1
    assert observed_labels[0].tolist() == [int(held >= 5)]
    np.testing.assert_allclose(
        observed_images[0], (held - expected_mean) / expected_std, rtol=1e-6
    )


def _write_marker(path: str) -> None:
    Path(path).write_text("executed", encoding="utf-8")


class _ForeignCheckpointPayload:
    """Pickle reduction: loading the object calls ``_write_marker``."""

    def __init__(self, path: str) -> None:
        self.path = path

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (_write_marker, (self.path,))


def test_foreign_checkpoint_payload_does_not_execute(tmp_path: Path):
    ref = _tiny_dataset(tmp_path)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=2
    )
    from dlens.tools._torch_backends import build_model

    model = build_model(arch, dropout=0.0)
    marker = tmp_path / "payload-marker"
    evil = tmp_path / "evil.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": arch.model_dump(mode="json"),
            "dropout": 0.0,
            "mean": 0.0,
            "std": 1.0,
            "class_names": ref.class_names,
            "payload": _ForeignCheckpointPayload(str(marker)),
        },
        evil,
    )

    caught: Exception | None = None
    try:
        TorchInferBackend(device="cpu").infer(str(evil), ref)
    except Exception as exc:
        caught = exc

    # The marker exists only if the reduced callable ran inside torch.load.
    assert not marker.exists(), caught
    # infer must reject the foreign object instead of returning scores.
    assert caught is not None


@pytest.mark.parametrize(
    "missing_classes",
    [
        ["c"],
        ["c", "d"],
    ],
)
def test_torch_train_rejects_missing_classes(
    tmp_path, missing_classes
):
    ds = _tiny_dataset(
        tmp_path,
        n_per=2,
        classes=("a", "b"),
    )

    ds = ds.model_copy(
        update={
            "class_names": ["a", "b"] + missing_classes
        }
    )

    arch = ArchitectureSpec(
        name="cnn_tiny",
        family=ArchFamily.CNN,
        input_shape=(16, 16),
        channels=1,
        num_classes=ds.num_classes,
        depths=[1, 1],
        widths=[8, 8],
    )

    cfg = TrainingConfig(
        loss="cross_entropy",
        epochs=1,
        batch_size=2,
        learning_rate=1e-3,
    )

    output_root = tmp_path / "models"

    backend = TorchTrainBackend(
        output_root=str(output_root),
        device="cpu",
    )

    with pytest.raises(RuntimeError) as exc_info:
        backend.train(ds, arch, cfg)

    assert str(missing_classes) in str(exc_info.value)
    assert not output_root.exists()



def test_train_rejects_missing_class_after_holdout(tmp_path: Path):
    # One sample per class: any holdout leaves a class with no training samples.
    rng = np.random.default_rng(0)

    for name in ("a_0000", "b_0000"):
        np.save(
            tmp_path / f"{name}.npy",
            rng.random((16, 16)).astype(np.float32),
        )

    ds = DatasetRef(
        root=str(tmp_path),
        class_names=["a", "b"],
        image_shape=(16, 16),
        num_samples=2,
    )

    arch = ArchitectureSpec(
        name="cnn_tiny",
        family=ArchFamily.CNN,
        input_shape=(16, 16),
        channels=1,
        num_classes=2,
        depths=[1, 1],
        widths=[8, 8],
    )

    cfg = TrainingConfig(
        loss="cross_entropy",
        epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        early_stop_patience=1,
    )

    output_root = tmp_path / "models"

    backend = TorchTrainBackend(
        output_root=str(output_root),
        device="cpu",
        seed=0,
    )

    with pytest.raises(RuntimeError, match=r"holding out 1 of 2 sample\(s\) leaves 1 for 2 classes"):
        backend.train(ds, arch, cfg)

    assert not output_root.exists()

@pytest.mark.parametrize("seed", [0, 81])
def test_holdout_keeps_minority_class_in_training(tmp_path: Path, seed: int):
    # 18 "a" and 2 "b": seed 81's permutation put both "b" samples in the
    # 2-sample holdout and training stopped with a RuntimeError (#851).
    rng = np.random.default_rng(42)
    for cls, n in (("a", 18), ("b", 2)):
        for i in range(n):
            np.save(tmp_path / f"{cls}_{i:04d}.npy", rng.normal(size=(16, 16)).astype(np.float32))
    ds = DatasetRef(root=str(tmp_path), class_names=["a", "b"], image_shape=(16, 16), num_samples=20)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=2
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=4, early_stop_patience=1)
    tr = TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu", seed=seed).train(
        ds, arch, cfg
    )
    assert tr.epochs_run == 1


def test_holdout_split_is_todays_split_when_every_class_is_kept():
    from dlens.tools._torch_backends import _holdout_split

    y = np.array([0] * 18 + [1] * 2)
    checked = 0
    for seed in range(200):
        idx = np.random.default_rng(seed).permutation(len(y))
        if set(y[idx[2:]].tolist()) != {0, 1}:
            continue
        hold, keep = _holdout_split(y, 2, 2, seed)
        assert hold.tolist() == idx[:2].tolist()
        assert keep.tolist() == idx[2:].tolist()
        checked += 1
    assert checked > 150


def test_holdout_split_fallback_is_seeded_and_keeps_every_class():
    from dlens.tools._torch_backends import _holdout_split

    # Seed 81 puts both "b" samples in today's 2-sample holdout (#851).
    y = np.array([0] * 18 + [1] * 2)
    idx = np.random.default_rng(81).permutation(len(y))
    assert set(y[idx[2:]].tolist()) == {0}

    hold, keep = _holdout_split(y, 2, 2, 81)
    again_hold, again_keep = _holdout_split(y, 2, 2, 81)
    assert hold.tolist() == again_hold.tolist()
    assert keep.tolist() == again_keep.tolist()
    assert len(hold) == 2
    assert sorted(np.concatenate([hold, keep]).tolist()) == list(range(len(y)))
    assert set(y[keep].tolist()) == {0, 1}


def test_holdout_split_raises_when_no_split_keeps_every_class():
    from dlens.tools._torch_backends import _holdout_split

    with pytest.raises(RuntimeError, match=r"leaves 2 for 3 classes"):
        _holdout_split(np.array([0, 1, 2]), 1, 3, 0)


def test_train_drops_single_sample_last_batch(tmp_path: Path):
    # 9 samples with batch_size=4 give batches of 4, 4 and 1. 16x16 inputs reach 1x1
    # in resnet18, so the one-sample batch used to crash BatchNorm (#227).
    ds = _tiny_dataset(tmp_path, n_per=3, classes=("a", "b", "c"))
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=3
    )
    cfg = TrainingConfig(
        loss="cross_entropy",
        epochs=1,
        batch_size=4,
        learning_rate=1e-3,
        early_stop_patience=0,
    )
    tr = TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(ds, arch, cfg)
    assert tr.epochs_run == 1


def test_train_drops_single_sample_last_batch_after_holdout(tmp_path: Path):
    # 10 samples minus the 10% early-stopping holdout leave 9: batches of 4, 4 and 1 (#227).
    ds = _tiny_dataset(tmp_path, n_per=5)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=2
    )
    cfg = TrainingConfig(
        loss="cross_entropy",
        epochs=1,
        batch_size=4,
        learning_rate=1e-3,
        early_stop_patience=1,
    )
    tr = TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(ds, arch, cfg)
    assert tr.epochs_run == 1


@pytest.mark.parametrize("n_per", [1, 4], ids=["one-sample", "multiple-samples"])
def test_train_rejects_single_class_before_training_or_writing(
    tmp_path: Path, n_per: int
):
    ds = _tiny_dataset(tmp_path, n_per=n_per, classes=("only",))
    arch = ArchitectureSpec(
        name="resnet18",
        family=ArchFamily.RESNET,
        input_shape=(16, 16),
        channels=1,
        num_classes=1,
    )
    cfg = TrainingConfig(
        loss="cross_entropy",
        epochs=1,
        batch_size=4,
        learning_rate=1e-3,
        early_stop_patience=0,
    )
    output_root = tmp_path / "models"

    with pytest.raises(
        ValueError, match=r"at least two classes; got 1"
    ):
        TorchTrainBackend(output_root=str(output_root), device="cpu").train(
            ds, arch, cfg
        )

    assert not output_root.exists()


@pytest.mark.parametrize(
    ("family", "arch_shape", "data_shape"),
    [
        (ArchFamily.MLPMIXER, (32, 32), (16, 16)),
        (ArchFamily.VIT, (16, 16), (32, 32)),
        (ArchFamily.VIT, (32, 32), (16, 16)),
    ],
)
def test_train_rejects_mismatched_input_shape_for_fixed_token_families(
    tmp_path: Path, family: ArchFamily, arch_shape: tuple[int, int], data_shape: tuple[int, int]
):
    ds = _tiny_dataset(tmp_path, shape=data_shape)
    arch = ArchitectureSpec(
        name=f"{family.value}_bad",
        family=family,
        input_shape=arch_shape,
        channels=1,
        num_classes=2,
        depths=[1, 1],
        widths=[8, 16],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=2)
    output_root = tmp_path / "models"
    with pytest.raises(ValueError, match="input_shape"):
        TorchTrainBackend(output_root=str(output_root), device="cpu").train(ds, arch, cfg)
    assert not output_root.exists()


@pytest.mark.parametrize("family", [ArchFamily.VIT, ArchFamily.MLPMIXER])
def test_infer_rejects_mismatched_input_shape_for_fixed_token_families(
    tmp_path: Path, family: ArchFamily
):
    (tmp_path / "train").mkdir()
    (tmp_path / "val").mkdir()
    train_ds = _tiny_dataset(tmp_path / "train", shape=(16, 16))
    val_ds = _tiny_dataset(tmp_path / "val", shape=(32, 32))
    arch = ArchitectureSpec(
        name=f"{family.value}_ok",
        family=family,
        input_shape=(16, 16),
        channels=1,
        num_classes=2,
        depths=[1, 1],
        widths=[8, 16],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=2)
    tr = TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(
        train_ds, arch, cfg
    )
    with pytest.raises(ValueError, match="input_shape"):
        TorchInferBackend(device="cpu").infer(tr.weights_path, val_ds)


@pytest.mark.parametrize("family", [ArchFamily.CNN, ArchFamily.RESNET])
def test_adaptive_families_allow_mismatched_input_shape(tmp_path: Path, family: ArchFamily):
    ds = _tiny_dataset(tmp_path, shape=(16, 16))
    arch = ArchitectureSpec(
        name=f"{family.value}_adaptive",
        family=family,
        input_shape=(32, 32),
        channels=1,
        num_classes=2,
        depths=[1, 1],
        widths=[8, 16],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=2)
    tr = TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(ds, arch, cfg)
    ir = TorchInferBackend(device="cpu").infer(tr.weights_path, ds)
    assert ir.num_samples == ds.num_samples


def test_device_selection_precedence():
    mock_torch = MagicMock()
    mock_torch.device = lambda d: f"device:{d}"

    # 1. CUDA takes top precedence even if MPS is also available
    mock_torch.cuda.is_available.return_value = True
    mock_torch.backends.mps.is_available.return_value = True
    assert _device(mock_torch) == "device:cuda"

    # 2. When CUDA is unavailable and MPS is available, fallback to MPS
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = True
    assert _device(mock_torch) == "device:mps"

    # 3. When both CUDA and MPS are unavailable, fallback to CPU
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = False
    assert _device(mock_torch) == "device:cpu"


def test_device_selection_safe_on_missing_or_faulty_backends():
    # If torch is missing cuda/backends attributes or is_available raises
    faulty_torch = MagicMock()
    faulty_torch.device = lambda d: f"device:{d}"
    faulty_torch.cuda.is_available.side_effect = RuntimeError("CUDA driver error")
    faulty_torch.backends.mps.is_available.side_effect = AttributeError("No MPS")
    assert _device(faulty_torch) == "device:cpu"


def test_backends_use_automatic_device_and_preserve_override(tmp_path: Path):
    ds = _tiny_dataset(tmp_path, n_per=4)
    arch = ArchitectureSpec(
        name="resnet18", family=ArchFamily.RESNET, input_shape=(16, 16), channels=1, num_classes=2
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=4, learning_rate=1e-3)

    # Automatic device selection is invoked when device=None
    with patch("dlens.tools._torch_backends._device", return_value=torch.device("cpu")) as mock_dev:
        train_be = TorchTrainBackend(output_root=str(tmp_path / "auto_m"), device=None)
        tr = train_be.train(ds, arch, cfg)
        mock_dev.assert_called_once()

    with patch("dlens.tools._torch_backends._device", return_value=torch.device("cpu")) as mock_dev:
        infer_be = TorchInferBackend(device=None)
        ir = infer_be.infer(tr.weights_path, ds)
        mock_dev.assert_called_once()
        assert ir.backend == "torch"

    # Explicit override preserves specified device without calling _device
    with patch("dlens.tools._torch_backends._device") as mock_dev:
        train_override = TorchTrainBackend(output_root=str(tmp_path / "ovr_m"), device="cpu")
        tr_ovr = train_override.train(ds, arch, cfg)
        mock_dev.assert_not_called()

    with patch("dlens.tools._torch_backends._device") as mock_dev:
        infer_override = TorchInferBackend(device="cpu")
        ir_ovr = infer_override.infer(tr_ovr.weights_path, ds)
        mock_dev.assert_not_called()
        assert ir_ovr.backend == "torch"


def test_training_config_validates_optimizer_scheduler_and_loss():
    from pydantic import ValidationError

    for opt in ("adamw", "adam", "sgd"):
        for sched in ("cosine", "none"):
            for loss in ("cross_entropy", "mse"):
                cfg = TrainingConfig(loss=loss, optimizer=opt, lr_scheduler=sched)
                assert cfg.optimizer == opt
                assert cfg.lr_scheduler == sched
                assert cfg.loss == loss

    for bad_kwargs in (
        {"loss": "focal"},
        {"loss": "cross_entropy", "optimizer": "rmsprop"},
        {"loss": "cross_entropy", "lr_scheduler": "step"},
    ):
        with pytest.raises(ValidationError):
            TrainingConfig(**bad_kwargs)


def test_torch_train_rejects_mse_loss(tmp_path: Path):
    ds = _tiny_dataset(tmp_path, n_per=2)
    arch = ArchitectureSpec(
        name="cnn_tiny",
        family=ArchFamily.CNN,
        input_shape=(16, 16),
        channels=1,
        num_classes=2,
        depths=[1, 1],
        widths=[8, 8],
    )
    cfg = TrainingConfig(loss="mse", epochs=1, batch_size=2, learning_rate=1e-3)
    output_root = tmp_path / "models"

    with pytest.raises(ValueError, match="cross_entropy"):
        TorchTrainBackend(output_root=str(output_root), device="cpu").train(ds, arch, cfg)

    assert not output_root.exists()


def test_torch_train_respects_optimizer_and_lr_scheduler(tmp_path: Path, monkeypatch):
    from dlens.tools._torch_backends import _build_optimizer, build_model

    ds = _tiny_dataset(tmp_path, n_per=8)
    arch = ArchitectureSpec(
        name="cnn_tiny",
        family=ArchFamily.CNN,
        input_shape=(16, 16),
        channels=1,
        num_classes=2,
        depths=[1, 1],
        widths=[8, 8],
    )

    def _run(tag: str, **cfg_kw):
        cfg = TrainingConfig(
            loss="cross_entropy", epochs=2, batch_size=8, learning_rate=1e-2, **cfg_kw
        )
        tr = TorchTrainBackend(output_root=str(tmp_path / tag), device="cpu", seed=0).train(
            ds, arch, cfg
        )
        sd = torch.load(tr.weights_path, map_location="cpu", weights_only=True)["state_dict"]
        return torch.cat([v.flatten() for v in sd.values() if hasattr(v, "flatten")])

    w_default = _run("default")
    w_explicit_default = _run("explicit", optimizer="adamw", lr_scheduler="cosine")
    w_adam = _run("adam", optimizer="adam")
    w_sgd = _run("sgd", optimizer="sgd")
    w_no_sched = _run("no_sched", lr_scheduler="none")

    monkeypatch.setattr(
        "dlens.tools._torch_backends._build_optimizer",
        lambda t, model, cfg: t.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        ),
    )
    monkeypatch.setattr(
        "dlens.tools._torch_backends._build_scheduler",
        lambda t, opt, cfg: t.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs),
    )
    w_main_path = _run("main_path")

    assert torch.equal(w_default, w_main_path)
    assert torch.equal(w_default, w_explicit_default)
    assert not torch.equal(w_default, w_adam)
    assert not torch.equal(w_default, w_sgd)
    assert not torch.equal(w_adam, w_sgd)
    assert not torch.equal(w_default, w_no_sched)

    sgd_opt = _build_optimizer(
        torch, build_model(arch), TrainingConfig(loss="cross_entropy", optimizer="sgd")
    )
    assert isinstance(sgd_opt, torch.optim.SGD)
    assert sgd_opt.defaults["momentum"] == 0.9


# --------------------------------------------------------------------------- #
# Opt-in RNG isolation & legacy baseline compatibility (#419)
# --------------------------------------------------------------------------- #

_DEVICE_PARAMS = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    ),
]


def _cnn(depths=(1, 1), widths=(8, 16)) -> ArchitectureSpec:
    return ArchitectureSpec(
        name=f"cnn_{len(depths)}x{widths[0]}",
        family=ArchFamily.CNN,
        input_shape=(16, 16),
        channels=1,
        num_classes=2,
        depths=list(depths),
        widths=list(widths),
    )


def _cfg(**overrides) -> TrainingConfig:
    params = {"loss": "cross_entropy", "epochs": 2, "batch_size": 4, "learning_rate": 1e-2}
    params.update(overrides)
    return TrainingConfig(**params)


def _override_stream_seed(monkeypatch, tb_mod, target_stream: str, offset: int) -> None:
    real_derive = tb_mod._derive_stream_seed
    monkeypatch.setattr(
        tb_mod,
        "_derive_stream_seed",
        lambda base, stream: (
            real_derive(base + offset, stream)
            if stream in (target_stream if isinstance(target_stream, tuple) else (target_stream,))
            else real_derive(base, stream)
        ),
    )


def _legacy_reference_train(
    ds: DatasetRef, arch: ArchitectureSpec, cfg: TrainingConfig, *, seed: int = 0, device_str: str = "cpu"
) -> dict:
    """Exact pre-#419 training sequence for legacy compatibility verification."""
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from dlens.tools._torch_backends import _build_optimizer, _build_scheduler, _normalize_images, build_model

    device = torch.device(device_str)
    torch.manual_seed(seed)
    x, y = _load_images(ds)
    es_x = es_y = None
    if cfg.early_stop_patience > 0:
        n_hold = max(1, len(y) // 10)
        idx = np.random.default_rng(seed).permutation(len(y))
        hold, keep = idx[:n_hold], idx[n_hold:]
        es_x, es_y, x, y = x[hold], y[hold], x[keep], y[keep]

    mean, std = float(x.mean()), float(x.std()) or 1.0
    x = _normalize_images(x, mean, std)
    if es_x is not None:
        es_x = _normalize_images(es_x, mean, std)

    model = build_model(arch, dropout=cfg.dropout).to(device)
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    cpu_after_build = torch.get_rng_state().clone()
    cuda_after_build = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None

    opt = _build_optimizer(torch, model, cfg)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=(len(y) % cfg.batch_size == 1),
    )
    sched = _build_scheduler(torch, opt, cfg)
    loss_fn = nn.CrossEntropyLoss()
    aug_decisions: list[tuple[int, int, int]] = []
    batches: list[tuple[list[float], list[int]]] = []

    def _augment(xb):
        h, v = int(torch.randint(0, 2, (1,))), None
        if h == 1:
            xb = torch.flip(xb, dims=[3])
        v = int(torch.randint(0, 2, (1,)))
        if v == 1:
            xb = torch.flip(xb, dims=[2])
        k = int(torch.randint(0, 4, (1,)))
        aug_decisions.append((h, v, k))
        return torch.rot90(xb, k=k, dims=[2, 3])

    model.train()
    best_acc, best_state, since_best = -1.0, None, 0
    for _ in range(cfg.epochs):
        for xb, yb in loader:
            batches.append((xb[:, 0, 0, 0].tolist(), yb.tolist()))
            xb, yb = xb.to(device), yb.to(device)
            if cfg.augment:
                xb = _augment(xb)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        if sched is not None:
            sched.step()
        if es_x is not None:
            model.eval()
            with torch.no_grad():
                hold_acc = float(
                    (model(torch.from_numpy(es_x).to(device)).argmax(1) == torch.from_numpy(es_y).to(device)).sum()
                ) / len(es_y)
            model.train()
            if hold_acc > best_acc + 1e-4:
                best_acc, since_best = hold_acc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                since_best += 1
            if since_best >= cfg.early_stop_patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "init_sd": init_sd,
        "final_sd": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "batches": batches,
        "aug_decisions": aug_decisions,
        "cpu_after_build": cpu_after_build,
        "cuda_after_build": cuda_after_build,
        "cpu_after_train": torch.get_rng_state().clone(),
        "cuda_after_train": torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None,
    }


def _observe_backend_train(
    monkeypatch,
    backend: TorchTrainBackend,
    ds: DatasetRef,
    arch: ArchitectureSpec,
    cfg: TrainingConfig,
    *,
    device_str: str = "cpu",
) -> dict:
    """Run ``backend.train`` while passively recording init, batches, aug, and dropout."""
    from torch.utils.data import DataLoader

    import dlens.tools._torch_backends as tb

    orig_build, orig_iter, orig_randint = tb._build_resnet, DataLoader.__iter__, torch.randint
    init_sd: dict[str, torch.Tensor] = {}
    batches: list[tuple[list[float], list[int]]] = []
    loader_generators: list[object | None] = []
    randint_calls: list[tuple[dict, int]] = []
    dropout_masks: list[tuple[torch.Tensor, torch.Tensor]] = []
    dropout_rng: list[torch.Tensor] = []
    rng_checkpoints: dict[str, torch.Tensor | None] = {}

    def spy_build(a, dropout=0.0):
        m = orig_build(a, dropout=dropout)
        rng_checkpoints["cpu_after_build"] = torch.get_rng_state().clone()
        if device_str.startswith("cuda"):
            rng_checkpoints["cuda_after_build"] = torch.cuda.get_rng_state(torch.device(device_str)).clone()
        for k, v in m.state_dict().items():
            init_sd[k] = v.detach().cpu().clone()
        for mod in m.modules():
            if isinstance(mod, torch.nn.Dropout):

                def _hook(module, inputs, output):
                    if module.training and module.p > 0:
                        state = (
                            torch.cuda.get_rng_state(output.device)
                            if output.is_cuda
                            else torch.get_rng_state()
                        )
                        dropout_rng.append(state.clone())
                        dropout_masks.append(
                            ((output.detach().cpu() == 0).clone(), (inputs[0].detach().cpu() != 0).clone())
                        )

                mod.register_forward_hook(_hook)
        return m

    def spy_iter(self):
        loader_generators.append(self.generator)
        for xb, yb in orig_iter(self):
            batches.append((xb[:, 0, 0, 0].tolist(), yb.tolist()))
            yield xb, yb

    def spy_randint(*args, **kwargs):
        res = orig_randint(*args, **kwargs)
        randint_calls.append((dict(kwargs), int(res)))
        return res

    with monkeypatch.context() as mp:
        mp.setattr(tb, "_build_resnet", spy_build)
        mp.setattr(DataLoader, "__iter__", spy_iter)
        mp.setattr(torch, "randint", spy_randint)
        tr = backend.train(ds, arch, cfg)
    rng_checkpoints["cpu_after_train"] = torch.get_rng_state().clone()
    if device_str.startswith("cuda"):
        rng_checkpoints["cuda_after_train"] = torch.cuda.get_rng_state(torch.device(device_str)).clone()

    ckpt = torch.load(tr.weights_path, map_location="cpu", weights_only=False)
    return {
        "result": tr,
        "checkpoint": ckpt,
        "init_sd": init_sd,
        "final_sd": {k: v.detach().cpu().clone() for k, v in ckpt["state_dict"].items()},
        "batches": batches,
        "loader_generators": loader_generators,
        "aug_decisions": [(randint_calls[i][1], randint_calls[i + 1][1], randint_calls[i + 2][1]) for i in range(0, len(randint_calls), 3)],
        "randint_kwargs": [kw for kw, _ in randint_calls],
        "dropout_masks": dropout_masks,
        "dropout_rng": dropout_rng,
        "rng_checkpoints": rng_checkpoints,
    }


def _assert_state_dicts_equal(actual: dict, expected: dict) -> None:
    assert list(actual.keys()) == list(expected.keys())
    for k in expected:
        assert torch.equal(actual[k], expected[k]), f"state_dict mismatch at {k}"


def _assert_dropout_masks_agree(obs1: dict, obs2: dict) -> None:
    """Assert identical dropout Bernoulli draws at positions where both inputs are nonzero."""
    assert len(obs1["dropout_masks"]) == len(obs2["dropout_masks"]) > 0
    compared = 0
    for (z1, nz1), (z2, nz2) in zip(obs1["dropout_masks"], obs2["dropout_masks"]):
        common = nz1 & nz2
        if common.any():
            assert torch.equal(z1[common], z2[common])
            compared += int(common.sum())
    assert compared > 0


def test_derive_stream_seed_deterministic_and_independent():
    from dlens.tools._torch_backends import _RNG_STREAMS, _derive_stream_seed

    seen = set()
    for base in (-1, 0, 1, 2, 3, 42, 2**31):
        derived = [_derive_stream_seed(base, s) for s in _RNG_STREAMS]
        assert derived == [_derive_stream_seed(base, s) for s in _RNG_STREAMS]
        assert len(set(derived)) == len(_RNG_STREAMS)
        for val in derived:
            assert 0 <= val < (1 << 63)
            torch.Generator(device="cpu").manual_seed(val)
            seen.add(val)
    assert len(seen) == 7 * len(_RNG_STREAMS)


def test_rng_isolation_defaults_to_false(tmp_path: Path):
    assert TorchTrainBackend(output_root=str(tmp_path)).rng_isolation is False


@pytest.mark.parametrize(
    ("device_str", "explicit_flag"),
    [
        ("cpu", None),
        ("cpu", False),
        pytest.param(
            "cuda",
            False,
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
        ),
    ],
)
def test_disabled_rng_isolation_matches_legacy_baseline(
    tmp_path: Path, monkeypatch, device_str: str, explicit_flag
):
    if device_str == "cuda":
        # Deterministic cuDNN makes the convolution training step match bit-for-bit.
        monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)

    ds = _tiny_dataset(tmp_path, n_per=6)
    arch, cfg = _cnn(), _cfg(dropout=0.3, augment=True, early_stop_patience=1)
    ref = _legacy_reference_train(ds, arch, cfg, seed=0, device_str=device_str)

    kwargs = {"output_root": str(tmp_path / "m"), "device": device_str, "seed": 0}
    if explicit_flag is not None:
        kwargs["rng_isolation"] = explicit_flag
    backend = TorchTrainBackend(**kwargs)
    assert backend.rng_isolation is False

    obs = _observe_backend_train(monkeypatch, backend, ds, arch, cfg, device_str=device_str)
    _assert_state_dicts_equal(obs["init_sd"], ref["init_sd"])
    _assert_state_dicts_equal(obs["final_sd"], ref["final_sd"])
    assert obs["batches"] == ref["batches"]
    assert obs["loader_generators"] and all(g is None for g in obs["loader_generators"])
    assert obs["aug_decisions"] == ref["aug_decisions"]
    assert all("generator" not in kw for kw in obs["randint_kwargs"])
    assert torch.equal(obs["rng_checkpoints"]["cpu_after_build"], ref["cpu_after_build"])
    assert torch.equal(obs["rng_checkpoints"]["cpu_after_train"], ref["cpu_after_train"])
    if device_str == "cuda":
        assert torch.equal(obs["rng_checkpoints"]["cuda_after_build"], ref["cuda_after_build"])
        assert torch.equal(obs["rng_checkpoints"]["cuda_after_train"], ref["cuda_after_train"])
    assert obs["result"].provenance is not None
    assert obs["result"].provenance.rng_isolation is False
    assert obs["checkpoint"]["provenance"]["rng_isolation"] is False


@pytest.mark.parametrize("device_str", _DEVICE_PARAMS)
def test_isolated_init_restores_global_rng(device_str: str):
    from dlens.tools._torch_backends import _build_model_isolated

    device = torch.device(device_str)
    cuda_initialized = torch.cuda.is_available() and (
        device_str == "cuda" or torch.cuda.is_initialized()
    )
    if device_str == "cuda":
        torch.zeros(1, device=device)
    if cuda_initialized:
        torch.cuda.manual_seed_all(888)
    torch.manual_seed(555)
    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(0).clone() if cuda_initialized else None

    model = _build_model_isolated(torch, _cnn(widths=(16, 32)), dropout=0.2, device=device, init_seed=42)
    assert next(model.parameters()).device.type == device_str
    assert torch.equal(torch.get_rng_state(), cpu_before)
    if cuda_initialized:
        assert torch.equal(torch.cuda.get_rng_state(0), cuda_before)
    if device_str == "cuda":
        torch.manual_seed(555)
        torch.cuda.manual_seed_all(888)
        cpu_before = torch.get_rng_state().clone()
        cuda_before = torch.cuda.get_rng_state(0).clone()
        cpu_model = _build_model_isolated(torch, _cnn(), dropout=0.2, device=torch.device("cpu"), init_seed=42)
        assert next(cpu_model.parameters()).device.type == "cpu"
        assert torch.equal(torch.get_rng_state(), cpu_before)
        assert torch.equal(torch.cuda.get_rng_state(0), cuda_before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cpu_isolated_train_keeps_cuda_uninitialized_and_seeds_dropout_lazily(tmp_path: Path):
    import subprocess
    import sys

    _tiny_dataset(tmp_path, n_per=4)
    code = f"""
import torch
from dlens.schemas._downstream import DatasetRef
from dlens.schemas._model_design import ArchFamily, ArchitectureSpec, TrainingConfig
from dlens.tools._torch_backends import TorchTrainBackend, _derive_stream_seed

ds = DatasetRef(root={str(tmp_path)!r}, class_names=["a", "b"], image_shape=(16, 16), num_samples=8)
arch = ArchitectureSpec(
    name="cnn_cpu", family=ArchFamily.CNN, input_shape=(16, 16),
    channels=1, num_classes=2, depths=[1, 1], widths=[8, 16],
)
# SGD keeps this CPU-only test focused on lazy seeding: AdamW.step() queries the
# accelerator stream, which initializes CUDA before the explicit allocation below.
cfg = TrainingConfig(loss="cross_entropy", optimizer="sgd", epochs=1, batch_size=4)
torch.manual_seed(777)
TorchTrainBackend(output_root={str(tmp_path / "m")!r}, device="cpu", seed=5, rng_isolation=True).train(ds, arch, cfg)
assert not torch.cuda.is_initialized()
torch.zeros(1, device="cuda")
assert int(torch.cuda.initial_seed()) == _derive_stream_seed(5, "dropout")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_isolated_mps_rng_guards_save_restore_and_seed(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from dlens.tools._torch_backends import _build_model_isolated, _fork_mps_rng, _seed_dropout_rng

    events: list[tuple[str, object]] = []
    saved_state = object()
    fake_mps = SimpleNamespace(
        get_rng_state=lambda: (events.append(("get", None)), saved_state)[1],
        set_rng_state=lambda state: events.append(("set", state)),
        manual_seed=lambda seed: events.append(("mps_seed", seed)),
    )
    fake_torch = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        mps=fake_mps,
        random=SimpleNamespace(fork_rng=lambda devices=None: nullcontext()),
        manual_seed=lambda seed: events.append(("manual_seed", seed)),
    )

    with _fork_mps_rng(fake_torch):
        events.append(("inside", None))
    assert events == [("get", None), ("inside", None), ("set", saved_state)]

    events.clear()
    fake_model = SimpleNamespace(to=lambda dev: ("moved", dev))
    monkeypatch.setattr("dlens.tools._torch_backends._build_resnet", lambda arch, dropout=0.0: fake_model)
    moved = _build_model_isolated(fake_torch, _cnn(), 0.2, torch.device("mps"), init_seed=42)
    assert moved == ("moved", torch.device("mps"))
    assert events == [("get", None), ("manual_seed", 42), ("set", saved_state)]

    events.clear()
    _seed_dropout_rng(fake_torch, torch.device("mps"), 99)
    assert events == [("manual_seed", 99), ("mps_seed", 99)]


@pytest.mark.parametrize("device_str", _DEVICE_PARAMS)
def test_isolated_rng_reproducible_and_seed_sensitive(
    tmp_path: Path, monkeypatch, device_str: str
):
    if device_str == "cuda":
        # Deterministic cuDNN makes the convolution training step match bit-for-bit.
        monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)

    ds = _tiny_dataset(tmp_path, n_per=8)
    arch, cfg = _cnn(), _cfg(dropout=0.4, augment=True)

    def _run(tag: str, seed: int, iso: bool):
        tr = TorchTrainBackend(
            output_root=str(tmp_path / tag), device=device_str, seed=seed, rng_isolation=iso
        ).train(ds, arch, cfg)
        return tr, torch.load(tr.weights_path, map_location="cpu", weights_only=False)

    tr0a, ck0a = _run("s0a", 0, True)
    tr0b, ck0b = _run("s0b", 0, True)
    _, ck1 = _run("s1", 1, True)
    tr_leg, ck_leg = _run("leg", 0, False)

    _assert_state_dicts_equal(ck0a["state_dict"], ck0b["state_dict"])
    assert any(not torch.equal(ck0a["state_dict"][k], ck1["state_dict"][k]) for k in ck0a["state_dict"])
    assert any(not torch.equal(ck0a["state_dict"][k], ck_leg["state_dict"][k]) for k in ck0a["state_dict"])
    assert tr0a.provenance is not None and tr0a.provenance.device == device_str
    assert tr0a.provenance.rng_isolation is True and ck0a["provenance"]["rng_isolation"] is True
    assert tr_leg.provenance is not None and tr_leg.provenance.rng_isolation is False
    assert TorchInferBackend(device=device_str).infer(tr0a.weights_path, ds).num_samples == ds.num_samples


@pytest.mark.parametrize("device_str", _DEVICE_PARAMS)
def test_isolated_data_order_and_augmentation_independence(
    tmp_path: Path, monkeypatch, device_str: str
):
    import dlens.tools._torch_backends as tb

    ds = _tiny_dataset(tmp_path, n_per=6)
    arch_narrow, arch_wide = _cnn(), _cnn(widths=(16, 32))
    cfg = _cfg(augment=True)

    def _obs(tag: str, arch: ArchitectureSpec, *, iso: bool = True):
        return _observe_backend_train(
            monkeypatch,
            TorchTrainBackend(output_root=str(tmp_path / tag), device=device_str, seed=0, rng_isolation=iso),
            ds, arch, cfg, device_str=device_str,
        )

    obs_narrow = _obs("in", arch_narrow)
    obs_wide = _obs("iw", arch_wide)
    assert obs_narrow["loader_generators"] and all(g is not None for g in obs_narrow["loader_generators"])
    assert all(kw.get("generator") is not None for kw in obs_narrow["randint_kwargs"])
    assert obs_narrow["batches"] == obs_wide["batches"]
    assert obs_narrow["aug_decisions"] == obs_wide["aug_decisions"]

    # Contrast: legacy mode couples width changes into DataLoader batch order.
    assert _obs("ln", arch_narrow, iso=False)["batches"] != _obs("lw", arch_wide, iso=False)["batches"]

    # Extra randomness consumed inside model construction leaves data order & aug unchanged.
    real_build = tb._build_resnet
    with monkeypatch.context() as mp:
        mp.setattr(tb, "_build_resnet", lambda a, dropout=0.0: (torch.randn(50, 50), real_build(a, dropout=dropout))[1])
        obs_noisy = _obs("noisy", arch_narrow)
    assert obs_noisy["batches"] == obs_narrow["batches"]
    assert obs_noisy["aug_decisions"] == obs_narrow["aug_decisions"]

    # Changing data_order seed leaves augmentation unchanged.
    with monkeypatch.context() as mp:
        _override_stream_seed(mp, tb, "data_order", 99)
        obs_reordered = _obs("reord", arch_narrow)
    assert obs_reordered["batches"] != obs_narrow["batches"]
    assert obs_reordered["aug_decisions"] == obs_narrow["aug_decisions"]

    # Changing augmentation seed leaves data_order and init unchanged.
    with monkeypatch.context() as mp:
        _override_stream_seed(mp, tb, "augmentation", 31)
        obs_reaug = _obs("reaug", arch_narrow)
    assert obs_reaug["aug_decisions"] != obs_narrow["aug_decisions"]
    assert obs_reaug["batches"] == obs_narrow["batches"]
    _assert_state_dicts_equal(obs_reaug["init_sd"], obs_narrow["init_sd"])


@pytest.mark.parametrize("device_str", _DEVICE_PARAMS)
def test_isolated_dropout_determinism_and_independence(
    tmp_path: Path, monkeypatch, device_str: str
):
    import dlens.tools._torch_backends as tb

    ds = _tiny_dataset(tmp_path, n_per=6)
    arch_shallow, arch_deeper = _cnn(), _cnn(depths=(2, 2))
    cfg = _cfg(dropout=0.5, augment=True)

    def _obs(tag: str, arch: ArchitectureSpec = arch_shallow):
        return _observe_backend_train(
            monkeypatch,
            TorchTrainBackend(output_root=str(tmp_path / tag), device=device_str, seed=0, rng_isolation=True),
            ds, arch, cfg, device_str=device_str,
        )

    obs_a, obs_b = _obs("a"), _obs("b")
    assert len(obs_a["dropout_rng"]) == len(obs_a["dropout_masks"]) == 6
    assert any((z & nz).any() for z, nz in obs_a["dropout_masks"])
    assert all(torch.equal(r1, r2) for r1, r2 in zip(obs_a["dropout_rng"], obs_b["dropout_rng"]))
    _assert_dropout_masks_agree(obs_a, obs_b)

    # Deeper architecture and changed init seed leave dropout RNG & active masks unchanged.
    obs_deeper = _obs("deeper", arch_deeper)
    assert all(torch.equal(r1, r2) for r1, r2 in zip(obs_a["dropout_rng"], obs_deeper["dropout_rng"]))
    _assert_dropout_masks_agree(obs_a, obs_deeper)

    with monkeypatch.context() as mp:
        _override_stream_seed(mp, tb, "initialization", 11)
        obs_other_init = _obs("oi")
    assert any(not torch.equal(obs_a["init_sd"][k], obs_other_init["init_sd"][k]) for k in obs_a["init_sd"])
    assert obs_other_init["batches"] == obs_a["batches"]
    assert obs_other_init["aug_decisions"] == obs_a["aug_decisions"]
    assert all(torch.equal(r1, r2) for r1, r2 in zip(obs_a["dropout_rng"], obs_other_init["dropout_rng"]))
    _assert_dropout_masks_agree(obs_a, obs_other_init)

    # Changed data_order + augmentation seeds leave dropout RNG & active masks unchanged.
    with monkeypatch.context() as mp:
        _override_stream_seed(mp, tb, ("data_order", "augmentation"), 17)
        obs_other_data = _obs("od")
    assert obs_other_data["batches"] != obs_a["batches"]
    assert obs_other_data["aug_decisions"] != obs_a["aug_decisions"]
    assert all(torch.equal(r1, r2) for r1, r2 in zip(obs_a["dropout_rng"], obs_other_data["dropout_rng"]))
    _assert_dropout_masks_agree(obs_a, obs_other_data)

    # Changed dropout seed changes dropout RNG & masks while init/data/aug stay identical.
    with monkeypatch.context() as mp:
        _override_stream_seed(mp, tb, "dropout", 5)
        obs_diff_drop = _obs("dd")
    _assert_state_dicts_equal(obs_diff_drop["init_sd"], obs_a["init_sd"])
    assert obs_diff_drop["batches"] == obs_a["batches"]
    assert obs_diff_drop["aug_decisions"] == obs_a["aug_decisions"]
    assert not torch.equal(obs_a["dropout_rng"][0], obs_diff_drop["dropout_rng"][0])
    assert any(
        not torch.equal(z1[nz1 & nz2], z2[nz1 & nz2])
        for (z1, nz1), (z2, nz2) in zip(obs_a["dropout_masks"], obs_diff_drop["dropout_masks"])
        if (nz1 & nz2).any()
    )


def test_checkpoint_without_rng_isolation_field_remains_loadable(tmp_path: Path):
    from dlens.schemas._downstream import ProvenanceRecord

    ds = _tiny_dataset(tmp_path, n_per=4)
    tr = TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu").train(
        ds, _cnn(), _cfg(epochs=1)
    )
    ckpt = torch.load(tr.weights_path, map_location="cpu", weights_only=False)
    ckpt["provenance"].pop("rng_isolation", None)
    legacy_ckpt_path = tmp_path / "legacy_model.pt"
    torch.save(ckpt, legacy_ckpt_path)

    assert ProvenanceRecord.model_validate(ckpt["provenance"]).rng_isolation is False
    assert TorchInferBackend(device="cpu").infer(str(legacy_ckpt_path), ds).num_samples == ds.num_samples


def test_checkpoint_and_result_provenance_agree_after_caller_mutation(tmp_path: Path):
    ds = _tiny_dataset(tmp_path, n_per=4)
    arch, cfg = _cnn(), _cfg(epochs=1)
    original_arch, original_cfg = arch.model_dump(mode="json"), cfg.model_dump(mode="json")

    tr = TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu", seed=0).train(ds, arch, cfg)
    cfg.epochs = 77
    arch.widths[1] = 512
    arch.depths[0] = 3

    saved = torch.load(tr.weights_path, map_location="cpu", weights_only=True)["provenance"]
    assert saved["architecture"] == original_arch
    assert saved["training_config"] == original_cfg
    assert tr.provenance.model_dump(mode="json") == saved


def test_torch_train_respects_epoch_deadline(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    ds = _tiny_dataset(tmp_path, n_per=8)
    arch = ArchitectureSpec(
        name="cnn_deadline",
        family=ArchFamily.CNN,
        input_shape=(16, 16),
        channels=1,
        num_classes=2,
        depths=[1, 1],
        widths=[8, 8],
    )
    cfg = TrainingConfig(loss="cross_entropy", epochs=5, batch_size=8, learning_rate=1e-3)

    # Without deadline, runs all 5 epochs and omits timed_out from metrics.
    full = TorchTrainBackend(output_root=str(tmp_path / "full"), device="cpu").train(ds, arch, cfg)
    assert full.epochs_run == 5
    assert "timed_out" not in full.metrics

    # Advance clock past deadline=10.0 on the 2nd epoch boundary check.
    ticks = iter([1.0, 12.0])
    monkeypatch.setattr("dlens.tools._torch_backends.time", SimpleNamespace(monotonic=lambda: next(ticks)))
    capped = TorchTrainBackend(output_root=str(tmp_path / "capped"), device="cpu").train(
        ds, arch, cfg, deadline=10.0
    )
    assert capped.epochs_run == 2
    assert capped.metrics["timed_out"] == 1.0
    ir = TorchInferBackend(device="cpu").infer(capped.weights_path, ds)
    assert ir.accuracy is not None and 0.0 <= ir.accuracy <= 1.0

    # Mutant 1 (> vs >=): exact equality time.monotonic() == deadline still triggers timeout.
    exact_ticks = iter([1.0, 10.0])
    monkeypatch.setattr(
        "dlens.tools._torch_backends.time", SimpleNamespace(monotonic=lambda: next(exact_ticks))
    )
    exact_capped = TorchTrainBackend(output_root=str(tmp_path / "exact"), device="cpu").train(
        ds, arch, cfg, deadline=10.0
    )
    assert exact_capped.epochs_run == 2
    assert exact_capped.metrics["timed_out"] == 1.0

    # Mutant 2 (dropping epochs_run < config.epochs): finishing the final epoch at/after
    # deadline completes all epochs cleanly without marking timed_out.
    cfg2 = TrainingConfig(loss="cross_entropy", epochs=2, batch_size=8, learning_rate=1e-3)
    final_ticks = iter([1.0, 50.0])
    monkeypatch.setattr(
        "dlens.tools._torch_backends.time", SimpleNamespace(monotonic=lambda: next(final_ticks))
    )
    finished = TorchTrainBackend(output_root=str(tmp_path / "finished"), device="cpu").train(
        ds, arch, cfg2, deadline=10.0
    )
    assert finished.epochs_run == 2
    assert "timed_out" not in finished.metrics


def test_torch_train_restores_best_weights_on_deadline_timeout(tmp_path: Path, monkeypatch):
    """Mutant 3: cutting training short still restores the best holdout weights."""
    from types import SimpleNamespace

    import torch

    from dlens.tools import _torch_backends

    ds = _tiny_dataset(tmp_path, n_per=10)
    arch = ArchitectureSpec(
        name="cnn_restore",
        family=ArchFamily.CNN,
        input_shape=(16, 16),
        channels=1,
        num_classes=2,
        depths=[1, 1],
        widths=[8, 8],
    )
    cfg = TrainingConfig(
        loss="cross_entropy",
        epochs=4,
        batch_size=8,
        learning_rate=1e-1,
        early_stop_patience=4,
    )

    import numpy as np

    orig_load = _torch_backends._load_images
    holdout_labels: list[torch.Tensor] = []

    def spy_load(dataset_ref):
        xs, ys = orig_load(dataset_ref)
        n_hold = max(1, len(ys) // 10)
        hold = np.random.default_rng(0).permutation(len(ys))[:n_hold]
        holdout_labels.append(torch.from_numpy(ys[hold].copy()))
        return xs, ys

    orig_build = _torch_backends._build_resnet
    eval_pass = 0
    snapshots: list[dict[str, torch.Tensor]] = []

    def spy_build(spec, dropout=0.0):
        model = orig_build(spec, dropout=dropout)
        orig_forward = model.forward

        def wrapped_forward(xb):
            nonlocal eval_pass
            if not model.training:
                eval_pass += 1
                snapshots.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                logits = torch.zeros((len(xb), 2), dtype=xb.dtype, device=xb.device)
                ys = holdout_labels[0].to(xb.device)
                if eval_pass == 1 and len(xb) == len(ys):
                    logits[torch.arange(len(xb)), ys] = 10.0  # 1.0 holdout accuracy
                    return logits
                if eval_pass == 2 and len(xb) == len(ys):
                    logits[torch.arange(len(xb)), 1 - ys] = 10.0  # 0.0 holdout accuracy
                    return logits
            return orig_forward(xb)

        model.forward = wrapped_forward
        return model

    monkeypatch.setattr(_torch_backends, "_load_images", spy_load)
    monkeypatch.setattr(_torch_backends, "_build_resnet", spy_build)
    ticks = iter([1.0, 12.0])
    monkeypatch.setattr("dlens.tools._torch_backends.time", SimpleNamespace(monotonic=lambda: next(ticks)))
    capped = TorchTrainBackend(output_root=str(tmp_path / "restore"), device="cpu").train(
        ds, arch, cfg, deadline=10.0
    )

    assert capped.epochs_run == 2
    assert capped.metrics["timed_out"] == 1.0
    assert capped.metrics["best_epoch"] == 1.0
    assert capped.metrics["holdout_accuracy"] == 1.0
    saved = torch.load(capped.weights_path, map_location="cpu", weights_only=True)["state_dict"]
    # Restored weights must match epoch 1 snapshot and differ from epoch 2 snapshot.
    assert any(not torch.equal(snapshots[0][k], snapshots[1][k]) for k in saved)
    for k in saved:
        assert torch.equal(saved[k], snapshots[0][k])


class _DivergingLoss:
    """CrossEntropyLoss that returns a NaN loss from batch ``diverge_from`` onwards."""

    def __init__(self, inner, diverge_from: int) -> None:
        self._inner = inner
        self._diverge_from = diverge_from
        self.calls = 0

    def __call__(self, logits, targets):
        self.calls += 1
        loss = self._inner(logits, targets)
        if self.calls >= self._diverge_from:
            loss = loss * float("nan")
        return loss


def _patch_diverging_loss(monkeypatch, diverge_from: int) -> None:
    real = torch.nn.CrossEntropyLoss
    holder = {}

    def factory(*args, **kwargs):
        holder.setdefault("loss", _DivergingLoss(real(*args, **kwargs), diverge_from))
        return holder["loss"]

    monkeypatch.setattr(torch.nn, "CrossEntropyLoss", factory)


def _divergence_arch() -> ArchitectureSpec:
    return ArchitectureSpec(
        name="resnet18",
        family=ArchFamily.RESNET,
        input_shape=(16, 16),
        channels=1,
        num_classes=2,
    )


def test_train_raises_and_writes_nothing_when_loss_diverges(tmp_path: Path, monkeypatch):
    from dlens.tools._training import TrainingDivergedError

    ds = _tiny_dataset(tmp_path, n_per=10)
    out_root = tmp_path / "models"
    cfg = TrainingConfig(
        loss="cross_entropy", epochs=3, batch_size=8, learning_rate=1e-3, early_stop_patience=0
    )
    _patch_diverging_loss(monkeypatch, diverge_from=1)

    with pytest.raises(TrainingDivergedError) as excinfo:
        TorchTrainBackend(output_root=str(out_root), device="cpu").train(
            ds, _divergence_arch(), cfg
        )

    assert "epoch 1/3" in str(excinfo.value)
    assert not list(out_root.rglob("*.pt"))
    assert not out_root.exists()


def test_train_restores_finite_best_state_when_a_later_epoch_diverges(
    tmp_path: Path, monkeypatch, capsys
):
    ds = _tiny_dataset(tmp_path, n_per=10)
    out_root = tmp_path / "models"
    cfg = TrainingConfig(
        loss="cross_entropy", epochs=3, batch_size=8, learning_rate=1e-3, early_stop_patience=3
    )
    # 18 training samples after the holdout split, batch_size 8 -> 3 batches per epoch,
    # so batch 4 is the first of epoch 2.
    _patch_diverging_loss(monkeypatch, diverge_from=4)

    tr = TorchTrainBackend(output_root=str(out_root), device="cpu", seed=7).train(
        ds, _divergence_arch(), cfg
    )

    epoch_lines = [
        ln for ln in capsys.readouterr().out.splitlines() if ln.strip().startswith("epoch ")
    ]
    assert len(epoch_lines) == 2
    assert "holdout=" in epoch_lines[0]
    assert "loss=nan" in epoch_lines[1] and "holdout=" not in epoch_lines[1]

    assert tr.epochs_run == 2
    assert tr.metrics["best_epoch"] == 1.0
    assert np.isfinite(tr.metrics["final_loss"])
    saved = torch.load(tr.weights_path, map_location="cpu", weights_only=True)["state_dict"]
    assert all(
        bool(torch.isfinite(v).all()) for v in saved.values() if v.is_floating_point()
    )


def test_train_rejects_non_finite_state_dict_before_saving(tmp_path: Path, monkeypatch):
    from dlens.tools import _torch_backends
    from dlens.tools._training import TrainingDivergedError

    ds = _tiny_dataset(tmp_path, n_per=10)
    out_root = tmp_path / "models"
    cfg = TrainingConfig(
        loss="cross_entropy", epochs=1, batch_size=8, learning_rate=1e-3, early_stop_patience=0
    )

    orig_build = _torch_backends._build_resnet
    poisoned: list[str] = []

    def spy_build(spec, dropout=0.0):
        model = orig_build(spec, dropout=dropout)
        for name, buf in model.named_buffers():
            if name.endswith("running_mean"):
                with torch.no_grad():
                    buf[0] = float("nan")
                poisoned.append(name)
                break
        return model

    monkeypatch.setattr(_torch_backends, "_build_resnet", spy_build)

    with pytest.raises(TrainingDivergedError) as excinfo:
        TorchTrainBackend(output_root=str(out_root), device="cpu").train(
            ds, _divergence_arch(), cfg
        )

    message = str(excinfo.value)
    assert poisoned and poisoned[0] in message
    assert "num_batches_tracked" not in message
    assert not list(out_root.rglob("*.pt"))
    assert not out_root.exists()


def test_train_raises_when_a_run_both_times_out_and_diverges(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from dlens.tools._training import TrainingDivergedError

    ds = _tiny_dataset(tmp_path, n_per=10)
    out_root = tmp_path / "models"
    cfg = TrainingConfig(
        loss="cross_entropy", epochs=4, batch_size=8, learning_rate=1e-3, early_stop_patience=0
    )
    # 20 samples, batch_size 8 -> 3 batches per epoch; batch 4 is the first of epoch 2.
    _patch_diverging_loss(monkeypatch, diverge_from=4)
    ticks = iter([1.0, 12.0])
    monkeypatch.setattr(
        "dlens.tools._torch_backends.time", SimpleNamespace(monotonic=lambda: next(ticks))
    )

    with pytest.raises(TrainingDivergedError) as excinfo:
        TorchTrainBackend(output_root=str(out_root), device="cpu").train(
            ds, _divergence_arch(), cfg, deadline=10.0
        )

    assert "epoch 2/4" in str(excinfo.value)
    assert not list(out_root.rglob("*.pt"))
    assert not out_root.exists()


_FINITE_BASELINE = {
    "train_accuracy": 0.5,
    "holdout_accuracy": 0.5,
    "best_epoch": 1.0,
}


def test_finite_run_metrics_are_unchanged(tmp_path: Path):
    ds = _tiny_dataset(tmp_path, n_per=10)
    cfg = TrainingConfig(
        loss="cross_entropy", epochs=2, batch_size=8, learning_rate=1e-3, early_stop_patience=3
    )

    tr = TorchTrainBackend(output_root=str(tmp_path / "models"), device="cpu").train(
        ds, _divergence_arch(), cfg
    )

    assert sorted(tr.metrics) == ["best_epoch", "final_loss", "holdout_accuracy", "train_accuracy"]
    assert tr.epochs_run == 2
    assert Path(tr.weights_path).exists()
    assert tr.metrics["train_accuracy"] == pytest.approx(_FINITE_BASELINE["train_accuracy"])
    assert tr.metrics["holdout_accuracy"] == pytest.approx(_FINITE_BASELINE["holdout_accuracy"])
    assert tr.metrics["best_epoch"] == _FINITE_BASELINE["best_epoch"]
    assert math.isfinite(tr.metrics["final_loss"])


def test_check_device_rejects_a_mistyped_or_unsupported_name():
    for bad in ("gpu", "CPU", "cpu:0", "cuda:zero", ""):
        with pytest.raises(ValueError, match="device must be cpu, cuda, cuda:<index> or mps"):
            TorchTrainBackend(output_root="models", device=bad)
        with pytest.raises(ValueError, match="device must be cpu, cuda, cuda:<index> or mps"):
            TorchInferBackend(device=bad)


def test_check_device_rejects_cuda_when_it_is_not_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for bad in ("cuda", "cuda:0"):
        with pytest.raises(ValueError, match="CUDA isn't available"):
            TorchTrainBackend(output_root="models", device=bad)
        with pytest.raises(ValueError, match="CUDA isn't available"):
            TorchInferBackend(device=bad)


def test_check_device_rejects_mps_when_it_is_not_available(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="MPS isn't available"):
        TorchInferBackend(device="mps")


def test_check_device_leaves_automatic_selection_and_cpu_alone():
    assert check_device(None) is None
    assert check_device("cpu") is None
    assert TorchTrainBackend(output_root="models", device=None)._device_override is None
    assert TorchInferBackend(device="cpu")._device_override == "cpu"


def test_check_device_compares_the_value_exactly_as_given():
    # torch does not strip the string either, so a padded value must fail here,
    # at construction, rather than later inside train().
    for padded in (" cpu ", "cpu ", " cpu"):
        with pytest.raises(ValueError, match="device must be cpu, cuda, cuda:<index> or mps"):
            TorchTrainBackend(output_root="models", device=padded)
        with pytest.raises(ValueError, match="device must be cpu, cuda, cuda:<index> or mps"):
            TorchInferBackend(device=padded)


def test_check_device_rejects_cuda_indices_torch_itself_would_reject(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for bad in ("cuda:01", "cuda:\u0660", "cuda:1.0", "cuda:-1", "cuda:"):
        with pytest.raises(ValueError, match="device must be cpu, cuda, cuda:<index> or mps"):
            TorchInferBackend(device=bad)


def test_check_device_rejects_a_cuda_index_that_is_not_there(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="only 1 CUDA device"):
        TorchTrainBackend(output_root="models", device="cuda:1")
    with pytest.raises(ValueError, match="only 1 CUDA device"):
        TorchInferBackend(device="cuda:1")
    assert TorchInferBackend(device="cuda:0")._device_override == "cuda:0"


def test_check_device_imports_torch_only_when_it_has_to(monkeypatch):
    import dlens.tools._torch_backends as backends

    def boom():
        raise AssertionError("torch must not be imported here")

    monkeypatch.setattr(backends, "_require_torch", boom)
    assert backends.check_device(None) is None
    assert backends.check_device("cpu") is None
    with pytest.raises(ValueError, match="device must be cpu, cuda, cuda:<index> or mps"):
        backends.check_device("gpu")
# --------------------------------------------------------------------------- #
# augment_mode: one flip/rotation per batch (default) or per image (#744)
# --------------------------------------------------------------------------- #


def _one_bright_pixel_dataset(tmp_path: Path, shape=(8, 8), n_per: int = 16) -> DatasetRef:
    """Identical images with one bright off-centre pixel: each flip/rotation moves it."""
    image = np.zeros(shape, dtype=np.float32)
    image[0, 1] = 1.0
    for c in ("a", "b"):
        for i in range(n_per):
            np.save(tmp_path / f"{c}_{i:04d}.npy", image)
    return DatasetRef(
        root=str(tmp_path), class_names=["a", "b"], image_shape=shape, num_samples=2 * n_per
    )


def _tiny_cnn(shape) -> ArchitectureSpec:
    return ArchitectureSpec(
        name="cnn_tiny", family=ArchFamily.CNN, input_shape=shape, channels=1,
        num_classes=2, depths=[1, 1], widths=[8, 16],
    )


def _train_recording_batches(monkeypatch, backend, ds, arch, cfg):
    """Train, and return the result and every training batch the model received."""
    import dlens.tools._torch_backends as tb

    batches: list[torch.Tensor] = []
    real_build = tb._build_resnet

    def recording_build(a, dropout=0.0):
        model = real_build(a, dropout=dropout)
        model.register_forward_pre_hook(
            lambda m, args: batches.append(args[0].detach().cpu().clone()) if m.training else None
        )
        return model

    with monkeypatch.context() as mp:
        mp.setattr(tb, "_build_resnet", recording_build)
        return backend.train(ds, arch, cfg), batches


def _bright_positions(batch: torch.Tensor) -> set[tuple[int, int]]:
    return {
        tuple(int(v) for v in np.unravel_index(int(x[0].argmax()), tuple(x[0].shape)))
        for x in batch
    }


def test_augment_mode_batch_is_the_default_and_shares_one_transform(tmp_path: Path, monkeypatch):
    ds = _one_bright_pixel_dataset(tmp_path)
    backend = TorchTrainBackend(output_root=str(tmp_path / "out"), device="cpu", seed=0)
    assert backend.augment_mode == "batch"

    tr, batches = _train_recording_batches(
        monkeypatch, backend, ds, _tiny_cnn((8, 8)), _cfg(batch_size=16, augment=True)
    )

    assert batches and all(len(_bright_positions(b)) == 1 for b in batches)
    assert tr.provenance is not None and tr.provenance.augment_mode == "batch"
    # Default payloads stay as they were before the option existed.
    assert "augment_mode" not in tr.provenance.model_dump()
    ckpt = torch.load(tr.weights_path, map_location="cpu", weights_only=False)
    assert "augment_mode" not in ckpt["provenance"]


@pytest.mark.parametrize("rng_isolation", [False, True])
def test_augment_mode_sample_transforms_each_image(
    tmp_path: Path, monkeypatch, rng_isolation: bool
):
    ds = _one_bright_pixel_dataset(tmp_path)
    backend = TorchTrainBackend(
        output_root=str(tmp_path / "out"), device="cpu", seed=0,
        rng_isolation=rng_isolation, augment_mode="sample",
    )

    tr, batches = _train_recording_batches(
        monkeypatch, backend, ds, _tiny_cnn((8, 8)), _cfg(batch_size=16, augment=True)
    )

    assert batches and all(tuple(b.shape) == (16, 1, 8, 8) for b in batches)
    assert all(len(_bright_positions(b)) > 1 for b in batches)
    assert tr.provenance is not None and tr.provenance.augment_mode == "sample"
    ckpt = torch.load(tr.weights_path, map_location="cpu", weights_only=False)
    assert ckpt["provenance"]["augment_mode"] == "sample"


@pytest.mark.parametrize("rng_isolation", [False, True])
def test_augment_mode_batch_keeps_todays_draws_and_weights(
    tmp_path: Path, monkeypatch, rng_isolation: bool
):
    from dlens.tools._torch_backends import _derive_stream_seed

    ds = _tiny_dataset(tmp_path, n_per=6)
    arch, cfg = _cnn(), _cfg(dropout=0.3, augment=True, early_stop_patience=1)

    def _obs(tag: str, **kwargs):
        backend = TorchTrainBackend(
            output_root=str(tmp_path / tag), device="cpu", seed=0,
            rng_isolation=rng_isolation, **kwargs,
        )
        return _observe_backend_train(monkeypatch, backend, ds, arch, cfg)

    default, explicit = _obs("default"), _obs("batch", augment_mode="batch")
    _assert_state_dicts_equal(explicit["final_sd"], default["final_sd"])
    assert explicit["aug_decisions"] == default["aug_decisions"]

    # One flip, one flip and one rotation per batch, drawn as before #744.
    if rng_isolation:
        gen = torch.Generator(device="cpu").manual_seed(_derive_stream_seed(0, "augmentation"))
        expected = [
            tuple(int(torch.randint(0, high, (1,), generator=gen)) for high in (2, 2, 4))
            for _ in default["aug_decisions"]
        ]
    else:
        ref = _legacy_reference_train(ds, arch, cfg, seed=0)
        _assert_state_dicts_equal(default["final_sd"], ref["final_sd"])
        expected = ref["aug_decisions"]
    assert default["aug_decisions"] and default["aug_decisions"] == expected


def test_augment_mode_sample_with_rng_isolation_reproduces_with_the_same_seed(
    tmp_path: Path, monkeypatch
):
    ds = _one_bright_pixel_dataset(tmp_path)
    arch, cfg = _tiny_cnn((8, 8)), _cfg(batch_size=16, augment=True)

    def _run(tag: str, seed: int):
        backend = TorchTrainBackend(
            output_root=str(tmp_path / tag), device="cpu", seed=seed,
            rng_isolation=True, augment_mode="sample",
        )
        tr, batches = _train_recording_batches(monkeypatch, backend, ds, arch, cfg)
        ckpt = torch.load(tr.weights_path, map_location="cpu", weights_only=False)
        return ckpt["state_dict"], batches

    sd_a, batches_a = _run("a", 0)
    sd_b, batches_b = _run("b", 0)
    _, batches_other = _run("c", 1)

    _assert_state_dicts_equal(sd_b, sd_a)
    assert batches_a and len(batches_b) == len(batches_a)
    assert all(torch.equal(b, a) for a, b in zip(batches_a, batches_b))
    assert any(not torch.equal(c, a) for a, c in zip(batches_a, batches_other))


def test_augment_mode_sample_draws_from_the_isolated_augmentation_stream(
    tmp_path: Path, monkeypatch
):
    from dlens.tools._torch_backends import _derive_stream_seed

    ds, arch = _one_bright_pixel_dataset(tmp_path), _tiny_cnn((8, 8))

    def _batches(tag: str, augment: bool):
        backend = TorchTrainBackend(
            output_root=str(tmp_path / tag), device="cpu", seed=0,
            rng_isolation=True, augment_mode="sample",
        )
        cfg = _cfg(batch_size=16, augment=augment)
        return _train_recording_batches(monkeypatch, backend, ds, arch, cfg)[1]

    # Every image is identical, so one unaugmented image is the input to every transform.
    image = _batches("plain", augment=False)[0][0]
    batches = _batches("augmented", augment=True)

    gen = torch.Generator(device="cpu").manual_seed(_derive_stream_seed(0, "augmentation"))
    assert batches
    for batch in batches:
        hflip, vflip, turns = (
            torch.randint(0, high, (len(batch),), generator=gen).tolist() for high in (2, 2, 4)
        )
        for i, actual in enumerate(batch):
            expected = torch.flip(image, dims=[2]) if hflip[i] else image
            expected = torch.flip(expected, dims=[1]) if vflip[i] else expected
            assert torch.equal(actual, torch.rot90(expected, k=turns[i], dims=[1, 2]))


@pytest.mark.parametrize(("shape", "n_orientations"), [((8, 8), 8), ((8, 12), 4)])
def test_augment_mode_sample_uses_every_orientation_about_equally(
    tmp_path: Path, monkeypatch, shape, n_orientations: int
):
    ds = _one_bright_pixel_dataset(tmp_path, shape=shape, n_per=128)
    backend = TorchTrainBackend(
        output_root=str(tmp_path / "out"), device="cpu", seed=0,
        rng_isolation=True, augment_mode="sample",
    )

    _, batches = _train_recording_batches(
        monkeypatch, backend, ds, _tiny_cnn(shape), _cfg(batch_size=64, epochs=4, augment=True)
    )

    # 1024 images; the bright pixel lands somewhere different for each orientation.
    images = torch.cat(batches)
    _, counts = images.flatten(1).argmax(dim=1).unique(return_counts=True)
    assert len(images) == 1024 and len(counts) == n_orientations
    share = counts / len(images) * n_orientations  # 1.0 means equally often
    assert share.min() > 0.65 and share.max() < 1.35


def test_augment_mode_sample_keeps_non_square_images_their_shape(tmp_path: Path, monkeypatch):
    ds = _one_bright_pixel_dataset(tmp_path, shape=(8, 12))
    backend = TorchTrainBackend(
        output_root=str(tmp_path / "out"), device="cpu", seed=0, augment_mode="sample"
    )

    _, batches = _train_recording_batches(
        monkeypatch, backend, ds, _tiny_cnn((8, 12)), _cfg(batch_size=16, augment=True)
    )

    assert batches and all(tuple(b.shape[-2:]) == (8, 12) for b in batches)
    assert all(len(_bright_positions(b)) > 1 for b in batches)


@pytest.mark.parametrize("rng_isolation", [False, True])
@pytest.mark.parametrize("shape", [(8, 12), (12, 8)])
def test_augment_mode_batch_keeps_non_square_images_their_shape(
    tmp_path: Path, monkeypatch, shape, rng_isolation: bool
):
    h, w = shape
    ds = _one_bright_pixel_dataset(tmp_path, shape=shape, n_per=128)
    backend = TorchTrainBackend(
        output_root=str(tmp_path / "out"), device="cpu", seed=0, rng_isolation=rng_isolation
    )

    _, batches = _train_recording_batches(
        monkeypatch, backend, ds, _tiny_cnn(shape), _cfg(batch_size=32, epochs=4, augment=True)
    )

    # Flips and a 180-degree turn can only move the pixel at (0, 1) to these corners.
    corners = {(0, 1), (0, w - 2), (h - 1, 1), (h - 1, w - 2)}
    seen: set[tuple[int, int]] = set()
    assert batches
    for batch in batches:
        assert tuple(batch.shape[-2:]) == shape
        positions = _bright_positions(batch)
        # One transform per batch, so every image in the batch has the same orientation.
        assert len(positions) == 1
        # An odd turn moves the pixel outside the four corners, e.g. to (1, 0).
        assert positions <= corners
        seen |= positions
    # More than one orientation appears, so a fix that turns all augmentation off fails.
    assert len(seen) > 1


@pytest.mark.parametrize("rng_isolation", [False, True])
def test_augment_mode_batch_still_draws_quarter_turns_on_square_images(
    tmp_path: Path, monkeypatch, rng_isolation: bool
):
    ds = _one_bright_pixel_dataset(tmp_path, shape=(8, 8), n_per=128)
    backend = TorchTrainBackend(
        output_root=str(tmp_path / "out"), device="cpu", seed=0, rng_isolation=rng_isolation
    )

    _, batches = _train_recording_batches(
        monkeypatch, backend, ds, _tiny_cnn((8, 8)), _cfg(batch_size=32, epochs=4, augment=True)
    )

    # The four corners come from flips alone; the other four positions need a 90 or 270 turn.
    corners = {(0, 1), (0, 6), (7, 1), (7, 6)}
    seen: set[tuple[int, int]] = set()
    assert batches
    for batch in batches:
        positions = _bright_positions(batch)
        assert len(positions) == 1
        seen |= positions
    assert any(position not in corners for position in seen)


def test_augment_mode_sample_without_augment_leaves_images_unchanged(tmp_path: Path, monkeypatch):
    ds = _one_bright_pixel_dataset(tmp_path)
    backend = TorchTrainBackend(
        output_root=str(tmp_path / "out"), device="cpu", seed=0, augment_mode="sample"
    )

    _, batches = _train_recording_batches(
        monkeypatch, backend, ds, _tiny_cnn((8, 8)), _cfg(batch_size=16, augment=False)
    )

    assert batches and all(_bright_positions(b) == {(0, 1)} for b in batches)


def test_augment_mode_rejects_unknown_value(tmp_path: Path):
    with pytest.raises(ValueError, match="augment_mode"):
        TorchTrainBackend(output_root=str(tmp_path), augment_mode="per_image")


        
        
@pytest.mark.parametrize("patience", [1, 2, 3])
def test_early_stopping_stops_patience_epochs_after_the_best_one(
    tmp_path: Path, patience: int
):
    # 16 images hold out 1, so holdout accuracy is 0 or 1 and sets
    # a new best at most twice, regardless of which image is held out.
    # A correct run stops by epoch 2 * patience + 1. The cap leaves room for a run
    # that waits one epoch too long to stop by itself, so the last assertion catches it.
    ds = _tiny_dataset(tmp_path)
    cfg = _cfg(
        epochs=2 * patience + 4,
        early_stop_patience=patience,
    )

    tr = TorchTrainBackend(
        output_root=str(tmp_path / "m"),
        device="cpu",
        seed=0,
    ).train(ds, _cnn(), cfg)

    assert tr.epochs_run < cfg.epochs, (
        "the run must stop early, not reach the epoch cap"
    )
    assert tr.epochs_run == tr.metrics["best_epoch"] + patience, (
        "training must stop exactly patience epochs after the best epoch"
    )


def test_infer_accuracy_is_the_share_of_correct_predictions(
    tmp_path: Path,
):
    # With 15 images the share of correct predictions can't be 0.5,
    # the one value where accuracy and error rate are equal.
    ds = _tiny_dataset(tmp_path, n_per=5, classes=("a", "b", "c"))
    arch = _cnn().model_copy(update={"num_classes": 3})

    tr = TorchTrainBackend(
        output_root=str(tmp_path / "m"),
        device="cpu",
        seed=0,
    ).train(
        ds,
        arch,
        _cfg(epochs=1, early_stop_patience=0),
    )

    ir = TorchInferBackend(device="cpu").infer(tr.weights_path, ds)

    assert len(ir.predictions) == len(ir.true_labels) == ir.num_samples == 15

    correct = sum(
        p == t
        for p, t in zip(ir.predictions, ir.true_labels, strict=True)
    )
    assert ir.accuracy == pytest.approx(correct / ir.num_samples)


def test_infer_rejects_overflowing_finite_checkpoint(tmp_path: Path):
    ds = _tiny_dataset(tmp_path, n_per=2)
    arch = _cnn()
    trained = TorchTrainBackend(output_root=str(tmp_path / "m"), device="cpu").train(
        ds, arch, _cfg(epochs=1, early_stop_patience=0)
    )
    checkpoint = torch.load(trained.weights_path, map_location="cpu", weights_only=True)
    model = build_model(arch)
    model.load_state_dict(checkpoint["state_dict"])
    norm = [layer for layer in model if isinstance(layer, torch.nn.BatchNorm2d)][-1]
    classifier = model[-1]
    with torch.no_grad():
        norm.weight.zero_()
        norm.bias.fill_(1.0)
        classifier.weight.zero_()
        classifier.bias.copy_(torch.tensor([0.0, 1.0]))
    checkpoint["state_dict"] = model.state_dict()
    torch.save(checkpoint, trained.weights_path)

    infer = TorchInferBackend(device="cpu")
    result = infer.infer(trained.weights_path, ds)
    expected = torch.softmax(torch.tensor([0.0, 1.0]), dim=0).tolist()
    assert result.probabilities == [expected] * ds.num_samples
    assert result.predictions == [1] * ds.num_samples
    assert result.accuracy == 0.5

    with torch.no_grad():
        classifier.weight[0].fill_(3e38)
    assert all(torch.isfinite(value).all() for value in model.state_dict().values())
    checkpoint["state_dict"] = model.state_dict()
    torch.save(checkpoint, trained.weights_path)
    with pytest.raises(
        ValueError,
        match=r"Non-finite inference outputs for 4 sample\(s\); first affected sample index: 0",
    ):
        infer.infer(trained.weights_path, ds)


def test_infer_nonfinite_logits_report_dataset_index(tmp_path: Path, monkeypatch):
    from dlens.tools import _torch_backends

    ds = _tiny_dataset(tmp_path, n_per=2)
    arch = _cnn()
    model = build_model(arch)
    weights = tmp_path / "model.pt"
    torch.save(
        {
            "architecture": arch.model_dump(mode="json"),
            "state_dict": model.state_dict(),
            "mean": 0.0,
            "std": 1.0,
        },
        weights,
    )
    x = np.zeros((260, 1, 16, 16), dtype=np.float32)
    y = np.arange(260) % 2
    monkeypatch.setattr(_torch_backends, "_load_images", lambda ref: (x, y))
    monkeypatch.setattr(_torch_backends, "_build_resnet", lambda *args, **kwargs: model)

    def forward(batch):
        logits = torch.zeros((len(batch), 2), device=batch.device)
        if len(batch) == 4:
            logits[1, 0] = float("nan")
            logits[3, 1] = float("inf")
        return logits

    monkeypatch.setattr(model, "forward", forward)
    with pytest.raises(
        ValueError,
        match=r"Non-finite inference outputs for 2 sample\(s\); first affected sample index: 257",
    ):
        TorchInferBackend(device="cpu").infer(str(weights), ds)


def _patch_step_overflow(monkeypatch, overflow_on_step: int) -> dict[str, object]:
    """Poison the first model parameter to NaN right after opt.step() call ``overflow_on_step``."""
    from dlens.tools import _torch_backends

    real_build_opt = _torch_backends._build_optimizer
    state: dict[str, object] = {"calls": 0, "poisoned": None}

    def wrapped_build_opt(torch_mod, model, config):
        opt = real_build_opt(torch_mod, model, config)

        def post_step(_opt, _args, _kwargs):
            state["calls"] = int(state["calls"]) + 1
            if state["calls"] == overflow_on_step:
                name, param = next(model.named_parameters())
                with torch_mod.no_grad():
                    param.fill_(float("nan"))
                state["poisoned"] = name

        opt.register_step_post_hook(post_step)
        return opt

    monkeypatch.setattr(_torch_backends, "_build_optimizer", wrapped_build_opt)
    return state


def _bias_holdout_toward_class_zero_trap(monkeypatch) -> None:
    """Hold out class-0 samples and bias logits toward class 1 so epoch 1 scores 0.0.

    If a later epoch's NaN weights are evaluated instead of caught, argmax(NaN)
    predicts class 0 for every holdout sample (fake holdout_accuracy=1.0) and
    overwrites the healthy epoch-1 best_state.
    """
    from dlens.tools import _torch_backends

    monkeypatch.setattr(
        _torch_backends,
        "_holdout_split",
        lambda y, n_hold, num_classes, seed: (
            np.array([0, 1], dtype=np.int64),
            np.arange(2, len(y), dtype=np.int64),
        ),
    )
    orig_build = _torch_backends._build_resnet

    def biased_build(spec, dropout=0.0):
        model = orig_build(spec, dropout=dropout)
        with torch.no_grad():
            model[-1].bias.copy_(torch.tensor([-10.0, 10.0]))
        return model

    monkeypatch.setattr(_torch_backends, "_build_resnet", biased_build)


def test_train_restores_finite_best_state_when_step_overflows_on_finite_loss_epoch(
    tmp_path: Path, monkeypatch
):
    ds = _tiny_dataset(tmp_path, n_per=10)
    out_root = tmp_path / "models"
    cfg = TrainingConfig(
        loss="cross_entropy", epochs=3, batch_size=8, learning_rate=1e-3, early_stop_patience=3
    )
    _bias_holdout_toward_class_zero_trap(monkeypatch)
    # 18 training samples after holdout, batch_size=8 -> 3 batches/epoch; step 6 is epoch 2's last batch.
    step_state = _patch_step_overflow(monkeypatch, overflow_on_step=6)

    tr = TorchTrainBackend(output_root=str(out_root), device="cpu").train(
        ds, _divergence_arch(), cfg
    )

    assert step_state["calls"] == 6
    assert tr.epochs_run == 2
    assert tr.metrics["best_epoch"] == 1.0
    assert np.isfinite(tr.metrics["final_loss"])
    saved = torch.load(tr.weights_path, map_location="cpu", weights_only=True)["state_dict"]
    assert all(
        bool(torch.isfinite(v).all()) for v in saved.values() if v.is_floating_point()
    )


def test_train_recovers_best_state_when_step_overflows_on_final_epoch(
    tmp_path: Path, monkeypatch
):
    ds = _tiny_dataset(tmp_path, n_per=10)
    out_root = tmp_path / "models"
    cfg = TrainingConfig(
        loss="cross_entropy", epochs=2, batch_size=8, learning_rate=1e-3, early_stop_patience=3
    )
    _bias_holdout_toward_class_zero_trap(monkeypatch)
    # Step 6 is the final batch of the final scheduled epoch (epoch 2/2).
    _patch_step_overflow(monkeypatch, overflow_on_step=6)

    tr = TorchTrainBackend(output_root=str(out_root), device="cpu").train(
        ds, _divergence_arch(), cfg
    )

    assert tr.epochs_run == 2
    assert tr.metrics["best_epoch"] == 1.0
    saved = torch.load(tr.weights_path, map_location="cpu", weights_only=True)["state_dict"]
    assert all(
        bool(torch.isfinite(v).all()) for v in saved.values() if v.is_floating_point()
    )


def test_train_stops_immediately_when_step_overflows_without_early_stopping(
    tmp_path: Path, monkeypatch
):
    from dlens.tools._training import TrainingDivergedError

    ds = _tiny_dataset(tmp_path, n_per=10)
    out_root = tmp_path / "models"
    cfg = TrainingConfig(
        loss="cross_entropy", epochs=3, batch_size=8, learning_rate=1e-3, early_stop_patience=0
    )
    # 20 training samples, batch_size=8 -> 3 batches/epoch; step 3 is epoch 1's last batch.
    step_state = _patch_step_overflow(monkeypatch, overflow_on_step=3)

    with pytest.raises(TrainingDivergedError) as excinfo:
        TorchTrainBackend(output_root=str(out_root), device="cpu").train(
            ds, _divergence_arch(), cfg
        )

    assert step_state["calls"] == 3
    assert "epoch 1/3" in str(excinfo.value)
    assert str(step_state["poisoned"]) in str(excinfo.value)
    assert not list(out_root.rglob("*.pt"))


def _patch_eval_scores_to_nan(monkeypatch, only_pass: int | None = None) -> None:
    """Make the model's scores NaN in eval mode, while its weights stay finite.

    ``only_pass`` limits this to one eval-mode forward pass, counted from 1.
    """
    from dlens.tools import _torch_backends

    real_build = _torch_backends._build_resnet
    passes = {"eval": 0}

    def build(spec, dropout=0.0):
        model = real_build(spec, dropout=dropout)

        def scores_to_nan(module, _inputs, scores):
            if module.training:
                return scores
            passes["eval"] += 1
            if only_pass is not None and passes["eval"] != only_pass:
                return scores
            return torch.full_like(scores, float("nan"))

        model.register_forward_hook(scores_to_nan)
        return model

    monkeypatch.setattr(_torch_backends, "_build_resnet", build)


def test_train_keeps_best_epoch_when_holdout_scores_are_not_finite(tmp_path: Path, monkeypatch, capsys):
    ds = _tiny_dataset(tmp_path, n_per=10)
    out_root = tmp_path / "models"
    cfg = TrainingConfig(
        loss="cross_entropy", epochs=3, batch_size=8, learning_rate=1e-3, early_stop_patience=3
    )
    _bias_holdout_toward_class_zero_trap(monkeypatch)
    _patch_eval_scores_to_nan(monkeypatch, only_pass=2)

    tr = TorchTrainBackend(output_root=str(out_root), device="cpu").train(
        ds, _divergence_arch(), cfg
    )

    assert tr.epochs_run == 2
    assert tr.metrics["best_epoch"] == 1.0
    assert tr.metrics["holdout_accuracy"] == 0.0
    assert "(the model's scores are not finite); restoring epoch 1" in capsys.readouterr().out


def test_train_saves_nothing_when_final_scores_are_not_finite(tmp_path: Path, monkeypatch):
    from dlens.tools._training import TrainingDivergedError

    ds = _tiny_dataset(tmp_path, n_per=10)
    out_root = tmp_path / "models"
    cfg = TrainingConfig(
        loss="cross_entropy", epochs=1, batch_size=8, early_stop_patience=0
    )
    _patch_eval_scores_to_nan(monkeypatch)

    with pytest.raises(TrainingDivergedError, match="epoch 1/1: the model's scores are not finite"):
        TorchTrainBackend(output_root=str(out_root), device="cpu").train(
            ds, _divergence_arch(), cfg
        )

    assert not list(out_root.rglob("*.pt"))


def test_train_raises_when_first_holdout_scores_are_not_finite(tmp_path: Path, monkeypatch):
    from dlens.tools._training import TrainingDivergedError

    ds = _tiny_dataset(tmp_path, n_per=10)
    out_root = tmp_path / "models"
    cfg = TrainingConfig(
        loss="cross_entropy", epochs=3, batch_size=8, early_stop_patience=3
    )
    _patch_eval_scores_to_nan(monkeypatch, only_pass=1)

    with pytest.raises(TrainingDivergedError, match="epoch 1/3: the model's scores are not finite"):
        TorchTrainBackend(output_root=str(out_root), device="cpu").train(
            ds, _divergence_arch(), cfg
        )

    assert not list(out_root.rglob("*.pt"))
