"""Real torch backends on a tiny dataset (skipped if torch isn't installed)."""

from __future__ import annotations

from pathlib import Path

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

    ds = _tiny_dataset(tmp_path, n_per=20)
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
    rng = np.random.default_rng(0)

    for name in ("a_0000", "a_0001", "b_0000"):
        np.save(
            tmp_path / f"{name}.npy",
            rng.random((16, 16)).astype(np.float32),
        )

    ds = DatasetRef(
        root=str(tmp_path),
        class_names=["a", "b"],
        image_shape=(16, 16),
        num_samples=3,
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

    with pytest.raises(RuntimeError, match=r"holdout.*\['b'\]"):
        backend.train(ds, arch, cfg)

    assert not output_root.exists()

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
