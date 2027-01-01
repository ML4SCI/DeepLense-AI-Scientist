"""Offline unit tests for #783 training-free BatchNorm recalibration prep."""
from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch
import torch.nn as nn

from scripts import recalibrate_bn as rbn  # noqa: E402


class TinyBNNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(4)
        self.drop = nn.Dropout(p=0.5)
        self.conv2 = nn.Conv2d(4, 6, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(6)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(6, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.drop(x)
        x = torch.relu(self.bn2(self.conv2(x)))
        return self.fc(self.pool(x).flatten(1))


def _make_model_and_data():
    torch.manual_seed(0)
    model = TinyBNNet().eval()
    # Set intentionally stale running buffers matching real 25-epoch checkpoints (num_batches_tracked=1425)
    with torch.no_grad():
        model.bn1.running_mean.fill_(5.0)
        model.bn1.running_var.fill_(9.0)
        model.bn1.num_batches_tracked.fill_(1425)
        model.bn2.running_mean.fill_(-3.0)
        model.bn2.running_var.fill_(0.2)
        model.bn2.num_batches_tracked.fill_(1425)
    rng = np.random.default_rng(42)
    # Deliberate unequal tail batch when batch_size=16 (4*16 + 2 = 66)
    imgs = rng.normal(loc=0.5, scale=1.5, size=(66, 1, 8, 8)).astype(np.float32)
    # Give tail 2 images a very different mean so cumulative vs exact diverges clearly
    imgs[-2:] += 20.0
    return model, imgs


def test_cumulative_preserves_weights_and_updates_buffers():
    model, imgs = _make_model_and_data()
    before = rbn.snapshot_state(model)
    recal = rbn.recalibrate_bn_cumulative(model, imgs, batch_size=16)
    after = rbn.snapshot_state(recal)

    # All learned weights including BN affine weight/bias are bit-identical
    rbn.assert_non_buffer_weights_identical(before, after)
    assert torch.equal(before["bn1.weight"], after["bn1.weight"])
    assert torch.equal(before["bn1.bias"], after["bn1.bias"])
    assert torch.equal(before["conv1.weight"], after["conv1.weight"])
    assert torch.equal(before["fc.weight"], after["fc.weight"])

    # Original model is untouched (cloned before recalibration)
    assert torch.equal(model.bn1.running_mean, before["bn1.running_mean"])

    # Running buffers actually changed and tracked all 5 batches (4*16 + 2)
    drift = rbn.bn_buffer_drift(before, after)
    assert len(drift) == 2
    assert drift[0]["mean_l2"] > 0.5
    assert drift[0]["var_l2"] > 0.5
    assert drift[0]["num_batches_after"] == 5

    # Dropout stayed in eval mode (deterministic outputs)
    x = torch.as_tensor(imgs[:4])
    assert torch.equal(recal(x), recal(x))


def test_exact_population_matches_full_batch_and_differs_from_tail_cumulative():
    model, imgs = _make_model_and_data()
    exact = rbn.recalibrate_bn_exact_population(model, imgs, batch_size=16)
    cum = rbn.recalibrate_bn_cumulative(model, imgs, batch_size=16)

    # Ground-truth bn1 moments over all 66 images
    with torch.no_grad():
        a1 = model.conv1(torch.as_tensor(imgs))
        gt_mean = a1.mean(dim=(0, 2, 3))
        gt_var_unbiased = a1.var(dim=(0, 2, 3), unbiased=True)

    assert torch.allclose(exact.bn1.running_mean, gt_mean, atol=1e-5, rtol=1e-5)
    assert torch.allclose(exact.bn1.running_var, gt_var_unbiased, atol=1e-4, rtol=1e-4)

    # Unequal tail batch shifts cumulative average away from exact population mean
    assert not torch.allclose(exact.bn1.running_mean, cum.bn1.running_mean, atol=0.1)


def test_wrong_checkpoint_hash_rejected_before_output(tmp_path: pathlib.Path):
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"fake-checkpoint-bytes")
    orig_sha = rbn.sha256_file(ckpt)
    out_dir = tmp_path / "must_not_exist"

    with pytest.raises(ValueError, match="SHA-256"):
        rbn.verify_checkpoint_hash(ckpt, "0" * 64)
        out_dir.mkdir()

    assert not out_dir.exists()
    assert rbn.sha256_file(ckpt) == orig_sha


def test_train_mode_diagnostic_does_not_mutate_buffers():
    model, imgs = _make_model_and_data()
    before = rbn.snapshot_state(model)
    logits = rbn.train_mode_diagnostic(model, imgs, batch_size=16)
    after = rbn.snapshot_state(model)

    assert logits.shape == (len(imgs), 3)
    for k in before:
        assert torch.equal(before[k], after[k]), f"Buffer {k} mutated!"


def test_d4_augment_array_shape():
    imgs = np.zeros((3, 1, 8, 8), dtype=np.float32)
    aug = rbn.d4_augment_array(imgs)
    assert aug.shape == (24, 1, 8, 8)


def test_primary_equal_eight_batches_of_225():
    model, _ = _make_model_and_data()
    rng = np.random.default_rng(123)
    imgs = rng.normal(size=(1800, 1, 4, 4)).astype(np.float32)
    recal = rbn.recalibrate_bn_cumulative(model, imgs, batch_size=225, shuffle_seed=783)
    assert int(recal.bn1.num_batches_tracked) == 8
    assert int(recal.bn2.num_batches_tracked) == 8


def test_replay_schedule_matches_real_trainer_loop(tmp_path: pathlib.Path, monkeypatch):
    """Compare trainer_epoch_schedule directly against TorchTrainBackend.train() (rng_isolation=False)."""
    from dlens.schemas._downstream import DatasetRef
    from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig
    from dlens.tools._torch_backends import TorchTrainBackend, _load_images, _normalization_stats, _normalize_images

    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    rng = np.random.default_rng(7)
    for cls in ("no_sub", "cdm", "axion"):
        for i in range(6):
            arr = rng.normal(size=(8, 8)).astype(np.float32)
            # Tag each image uniquely in corner so batch order & orientation are unambiguous
            arr[0, 0] = 100.0 + (0 if cls == "no_sub" else 20 if cls == "cdm" else 40) + i
            np.save(ds_dir / f"{cls}_{i:03d}.npy", arr)

    ref = DatasetRef(
        root=str(ds_dir),
        class_names=("no_sub", "cdm", "axion"),
        num_samples=18,
        image_shape=(8, 8),
        format="npy",
    )
    arch = ArchitectureSpec(
        name="tiny_cnn",
        family="cnn",
        channels=1,
        num_classes=3,
        input_shape=(8, 8),
        depths=[1, 1],
        widths=[8, 16],
    )
    cfg = TrainingConfig(
        epochs=3,
        batch_size=5,
        learning_rate=1e-3,
        loss="cross_entropy",
        augment=True,
        dropout=0.0,
        early_stop_patience=0,
    )

    seen_batches: list[torch.Tensor] = []
    real_rot90 = torch.rot90

    def _spy_rot90(inp, *args, **kwargs):
        out = real_rot90(inp, *args, **kwargs)
        seen_batches.append(out.detach().cpu().clone())
        return out

    monkeypatch.setattr(torch, "rot90", _spy_rot90)
    TorchTrainBackend(
        output_root=str(tmp_path / "out"), device="cpu", seed=1, rng_isolation=False
    ).train(ref, arch, cfg)
    monkeypatch.setattr(torch, "rot90", real_rot90)

    # 18 images, bs=5 -> 4 batches/epoch -> last epoch is last 4 batches
    raw_x, _ = _load_images(ref)
    mean, std = _normalization_stats(raw_x)
    norm_x = _normalize_images(raw_x, mean, std)

    sched = rbn.trainer_epoch_schedule(
        len(norm_x),
        base_seed=1,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        architecture=arch,
        dropout=cfg.dropout,
        rng_isolation=False,
    )
    last_epoch_real = seen_batches[-len(sched) :]
    assert len(sched) == 4
    for step, real_xb in zip(sched, last_epoch_real):
        xb = torch.as_tensor(norm_x[step["indices"]])
        xb_aug = rbn.apply_batch_turn(xb, hflip=step["hflip"], vflip=step["vflip"], turns=step["turns"])
        assert torch.equal(xb_aug, real_xb)


def test_hand_computed_rebn_primary_mean_checks_reset_and_permutation():
    """Verify bn1.running_mean equals exact hand-computed average over permuted batches."""
    model = TinyBNNet().eval()
    with torch.no_grad():
        # Identity-like single-channel conv so bn1 sees input values directly on channel 0
        model.conv1.weight.zero_()
        model.conv1.weight[0, 0, 1, 1] = 1.0
        model.bn1.running_mean.fill_(99.0)
        model.bn1.num_batches_tracked.fill_(1425)
    # 6 constant-value images -> permutation changes batch means noticeably with bs=2
    vals = np.array([0.0, 2.0, 10.0, 20.0, 100.0, 200.0], dtype=np.float32)
    imgs = np.zeros((6, 1, 4, 4), dtype=np.float32)
    for i, v in enumerate(vals):
        imgs[i, 0, :, :] = v
    # Verify permutation actually differs from identity for seed 783
    perm = np.random.default_rng(783).permutation(6)
    assert not np.array_equal(perm, np.arange(6))
    # For equal batch sizes (2,2,2), average of batch means == overall mean; test UNEQUAL (bs=4 -> 4,2)
    # so permutation genuinely shifts the cumulative average!
    b0_mean = vals[perm[:4]].mean()
    b1_mean = vals[perm[4:]].mean()
    expected_perm = 0.5 * (b0_mean + b1_mean)
    unperm = 0.5 * (vals[:4].mean() + vals[4:].mean())
    assert abs(expected_perm - unperm) > 1.0

    recal = rbn.recalibrate_bn_cumulative(model, imgs, batch_size=4, shuffle_seed=783)
    assert float(recal.bn1.running_mean[0]) == pytest.approx(expected_perm, abs=1e-4)
    assert int(recal.bn1.num_batches_tracked) == 2


def test_hand_computed_replay_ema_mean_checks_order_and_no_reset():
    """Verify replay bn1.running_mean matches exact momentum=0.1 EMA from saved buffer in order."""
    model = TinyBNNet().eval()
    with torch.no_grad():
        model.conv1.weight.zero_()
        model.conv1.weight[0, 0, 1, 1] = 1.0
        model.bn1.running_mean.fill_(50.0)
        model.bn1.num_batches_tracked.fill_(1425)
    vals = np.array([1.0, 5.0, 25.0, 250.0, 2.0, 10.0], dtype=np.float32)
    imgs = np.zeros((6, 1, 4, 4), dtype=np.float32)
    for i, v in enumerate(vals):
        imgs[i, 0, :, :] = v

    recal, sched = rbn.replay_last_epoch_bn(
        model,
        imgs,
        base_seed=1,
        epochs=1,
        batch_size=3,
        apply_turns=False,
        reset_stats=False,
        momentum=0.1,
        rng_isolation=True,
    )
    assert len(sched) == 2
    expected = 50.0
    for step in sched:
        expected = 0.9 * expected + 0.1 * float(vals[step["indices"]].mean())
    reversed_expected = 50.0
    for step in reversed(sched):
        reversed_expected = 0.9 * reversed_expected + 0.1 * float(vals[step["indices"]].mean())
    assert abs(expected - reversed_expected) > 0.5
    assert float(recal.bn1.running_mean[0]) == pytest.approx(expected, abs=1e-4)
    assert int(recal.bn1.num_batches_tracked) == 1427


def test_replay_last_epoch_bn_preserves_weights_and_distinguishes_turns():
    torch.manual_seed(7)
    model = TinyBNNet().eval()
    # Set intentionally distinct saved buffers with realistic num_batches_tracked=1425
    with torch.no_grad():
        model.bn1.running_mean.fill_(10.0)
        model.bn1.running_var.fill_(4.0)
        model.bn1.num_batches_tracked.fill_(1425)
    rng = np.random.default_rng(11)
    imgs = rng.normal(loc=0.0, scale=0.5, size=(180, 1, 8, 8)).astype(np.float32)
    imgs[:, :, :, :4] += 5.0
    before = rbn.snapshot_state(model)

    # Default EMA mode: momentum=0.1, no reset (matches trainer)
    recal_turns, sched_t = rbn.replay_last_epoch_bn(
        model, imgs, base_seed=1, epochs=3, batch_size=32, apply_turns=True, rng_isolation=True
    )
    recal_up, sched_u = rbn.replay_last_epoch_bn(
        model, imgs, base_seed=1, epochs=3, batch_size=32, apply_turns=False, rng_isolation=True
    )
    recal_plain, _ = rbn.replay_last_epoch_bn(
        model, imgs, base_seed=1, epochs=3, batch_size=32, apply_turns=True,
        reset_stats=True, momentum=None, rng_isolation=True,
    )
    assert len(sched_t) == len(sched_u) == 6
    rbn.assert_non_buffer_weights_identical(before, rbn.snapshot_state(recal_turns))
    rbn.assert_non_buffer_weights_identical(before, rbn.snapshot_state(recal_up))
    rbn.assert_non_buffer_weights_identical(before, rbn.snapshot_state(recal_plain))
    assert not torch.allclose(recal_turns.bn1.running_mean, before["bn1.running_mean"], atol=1e-4)
    assert not torch.allclose(recal_turns.bn1.running_mean, recal_up.bn1.running_mean, atol=1e-4)
    assert not torch.allclose(recal_turns.bn1.running_mean, recal_plain.bn1.running_mean, atol=1e-4)
    assert int(recal_turns.bn1.num_batches_tracked) == 1431
    assert int(recal_plain.bn1.num_batches_tracked) == 6


def test_classify_replay_outcome_thresholds():
    assert rbn.classify_replay_outcome(0.65, 0.64, 0.85) == "wrong_orientation"
    assert rbn.classify_replay_outcome(0.65, 0.74, 0.85) == "lagging_averages"
    assert rbn.classify_replay_outcome(0.65, 0.69, 0.75) == "unclear"
    assert rbn.classify_replay_outcome(0.85, 0.85, 0.87) == "unclear"


def test_cli_runner_rejects_bad_hash_before_output(tmp_path: pathlib.Path):
    import json
    from scripts import run_model1_bn_recalibration as runner

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    ckpt = ckpt_dir / "cnn_medium_s4_seed0.pt"
    ckpt.write_bytes(b"not-real")
    hashes = tmp_path / "hashes.json"
    hashes.write_text(json.dumps({"0": "a" * 64}))
    out_dir = tmp_path / "out_must_not_exist"

    with pytest.raises(ValueError, match="SHA-256"):
        runner.main([
            "--repo-root", str(tmp_path),
            "--raw-root", str(tmp_path),
            "--train-dir", str(tmp_path),
            "--checkpoints-dir", str(ckpt_dir),
            "--hashes-json", str(hashes),
            "--out-dir", str(out_dir),
            "--seeds", "0",
        ])
    assert not out_dir.exists()
