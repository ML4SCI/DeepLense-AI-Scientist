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
    # Set intentionally stale running buffers
    with torch.no_grad():
        model.bn1.running_mean.fill_(5.0)
        model.bn1.running_var.fill_(9.0)
        model.bn2.running_mean.fill_(-3.0)
        model.bn2.running_var.fill_(0.2)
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


def test_misclassification_overlap_exact_and_chance():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    preds = {
        "a": np.array([1, 1, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]),  # misses 2/4 class 0
        "b": np.array([1, 0, 2, 0, 1, 1, 1, 0, 2, 2, 2, 2]),  # misses 2/4 class 0 (1 shared), 1/4 class 1
    }
    res = rbn.misclassification_overlap_matrix(preds, labels, ["no_sub", "cdm", "axion"])
    c0 = res["pairs"]["a__b"]["no_sub"]
    assert c0["n"] == 4
    assert c0["errors_a"] == 2
    assert c0["errors_b"] == 2
    assert c0["shared_errors"] == 1
    assert c0["expected_shared_chance"] == pytest.approx(1.0)
    assert c0["excess_over_chance"] == pytest.approx(0.0)
    assert c0["jaccard"] == pytest.approx(1 / 3)
    assert res["pairs"]["a__b"]["axion"]["jaccard"] is None
    assert res["pairs"]["a__b"]["all"]["shared_errors"] == 1
    assert res["pairs"]["a__b"]["all"]["expected_shared_chance"] == pytest.approx(2 * 3 / 12)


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


def test_replay_schedule_matches_real_trainer_loop():
    from torch.utils.data import DataLoader, TensorDataset

    n_samples, epochs, batch_size, base_seed = 1800, 25, 32, 1
    imgs = np.arange(n_samples * 16, dtype=np.float32).reshape(n_samples, 1, 4, 4)

    # Mirror dlens.tools._torch_backends with rng_isolation=True, augment_mode='batch'
    data_gen = torch.Generator(device="cpu").manual_seed(rbn.derive_stream_seed(base_seed, "data_order"))
    aug_gen = torch.Generator(device="cpu").manual_seed(rbn.derive_stream_seed(base_seed, "augmentation"))
    loader = DataLoader(
        TensorDataset(torch.from_numpy(imgs)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=data_gen,
    )
    ref_batches = []
    for ep in range(epochs):
        cur = []
        for (xb,) in loader:
            if int(torch.randint(0, 2, (1,), generator=aug_gen)) == 1:
                xb = torch.flip(xb, dims=[3])
            if int(torch.randint(0, 2, (1,), generator=aug_gen)) == 1:
                xb = torch.flip(xb, dims=[2])
            turns = int(torch.randint(0, 4, (1,), generator=aug_gen))
            xb = torch.rot90(xb, k=turns, dims=[2, 3])
            cur.append(xb)
        if ep == epochs - 1:
            ref_batches = cur

    sched = rbn.trainer_epoch_schedule(n_samples, base_seed=base_seed, epochs=epochs, batch_size=batch_size)
    assert len(sched) == len(ref_batches) == 57
    for step, ref_xb in zip(sched, ref_batches):
        xb = torch.as_tensor(imgs[step["indices"]])
        xb_aug = rbn.apply_batch_turn(xb, hflip=step["hflip"], vflip=step["vflip"], turns=step["turns"])
        assert torch.equal(xb_aug, ref_xb)


def test_replay_last_epoch_bn_preserves_weights_and_distinguishes_turns():
    torch.manual_seed(7)
    model = TinyBNNet().eval()
    # Set intentionally distinct saved buffers so reset_stats=False differs from True
    with torch.no_grad():
        model.bn1.running_mean.fill_(10.0)
        model.bn1.running_var.fill_(4.0)
    rng = np.random.default_rng(11)
    imgs = rng.normal(loc=0.0, scale=0.5, size=(180, 1, 8, 8)).astype(np.float32)
    imgs[:, :, :, :4] += 5.0
    before = rbn.snapshot_state(model)

    # Default EMA mode: momentum=0.1, no reset (matches trainer)
    recal_turns, sched_t = rbn.replay_last_epoch_bn(
        model, imgs, base_seed=1, epochs=3, batch_size=32, apply_turns=True
    )
    recal_up, sched_u = rbn.replay_last_epoch_bn(
        model, imgs, base_seed=1, epochs=3, batch_size=32, apply_turns=False
    )
    recal_plain, _ = rbn.replay_last_epoch_bn(
        model, imgs, base_seed=1, epochs=3, batch_size=32, apply_turns=True, reset_stats=True, momentum=None
    )
    assert len(sched_t) == len(sched_u) == 6
    rbn.assert_non_buffer_weights_identical(before, rbn.snapshot_state(recal_turns))
    rbn.assert_non_buffer_weights_identical(before, rbn.snapshot_state(recal_up))
    rbn.assert_non_buffer_weights_identical(before, rbn.snapshot_state(recal_plain))
    assert not torch.allclose(recal_turns.bn1.running_mean, before["bn1.running_mean"], atol=1e-4)
    assert not torch.allclose(recal_turns.bn1.running_mean, recal_up.bn1.running_mean, atol=1e-4)
    assert not torch.allclose(recal_turns.bn1.running_mean, recal_plain.bn1.running_mean, atol=1e-4)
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
