"""Training-free BatchNorm recalibration and diagnostic helpers for ML4SCI #783.

Designed to plug directly into ``scripts/run_model1_calibration_seeds.py`` (#717 / #785)
for all ORIG checkpoint checks, split verification, calibration metrics, and Student-t
seed intervals — zero duplicate evaluator logic and zero gradient updates.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint_hash(path: Path, expected_sha256: str) -> str:
    """Fail-closed SHA-256 check; raises before any model load or output creation."""
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    got = sha256_file(path)
    if got != expected_sha256.lower().strip():
        raise ValueError(f"{path.name}: SHA-256 {got} != expected {expected_sha256}")
    return got


def _bn_layers(model: Any) -> list[tuple[str, Any]]:
    import torch.nn as nn

    return [
        (name, m)
        for name, m in model.named_modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
    ]


def snapshot_state(model: Any) -> dict[str, Any]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def assert_non_buffer_weights_identical(before_sd: dict[str, Any], after_sd: dict[str, Any]) -> None:
    """Assert every learnable parameter (incl. BN affine weight/bias) is bit-identical."""
    import torch

    buffer_suffixes = (".running_mean", ".running_var", ".num_batches_tracked")
    assert set(before_sd) == set(after_sd), "state_dict keys changed"
    for k in before_sd:
        if k.endswith(buffer_suffixes) or k in ("running_mean", "running_var", "num_batches_tracked"):
            continue
        if not torch.equal(before_sd[k], after_sd[k]):
            raise AssertionError(f"Parameter {k!r} changed during training-free recalibration!")


def bn_buffer_drift(before_sd: dict[str, Any], after_sd: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute per-layer L2 and relative drift of running_mean and running_var."""
    import torch

    out = []
    for k in sorted(before_sd):
        if not k.endswith(".running_mean") and k != "running_mean":
            continue
        prefix = k[: -len("running_mean")]
        rm_b, rm_a = before_sd[k].float(), after_sd[k].float()
        rv_b, rv_a = before_sd[prefix + "running_var"].float(), after_sd[prefix + "running_var"].float()
        mean_l2 = float(torch.linalg.norm(rm_a - rm_b))
        mean_ref = float(torch.linalg.norm(rm_b))
        var_l2 = float(torch.linalg.norm(rv_a - rv_b))
        var_ref = float(torch.linalg.norm(rv_b))
        out.append({
            "layer": prefix.rstrip(".") or "<root>",
            "mean_l2": mean_l2,
            "mean_rel": mean_l2 / max(mean_ref, 1e-12),
            "var_l2": var_l2,
            "var_rel": var_l2 / max(var_ref, 1e-12),
            "num_batches_before": int(before_sd[prefix + "num_batches_tracked"]),
            "num_batches_after": int(after_sd[prefix + "num_batches_tracked"]),
        })
    return out


_SEED_MASK_63 = (1 << 63) - 1


def derive_stream_seed(base_seed: int, stream: str) -> int:
    """Match ``dlens.tools._torch_backends._derive_stream_seed`` exactly."""
    payload = f"{int(base_seed)}:{stream}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & _SEED_MASK_63


def trainer_epoch_schedule(
    n_samples: int,
    *,
    base_seed: int,
    epochs: int = 25,
    batch_size: int = 32,
    is_square: bool = True,
) -> list[dict[str, Any]]:
    """Return exact (batch_indices, hflip, vflip, turns) for the final training epoch.

    Mirrors ``dlens.tools._torch_backends`` with ``rng_isolation=True`` and
    ``augment_mode='batch'``: independent CPU generators seeded with
    ``derive_stream_seed(base_seed, 'data_order')`` and ``'augmentation'``.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    if n_samples < 1 or epochs < 1 or batch_size < 1:
        raise ValueError(f"Invalid schedule args: n={n_samples}, epochs={epochs}, bs={batch_size}")

    single_last = batch_size > 1 and (n_samples % batch_size) == 1
    data_gen = torch.Generator(device="cpu").manual_seed(derive_stream_seed(base_seed, "data_order"))
    aug_gen = torch.Generator(device="cpu").manual_seed(derive_stream_seed(base_seed, "augmentation"))
    loader = DataLoader(
        TensorDataset(torch.arange(n_samples, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=single_last,
        generator=data_gen,
    )

    last_epoch: list[dict[str, Any]] = []
    for epoch in range(epochs):
        cur: list[dict[str, Any]] = []
        for (idx_batch,) in loader:
            hflip = int(torch.randint(0, 2, (1,), generator=aug_gen)) == 1
            vflip = int(torch.randint(0, 2, (1,), generator=aug_gen)) == 1
            if is_square:
                turns = int(torch.randint(0, 4, (1,), generator=aug_gen))
            else:
                turns = int(torch.randint(0, 2, (1,), generator=aug_gen)) * 2
            cur.append({
                "indices": idx_batch.numpy().copy(),
                "hflip": hflip,
                "vflip": vflip,
                "turns": turns,
            })
        if epoch == epochs - 1:
            last_epoch = cur
    return last_epoch


def apply_batch_turn(batch: Any, *, hflip: bool, vflip: bool, turns: int) -> Any:
    """Apply ``_augment`` flip/rotation operations matching ``_torch_backends._augment``."""
    import torch

    xb = batch
    if hflip:
        xb = torch.flip(xb, dims=[3])
    if vflip:
        xb = torch.flip(xb, dims=[2])
    return torch.rot90(xb, k=turns, dims=[2, 3])


def classify_replay_outcome(
    orig_acc: float,
    turns_acc: float,
    upright_acc: float,
    *,
    close_tol: float = 0.03,
    better_tol: float = 0.05,
) -> str:
    """Apply the pre-specified #783 replay reading thresholds.

    - ``wrong_orientation``: ``|turns - orig| <= close_tol`` and ``upright - orig >= better_tol``.
    - ``lagging_averages``: ``turns - orig >= better_tol``.
    - ``unclear``: any other pattern.
    """
    d_turns = turns_acc - orig_acc
    d_upright = upright_acc - orig_acc
    if abs(d_turns) <= close_tol and d_upright >= better_tol:
        return "wrong_orientation"
    if d_turns >= better_tol:
        return "lagging_averages"
    return "unclear"


def replay_last_epoch_bn(
    model: Any,
    images: np.ndarray,
    *,
    base_seed: int,
    epochs: int = 25,
    batch_size: int = 32,
    apply_turns: bool = True,
    reset_stats: bool = False,
    momentum: float | None = 0.1,
    device: str = "cpu",
) -> tuple[Any, list[dict[str, Any]]]:
    """Replay the trainer's exact final epoch through frozen final weights (#1195 control).

    Defaults match the trainer's EMA behavior (``reset_stats=False, momentum=0.1``),
    starting from the checkpoint's saved running averages and passing the 57 batches in
    order. ``images`` must be ordered exactly as ``dlens.tools._torch_backends._load_images``
    (``iter_class_files(root, ('no_sub', 'cdm', 'axion'))``). Keeps non-BN layers in eval
    mode and verifies all non-buffer parameters remain bit-identical.
    """
    import torch

    if images.ndim != 4:
        raise ValueError(f"Expected (N, C, H, W) images, got shape {images.shape}")

    before_sd = snapshot_state(model)
    recal = copy.deepcopy(model).to(device)
    recal.eval()
    bns = _bn_layers(recal)
    if not bns:
        raise ValueError("Model contains no BatchNorm layers")
    for _, bn in bns:
        if reset_stats:
            bn.reset_running_stats()
        bn.momentum = momentum
        bn.train()

    schedule = trainer_epoch_schedule(
        images.shape[0],
        base_seed=base_seed,
        epochs=epochs,
        batch_size=batch_size,
        is_square=(images.shape[-2] == images.shape[-1]),
    )
    with torch.no_grad():
        for step in schedule:
            xb = torch.as_tensor(images[step["indices"]], dtype=torch.float32, device=device)
            if apply_turns:
                xb = apply_batch_turn(
                    xb,
                    hflip=step["hflip"],
                    vflip=step["vflip"],
                    turns=step["turns"],
                )
            recal(xb)
    recal.eval()
    assert_non_buffer_weights_identical(before_sd, snapshot_state(recal))
    return recal, schedule


def d4_augment_array(images: np.ndarray) -> np.ndarray:
    """Deterministic full D4 expansion (8 orientations per image: 4 rotations x 2 flips)."""
    views = []
    for img in images:
        for k in range(4):
            rot = np.rot90(img, k=k, axes=(-2, -1))
            views.append(rot)
            views.append(np.flip(rot, axis=-1))
    return np.ascontiguousarray(np.stack(views, axis=0), dtype=np.float32)


def recalibrate_bn_cumulative(
    model: Any,
    images: np.ndarray,
    *,
    batch_size: int = 256,
    shuffle_seed: int | None = None,
    device: str = "cpu",
) -> Any:
    """Primary #783 recipe (RE-BN-primary) and cumulative mini-batch sensitivity controls.

    Clones ``model``, keeps non-BN layers (e.g., dropout) in eval mode, resets BN running
    stats with ``momentum=None`` (equal-weighted average of mini-batch moments), executes
    1 deterministic pass with ``torch.no_grad()``, and returns the cloned model in eval
    mode. Note: with an unequal final tail batch this differs from exact full-dataset
    population moments and omits between-batch mean variance (law of total variance).
    """
    import torch

    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if images.ndim != 4:
        raise ValueError(f"Expected (N, C, H, W) images, got shape {images.shape}")

    before_sd = snapshot_state(model)
    recal = copy.deepcopy(model).to(device)
    recal.eval()
    bns = _bn_layers(recal)
    if not bns:
        raise ValueError("Model contains no BatchNorm layers")
    for _, bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
        bn.train()

    n = images.shape[0]
    order = np.arange(n) if shuffle_seed is None else np.random.default_rng(shuffle_seed).permutation(n)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            batch = torch.as_tensor(images[idx], dtype=torch.float32, device=device)
            recal(batch)
    recal.eval()
    assert_non_buffer_weights_identical(before_sd, snapshot_state(recal))
    return recal


def recalibrate_bn_exact_population(
    model: Any,
    images: np.ndarray,
    *,
    batch_size: int = 256,
    device: str = "cpu",
) -> Any:
    """Sequential topological two-pass exact population moments per BN layer.

    Each BN layer is calibrated in execution order using the exact mean and variance
    across *all* ``N`` activations before forwarding to the next layer, preventing
    upstream mini-batch noise from contaminating downstream layers. Stores biased
    mean and Bessel-corrected variance (matching PyTorch BatchNorm running_var when
    N > 1; biased variance if N == 1).
    """
    import torch

    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if images.ndim != 4:
        raise ValueError(f"Expected (N, C, H, W) images, got shape {images.shape}")

    before_sd = snapshot_state(model)
    recal = copy.deepcopy(model).to(device)
    recal.eval()
    bns = _bn_layers(recal)
    if not bns:
        raise ValueError("Model contains no BatchNorm layers")

    # Discover exact topological order via one dry eval forward pass
    topo: list[tuple[str, Any]] = []
    seen: set[int] = set()
    handles = []
    for name, bn in bns:
        def _rec(_m, _i, _o, _name=name, _bn=bn):
            if id(_bn) not in seen:
                seen.add(id(_bn))
                topo.append((_name, _bn))
        handles.append(bn.register_forward_hook(_rec))
    with torch.no_grad():
        recal(torch.as_tensor(images[:1], dtype=torch.float32, device=device))
    for h in handles:
        h.remove()
    if len(topo) != len(bns):
        raise RuntimeError(f"Only reached {len(topo)}/{len(bns)} BatchNorm layers during forward pass")

    n = images.shape[0]
    for name, target_bn in topo:
        count = 0
        mean_c: torch.Tensor | None = None
        m2_c: torch.Tensor | None = None
        reduce_dims: tuple[int, ...] | None = None

        def _pre_hook(_m, inputs):
            nonlocal count, mean_c, m2_c, reduce_dims
            # On-device centered moments (Chan/Welford) avoid cancellation and copy only (C,) to CPU float64.
            x = inputs[0].detach()
            if reduce_dims is None:
                reduce_dims = (0,) + tuple(range(2, x.ndim))
            n_el = x.shape[0] * math.prod(x.shape[2:]) if x.ndim > 2 else x.shape[0]
            b_mean = x.mean(dim=reduce_dims)
            view_shape = (1, -1) + (1,) * (x.ndim - 2)
            b_m2 = ((x - b_mean.view(view_shape)) ** 2).sum(dim=reduce_dims)
            bm = b_mean.cpu().to(torch.float64)
            bm2 = b_m2.cpu().to(torch.float64)
            if count == 0:
                count = n_el
                mean_c = bm
                m2_c = bm2
            else:
                new_count = count + n_el
                delta = bm - mean_c
                mean_c = mean_c + delta * (n_el / new_count)
                m2_c = m2_c + bm2 + (delta * delta) * (count * n_el / new_count)
                count = new_count

        h = target_bn.register_forward_pre_hook(_pre_hook)
        try:
            with torch.no_grad():
                for start in range(0, n, batch_size):
                    batch = torch.as_tensor(images[start : start + batch_size], dtype=torch.float32, device=device)
                    recal(batch)
        finally:
            h.remove()

        assert mean_c is not None and m2_c is not None and count > 0
        mean = mean_c
        var_unbiased = torch.clamp(m2_c / (count - 1), min=0.0) if count > 1 else torch.zeros_like(m2_c)
        with torch.no_grad():
            target_bn.running_mean.copy_(mean.to(device=target_bn.running_mean.device, dtype=target_bn.running_mean.dtype))
            target_bn.running_var.copy_(var_unbiased.to(device=target_bn.running_var.device, dtype=target_bn.running_var.dtype))
            target_bn.num_batches_tracked.fill_(1)

    recal.eval()
    assert_non_buffer_weights_identical(before_sd, snapshot_state(recal))
    return recal


def train_mode_diagnostic(
    model: Any,
    val_images: np.ndarray,
    *,
    batch_size: int = 32,
    device: str = "cpu",
) -> np.ndarray:
    """Strictly diagnostic model.train() forward on a clone with track_running_stats=False.

    Uses evaluation-batch moments (batch-composition dependent, leaks eval distribution).
    Never report as held-out accuracy. Original model and running buffers are untouched.
    """
    import torch

    diag = copy.deepcopy(model).to(device)
    diag.eval()
    for _, bn in _bn_layers(diag):
        bn.track_running_stats = False
        bn.train()
    logits_list = []
    with torch.no_grad():
        for start in range(0, val_images.shape[0], batch_size):
            batch = torch.as_tensor(val_images[start : start + batch_size], dtype=torch.float32, device=device)
            logits_list.append(diag(batch).detach().cpu().numpy())
    return np.concatenate(logits_list, axis=0)


def misclassification_overlap_matrix(
    predictions_by_model: dict[str, np.ndarray],
    labels: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Pairwise error overlap across all model pairs, per class, vs. chance expectation.

    For each class ``c`` (with ``n_c`` samples) and ordered pair ``(a, b)``, computes:
    - ``errors_a``, ``errors_b``, ``shared_errors``
    - ``expected_shared_chance = errors_a * errors_b / n_c``
    - ``excess_over_chance = shared_errors - expected_shared_chance``
    - ``jaccard = shared_errors / union_errors`` (None if union == 0)
    """
    y = np.asarray(labels, dtype=np.int64)
    names = list(predictions_by_model.keys())
    out: dict[str, Any] = {"models": names, "classes": list(class_names), "pairs": {}}
    for i, a in enumerate(names):
        pa = np.asarray(predictions_by_model[a], dtype=np.int64)
        assert pa.shape == y.shape, f"{a}: shape {pa.shape} != {y.shape}"
        for b in names[i + 1 :]:
            pb = np.asarray(predictions_by_model[b], dtype=np.int64)
            assert pb.shape == y.shape, f"{b}: shape {pb.shape} != {y.shape}"
            pair_res = {}
            for ci, cname in enumerate(class_names):
                mask = y == ci
                nc = int(mask.sum())
                ea = pa[mask] != ci
                eb = pb[mask] != ci
                n_ea = int(ea.sum())
                n_eb = int(eb.sum())
                shared = int((ea & eb).sum())
                union = int((ea | eb).sum())
                expected = (n_ea * n_eb / nc) if nc else 0.0
                pair_res[cname] = {
                    "n": nc,
                    "errors_a": n_ea,
                    "errors_b": n_eb,
                    "shared_errors": shared,
                    "expected_shared_chance": expected,
                    "excess_over_chance": shared - expected,
                    "jaccard": (shared / union) if union else None,
                }
            # Overall across all classes
            ea_all = pa != y
            eb_all = pb != y
            n_ea, n_eb = int(ea_all.sum()), int(eb_all.sum())
            shared = int((ea_all & eb_all).sum())
            union = int((ea_all | eb_all).sum())
            expected = n_ea * n_eb / len(y) if len(y) else 0.0
            pair_res["all"] = {
                "n": int(len(y)),
                "errors_a": n_ea,
                "errors_b": n_eb,
                "shared_errors": shared,
                "expected_shared_chance": expected,
                "excess_over_chance": shared - expected,
                "jaccard": (shared / union) if union else None,
            }
            out["pairs"][f"{a}__{b}"] = pair_res
    return out
