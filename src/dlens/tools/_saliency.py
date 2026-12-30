"""Saliency for trained classifiers: Integrated Gradients, Grad-CAM and ring annuli.

Hand-written on top of torch autograd, with no saliency library.

* :func:`integrated_gradients` works for every family the backend builds (cnn,
  resnet, vit, mlpmixer, hybrid, equivariant). It only needs gradients with respect
  to the input, so patch embeddings, attention and the C4 group convolutions need no
  special handling. The path runs from ``baseline`` to the image in ``steps`` midpoint
  Riemann steps, and attributions are taken on the target class logit. Completeness
  (the attributions sum to ``f(image) - f(baseline)``) holds up to the Riemann error,
  and ``completeness_gap`` reports how far off it is. Read the gap against
  ``score - baseline_score``: when it is not small relative to that difference, the
  map is not converged and needs more steps. 256 steps is the default; on a real
  ResNet-34 checkpoint, 64 steps left one image's gap at 11.5 times its score
  difference, against 0.5 times at 256 and 0.11 times at 1024.
* :func:`grad_cam` is a cross-check for the plain convnets only (cnn, resnet). Its
  maps are coarse (the last feature map is upsampled), and it is not defined in a
  comparable way for the other families. :func:`gradcam_layer` picks the layer.
* :func:`annulus_mask` and :func:`annulus_share` give one number per image: the share
  of absolute attribution inside an annulus around the Einstein ring. It has no sign:
  a ring that lowers the score counts as much as one that raises it.
* :func:`randomized_model` and :func:`map_similarity` implement the
  randomised-weights sanity check (Adebayo et al., 2018): the same architecture with
  freshly initialised weights should give a different map. A high rank correlation
  between the trained and randomised maps means the map reflects the input or the
  architecture more than what the model learned.

An attribution's sign is relative to the baseline: along the path from the baseline to
the image, positive pixels add to the target logit and negative ones subtract from it.
That is not the effect of masking or isolating those pixels, which the map does not
measure. A blank baseline is not neutral. A classifier without a "nothing" class puts
the blank image in one of its classes too, often with high confidence. When an image
scores below the baseline, its map adds up to a negative number, so on balance it shows
what lowers the score. Read the sign together with ``score - baseline_score`` and the
class the model gives the baseline.

The null for the annulus share is the input, not a uniform map. IG multiplies the
path gradient by ``x - baseline``, so with a blank baseline every zero-count pixel
gets exactly zero attribution, and any IG map, even a random model's, follows where
the light is. The reference for an image is therefore the share of
``|x - baseline|`` inside the same annulus (``annulus_share(x - baseline, mask)``).
Even that ratio is not 1 for a model that learned nothing: on real Model I images a
randomised ResNet-34 gave IG-to-input ratios of 0.98 to 1.26. So compare a trained
model's ratio with the randomised model's ratio on the same images, not with 1. For the
same reason, compare maps by rank correlation over the pixels where
``x != baseline`` (``map_similarity(a, b, where=...)``): over all pixels the shared
zero set alone makes two unrelated maps look similar.

Inputs here are already normalised the way the model was trained
(``(image - mean) / std`` from the checkpoint); :func:`load_checkpoint` returns that
mean and std.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable
from typing import Any, Optional

import numpy as np

from dlens.tools._hashing import sha256_file as file_sha256  # noqa: F401  (re-exported)
from dlens.tools._rank_validity import spearman_rho

#: Families Grad-CAM is offered for (plain convnets).
GRADCAM_FAMILIES = ("cnn", "resnet")


def _require_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("Saliency requires PyTorch: uv pip install torch") from exc
    return torch


def _as_input(torch, image: Any, device) -> Any:
    x = torch.as_tensor(np.asarray(image, dtype=np.float32), device=device)
    if x.ndim != 2:
        raise ValueError(f"image must be 2-D (H, W), got shape {tuple(x.shape)}")
    return x[None, None]


def _device_of(model) -> Any:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return "cpu"


def _check_eval(model) -> None:
    if model.training:
        raise ValueError("model must be in eval mode (call model.eval()): BatchNorm and "
                         "dropout would otherwise change the map")


def _check_target(target: int, logits) -> None:
    n = logits.shape[1]
    if not isinstance(target, int) or isinstance(target, bool) or not 0 <= target < n:
        raise ValueError(f"target must be a class index in [0, {n}), got {target!r}")


# --------------------------------------------------------------------------- #
# Integrated Gradients
# --------------------------------------------------------------------------- #


def integrated_gradients(
    model,
    image: Any,
    target: int,
    *,
    baseline: Any = None,
    steps: int = 256,
    batch_size: int = 16,
) -> tuple[np.ndarray, dict[str, float]]:
    """Integrated Gradients of the ``target`` logit for one ``(H, W)`` image.

    ``baseline`` defaults to all zeros (in the model's normalised input space); pass
    the normalised blank image to start from an empty sky instead. The model must be
    in eval mode (``ValueError`` otherwise). Returns the ``(H, W)`` attribution map and a dict with
    ``score`` (target logit at the image), ``baseline_score`` and
    ``completeness_gap`` (``sum(attribution) - (score - baseline_score)``).
    """
    torch = _require_torch()
    _check_eval(model)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    device = _device_of(model)
    x = _as_input(torch, image, device)
    b = torch.zeros_like(x) if baseline is None else _as_input(torch, baseline, device)
    if b.shape != x.shape:
        raise ValueError(f"baseline shape {tuple(b.shape)} != image shape {tuple(x.shape)}")

    with torch.no_grad():
        ends = model(torch.cat([x, b]))
    _check_target(target, ends)
    score, baseline_score = float(ends[0, target]), float(ends[1, target])

    alphas = (torch.arange(steps, dtype=x.dtype, device=device) + 0.5) / steps
    total = torch.zeros_like(x)
    for i in range(0, steps, batch_size):
        a = alphas[i : i + batch_size].view(-1, 1, 1, 1)
        path = (b + a * (x - b)).requires_grad_(True)
        (grad,) = torch.autograd.grad(model(path)[:, target].sum(), path)
        total += grad.sum(0, keepdim=True)
    attribution = ((x - b) * total / steps)[0, 0].detach().cpu().numpy()
    gap = float(attribution.sum(dtype=np.float64)) - (score - baseline_score)
    return attribution, {
        "score": score,
        "baseline_score": baseline_score,
        "completeness_gap": gap,
    }


# --------------------------------------------------------------------------- #
# Grad-CAM (plain convnets only)
# --------------------------------------------------------------------------- #


def gradcam_layer(model, family: str):
    """The module whose output Grad-CAM uses: the last feature map before pooling.

    For ``cnn`` (a flat ``nn.Sequential``) that is the last ReLU; for ``resnet`` the
    last stage. Other families raise ``ValueError``.
    """
    torch = _require_torch()
    nn = torch.nn
    if family not in GRADCAM_FAMILIES:
        raise ValueError(f"Grad-CAM is only offered for {GRADCAM_FAMILIES}, got {family!r}")
    want = nn.ReLU if family == "cnn" else nn.Sequential
    found = [m for m in model.children() if isinstance(m, want)]
    if not found:
        raise ValueError(f"no {want.__name__} layer found in a {family} model")
    return found[-1]


def grad_cam(model, image: Any, target: int, layer) -> np.ndarray:
    """Grad-CAM map of the ``target`` logit, upsampled bilinearly to ``(H, W)``.

    The model must be in eval mode.
    """
    torch = _require_torch()
    _check_eval(model)
    x = _as_input(torch, image, _device_of(model)).requires_grad_(True)
    captured: dict[str, Any] = {}
    handle = layer.register_forward_hook(lambda _m, _i, out: captured.__setitem__("a", out))
    try:
        logits = model(x)
    finally:
        handle.remove()
    _check_target(target, logits)
    acts = captured["a"]
    (grad,) = torch.autograd.grad(logits[0, target], acts)
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * acts).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(
        cam, size=tuple(x.shape[-2:]), mode="bilinear", align_corners=False
    )
    return cam[0, 0].detach().cpu().numpy()


# --------------------------------------------------------------------------- #
# Ring annulus
# --------------------------------------------------------------------------- #


def annulus_mask(
    shape: tuple[int, int],
    radius_px: float,
    halfwidth_px: float,
    center: Optional[tuple[float, float]] = None,
) -> np.ndarray:
    """Boolean mask of pixels whose centre lies within ``halfwidth_px`` of the ring.

    The centre defaults to the middle of the image, ``((H - 1) / 2, (W - 1) / 2)``
    as ``(row, col)``, where the simulated lens sits.
    """
    for name, v in (("radius_px", radius_px), ("halfwidth_px", halfwidth_px)):
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{name} must be a finite number, got {v!r}")
    if radius_px < 0 or halfwidth_px <= 0:
        raise ValueError("radius_px must be >= 0 and halfwidth_px > 0")
    h, w = shape
    if center is None:
        cy, cx = (h - 1) / 2, (w - 1) / 2
    else:
        try:
            cy, cx = center
            valid = all(
                isinstance(v, numbers.Real)
                and not isinstance(v, bool)
                and math.isfinite(v)
                for v in (cy, cx)
            )
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(
                f"center must be a pair of two finite numbers, got {center!r}"
            )
    yy, xx = np.indices((h, w), dtype=np.float64)
    return np.abs(np.hypot(yy - cy, xx - cx) - radius_px) <= halfwidth_px


def annulus_share(attribution: Any, mask: np.ndarray) -> dict[str, Optional[float]]:
    """Share of absolute attribution inside ``mask``, and the mask's share of the area.

    Returns ``share`` (``None`` for an all-zero map) and ``area_fraction``. Compare
    ``share`` with the same quantity for ``x - baseline``, not with
    ``area_fraction``: see the module docstring. ``share`` doesn't show the direction;
    for that, sum the signed map inside ``mask``.
    """
    a = np.abs(np.asarray(attribution, dtype=np.float64))
    if mask.dtype != bool:
        raise ValueError(f"mask must have dtype bool, got {mask.dtype}")
    if a.shape != mask.shape:
        raise ValueError(f"attribution shape {a.shape} != mask shape {mask.shape}")
    if not np.isfinite(a).all():
        raise ValueError("attribution contains non-finite values")
    area = float(mask.mean())
    total = float(a.sum())
    share = float(a[mask].sum()) / total if total > 0 else None
    return {"share": share, "area_fraction": area}


# --------------------------------------------------------------------------- #
# Randomised-weights sanity check
# --------------------------------------------------------------------------- #


def randomized_model(build: Callable[[], Any], seed: int):
    """Build a freshly initialised copy of the architecture, in eval mode.

    ``build`` constructs the model (e.g. ``lambda: build_model(arch)``);
    the CPU default generator is seeded inside a forked RNG state. This
    preserves the caller's CPU RNG state without globally reseeding
    accelerator generators.
    """
    torch = _require_torch()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = build()
    return model.eval()


def map_similarity(a: Any, b: Any, where: Any = None) -> float:
    """Spearman rank correlation between the absolute values of two maps.

    ``where`` (a boolean array of the same shape) restricts it to those pixels, e.g.
    ``x != baseline``. ``nan`` when either map is constant there or fewer than two
    pixels are selected.
    """
    x = np.abs(np.asarray(a, dtype=np.float64))
    y = np.abs(np.asarray(b, dtype=np.float64))
    if x.shape != y.shape:
        raise ValueError(f"maps differ in shape: {x.shape} and {y.shape}")
    if where is not None:
        keep = np.asarray(where, dtype=bool)
        if keep.shape != x.shape:
            raise ValueError(f"where has shape {keep.shape}, maps have {x.shape}")
        x, y = x[keep], y[keep]
    return spearman_rho(x.ravel().tolist(), y.ravel().tolist())


def seed_from_digest(sha256_hex: str) -> int:
    """A 60-bit seed from a SHA-256 hex digest (e.g. of the checkpoint file).

    Training seeds are small integers (``run_multi_seed.py`` uses 0, 1, 2, ...), and
    the derived seed is spread evenly over 60 bits, so the chance it falls below, say,
    2**20 is 2**-40. Comparing a model with its own initial weights would make the
    check meaningless.
    """
    if len(sha256_hex) != 64:
        raise ValueError("expected a SHA-256 hex digest")
    return int(sha256_hex[:15], 16)


def load_image(path: Any, shape: tuple[int, int]) -> np.ndarray:
    """Read one image as ``float32``, the way ``_torch_backends._load_images`` does.

    The official axion files store ``[image, axion_mass]`` as an object array; the
    image is element 0. Raises ``ValueError`` on a non-real dtype, a wrong shape or
    non-finite pixels.
    """
    from dlens.tools._npy import load_npy

    item = load_npy(str(path))
    if item.dtype == object:
        if item.ndim != 1 or item.shape[0] == 0:
            raise ValueError(f"{path}: object array has no image (shape {item.shape})")
        item = np.asarray(item[0])
    if item.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{path}: expected a real numeric image, got {item.dtype}")
    if item.shape != tuple(shape):
        raise ValueError(f"{path}: expected shape {tuple(shape)}, got {item.shape}")
    with np.errstate(over="ignore"):
        image = item.astype(np.float32)
    if not np.isfinite(image).all():
        raise ValueError(f"{path}: image contains non-finite pixels")
    return image


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #


def load_checkpoint(weights_path: str, device: str = "cpu"):
    """Load a ``TorchTrainBackend`` checkpoint as an eval-mode model.

    Returns ``(model, arch, info)`` where ``info`` has ``mean``, ``std``,
    ``class_names`` and ``dropout`` from the checkpoint.
    """
    torch = _require_torch()
    from dlens.schemas._model_design import ArchitectureSpec
    from dlens.tools._torch_backends import build_model

    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    arch = ArchitectureSpec(**ckpt["architecture"])
    dropout = ckpt.get("dropout", 0.0)
    model = build_model(arch, dropout=dropout).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    info = {
        "mean": float(ckpt["mean"]),
        "std": float(ckpt["std"]),
        "class_names": list(ckpt["class_names"]) if ckpt.get("class_names") else None,
        "dropout": dropout,
    }
    return model, arch, info
