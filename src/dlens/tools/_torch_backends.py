# tools/_torch_backends.py
"""Real (torch) training and inference backends for the Train / Infer agents.

Builds a genuine CNN from the Model Design agent's ``ArchitectureSpec`` (a
from-scratch ResNet — no torchvision dependency, single-channel friendly), trains
it with the ``TrainingConfig`` hyperparameters on CUDA, MPS (Apple Silicon), or CPU, and
runs held-out inference from the saved checkpoint.

torch is imported lazily so the framework (and the offline test suite) works
without it; install with the ``training`` extra.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import math
import re
import time
import uuid
from pathlib import Path

import numpy as np

from dlens.schemas._downstream import DatasetRef, InferResult, TrainResult
from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig
from dlens.tools._hashing import sha256_file
from dlens.tools._npy import load_npy
from dlens.tools._provenance import make_provenance
from dlens.tools._dataset_discovery import iter_class_files
from dlens.tools._training import TrainingDivergedError, _check_class_coverage

_BLOCKS_BY_NAME = {"resnet18": (2, 2, 2, 2), "resnet34": (3, 4, 6, 3)}
_RNG_STREAMS = ("initialization", "data_order", "augmentation", "dropout")
_AUGMENT_MODES = ("batch", "sample")
_SEED_MASK_63 = (1 << 63) - 1


def _derive_stream_seed(base_seed: int, stream: str) -> int:
    """Derive a deterministic 63-bit non-negative seed for ``stream`` from ``base_seed``."""
    payload = f"{int(base_seed)}:{stream}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & _SEED_MASK_63


def _non_finite_state_names(torch, state_dict) -> list[str]:
    """Names of floating-point state-dict entries holding a NaN or an infinity."""
    names: list[str] = []
    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor) or not torch.is_floating_point(tensor):
            continue
        if not bool(torch.isfinite(tensor).all()):
            names.append(name)
    return names


def _divergence_detail(
    final_loss: float, bad_names: list[str], bad_scores: bool = False
) -> str:
    """Format non-finite loss, state-dict entries and/or scores for errors and logs."""
    detail = f"loss is {final_loss}" if not math.isfinite(final_loss) else ""
    if bad_names:
        shown = ", ".join(bad_names[:5])
        if len(bad_names) > 5:
            shown += f", ... ({len(bad_names)} entries)"
        detail = f"{detail}; " if detail else ""
        detail += f"non-finite state-dict entries: {shown}"
    if bad_scores:
        detail = f"{detail}; " if detail else ""
        detail += "the model's scores are not finite"
    return detail


def _fork_rng_devices(torch, device) -> list[int]:
    # Only include CUDA devices when CUDA is the target device or already
    # initialized, so CPU-only runs do not force CUDA context initialization.
    if hasattr(torch, "cuda") and (device.type == "cuda" or torch.cuda.is_initialized()):
        return list(range(torch.cuda.device_count()))
    return []


@contextmanager
def _fork_mps_rng(torch):
    # Save/restore MPS RNG directly via get_rng_state()/set_rng_state() rather
    # than fork_rng(..., device_type="mps"), which requires PyTorch >= 2.4.
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    mps = getattr(torch, "mps", None)
    if (
        mps_backend is None
        or not mps_backend.is_available()
        or mps is None
        or not (hasattr(mps, "get_rng_state") and hasattr(mps, "set_rng_state"))
    ):
        yield
        return
    state = mps.get_rng_state()
    try:
        yield
    finally:
        mps.set_rng_state(state)


def _build_model_isolated(
    torch, architecture: ArchitectureSpec, dropout: float, device, init_seed: int
):
    """Build and move the model using an isolated initialization RNG stream."""
    with ExitStack() as stack:
        stack.enter_context(torch.random.fork_rng(devices=_fork_rng_devices(torch, device)))
        if device.type == "mps":
            stack.enter_context(_fork_mps_rng(torch))
        torch.manual_seed(init_seed)
        return _build_resnet(architecture, dropout=dropout).to(device)


def _seed_dropout_rng(torch, device, dropout_seed: int) -> None:
    """Reseed global RNG after model construction so dropout uses its own stream.

    Because standard ``nn.Dropout`` reads PyTorch's process-global RNG rather
    than a ``torch.Generator``, isolated training leaves global CPU (and target
    accelerator) RNG seeded for dropout and does not restore the caller's
    pre-``train()`` global RNG state.
    """
    torch.manual_seed(dropout_seed)
    if device.type == "cuda" and hasattr(torch, "cuda"):
        torch.cuda.manual_seed_all(dropout_seed)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(dropout_seed)


def _require_torch():
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError(
            "The torch training backend requires PyTorch: uv pip install torch "
            "(or install the 'training' extra)."
        ) from exc
    import torch

    return torch


def _device(torch):
    """Select best available device: CUDA -> MPS -> CPU."""
    try:
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            return torch.device("cuda")
    except Exception:
        pass
    try:
        if (
            hasattr(torch, "backends")
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")
    except Exception:
        pass
    return torch.device("cpu")


# Exactly the `cuda:<index>` spellings torch accepts: no leading zeros and no
# non-ASCII digits, which `str.isdigit()` would let through.
_CUDA_DEVICE = re.compile(r"cuda:(?:0|[1-9][0-9]*)")


def check_device(device: str | None) -> None:
    """Reject a device string that is mistyped or not available on this machine.

    ``None`` keeps automatic selection (CUDA, then MPS, then CPU) exactly as it
    is. The accepted values are the ones the scripts' help texts name: ``cpu``,
    ``mps``, ``cuda`` and ``cuda:<index>``, compared exactly as given (torch does
    not strip either). ``cpu:0`` is refused because torch
    trains on it and then cannot restore a checkpoint tagged with it. Torch is
    imported only once a non-CPU device actually has to be checked.
    """
    if device is None:
        return
    if device == "cpu":
        return
    text = device
    if text != "mps" and text != "cuda" and not (
        isinstance(text, str) and _CUDA_DEVICE.fullmatch(text)
    ):
        raise ValueError(f"device must be cpu, cuda, cuda:<index> or mps, got {device!r}")
    torch = _require_torch()
    if text == "mps":
        available = (
            hasattr(torch, "backends")
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        )
        if not available:
            raise ValueError(
                f"device {text!r} was requested, but MPS isn't available on this machine"
            )
        return
    if not (hasattr(torch, "cuda") and torch.cuda.is_available()):
        raise ValueError(
            f"device {text!r} was requested, but CUDA isn't available on this machine"
        )
    if text != "cuda":
        index = int(text.split(":", 1)[1])
        count = torch.cuda.device_count()
        if index >= count:
            raise ValueError(
                f"device {text!r} was requested, but only {count} CUDA device(s) are visible"
            )


def build_model(arch: ArchitectureSpec, dropout: float = 0.0):
    """Build a real torch model from the spec (only BUILDABLE_FAMILIES).

    * ``resnet`` — BasicBlock ResNet; stages from ``depths``/``widths`` (falls back
      to the named preset, e.g. resnet18/resnet34, with classic widths).
    * ``cnn``    — VGG-like plain convnet: ``depths[i]`` 3x3 convs at ``widths[i]``
      channels per stage, followed by 2x2 max-pooling after every stage
      (including the final stage).
    * ``vit``, ``mlpmixer``, ``hybrid``, ``equivariant`` — delegated to
      ``dlens.tools._arch_families``; see that module for how depths/widths map.

    A Dropout layer is always present before the classifier (p=0 disables it) so
    checkpoint state_dict indices are stable regardless of the dropout setting.
    For ``vit``, ``hybrid`` and ``mlpmixer`` the same ``dropout`` also acts inside
    every block.
    """
    _require_torch()
    from torch import nn

    from dlens.schemas._model_design import ArchFamily

    if not arch.is_buildable():
        raise ValueError(f"Architecture family '{arch.family.value}' is not buildable.")

    num_classes = arch.num_classes or 2
    in_ch = arch.channels or 1
    if arch.depths is not None:
        blocks, widths = tuple(arch.depths), tuple(arch.widths)
    else:
        blocks = _BLOCKS_BY_NAME.get(arch.name.lower(), (2, 2, 2, 2))
        widths = (64, 128, 256, 512)[: len(blocks)]

    # Families beyond cnn/resnet live in _arch_families (vit, mlpmixer, hybrid,
    # equivariant). cnn/resnet stay here untouched: the published runs depend on
    # their exact behaviour.
    if arch.family not in (ArchFamily.CNN, ArchFamily.RESNET):
        from dlens.tools._arch_families import build_family

        return build_family(arch, dropout=dropout)

    if arch.family == ArchFamily.CNN:
        layers: list = []
        cin = in_ch
        for d, w in zip(blocks, widths):
            for _ in range(d):
                layers += [nn.Conv2d(cin, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w),
                           nn.ReLU(inplace=True)]
                cin = w
            layers.append(nn.MaxPool2d(2))
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                   nn.Linear(widths[-1], num_classes)]
        return nn.Sequential(*layers)

    class BasicBlock(nn.Module):
        def __init__(self, cin, cout, stride=1):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(cout)
            self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(cout)
            self.act = nn.ReLU(inplace=True)
            self.down = None
            if stride != 1 or cin != cout:
                self.down = nn.Sequential(
                    nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
                )

        def forward(self, x):
            idn = x if self.down is None else self.down(x)
            out = self.act(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return self.act(out + idn)

    def stage(cin, cout, n, stride):
        layers = [BasicBlock(cin, cout, stride)]
        layers += [BasicBlock(cout, cout) for _ in range(n - 1)]
        return nn.Sequential(*layers)

    stem = [
        nn.Conv2d(in_ch, widths[0], 7, 2, 3, bias=False),
        nn.BatchNorm2d(widths[0]),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(3, 2, 1),
    ]
    stages = []
    cin = widths[0]
    for s, (d, w) in enumerate(zip(blocks, widths)):
        stages.append(stage(cin, w, d, 1 if s == 0 else 2))
        cin = w
    head = [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(widths[-1], num_classes)]
    return nn.Sequential(*stem, *stages, *head)


# Backwards-compatible alias (train/infer call sites predate the cnn family).
_build_resnet = build_model


def _load_images(ref: DatasetRef) -> tuple[np.ndarray, np.ndarray]:
    """Load ``<class>_*.npy`` under ``ref.root`` into (X[N,1,H,W] float32, y[N])."""
    discovered = iter_class_files(ref.root, ref.class_names)
    _check_class_coverage(ref, [len(files) for _, files in discovered])
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for label, (_, files) in enumerate(discovered):
        for fp in files:
            item = load_npy(fp)
            if item.dtype == object:  # official axion files store [image, axion_mass]
                if item.ndim != 1 or item.shape[0] == 0:
                    raise ValueError(f"{fp}: object array has no image (shape {item.shape})")
                item = np.asarray(item[0])
            if item.dtype.kind not in ("i", "u", "f"):
                raise ValueError(f"{fp}: expected a real numeric image, got {item.dtype}")
            if item.shape != ref.image_shape:
                raise ValueError(f"{fp}: expected shape {ref.image_shape}, got {item.shape}")
            # A finite float64 pixel can overflow when converted to float32.
            with np.errstate(over="ignore"):
                image = item.astype(np.float32)
            if not np.isfinite(image).all():
                raise ValueError(f"{fp}: image contains non-finite pixels")
            xs.append(image)
            ys.append(label)
    if not xs:
        raise RuntimeError(f"No .npy samples under {ref.root!r} for {ref.class_names}.")
    x = np.stack(xs)[:, None, :, :]
    return x, np.asarray(ys, dtype=np.int64)


def _normalization_stats(images: np.ndarray) -> tuple[float, float]:
    # Preserve the float32 statistics used by published runs when finite.
    with np.errstate(over="ignore", invalid="ignore"):
        mean, std = float(images.mean()), float(images.std())
    if std == 0.0 or not (np.isfinite(mean) and np.isfinite(std)):
        mean, std = float(images.mean(dtype=np.float64)), float(images.std(dtype=np.float64))
    std = std or 1.0
    return mean, std


def _normalize_images(images: np.ndarray, mean: float, std: float) -> np.ndarray:
    with np.errstate(over="raise"):
        try:
            return (images - mean) / std
        except FloatingPointError:
            # Centering can overflow even when the final normalized values fit.
            return ((images.astype(np.float64) - mean) / std).astype(np.float32)


def _validate_input_shape(arch: ArchitectureSpec, dataset: DatasetRef) -> None:
    from dlens.schemas._model_design import ArchFamily

    if (
        arch.family in (ArchFamily.VIT, ArchFamily.MLPMIXER)
        and tuple(arch.input_shape) != tuple(dataset.image_shape)
    ):
        raise ValueError(
            f"{arch.family.value} architecture.input_shape {tuple(arch.input_shape)} "
            f"does not match dataset.image_shape {tuple(dataset.image_shape)}"
        )


def _build_optimizer(torch, model, config: TrainingConfig):
    """Build the PyTorch optimizer configured on ``TrainingConfig``."""
    kwargs = {"lr": config.learning_rate, "weight_decay": config.weight_decay}
    if config.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), **kwargs)
    if config.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), **kwargs)
    if config.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), momentum=0.9, **kwargs)
    raise ValueError(
        f"Unsupported optimizer {config.optimizer!r}; expected one of 'adamw', 'adam', 'sgd'."
    )


def _build_scheduler(torch, optimizer, config: TrainingConfig):
    """Build the PyTorch learning-rate scheduler configured on ``TrainingConfig``."""
    if config.lr_scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    if config.lr_scheduler == "none":
        return None
    raise ValueError(
        f"Unsupported lr_scheduler {config.lr_scheduler!r}; expected 'cosine' or 'none'."
    )


def _holdout_split(
    y: np.ndarray, n_hold: int, num_classes: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the (holdout, training) indices for early stopping.

    The holdout is the first ``n_hold`` indices of a seeded permutation. If that
    leaves a class with no training samples, the fallback walks the same
    permutation and skips any sample that would remove a class's last training
    sample, so the same seed always gives the same split. Raises
    ``RuntimeError`` when no holdout of ``n_hold`` samples can keep every class.
    """
    idx = np.random.default_rng(seed).permutation(len(y))
    hold, keep = idx[:n_hold], idx[n_hold:]
    if np.all(np.bincount(y[keep], minlength=num_classes) > 0):
        return hold, keep

    n_train = len(y) - n_hold
    if n_train < num_classes:
        raise RuntimeError(
            "No early-stopping holdout keeps a training sample of every class: "
            f"holding out {n_hold} of {len(y)} sample(s) leaves {n_train} for "
            f"{num_classes} classes."
        )
    remaining = np.bincount(y, minlength=num_classes)
    held: list[int] = []
    for i in idx:
        if len(held) == n_hold:
            break
        if remaining[y[i]] > 1:
            held.append(int(i))
            remaining[y[i]] -= 1
    held_set = set(held)
    keep = np.array([i for i in idx if int(i) not in held_set], dtype=idx.dtype)
    return np.array(held, dtype=idx.dtype), keep


class TorchTrainBackend:
    """Real CNN training driven by ArchitectureSpec + TrainingConfig."""

    name = "torch"

    def __init__(
        self,
        output_root: str = "models",
        device: str | None = None,
        seed: int = 0,
        rng_isolation: bool = False,
        augment_mode: str = "batch",
    ) -> None:
        check_device(device)
        if (
            isinstance(seed, bool)
            or not isinstance(seed, (int, np.integer))
            or seed < 0
        ):
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")
        if augment_mode not in _AUGMENT_MODES:
            raise ValueError(
                f"augment_mode must be one of {_AUGMENT_MODES}, got {augment_mode!r}"
            )
        self._output_root = output_root
        self._device_override = device
        # Training seed. Default 0 reproduces the original single-seed runs (incl.
        # the definitive paper run and the broadened architecture search); vary it
        # for multi-seed replication, where the spread across seeds IS the
        # measurement.
        self._seed = int(seed)
        self._rng_isolation = bool(rng_isolation)
        self._augment_mode = augment_mode

    @property
    def augment_mode(self) -> str:
        """How ``config.augment`` draws its flips and 90-degree rotations.

        ``"batch"`` (default, used by every published run) draws one transform and
        applies it to the whole batch. ``"sample"`` draws one per image, as the SR
        dataset does. For non-square images both modes rotate only by 0 or 180
        degrees, so every image in the batch keeps the same shape.

        Without ``rng_isolation``, ``"sample"`` also changes the data order and
        dropout draws, because it consumes the shared RNG differently. Compare the
        two modes with ``rng_isolation=True``.
        """
        return self._augment_mode

    @property
    def seed(self) -> int:
        """The training seed this backend was constructed with."""
        return self._seed

    @property
    def rng_isolation(self) -> bool:
        """Whether separate RNG streams are used for training components.

        When enabled, ``train()`` isolates initialization, DataLoader shuffling,
        and augmentation, and reseeds the process-global RNG for dropout after
        model construction (leaving the caller's global RNG modified). Dropout
        draws one number per mask element, so a width change before a dropout
        layer still shifts subsequent masks after the first batch (depth
        changes do not).
        """
        return self._rng_isolation

    def train(
        self,
        dataset: DatasetRef,
        architecture: ArchitectureSpec,
        config: TrainingConfig,
        *,
        deadline: float | None = None,
    ) -> TrainResult:
        """Train ``architecture`` on ``dataset``.

        ``deadline`` is a soft monotonic clock cutoff (`time.monotonic()`). It is
        checked only between epochs when ``epochs_run < config.epochs``, so an
        epoch that starts before ``deadline`` always finishes before stopping.
        When cut short, the best checkpoint seen so far is restored/saved if
        early stopping is enabled (otherwise the last completed epoch is saved),
        and ``metrics["timed_out"]`` is set to ``1.0``.
        """
        if dataset.num_classes < 2:
            raise ValueError(
                "Classification training requires at least two classes; "
                f"got {dataset.num_classes}."
            )
        if architecture.num_classes is None:
            architecture = architecture.model_copy(update={"num_classes": dataset.num_classes})
        elif architecture.num_classes != dataset.num_classes:
            raise ValueError(
                f"architecture.num_classes ({architecture.num_classes}) does not match "
                f"dataset.num_classes ({dataset.num_classes})"
            )
        if architecture.channels != 1:
            raise ValueError(
                f"architecture.channels ({architecture.channels}) does not match "
                f"the 1 channel produced by the dataset loader"
            )
        _validate_input_shape(architecture, dataset)
        if config.loss != "cross_entropy":
            raise ValueError(
                "TorchTrainBackend only supports 'cross_entropy' loss for classification "
                f"(got {config.loss!r})."
            )

        torch = _require_torch()
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        device = torch.device(self._device_override) if self._device_override else _device(torch)
        if not self._rng_isolation:
            # Legacy path: preserve exact original global RNG seeding and consumption.
            torch.manual_seed(self._seed)
        x, y = _load_images(dataset)
        counts = np.bincount(y, minlength=dataset.num_classes)
        missing = [
            name for name, count in zip(dataset.class_names, counts)
            if count == 0
        ]
        if missing:
            raise RuntimeError(
                f"No samples found under {dataset.root!r} "
                f"for class(es) {missing}."
            )

        # Early stopping: hold out a seeded 10% slice of TRAIN (never touches val/).
        # Tied to the same seed, so a given seed pairs identical splits across the
        # architectures being compared.
        es_x = es_y = None
        if config.early_stop_patience > 0:
            n_total = len(y)
            n_hold = max(1, n_total // 10)
            if n_total - n_hold < 1:
                raise ValueError(
                    f"Early stopping requires at least 2 training samples after the "
                    f"10% holdout split (got {n_total} sample(s), holdout={n_hold})."
                )
            hold, keep = _holdout_split(y, n_hold, dataset.num_classes, self._seed)
            es_x, es_y = x[hold], y[hold]
            x, y = x[keep], y[keep]
            counts = np.bincount(y, minlength=dataset.num_classes)
            missing = [
                name for name, count in zip(dataset.class_names, counts)
                if count == 0
            ]
            if missing:
                raise RuntimeError(
                    "No training samples remain after the holdout split "
                    f"for class(es) {missing}."
                )

        mean, std = _normalization_stats(x)
        x = _normalize_images(x, mean, std)
        if es_x is not None:
            es_x = _normalize_images(es_x, mean, std)

        # BatchNorm can't train on a one-sample batch (#227): drop a single-sample
        # last batch, but only when at least one full batch remains.
        single_last = len(y) % config.batch_size == 1
        if single_last and len(y) < config.batch_size:
            raise ValueError(
                f"Training needs at least 2 samples when batch_size > 1 "
                f"(got {len(y)} training sample)."
            )

        if self._rng_isolation:
            init_seed = _derive_stream_seed(self._seed, "initialization")
            data_order_seed = _derive_stream_seed(self._seed, "data_order")
            aug_seed = _derive_stream_seed(self._seed, "augmentation")
            dropout_seed = _derive_stream_seed(self._seed, "dropout")

            model = _build_model_isolated(
                torch, architecture, dropout=config.dropout, device=device, init_seed=init_seed
            )
            _seed_dropout_rng(torch, device, dropout_seed)
            data_generator = torch.Generator(device="cpu").manual_seed(data_order_seed)
            aug_generator = torch.Generator(device="cpu").manual_seed(aug_seed)
            loader = DataLoader(
                TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                batch_size=config.batch_size,
                shuffle=True,
                drop_last=single_last,
                generator=data_generator,
            )
        else:
            model = _build_resnet(architecture, dropout=config.dropout).to(device)
            aug_generator = None
            loader = DataLoader(
                TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                batch_size=config.batch_size, shuffle=True, drop_last=single_last,
            )

        opt = _build_optimizer(torch, model, config)
        sched = _build_scheduler(torch, opt, config)
        loss_fn = nn.CrossEntropyLoss()

        def _augment(xb):
            # Lensing images tolerate flips/90-degree rotations (orientation symmetry).
            aug_kwargs = {"generator": aug_generator} if aug_generator is not None else {}
            if int(torch.randint(0, 2, (1,), **aug_kwargs)) == 1:
                xb = torch.flip(xb, dims=[3])
            if int(torch.randint(0, 2, (1,), **aug_kwargs)) == 1:
                xb = torch.flip(xb, dims=[2])
            if xb.shape[-2] == xb.shape[-1]:
                turns = int(torch.randint(0, 4, (1,), **aug_kwargs))
            else:
                # A 90-degree turn would swap a non-square image's height and width,
                # so the batch would change shape from one iteration to the next.
                turns = int(torch.randint(0, 2, (1,), **aug_kwargs)) * 2
            return torch.rot90(xb, k=turns, dims=[2, 3])

        def _augment_per_image(xb):
            # Same flips and rotations as _augment, drawn independently for each image.
            aug_kwargs = {"generator": aug_generator} if aug_generator is not None else {}
            n = xb.shape[0]
            hflip = torch.randint(0, 2, (n,), **aug_kwargs).bool().view(-1, 1, 1, 1).to(xb.device)
            vflip = torch.randint(0, 2, (n,), **aug_kwargs).bool().view(-1, 1, 1, 1).to(xb.device)
            if xb.shape[-2] == xb.shape[-1]:
                turns = torch.randint(0, 4, (n,), **aug_kwargs)
            else:
                # A 90-degree turn would change a non-square image's shape.
                turns = torch.randint(0, 2, (n,), **aug_kwargs) * 2
            xb = torch.where(hflip, torch.flip(xb, dims=[3]), xb)
            xb = torch.where(vflip, torch.flip(xb, dims=[2]), xb)
            out = xb.clone()
            for k in (1, 2, 3):
                idx = torch.nonzero(turns == k).flatten().to(xb.device)
                if len(idx):
                    out[idx] = torch.rot90(xb[idx], k=k, dims=[2, 3])
            return out

        augment = _augment_per_image if self._augment_mode == "sample" else _augment

        def _eval_acc(xs: np.ndarray, ys: np.ndarray) -> float | None:
            was_training = model.training
            model.eval()
            correct = 0
            finite = True
            with torch.no_grad():
                for i in range(0, len(xs), 256):
                    xb = torch.from_numpy(xs[i : i + 256]).to(device)
                    yb = torch.from_numpy(ys[i : i + 256]).to(device)
                    logits = model(xb)
                    if not torch.isfinite(logits).all():
                        finite = False
                        break
                    correct += int((logits.argmax(1) == yb).sum())
            if was_training:
                model.train()
            return correct / len(ys) if finite else None

        model.train()
        final_loss = 0.0
        best_acc, best_state, since_best = -1.0, None, 0
        best_loss, best_epoch = 0.0, 0
        epochs_run = 0
        timed_out = False
        for epoch in range(config.epochs):
            tot, correct, loss_sum = 0, 0, 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                if config.augment:
                    xb = augment(xb)
                opt.zero_grad()
                logits = model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
                loss_sum += float(loss.detach()) * len(yb)
                correct += int((logits.argmax(1) == yb).sum())
                tot += len(yb)
            if sched is not None:
                sched.step()
            final_loss, epoch_train_acc = loss_sum / tot, correct / tot
            epochs_run = epoch + 1
            line = f"    epoch {epochs_run}/{config.epochs}  loss={final_loss:.4f}  acc={epoch_train_acc:.4f}"
            epoch_state = model.state_dict()
            bad_names = _non_finite_state_names(torch, epoch_state)
            diverged = not math.isfinite(final_loss) or bool(bad_names)
            bad_scores = False
            if es_x is not None and not diverged:
                hold_acc = _eval_acc(es_x, es_y)
                if hold_acc is None:
                    diverged = bad_scores = True
                else:
                    line += f"  holdout={hold_acc:.4f}"
                    if hold_acc > best_acc + 1e-4:
                        best_acc, since_best = hold_acc, 0
                        best_state = {k: v.detach().cpu().clone() for k, v in epoch_state.items()}
                        best_loss, best_epoch = final_loss, epochs_run
                    else:
                        since_best += 1
            print(line, flush=True)
            if diverged:
                detail = _divergence_detail(final_loss, bad_names, bad_scores)
                if best_state is None:
                    raise TrainingDivergedError(
                        f"Training diverged at epoch {epochs_run}/{config.epochs}: "
                        f"{detail}. No checkpoint was written."
                    )
                print(
                    f"    diverged at epoch {epochs_run}/{config.epochs} "
                    f"({detail}); restoring epoch {best_epoch}",
                    flush=True,
                )
                break
            if es_x is not None and since_best >= config.early_stop_patience:
                print(f"    early stop at epoch {epochs_run} (best holdout={best_acc:.4f})", flush=True)
                break
            if deadline is not None and epochs_run < config.epochs and time.monotonic() >= deadline:
                timed_out = True
                print(
                    f"    time cap reached after epoch {epochs_run}/{config.epochs}",
                    flush=True,
                )
                break
        if best_state is not None:
            # Report the loss of the epoch whose weights are restored and saved,
            # not the last epoch that ran (same reason train_accuracy is
            # recomputed below). epochs_run stays the number of epochs trained.
            model.load_state_dict(best_state)
            final_loss = best_loss

        # Evaluate the final/restored checkpoint on non-augmented training inputs
        # in eval mode so train_accuracy matches validation inference semantics.
        eval_train_acc = _eval_acc(x, y)

        provenance = make_provenance(
            backend=self.name,
            device=str(device),
            seed=self._seed,
            rng_isolation=self._rng_isolation,
            augment_mode=self._augment_mode,
            architecture=architecture,
            training_config=config,
        )
        state_dict = model.state_dict()
        bad_names = _non_finite_state_names(torch, state_dict)
        if not math.isfinite(final_loss) or bad_names or eval_train_acc is None:
            detail = _divergence_detail(final_loss, bad_names, eval_train_acc is None)
            raise TrainingDivergedError(
                f"Training diverged at epoch {epochs_run}/{config.epochs}: {detail}. "
                "No checkpoint was written."
            )

        run_id = str(uuid.uuid4())[:8]
        out_dir = Path(self._output_root) / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = str(out_dir / "model.pt")
        torch.save(
            {
                "state_dict": state_dict,
                "architecture": architecture.model_dump(mode="json"),
                "dropout": config.dropout,
                "mean": mean, "std": std,
                "class_names": dataset.class_names,
                "provenance": provenance.model_dump(mode="json"),
            },
            weights_path,
        )
        metrics = {"train_accuracy": round(eval_train_acc, 4), "final_loss": round(final_loss, 4)}
        if best_acc >= 0:
            metrics["holdout_accuracy"] = round(best_acc, 4)
        if best_state is not None:
            metrics["best_epoch"] = float(best_epoch)
        if timed_out:
            metrics["timed_out"] = 1.0
        return TrainResult(
            run_id=run_id,
            weights_path=weights_path,
            weights_sha256=sha256_file(weights_path),
            backend=self.name,
            num_classes=dataset.num_classes,
            metrics=metrics,
            epochs_run=epochs_run,
            provenance=provenance,
        )


class TorchInferBackend:
    """Inference from a TorchTrainBackend checkpoint."""

    name = "torch"

    def __init__(self, device: str | None = None) -> None:
        check_device(device)
        self._device_override = device

    def infer(self, weights_path: str, dataset: DatasetRef) -> InferResult:
        torch = _require_torch()

        device = torch.device(self._device_override) if self._device_override else _device(torch)
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
        ckpt_classes = ckpt.get("class_names")
        if ckpt_classes is not None and list(ckpt_classes) != list(dataset.class_names):
            raise ValueError(
                f"Dataset class_names {list(dataset.class_names)} do not match "
                f"checkpoint class_names {list(ckpt_classes)}"
            )
        arch = ArchitectureSpec(**ckpt["architecture"])
        _validate_input_shape(arch, dataset)
        model = _build_resnet(arch, dropout=ckpt.get("dropout", 0.0)).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        x, y = _load_images(dataset)
        x = _normalize_images(x, ckpt["mean"], ckpt["std"])
        probs_all: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(x), 256):
                xb = torch.from_numpy(x[i : i + 256]).to(device)
                logits = model(xb)
                bad_rows = ~torch.isfinite(logits).all(dim=1)
                if bad_rows.any():
                    indices = bad_rows.nonzero(as_tuple=True)[0]
                    raise ValueError(
                        f"Non-finite inference outputs for {indices.numel()} sample(s); "
                        f"first affected sample index: {i + indices[0].item()}"
                    )
                probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
        probs = np.concatenate(probs_all)
        preds = probs.argmax(1)
        return InferResult(
            run_id=str(uuid.uuid4())[:8],
            num_samples=int(len(y)),
            num_classes=int(probs.shape[1]),
            predictions=preds.astype(int).tolist(),
            probabilities=probs.tolist(),
            true_labels=y.astype(int).tolist(),
            accuracy=float((preds == y).mean()),
            backend=self.name,
        )
