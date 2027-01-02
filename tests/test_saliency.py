"""Tests for saliency (``dlens.tools._saliency``) and ``scripts/run_saliency.py``
(#426, milestone 4). Offline, CPU only, tiny synthetic models and images.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import stat
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlens.schemas._model_design import ArchFamily, ArchitectureSpec  # noqa: E402
from dlens.tools._saliency import (  # noqa: E402
    annulus_mask,
    annulus_share,
    file_sha256,
    grad_cam,
    gradcam_layer,
    integrated_gradients,
    load_checkpoint,
    load_image,
    map_similarity,
    randomized_model,
    seed_from_digest,
)
from dlens.tools._torch_backends import TorchInferBackend, build_model  # noqa: E402
from dlens.tools._training import build_dataset_ref  # noqa: E402

HW = 32
CLASSES = ["no_sub", "cdm", "axion"]
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_saliency.py"

# Small configs that satisfy ArchitectureSpec's limits (2 stages, widths >= 8).
CONFIGS = {
    ArchFamily.CNN: ([1, 1], [8, 16]),
    ArchFamily.RESNET: ([1, 1], [8, 16]),
    ArchFamily.VIT: ([1, 1], [16, 32]),
    ArchFamily.MLPMIXER: ([1, 1], [16, 32]),
    ArchFamily.HYBRID: ([1, 1], [8, 32]),
    ArchFamily.EQUIVARIANT: ([1, 1], [8, 8]),
}
FAMILIES = sorted(CONFIGS, key=lambda f: f.value)


def _spec(family: ArchFamily) -> ArchitectureSpec:
    depths, widths = CONFIGS[family]
    return ArchitectureSpec(
        name=f"{family.value}_tiny", family=family, input_shape=(HW, HW), channels=1,
        num_classes=len(CLASSES), depths=depths, widths=widths,
        physics_informed=(family is ArchFamily.EQUIVARIANT),
    )


def _model(family: ArchFamily, seed: int = 0):
    torch.manual_seed(seed)
    return build_model(_spec(family)).eval()


def _image(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(HW, HW)).astype(np.float32)


class MaskedSum(torch.nn.Module):
    """Logit ``k`` = sum of the pixels under ``masks[k]``: a model with a known answer."""

    def __init__(self, masks: np.ndarray) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.as_tensor(masks, dtype=torch.float32))
        self.eval()

    def forward(self, x):
        return torch.einsum("bchw,khw->bk", x, self.w)


# --------------------------------------------------------------------------- #
# Integrated Gradients
# --------------------------------------------------------------------------- #


def test_ig_is_exact_for_a_linear_model():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(2, HW, HW)).astype(np.float32)
    x, b = _image(2), _image(3)
    attr, info = integrated_gradients(MaskedSum(w), x, 1, baseline=b, steps=4)
    np.testing.assert_allclose(attr, (x - b) * w[1], rtol=1e-5, atol=1e-5)
    assert abs(info["completeness_gap"]) < 1e-3


@pytest.mark.parametrize("family", FAMILIES, ids=lambda f: f.value)
def test_ig_runs_and_is_complete_for_every_family(family):
    model = _model(family)
    attr, info = integrated_gradients(model, _image(), 1, steps=64)
    assert attr.shape == (HW, HW) and np.isfinite(attr).all()
    delta = info["score"] - info["baseline_score"]
    assert abs(info["completeness_gap"]) <= 0.02 * abs(delta) + 1e-4


def test_ig_respects_c4_equivariance():
    # A rotation-invariant model gives a map that rotates with the image.
    model = _model(ArchFamily.EQUIVARIANT)
    x = _image(4)
    attr, _ = integrated_gradients(model, x, 2, steps=16)
    attr_rot, _ = integrated_gradients(model, np.rot90(x), 2, steps=16)
    np.testing.assert_allclose(attr_rot, np.rot90(attr), atol=1e-5)


def test_ig_batch_size_does_not_change_the_result():
    model, x = _model(ArchFamily.CNN), _image()
    a1, _ = integrated_gradients(model, x, 0, steps=10, batch_size=1)
    a2, _ = integrated_gradients(model, x, 0, steps=10, batch_size=7)
    np.testing.assert_allclose(a1, a2, atol=1e-6)


@pytest.mark.parametrize("kwargs, match", [
    ({"steps": 0}, "steps"), ({"batch_size": 0}, "batch_size"),
    ({"baseline": np.zeros((4, 4))}, "baseline shape"),
])
def test_ig_rejects_bad_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        integrated_gradients(_model(ArchFamily.CNN), _image(), 0, **kwargs)


@pytest.mark.parametrize("target", [-1, 3, 1.0, True])
def test_ig_rejects_bad_target(target):
    with pytest.raises(ValueError, match="target"):
        integrated_gradients(_model(ArchFamily.CNN), _image(), target, steps=2)


def test_ig_and_grad_cam_refuse_a_model_in_train_mode():
    model = _model(ArchFamily.CNN).train()
    with pytest.raises(ValueError, match="eval mode"):
        integrated_gradients(model, _image(), 0, steps=2)
    with pytest.raises(ValueError, match="eval mode"):
        grad_cam(model, _image(), 0, gradcam_layer(model, "cnn"))


def test_ig_rejects_non_2d_image():
    with pytest.raises(ValueError, match="2-D"):
        integrated_gradients(_model(ArchFamily.CNN), np.zeros((1, HW, HW)), 0)


@pytest.mark.parametrize("view_fn", [np.rot90, np.fliplr], ids=["rot90", "fliplr"])
def test_ig_and_grad_cam_accept_negative_stride_views(view_fn):
    model = _model(ArchFamily.CNN)
    x_view = view_fn(_image(0))
    base_view = view_fn(_image(1))

    attr_view, _ = integrated_gradients(model, x_view, 0, steps=4)
    attr_copy, _ = integrated_gradients(model, x_view.copy(), 0, steps=4)
    np.testing.assert_array_equal(attr_view, attr_copy)

    attr_base_view, _ = integrated_gradients(model, _image(2), 0, baseline=base_view, steps=4)
    attr_base_copy, _ = integrated_gradients(model, _image(2), 0, baseline=base_view.copy(), steps=4)
    np.testing.assert_array_equal(attr_base_view, attr_base_copy)

    layer = gradcam_layer(model, "cnn")
    cam_view = grad_cam(model, x_view, 0, layer)
    cam_copy = grad_cam(model, x_view.copy(), 0, layer)
    np.testing.assert_array_equal(cam_view, cam_copy)


# --------------------------------------------------------------------------- #
# Grad-CAM
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("family", [ArchFamily.CNN, ArchFamily.RESNET], ids=lambda f: f.value)
def test_grad_cam_on_plain_convnets(family):
    model = _model(family)
    layer = gradcam_layer(model, family.value)
    cam = grad_cam(model, _image(), 1, layer)
    assert cam.shape == (HW, HW)
    assert np.isfinite(cam).all() and (cam >= 0).all()
    assert not any(h for h in layer._forward_hooks.values())  # hook removed


def test_gradcam_layer_picks_the_last_feature_map():
    model = _model(ArchFamily.CNN)
    relus = [m for m in model.children() if isinstance(m, torch.nn.ReLU)]
    assert gradcam_layer(model, "cnn") is relus[-1]
    resnet = _model(ArchFamily.RESNET)
    stages = [m for m in resnet.children() if isinstance(m, torch.nn.Sequential)]
    assert gradcam_layer(resnet, "resnet") is stages[-1]


@pytest.mark.parametrize("family", ["vit", "mlpmixer", "hybrid", "equivariant"])
def test_gradcam_is_not_offered_for_other_families(family):
    with pytest.raises(ValueError, match="only offered"):
        gradcam_layer(_model(ArchFamily(family)), family)


@pytest.mark.parametrize(
    ("family", "model", "message"),
    [
        pytest.param(
            "cnn",
            torch.nn.Sequential(torch.nn.Conv2d(1, 1, 3)),
            "no ReLU layer found in a cnn model",
            id="cnn_without_relu",
        ),
        pytest.param(
            "resnet",
            torch.nn.Sequential(torch.nn.Linear(2, 2)),
            "no Sequential layer found in a resnet model",
            id="resnet_without_sequential_stage",
        ),
    ],
)
def test_gradcam_layer_rejects_a_model_without_the_layer(family, model, message):
    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        gradcam_layer(model, family)


# --------------------------------------------------------------------------- #
# Annulus
# --------------------------------------------------------------------------- #


def test_annulus_mask_geometry():
    mask = annulus_mask((HW, HW), radius_px=10, halfwidth_px=2)
    c = (HW - 1) / 2
    yy, xx = np.indices((HW, HW))
    r = np.hypot(yy - c, xx - c)
    assert mask[r < 7.9].sum() == 0 and mask[r > 12.1].sum() == 0
    assert mask[(r > 8.1) & (r < 11.9)].all()
    # Area close to the continuous annulus, 2 * pi * R * 2w.
    assert mask.sum() == pytest.approx(2 * np.pi * 10 * 4, rel=0.1)
    assert np.array_equal(mask, np.rot90(mask))  # centred


def test_annulus_mask_custom_center_and_bad_values():
    mask = annulus_mask((HW, HW), 0, 0.5, center=(3, 4))
    assert list(zip(*np.nonzero(mask))) == [(3, 4)]
    np.testing.assert_array_equal(
        annulus_mask((HW, HW), 0, 0.5, center=(np.int64(3), np.float32(4))), mask
    )
    for r, w in [(-1, 1), (5, 0), (float("nan"), 1), (5, True)]:
        with pytest.raises(ValueError):
            annulus_mask((HW, HW), r, w)
    for center in [(float("nan"), 4), (3, float("inf")), (3,), (3, 4, 5), "34", (True, 4)]:
        with pytest.raises(ValueError, match="center"):
            annulus_mask((HW, HW), 0, 0.5, center=center)


def test_annulus_share_values():
    mask = annulus_mask((HW, HW), 10, 2)
    inside = np.where(mask, -3.0, 0.0)  # negative attribution counts by magnitude
    assert annulus_share(inside, mask)["share"] == pytest.approx(1.0)
    uniform = annulus_share(np.ones((HW, HW)), mask)
    assert uniform["share"] == pytest.approx(uniform["area_fraction"])
    assert uniform["area_fraction"] == pytest.approx(mask.mean())
    assert annulus_share(np.where(mask, 0.0, 1.0), mask)["share"] == 0
    assert annulus_share(np.zeros((HW, HW)), mask)["share"] is None


def test_annulus_share_rejects_bad_maps():
    mask = annulus_mask((HW, HW), 10, 2)
    with pytest.raises(ValueError, match="shape"):
        annulus_share(np.ones((4, 4)), mask)
    with pytest.raises(ValueError, match="non-finite"):
        annulus_share(np.full((HW, HW), np.nan), mask)
    for bad_mask in (mask.astype(int), mask.astype(float)):
        with pytest.raises(ValueError, match="bool"):
            annulus_share(np.ones((HW, HW)), bad_mask)


def test_ig_is_zero_where_the_input_equals_the_baseline():
    # So any IG map follows the light: the null is the input's own annulus share.
    x = _image(8)
    x[: HW // 2] = 0.0
    model = _model(ArchFamily.RESNET)
    attr, _ = integrated_gradients(model, x, 1, steps=8)
    assert (attr[: HW // 2] == 0).all()
    random_attr, _ = integrated_gradients(_model(ArchFamily.RESNET, seed=9), x, 1, steps=8)
    signal = x != 0
    # The shared zero set inflates the correlation over all pixels.
    assert map_similarity(attr, random_attr) > map_similarity(attr, random_attr, where=signal)


def test_ig_annulus_share_recovers_a_planted_ring_model():
    # Class 0 looks only at the ring, class 1 only at the centre.
    ring = annulus_mask((HW, HW), 10, 2)
    centre = annulus_mask((HW, HW), 0, 4)
    model = MaskedSum(np.stack([ring, centre]).astype(np.float32))
    x = np.abs(_image(5)) + 1
    attr_ring, _ = integrated_gradients(model, x, 0, steps=8)
    attr_centre, _ = integrated_gradients(model, x, 1, steps=8)
    assert annulus_share(attr_ring, ring)["share"] == pytest.approx(1.0)
    assert annulus_share(attr_centre, ring)["share"] == 0


# --------------------------------------------------------------------------- #
# Randomised-weights check
# --------------------------------------------------------------------------- #


def test_randomized_model_is_seeded_and_leaves_the_rng_alone():
    spec = _spec(ArchFamily.CNN)
    torch.manual_seed(123)
    state = torch.get_rng_state()
    a = randomized_model(lambda: build_model(spec), seed=7)
    assert torch.equal(torch.get_rng_state(), state)
    b = randomized_model(lambda: build_model(spec), seed=7)
    c = randomized_model(lambda: build_model(spec), seed=8)
    pa, pb, pc = (next(m.parameters()) for m in (a, b, c))
    assert torch.equal(pa, pb) and not torch.equal(pa, pc)
    assert not a.training


def test_randomized_model_does_not_seed_accelerators(monkeypatch):
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(
        torch.cuda, "manual_seed_all", lambda seed: calls.append(("cuda", seed))
    )
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        monkeypatch.setattr(
            torch.mps, "manual_seed", lambda seed: calls.append(("mps", seed))
        )

    randomized_model(lambda: build_model(_spec(ArchFamily.CNN)), seed=7)
    assert calls == []


def test_randomized_model_restores_cpu_rng_on_build_error():
    torch.manual_seed(123)
    state = torch.get_rng_state()

    def failing_build():
        torch.randn(4)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        randomized_model(failing_build, seed=7)

    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="MPS not available",
)
def test_randomized_model_leaves_mps_rng_alone():
    torch.mps.manual_seed(123)
    mps_state = torch.mps.get_rng_state()
    randomized_model(lambda: build_model(_spec(ArchFamily.CNN)), seed=7)
    assert torch.equal(torch.mps.get_rng_state(), mps_state)


def test_map_similarity():
    a = _image(6)
    assert map_similarity(a, -a) == pytest.approx(1.0)  # absolute values
    assert map_similarity(a, 2 * a) == pytest.approx(1.0)
    assert abs(map_similarity(a, _image(7))) < 0.1
    assert np.isnan(map_similarity(np.ones((4, 4)), a[:4, :4]))
    with pytest.raises(ValueError, match="differ"):
        map_similarity(a, a[:4])


def test_map_similarity_where():
    a, b = _image(6), _image(7)
    keep = np.zeros((HW, HW), dtype=bool)
    keep[:5] = True
    expected = map_similarity(a[:5], b[:5])
    assert map_similarity(a, b, where=keep) == pytest.approx(expected)
    a2 = a.copy()
    a2[~keep] = 123.0  # pixels outside `where` don't matter
    assert map_similarity(a2, b, where=keep) == pytest.approx(expected)
    with pytest.raises(ValueError, match="where"):
        map_similarity(a, b, where=keep[:4])


def test_seed_from_digest_never_hits_a_small_training_seed(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"checkpoint")
    seed = seed_from_digest(file_sha256(path))
    assert seed == int(file_sha256(path)[:15], 16)
    assert seed > 10**6  # fixed digest, so this is deterministic
    with pytest.raises(ValueError):
        seed_from_digest("abc")


@pytest.mark.parametrize("shape", [(0,), ()])
def test_load_image_rejects_object_array_without_an_image_naming_the_file(tmp_path, shape):
    path = tmp_path / "axion_1.npy"
    np.save(path, np.empty(shape, dtype=object), allow_pickle=True)

    with pytest.raises(ValueError) as raised:
        load_image(path, (HW, HW))

    assert str(raised.value) == f"{path}: object array has no image (shape {shape})"


def test_load_image_rejects_axion_file_with_empty_image(tmp_path):
    packed = np.empty(2, dtype=object)
    packed[:] = [np.zeros((0, 5)), 1e-23]
    path = tmp_path / "axion_1.npy"
    np.save(path, packed, allow_pickle=True)

    with pytest.raises(ValueError) as raised:
        load_image(path, (HW, HW))

    assert str(raised.value) == f"{path}: expected shape ({HW}, {HW}), got (0, 5)"


def test_load_image_reads_plain_numeric_files_unchanged(tmp_path):
    image = _image(10)
    path = tmp_path / "cdm_1.npy"
    np.save(path, image)

    np.testing.assert_array_equal(load_image(path, (HW, HW)), image)


def test_load_image_reads_axion_object_arrays(tmp_path):
    image = _image(10)
    obj = np.empty(2, dtype=object)
    obj[0], obj[1] = image.astype(np.float64), 1e-23
    np.save(tmp_path / "axion_1.npy", obj, allow_pickle=True)
    np.testing.assert_array_equal(load_image(tmp_path / "axion_1.npy", (HW, HW)), image)
    bad = image.copy()
    bad[0, 0] = np.inf
    np.save(tmp_path / "cdm_1.npy", bad)
    with pytest.raises(ValueError, match="non-finite"):
        load_image(tmp_path / "cdm_1.npy", (HW, HW))
    with pytest.raises(ValueError, match="expected shape"):
        load_image(tmp_path / "axion_1.npy", (4, 4))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_load_image_rejects_complex_arrays(tmp_path, dtype):
    path = tmp_path / "cdm_1.npy"
    np.save(path, np.full((HW, HW), 1j, dtype=dtype))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as exc:
            load_image(path, (HW, HW))

    assert f"{path}: expected a real numeric image, got {np.dtype(dtype)}" in str(exc.value)


def test_load_image_rejects_complex_image_in_axion_object_array(tmp_path):
    obj = np.empty(2, dtype=object)
    obj[0], obj[1] = np.full((HW, HW), 1j, dtype=np.complex64), 1e-23
    path = tmp_path / "axion_1.npy"
    np.save(path, obj, allow_pickle=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as exc:
            load_image(path, (HW, HW))

    assert f"{path}: expected a real numeric image, got complex64" in str(exc.value)


def test_load_image_rejects_axion_object_array_with_scalar_complex_image(tmp_path):
    obj = np.empty(2, dtype=object)
    obj[0], obj[1] = np.complex128(1j), 1e-23
    path = tmp_path / "axion_1.npy"
    np.save(path, obj, allow_pickle=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as exc:
            load_image(path, (HW, HW))

    assert f"{path}: expected a real numeric image, got complex128" in str(exc.value)


@pytest.mark.parametrize(
    "array",
    [
        np.ones((HW, HW), dtype=bool),
        np.full((HW, HW), "x", dtype="<U4"),
        np.zeros((HW, HW), dtype="datetime64[ns]"),
        np.zeros((HW, HW), dtype=[("x", "f4")]),
    ],
    ids=["bool", "string", "datetime64", "structured"],
)
def test_load_image_rejects_non_real_dtypes(tmp_path, array):
    path = tmp_path / "cdm_1.npy"
    np.save(path, array)

    with pytest.raises(ValueError) as exc:
        load_image(path, (HW, HW))

    assert f"{path}: expected a real numeric image, got {array.dtype}" in str(exc.value)


# --------------------------------------------------------------------------- #
# Checkpoint + script
# --------------------------------------------------------------------------- #


def _save_checkpoint(path: Path, family: ArchFamily) -> None:
    model = _model(family)
    torch.save({
        "state_dict": model.state_dict(),
        "architecture": _spec(family).model_dump(mode="json"),
        "dropout": 0.0, "mean": 2.0, "std": 3.0, "class_names": CLASSES,
    }, path)


def test_load_checkpoint_round_trip(tmp_path):
    path = tmp_path / "model.pt"
    _save_checkpoint(path, ArchFamily.CNN)
    model, arch, info = load_checkpoint(str(path))
    assert arch.family is ArchFamily.CNN and not model.training
    assert info == {"mean": 2.0, "std": 3.0, "class_names": CLASSES, "dropout": 0.0}
    x = torch.as_tensor(_image()[None, None])
    assert torch.allclose(model(x), _model(ArchFamily.CNN)(x))


def _load_script():
    spec = importlib.util.spec_from_file_location(SCRIPT_PATH.stem, SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (
            [(1.0, None), (None, 2.0), (3.0, 4.0)],
            {"n": 3, "mean_first": 2.0, "n_first": 2,
             "mean_second": 3.0, "n_second": 2},
        ),
        (
            [(None, None), (None, None)],
            {"n": 2, "mean_first": None, "n_first": 0,
             "mean_second": None, "n_second": 0},
        ),
        (
            [(1.0, 2.0), (3.0, 4.0)],
            {"n": 2, "mean_first": 2.0, "n_first": 2,
             "mean_second": 3.0, "n_second": 2},
        ),
    ],
    ids=["some-undefined", "all-undefined", "none-undefined"],
)
def test_summaries_report_defined_counts_beside_each_mean(values, expected):
    module = _load_script()
    rows = [
        {
            "label": "cdm",
            "annuli": {"0.5": {"area_fraction": 0.25, "first": first, "second": second}},
            "sanity": {"first": first, "second": second},
        }
        for first, second in values
    ]

    assert module.summarize(rows) == {"0.5": {"cdm": expected}}
    assert module.summarize_sanity(rows) == {"cdm": expected}


def _write_manifest(root: Path, groups=(0, 1, 50, 99), target=0.5) -> Path:
    root.mkdir()
    rows = []
    rng = np.random.default_rng(0)
    for g in groups:
        for label in CLASSES:
            for condition in ("nominal", "ring_matched"):
                name = f"{g:03}_{label}_{condition}.npy"
                img = rng.poisson(5, size=(HW, HW)).astype(np.float32)
                img[:6] = 0  # zero-count pixels, so signal and all-pixel rho differ
                np.save(root / name, img)
                row = {"group": g, "label": label, "condition": condition, "factor": 1.0,
                       "host_mass": 1e12, "path": name,
                       "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()}
                if condition == "ring_matched":
                    row |= {"target": target, "achieved": target, "residual": 0.0}
                rows.append(row)
    path = root / "manifest.json"
    path.write_text(json.dumps({"version": 2, "shape": [HW, HW], "images": rows}))
    return path


def _run_script(*argv) -> int:
    return _load_script().main([str(a) for a in argv])


@pytest.mark.parametrize("family", [ArchFamily.CNN, ArchFamily.VIT], ids=lambda f: f.value)
def test_script_on_a_manifest(tmp_path, family):
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, family)
    manifest = _write_manifest(tmp_path / "bench")
    out = tmp_path / "out"
    assert _run_script("--checkpoint", ckpt, "--manifest", manifest,
                       "--output", out, "--steps", "4") == 0

    result = json.loads((out / "saliency.json").read_text(), parse_constant=pytest.fail)
    rows = result["images"]
    assert [r["group"] for r in rows] == [0] * 6 + [50] * 6 + [99] * 6  # 0,50,99 only
    assert rows[0]["sample_id"] == "000_no_sub_nominal"
    assert result["checkpoint_sha256"] == file_sha256(ckpt)
    assert result["image_set"]["manifest_sha256"] == file_sha256(manifest)
    assert result["settings"]["annulus_halfwidths_arcsec"] == [0.25, 0.5]
    assert result["settings"]["sanity_seed"] == seed_from_digest(file_sha256(ckpt))
    assert result["settings"]["sanity_seed_source"] == "checkpoint SHA-256"
    assert rows[0]["ring_radius_px"] == pytest.approx(10.0)  # 0.5" / 0.05"
    assert set(rows[0]["annuli"]) == {"0.25", "0.5"}
    narrow, wide = rows[0]["annuli"]["0.25"], rows[0]["annuli"]["0.5"]
    assert wide["area_fraction"] > narrow["area_fraction"]
    assert wide["input_share"] > narrow["input_share"]
    assert narrow["ig_over_input"] == pytest.approx(narrow["ig_share"] / narrow["input_share"])
    assert "random_ig_share" in narrow
    assert ("gradcam_share" in narrow) == (family is ArchFamily.CNN)
    assert set(rows[0]["sanity"]) >= {"spearman_signal_pixels", "spearman_all_pixels"}
    assert list(result["per_class"]) == ["0.25", "0.5"]
    assert list(result["per_class"]["0.5"]) == CLASSES
    assert all(v["n"] == 6 for v in result["per_class"]["0.5"].values())
    assert {"mean_input_share", "mean_ig_share", "mean_ig_over_input",
            "mean_random_ig_share"} <= set(result["per_class"]["0.5"]["cdm"])
    assert set(result["per_condition"]) == {"nominal", "ring_matched"}
    assert list(result["per_class_sanity"]) == CLASSES

    maps = np.load(out / "maps.npz")
    expected = {"ig_000_no_sub_nominal", "ig_random_099_axion_ring_matched"}
    if family is ArchFamily.CNN:
        expected.add("gradcam_050_cdm_nominal")
    assert expected <= set(maps.files)
    assert maps["ig_000_no_sub_nominal"].shape == (HW, HW)
    assert not [p for p in out.iterdir() if p.name.endswith(".tmp")]
    _check_wiring(result, maps, ckpt, tmp_path / "bench", family)

    # A second run into the same directory is refused rather than overwriting.
    with pytest.raises(SystemExit):
        _run_script("--checkpoint", ckpt, "--manifest", manifest, "--output", out)


def test_script_matches_torch_infer_backend_and_centres_the_annulus(tmp_path):
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, ArchFamily.CNN)  # mean 2, std 3: normalisation matters
    images = tmp_path / "val"
    images.mkdir()
    rng = np.random.default_rng(11)
    for c in CLASSES:
        for k in range(2):
            img = rng.poisson(4, size=(HW, HW)).astype(np.float32)
            img[:3] = 0  # some zero-count pixels, as in real images
            np.save(images / f"{c}_{k}.npy", img)
    out = tmp_path / "out"
    _run_script("--checkpoint", ckpt, "--image-dir", images, "--output", out,
                "--ring-radius-arcsec", "0.4", "--steps", "2", "--no-sanity")
    rows = {r["path"]: r for r in json.loads((out / "saliency.json").read_text())["images"]}

    ref = build_dataset_ref(str(images), CLASSES)
    infer = TorchInferBackend(device="cpu").infer(str(ckpt), ref)
    files = [f"{c}_{k}.npy" for c in CLASSES for k in range(2)]  # _load_images order
    for name, probs in zip(files, infer.probabilities):
        np.testing.assert_allclose(rows[name]["probabilities"], probs, atol=1e-6)

    # Independent annulus: centre ((H-1)/2, (W-1)/2), radius 0.4" / 0.05" = 8 px.
    yy, xx = np.indices((HW, HW))
    r = np.hypot(yy - (HW - 1) / 2, xx - (HW - 1) / 2)
    for width in (0.25, 0.5):
        mask = np.abs(r - 8) <= width / 0.05
        for name in files:
            raw = np.load(images / name)
            expected = raw[mask].sum() / raw.sum()  # |x - blank| is raw / std
            row = rows[name]["annuli"][f"{width:g}"]
            assert row["input_share"] == pytest.approx(expected, rel=1e-6)
            assert row["area_fraction"] == pytest.approx(mask.mean())
    assert rows["cdm_0.npy"]["signal_pixel_fraction"] == pytest.approx(
        (np.load(images / "cdm_0.npy") != 0).mean())


# The report's fields before #1090, per image, per annulus and per class.
ANNULUS_FIELDS = {"area_fraction", "input_share", "ig_share", "ig_over_input", "gradcam_share",
                  "random_ig_share", "random_ig_over_input"}
REPORT_FIELDS = {"checkpoint", "checkpoint_sha256", "architecture", "class_names", "image_set",
                 "settings", "seconds", "per_class", "per_condition", "images", "per_class_sanity"}


def test_script_reports_the_blank_image_and_the_signed_annulus_sum(tmp_path):
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, ArchFamily.CNN)  # mean 2, std 3
    out = tmp_path / "out"
    # The second annulus covers the whole image.
    _run_script("--checkpoint", ckpt, "--manifest", _write_manifest(tmp_path / "bench"),
                "--output", out, "--steps", "4", "--annulus-halfwidths", "0.25,5")
    result = json.loads((out / "saliency.json").read_text(), parse_constant=pytest.fail)
    assert set(result) == REPORT_FIELDS | {"blank_image"}

    # The blank image is zero counts, normalised like every input.
    blank = torch.full((1, 1, HW, HW), (0.0 - 2.0) / 3.0)
    with torch.no_grad():
        logits = _model(ArchFamily.CNN)(blank)[0]
    stored = result["blank_image"]
    assert set(stored) == {"logits", "probabilities", "predicted"}
    np.testing.assert_allclose(stored["logits"], logits, atol=1e-5)
    np.testing.assert_allclose(stored["probabilities"], torch.softmax(logits, 0), atol=1e-6)
    assert stored["predicted"] == CLASSES[int(logits.argmax())]

    maps = np.load(out / "maps.npz")
    assert {r["label"] for r in result["images"]} == set(CLASSES)
    for row in result["images"]:
        ig = row["ig"]
        # Same number as the baseline score IG starts from, for the image's own class.
        assert ig["baseline_score"] == pytest.approx(
            stored["logits"][CLASSES.index(row["label"])], abs=1e-5)
        assert set(row["annuli"]["0.25"]) == ANNULUS_FIELDS | {"ig_signed_sum"}
        # Over the whole image, the signed sum is what completeness says it is.
        whole = row["annuli"]["5"]
        assert whole["area_fraction"] == 1
        assert whole["ig_signed_sum"] == pytest.approx(
            ig["score"] - ig["baseline_score"] + ig["completeness_gap"], abs=1e-9)
        # On the ring, it's the sum of the stored map inside the mask.
        mask = annulus_mask((HW, HW), row["ring_radius_px"], 0.25 / 0.05)
        assert row["annuli"]["0.25"]["ig_signed_sum"] == pytest.approx(
            maps[f"ig_{row['sample_id']}"][mask].sum(dtype=np.float64), abs=1e-9)

    # The summaries average it like the other annulus numbers.
    for rows, summary in [
        (result["images"], result["per_class"]),
        ([r for r in result["images"] if r["condition"] == "ring_matched"],
         result["per_condition"]["ring_matched"]),
    ]:
        for width, label in [("0.25", "no_sub"), ("5", "axion")]:
            sums = [r["annuli"][width]["ig_signed_sum"] for r in rows if r["label"] == label]
            assert summary[width][label]["mean_ig_signed_sum"] == pytest.approx(np.mean(sums))


def test_signed_annulus_sum_shows_a_ring_that_lowers_the_score(tmp_path, monkeypatch):
    # A planted model: the ring lowers no_sub's logit and raises cdm's by the same amount,
    # and light outside the ring raises both. axion's logit ignores the ring.
    ring = annulus_mask((HW, HW), 10, 5)
    model = MaskedSum(np.stack([np.where(ring, -1, 1), np.ones((HW, HW)), ~ring]))
    module = _load_script()
    info = {"mean": 2.0, "std": 3.0, "class_names": CLASSES, "dropout": 0.0}
    monkeypatch.setattr(module, "load_checkpoint",
                        lambda path, device="cpu": (model, _spec(ArchFamily.VIT), info))
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"the planted model replaces it")
    bench, out = tmp_path / "bench", tmp_path / "out"
    module.main([str(a) for a in (
        "--checkpoint", ckpt, "--manifest", _write_manifest(bench, groups=(0,)), "--output", out,
        "--groups", "0", "--conditions", "nominal", "--steps", "2", "--no-sanity",
        "--annulus-halfwidths", "0.25")])
    rows = {r["label"]: r for r in json.loads((out / "saliency.json").read_text())["images"]}
    for label, sign in [("no_sub", -1), ("cdm", 1), ("axion", 0)]:
        raw = np.load(bench / rows[label]["path"]).astype(np.float64)
        on_ring = rows[label]["annuli"]["0.25"]
        # x - blank is raw / std, so the ring's part of the score is known exactly.
        assert on_ring["ig_signed_sum"] == pytest.approx(sign * raw[ring].sum() / 3, rel=1e-5)
        # The share still uses absolute values: it can't tell no_sub from cdm.
        assert on_ring["ig_share"] == pytest.approx(
            abs(sign) * raw[ring].sum() / raw.sum(), rel=1e-5)


def test_script_selects_conditions_and_skips_sanity(tmp_path):
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, ArchFamily.CNN)
    manifest = _write_manifest(tmp_path / "bench")
    out = tmp_path / "out"
    _run_script("--checkpoint", ckpt, "--manifest", manifest, "--output", out,
                "--steps", "2", "--groups", "1", "--conditions", "nominal", "--no-sanity",
                "--annulus-halfwidths", "0.3")
    result = json.loads((out / "saliency.json").read_text())
    assert [(r["group"], r["condition"]) for r in result["images"]] == [(1, "nominal")] * 3
    assert "sanity" not in result["images"][0]
    assert "per_class_sanity" not in result
    assert result["settings"]["sanity_seed"] is None
    assert list(result["per_class"]) == ["0.3"]


def test_script_records_an_explicit_sanity_seed(tmp_path):
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, ArchFamily.RESNET)
    manifest = _write_manifest(tmp_path / "bench", groups=(0,))
    out = tmp_path / "out"
    _run_script("--checkpoint", ckpt, "--manifest", manifest, "--output", out,
                "--groups", "0", "--conditions", "nominal", "--steps", "2",
                "--sanity-seed", "77")
    settings = json.loads((out / "saliency.json").read_text())["settings"]
    assert (settings["sanity_seed"], settings["sanity_seed_source"]) == (77, "--sanity-seed")


def test_script_refuses_when_only_maps_exist(tmp_path):
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, ArchFamily.CNN)
    out = tmp_path / "out"
    out.mkdir()
    (out / "maps.npz").write_bytes(b"")
    with pytest.raises(SystemExit):
        _run_script("--checkpoint", ckpt, "--manifest", _write_manifest(tmp_path / "b"),
                    "--output", out)


def _same_rho(stored, rho: float) -> bool:
    """The script stores a NaN rho (a constant map, e.g. an all-zero Grad-CAM) as None."""
    return stored is None if not np.isfinite(rho) else stored == pytest.approx(rho)


def _check_wiring(result, maps, ckpt, bench, family):
    """Recompute each stored number independently for one row of every class."""
    model, arch, _ = load_checkpoint(str(ckpt))
    random = randomized_model(lambda: build_model(arch),
                              seed=seed_from_digest(file_sha256(ckpt)))
    blank = np.full((HW, HW), (0.0 - 2.0) / 3.0, dtype=np.float32)
    rows = [r for r in result["images"] if r["condition"] == "nominal"][:3]
    assert [r["label"] for r in rows] == CLASSES  # targets 0, 1 and 2
    for row in rows:
        sid, target = row["sample_id"], CLASSES.index(row["label"])
        x = (np.load(bench / row["path"]) - 2.0) / 3.0
        signal = x != blank
        ig, ig_r = maps[f"ig_{sid}"], maps[f"ig_random_{sid}"]
        # IG targets the true class, of the trained model and of the random model.
        expected, _ = integrated_gradients(model, x, target, baseline=blank, steps=4)
        np.testing.assert_allclose(ig, expected, atol=1e-5)
        expected_r, _ = integrated_gradients(random, x, target, baseline=blank, steps=4)
        np.testing.assert_allclose(ig_r, expected_r, atol=1e-5)
        assert not np.allclose(ig, ig_r)  # the random model is not the trained one
        # Rho over signal pixels and over all pixels, each where it belongs.
        sanity = row["sanity"]
        rho_signal = map_similarity(ig, ig_r, where=signal)
        rho_all = map_similarity(ig, ig_r)
        assert _same_rho(sanity["spearman_signal_pixels"], rho_signal)
        assert _same_rho(sanity["spearman_all_pixels"], rho_all)
        if np.isfinite(rho_signal) and np.isfinite(rho_all):
            assert rho_signal != pytest.approx(rho_all)
        for width in ("0.25", "0.5"):
            mask = annulus_mask((HW, HW), row["ring_radius_px"], float(width) / 0.05)
            a = row["annuli"][width]
            assert a["ig_share"] == pytest.approx(annulus_share(ig, mask)["share"])
            assert a["random_ig_share"] == pytest.approx(annulus_share(ig_r, mask)["share"])
            assert a["random_ig_over_input"] == pytest.approx(
                a["random_ig_share"] / a["input_share"])
        if family is ArchFamily.CNN:
            cam = maps[f"gradcam_{sid}"]
            with_where = map_similarity(ig, cam, where=signal)
            without = map_similarity(ig, cam)
            assert _same_rho(row["gradcam"]["spearman_with_ig_signal_pixels"], with_where)
            if np.isfinite(with_where) and np.isfinite(without):
                assert with_where != pytest.approx(without)
            cam_r = grad_cam(random, x, target, gradcam_layer(random, "cnn"))
            # nan when one map is constant (an all-zero Grad-CAM after the ReLU).
            assert _same_rho(sanity["gradcam_spearman_all_pixels"],
                             map_similarity(cam, cam_r))
    summary = result["per_class"]["0.5"]["cdm"]
    assert {"mean_ig_over_input", "mean_random_ig_over_input"} <= set(summary)


def test_same_rho_is_nan_aware():
    assert _same_rho(None, float("nan"))
    assert not _same_rho(0.5, float("nan"))
    assert _same_rho(0.5, 0.5) and not _same_rho(None, 0.5) and not _same_rho(0.4, 0.5)


def test_failed_json_write_removes_the_maps(tmp_path, monkeypatch):
    module = _load_script()
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, ArchFamily.CNN)
    manifest = _write_manifest(tmp_path / "bench", groups=(0,))
    out = tmp_path / "out"
    argv = ["--checkpoint", str(ckpt), "--manifest", str(manifest), "--output", str(out),
            "--groups", "0", "--steps", "2", "--conditions", "nominal", "--no-sanity"]
    real_replace = module.os.replace

    def fail_json(src, dst):
        if str(dst).endswith("saliency.json"):
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr(module.os, "replace", fail_json)
    with pytest.raises(OSError, match="disk full"):
        module.main(argv)
    assert list(out.iterdir()) == []
    monkeypatch.undo()
    assert module.main(argv) == 0  # the rerun is not blocked


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
@pytest.mark.parametrize(
    ("umask", "expected"), [(0o022, 0o644), (0o002, 0o664), (0o077, 0o600)]
)
def test_write_atomic_follows_the_umask(tmp_path, umask, expected):
    module = _load_script()
    path = tmp_path / "saliency.json"
    previous = os.umask(umask)
    try:
        module._write_atomic(path, lambda fh: fh.write(b"{}"))
    finally:
        os.umask(previous)
    assert path.read_bytes() == b"{}"
    assert stat.S_IMODE(path.stat().st_mode) == expected
    assert list(tmp_path.iterdir()) == [path]


def test_unserialisable_result_writes_nothing(tmp_path, monkeypatch):
    module = _load_script()
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, ArchFamily.CNN)
    manifest = _write_manifest(tmp_path / "bench", groups=(0,))
    out = tmp_path / "out"

    def no_nan(*_a, **_k):
        raise ValueError("Out of range float values are not JSON compliant")

    monkeypatch.setattr(module.json, "dumps", no_nan)
    with pytest.raises(ValueError, match="JSON compliant"):
        module.main(["--checkpoint", str(ckpt), "--manifest", str(manifest),
                     "--output", str(out), "--groups", "0", "--steps", "2",
                     "--conditions", "nominal", "--no-sanity"])
    assert not out.exists() or list(out.iterdir()) == []


def test_failed_write_leaves_no_files(tmp_path, monkeypatch):
    module = _load_script()
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, ArchFamily.CNN)
    manifest = _write_manifest(tmp_path / "bench", groups=(0,))
    out = tmp_path / "out"

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(module.np, "savez_compressed", boom)
    with pytest.raises(OSError, match="disk full"):
        module.main(["--checkpoint", str(ckpt), "--manifest", str(manifest),
                     "--output", str(out), "--groups", "0", "--steps", "2",
                     "--conditions", "nominal", "--no-sanity"])
    assert list(out.iterdir()) == []
    monkeypatch.undo()
    # The rerun is not blocked.
    assert module.main(["--checkpoint", str(ckpt), "--manifest", str(manifest),
                        "--output", str(out), "--groups", "0", "--steps", "2",
                        "--conditions", "nominal", "--no-sanity"]) == 0


def test_script_checks_hashes_and_groups(tmp_path):
    module = _load_script()
    manifest = _write_manifest(tmp_path / "bench")
    with pytest.raises(ValueError, match="groups \\[7\\]"):
        module.images_from_manifest(manifest, [0, 7], None, None)
    np.save(tmp_path / "bench" / "050_cdm_nominal.npy", np.zeros((HW, HW), np.float32))
    with pytest.raises(ValueError, match="SHA-256"):
        module.images_from_manifest(manifest, [50], None, None)


@pytest.mark.parametrize(
    "conditions",
    [
        ["nominal", "ring_matchd"],
        ["ring_matchd"],
    ],
    ids=["mixed-valid-and-unknown", "unknown-only"],
)
def test_manifest_rejects_unknown_conditions(tmp_path, conditions):
    module = _load_script()
    manifest = _write_manifest(tmp_path / "bench")

    with pytest.raises(ValueError, match="ring_matchd"):
        module.images_from_manifest(manifest, [0], conditions, None)


def test_script_rejects_unknown_conditions_without_output(tmp_path):
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, ArchFamily.CNN)
    manifest = _write_manifest(tmp_path / "bench", groups=(0,))
    out = tmp_path / "out"

    with pytest.raises(ValueError, match="ring_matchd"):
        _run_script(
            "--checkpoint", ckpt,
            "--manifest", manifest,
            "--groups", "0",
            "--conditions", "nominal,ring_matchd",
            "--steps", "2",
            "--no-sanity",
            "--output", out,
        )

    assert not (out / "saliency.json").exists()
    assert not (out / "maps.npz").exists()


def test_script_on_an_image_dir_with_axion_object_arrays(tmp_path, capsys):
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, ArchFamily.RESNET)
    images = tmp_path / "val"
    images.mkdir()
    for name in ("cdm_1.npy", "no_sub_3.npy", "other_4.npy"):
        np.save(images / name, _image())
    obj = np.empty(2, dtype=object)
    obj[0], obj[1] = _image().astype(np.float64), 1e-23
    np.save(images / "axion_2.npy", obj, allow_pickle=True)
    with pytest.raises(SystemExit) as exc_info:
        _run_script("--checkpoint", ckpt, "--image-dir", images, "--output", tmp_path / "a")
    assert exc_info.value.code == 2
    assert "--image-dir needs --ring-radius-arcsec" in capsys.readouterr().err
    assert not (tmp_path / "a").exists()
    _run_script("--checkpoint", ckpt, "--image-dir", images, "--output", tmp_path / "b",
                "--ring-radius-arcsec", "0.4", "--steps", "2")
    rows = json.loads((tmp_path / "b" / "saliency.json").read_text())["images"]
    assert [(r["sample_id"], r["label"]) for r in rows] == [
        ("axion_2", "axion"), ("cdm_1", "cdm"), ("no_sub_3", "no_sub")]
    assert "gradcam" in rows[0]
    assert "gradcam_axion_2" in np.load(tmp_path / "b" / "maps.npz").files


@pytest.mark.parametrize(
    ("mode", "extra_args", "err_match"),
    [
        ("manifest", ["--groups", ""], "--groups must not be empty"),
        ("manifest", ["--groups", " , "], "--groups must not be empty"),
        ("manifest", ["--conditions", ""], "--conditions must not be empty"),
        ("manifest", ["--conditions", " , "], "--conditions must not be empty"),
        ("image_dir", ["--ring-radius-arcsec", "0.4", "--files", ""], "--files must not be empty"),
        (
            "image_dir",
            ["--ring-radius-arcsec", "0.4", "--files", " , "],
            "--files must not be empty",
        ),
        (
            "image_dir",
            ["--ring-radius-arcsec", "0.4", "--pixel-scale", "inf"],
            "--pixel-scale must be a finite number > 0",
        ),
        (
            "image_dir",
            ["--ring-radius-arcsec", "0.4", "--pixel-scale=-inf"],
            "--pixel-scale must be a finite number > 0",
        ),
        (
            "image_dir",
            ["--ring-radius-arcsec", "0.4", "--pixel-scale", "nan"],
            "--pixel-scale must be a finite number > 0",
        ),
        (
            "image_dir",
            ["--ring-radius-arcsec", "0.4", "--annulus-halfwidths", "0.25,inf"],
            "--annulus-halfwidths must be distinct finite numbers > 0",
        ),
        (
            "image_dir",
            ["--ring-radius-arcsec", "0.4", "--annulus-halfwidths", "nan"],
            "--annulus-halfwidths must be distinct finite numbers > 0",
        ),
        (
            "image_dir",
            ["--ring-radius-arcsec", "inf"],
            "--ring-radius-arcsec must be a finite number >= 0",
        ),
        (
            "image_dir",
            ["--ring-radius-arcsec=-inf"],
            "--ring-radius-arcsec must be a finite number >= 0",
        ),
        (
            "image_dir",
            ["--ring-radius-arcsec", "nan"],
            "--ring-radius-arcsec must be a finite number >= 0",
        ),
        (
            "manifest",
            ["--ring-radius-arcsec", "inf"],
            "--ring-radius-arcsec must be a finite number >= 0",
        ),
        (
            "manifest",
            ["--files", "cdm_0.npy"],
            "--files can only be used with --image-dir",
        ),
        (
            "image_dir",
            ["--ring-radius-arcsec", "0.4", "--groups", "0"],
            "--groups can only be used with --manifest",
        ),
        (
            "image_dir",
            ["--ring-radius-arcsec", "0.4", "--conditions", "ring_matched"],
            "--conditions can only be used with --manifest",
        ),
        (
            "image_dir",
            [],
            "--image-dir needs --ring-radius-arcsec",
        ),
        (
            "image_dir",
            ["--ring-radius-arcsec", "0.4", "--device", "gpu"],
            "device must be cpu, cuda, cuda:<index> or mps",
        ),
    ],
)
def test_script_parse_args_rejects_invalid_cli_flags(
    tmp_path, capsys, mode, extra_args, err_match
):
    module = _load_script()
    out_dir = tmp_path / "out"
    src_args = (
        ["--manifest", str(tmp_path / "manifest.json")]
        if mode == "manifest"
        else ["--image-dir", str(tmp_path / "imgs")]
    )
    argv = ["--checkpoint", str(tmp_path / "missing.pt"), *src_args, *extra_args,
            "--output", str(out_dir)]
    with pytest.raises(SystemExit) as exc_info:
        module.main(argv)
    assert exc_info.value.code == 2
    assert err_match in capsys.readouterr().err
    assert not out_dir.exists()


@pytest.mark.parametrize(
    "case",
    ["regular_file", "symlink_to_file", "broken_symlink", "path_beneath_file"],
)
def test_script_parse_args_rejects_non_directory_output(
    tmp_path, monkeypatch, capsys, case
):
    module = _load_script()
    existing_file = tmp_path / "existing.txt"
    existing_file.write_bytes(b"keep-me")

    if case == "regular_file":
        out_path = existing_file
    elif case == "symlink_to_file":
        out_path = tmp_path / "sym_to_file"
        try:
            out_path.symlink_to(existing_file)
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")
    elif case == "broken_symlink":
        out_path = tmp_path / "broken_sym"
        try:
            out_path.symlink_to(tmp_path / "missing_target")
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")
    else:
        out_path = existing_file / "sub"

    def fail_if_called(*_args, **_kwargs):
        pytest.fail("run() should not be called for invalid --output")

    monkeypatch.setattr(module, "run", fail_if_called)

    argv = [
        "--checkpoint",
        str(tmp_path / "missing.pt"),
        "--manifest",
        str(tmp_path / "manifest.json"),
        "--output",
        str(out_path),
    ]
    with pytest.raises(SystemExit) as exc_info:
        module.main(argv)

    assert exc_info.value.code == 2
    assert "--output must be a directory" in capsys.readouterr().err
    assert existing_file.read_bytes() == b"keep-me"


@pytest.mark.parametrize("case", ["existing_empty_dir", "new_dir"])
def test_script_parse_args_accepts_valid_output_paths(tmp_path, case):
    module = _load_script()
    if case == "existing_empty_dir":
        out_path = tmp_path / "existing_out"
        out_path.mkdir()
    else:
        out_path = tmp_path / "new_out"

    args = module.parse_args(
        [
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--output",
            str(out_path),
        ]
    )
    assert args.output == out_path


def test_script_parse_args_valid_modes_and_default_groups(tmp_path):
    module = _load_script()
    ckpt = str(tmp_path / "m.pt")
    out_dir = str(tmp_path / "out")

    man_args = module.parse_args(
        ["--checkpoint", ckpt, "--manifest", str(tmp_path / "manifest.json"), "--output", out_dir]
    )
    assert man_args.groups == list(module.AGREED_GROUPS)
    assert man_args.conditions is None
    assert man_args.files is None

    dir_args = module.parse_args(
        [
            "--checkpoint", ckpt,
            "--image-dir", str(tmp_path / "imgs"),
            "--ring-radius-arcsec", "0",
            "--files", "cdm_1.npy",
            "--output", out_dir,
        ]
    )
    assert dir_args.groups is None
    assert dir_args.conditions is None
    assert dir_args.files == ["cdm_1.npy"]
    assert dir_args.ring_radius_arcsec == 0.0


@pytest.mark.parametrize(
    "conditions, expected_conditions",
    [
        (["nominal"], ["nominal"]),
        (["ring_matched", "nominal"], ["nominal", "ring_matched"]),
        (None, ["nominal", "ring_matched"]),
    ],
    ids=["single-condition", "both-conditions", "default-conditions"],
)
def test_manifest_preserves_valid_condition_selection(
    tmp_path, conditions, expected_conditions
):
    module = _load_script()
    manifest = _write_manifest(tmp_path / "bench", groups=(0, 1))

    rows = module.images_from_manifest(manifest, [1, 0], conditions, None)

    expected = [
        f"{group:03}_{label}_{condition}.npy"
        for group in (0, 1)
        for label in CLASSES
        for condition in expected_conditions
    ]

    assert [row["path"] for row in rows] == expected


def test_manifest_preserves_known_condition_without_matching_rows(tmp_path):
    module = _load_script()
    manifest = _write_manifest(tmp_path / "bench", groups=(0, 1))

    data = json.loads(manifest.read_text())
    data["images"] = [
        row for row in data["images"]
        if not (row["group"] == 0 and row["condition"] == "nominal")
    ]
    manifest.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="no images match"):
        module.images_from_manifest(manifest, [0], ["nominal"], None)

    rows = module.images_from_manifest(
        manifest, [0], ["nominal", "ring_matched"], None
    )

    assert [row["path"] for row in rows] == [
        f"000_{label}_ring_matched.npy" for label in CLASSES
    ]


def test_manifest_reports_sorted_unknown_conditions_before_hashing(
    tmp_path, monkeypatch
):
    module = _load_script()
    manifest = _write_manifest(tmp_path / "bench", groups=(0,))

    def unexpected_hash(*args, **kwargs):
        pytest.fail("Images must not be hashed for unknown conditions")

    monkeypatch.setattr(module, "file_sha256", unexpected_hash)

    with pytest.raises(ValueError) as exc:
        module.images_from_manifest(
            manifest, [0], ["ring_matchd", "nominal", "Nominal"], None
        )

    assert str(exc.value) == (
        f"conditions ['Nominal', 'ring_matchd'] are not in {manifest}"
    )
