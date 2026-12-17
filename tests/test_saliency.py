"""Tests for saliency (``dlens.tools._saliency``) and ``scripts/run_saliency.py``
(#426, milestone 4). Offline, CPU only, tiny synthetic models and images.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlens.schemas._model_design import ArchFamily, ArchitectureSpec  # noqa: E402
from dlens.tools._saliency import (  # noqa: E402
    annulus_mask,
    annulus_share,
    grad_cam,
    gradcam_layer,
    integrated_gradients,
    load_checkpoint,
    map_similarity,
    randomized_model,
)
from dlens.tools._torch_backends import build_model  # noqa: E402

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
    attr_rot, _ = integrated_gradients(model, np.rot90(x).copy(), 2, steps=16)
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


def test_ig_rejects_non_2d_image():
    with pytest.raises(ValueError, match="2-D"):
        integrated_gradients(_model(ArchFamily.CNN), np.zeros((1, HW, HW)), 0)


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
    for r, w in [(-1, 1), (5, 0), (float("nan"), 1), (5, True)]:
        with pytest.raises(ValueError):
            annulus_mask((HW, HW), r, w)


def test_annulus_share_values():
    mask = annulus_mask((HW, HW), 10, 2)
    inside = np.where(mask, -3.0, 0.0)  # negative attribution counts by magnitude
    assert annulus_share(inside, mask)["share"] == pytest.approx(1.0)
    uniform = annulus_share(np.ones((HW, HW)), mask)
    assert uniform["share"] == pytest.approx(uniform["area_fraction"])
    assert uniform["enrichment"] == pytest.approx(1.0)
    outside = annulus_share(np.where(mask, 0.0, 1.0), mask)
    assert outside["share"] == 0 and outside["enrichment"] == 0
    zero = annulus_share(np.zeros((HW, HW)), mask)
    assert zero["share"] is None and zero["enrichment"] is None


def test_annulus_share_rejects_bad_maps():
    mask = annulus_mask((HW, HW), 10, 2)
    with pytest.raises(ValueError, match="shape"):
        annulus_share(np.ones((4, 4)), mask)
    with pytest.raises(ValueError, match="non-finite"):
        annulus_share(np.full((HW, HW), np.nan), mask)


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


def test_map_similarity():
    a = _image(6)
    assert map_similarity(a, -a) == pytest.approx(1.0)  # absolute values
    assert map_similarity(a, 2 * a) == pytest.approx(1.0)
    assert abs(map_similarity(a, _image(7))) < 0.1
    assert np.isnan(map_similarity(np.ones((4, 4)), a[:4, :4]))
    with pytest.raises(ValueError, match="differ"):
        map_similarity(a, a[:4])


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


def _write_manifest(root: Path, groups=(0, 1, 50, 99), target=0.5) -> Path:
    root.mkdir()
    rows = []
    rng = np.random.default_rng(0)
    for g in groups:
        for label in CLASSES:
            for condition in ("nominal", "ring_matched"):
                name = f"{g:03}_{label}_{condition}.npy"
                np.save(root / name, rng.poisson(5, size=(HW, HW)).astype(np.float32))
                row = {"group": g, "label": label, "condition": condition, "factor": 1.0,
                       "host_mass": 1e12, "path": name,
                       "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()}
                if condition == "ring_matched":
                    row |= {"target": target, "achieved": target, "residual": 0.0}
                rows.append(row)
    path = root / "manifest.json"
    path.write_text(json.dumps({"version": 2, "shape": [HW, HW], "images": rows}))
    return path


@pytest.mark.parametrize("family", [ArchFamily.CNN, ArchFamily.VIT], ids=lambda f: f.value)
def test_script_on_a_manifest(tmp_path, family):
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, family)
    manifest = _write_manifest(tmp_path / "bench")
    out = tmp_path / "out"
    module = _load_script()
    assert module.main(["--checkpoint", str(ckpt), "--manifest", str(manifest),
                        "--output", str(out), "--steps", "4"]) == 0

    result = json.loads((out / "saliency.json").read_text(), parse_constant=pytest.fail)
    rows = result["images"]
    assert [r["group"] for r in rows] == [0] * 6 + [50] * 6 + [99] * 6  # 0,50,99 only
    assert list(result["per_class"]) == CLASSES
    assert all(v["n"] == 6 for v in result["per_class"].values())
    assert set(result["per_condition"]) == {"nominal", "ring_matched"}
    assert rows[0]["ring_radius_px"] == pytest.approx(10.0)  # 0.5" / 0.05"
    assert 0 <= rows[0]["ig"]["share"] <= 1
    assert "spearman_with_trained" in rows[0]["sanity"]
    assert ("gradcam" in rows[0]) == (family is ArchFamily.CNN)
    maps = np.load(out / "maps.npz")
    expected = {"ig_0", "ig_random_0"} | ({"gradcam_0"} if family is ArchFamily.CNN else set())
    assert expected <= set(maps.files)
    assert maps["ig_0"].shape == (HW, HW)

    # A second run into the same directory is refused rather than overwriting.
    with pytest.raises(SystemExit):
        module.main(["--checkpoint", str(ckpt), "--manifest", str(manifest),
                     "--output", str(out)])


def test_script_selects_conditions_and_skips_sanity(tmp_path):
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, ArchFamily.CNN)
    manifest = _write_manifest(tmp_path / "bench")
    out = tmp_path / "out"
    _load_script().main(["--checkpoint", str(ckpt), "--manifest", str(manifest),
                         "--output", str(out), "--steps", "2", "--groups", "1",
                         "--conditions", "nominal", "--no-sanity"])
    result = json.loads((out / "saliency.json").read_text())
    assert [(r["group"], r["condition"]) for r in result["images"]] == [(1, "nominal")] * 3
    assert "sanity" not in result["images"][0]
    assert "per_class_random" not in result


def test_script_checks_hashes_and_groups(tmp_path):
    module = _load_script()
    manifest = _write_manifest(tmp_path / "bench")
    with pytest.raises(ValueError, match="groups \\[7\\]"):
        module.images_from_manifest(manifest, [0, 7], None, None)
    np.save(tmp_path / "bench" / "050_cdm_nominal.npy", np.zeros((HW, HW), np.float32))
    with pytest.raises(ValueError, match="SHA-256"):
        module.images_from_manifest(manifest, [50], None, None)


def test_script_on_an_image_dir(tmp_path):
    ckpt = tmp_path / "model.pt"
    _save_checkpoint(ckpt, ArchFamily.RESNET)
    images = tmp_path / "val"
    images.mkdir()
    for name in ("cdm_1.npy", "axion_2.npy", "no_sub_3.npy", "other_4.npy"):
        np.save(images / name, _image())
    module = _load_script()
    with pytest.raises(ValueError, match="ring-radius"):
        module.main(["--checkpoint", str(ckpt), "--image-dir", str(images),
                     "--output", str(tmp_path / "a")])
    module.main(["--checkpoint", str(ckpt), "--image-dir", str(images), "--output",
                 str(tmp_path / "b"), "--ring-radius-arcsec", "0.4", "--steps", "2"])
    rows = json.loads((tmp_path / "b" / "saliency.json").read_text())["images"]
    assert [(r["path"], r["label"]) for r in rows] == [
        ("axion_2.npy", "axion"), ("cdm_1.npy", "cdm"), ("no_sub_3.npy", "no_sub")]
    assert "gradcam" in rows[0]
