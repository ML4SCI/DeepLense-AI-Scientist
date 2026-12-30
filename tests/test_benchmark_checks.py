"""Regression tests for load_and_verify_benchmark() checks (#1129).

Each test breaks one invariant of a minimal valid benchmark in tmp_path and
checks that load_and_verify_benchmark() raises the matching ValueError.
Offline, no API key or GPU needed.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import pytest
import numpy as np

from scripts import eval_model1_distribution_shift as ev


def _save(path: Path, image: np.ndarray) -> str:
    np.save(path, image)
    return sha256(path.read_bytes()).hexdigest()


def _make_benchmark(
    folder: Path,
    conditions: tuple[str, ...] = ev.CONDITIONS,
) -> tuple[dict, dict[tuple[str, str], dict]]:
    """Write a minimal valid 1-group benchmark and return (manifest, rows_by_label_cond)."""
    rng = np.random.default_rng(0)
    folder.mkdir()
    rows = []
    for label in ev.CLASSES:
        images = {c: rng.random(ev.IMAGE_SHAPE, dtype=np.float32) for c in conditions}
        # Pairing rule: no_sub ring_matched must be byte-identical to no_sub nominal.
        if label == "no_sub":
            images["ring_matched"] = images["nominal"]
        for condition, image in images.items():
            name = f"000_{label}_{condition}.npy"
            bkg, psf = ev.OBSERVATIONAL_PARAMS.get(
                condition, (ev.NOMINAL_BACKGROUND_RMS, ev.NOMINAL_PSF_FWHM)
            )
            rows.append(
                {
                    "group": 0,
                    "label": label,
                    "condition": condition,
                    "path": name,
                    "sha256": _save(folder / name, image),
                    "factor": 1.0,
                    "host_mass": 1e12,
                    "background_rms": bkg,
                    "psf_fwhm": psf,
                    "target": 1.0,
                    "achieved": 1.0,
                }
            )
    manifest = {
        "version": 2,
        "campaign": "benchmark",
        "namespace": [360, 2],
        "shape": list(ev.IMAGE_SHAPE),
        "dtype": "float32",
        "conditions": list(conditions),
        "streams": [{}],
        "images": rows,
    }
    by_label_cond = {(r["label"], r["condition"]): r for r in rows}
    return manifest, by_label_cond


def test_valid_benchmark_is_accepted(tmp_path: Path):
    folder = tmp_path / "bench"
    manifest, _ = _make_benchmark(folder)
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    bench = ev.load_and_verify_benchmark(folder, expected_groups=1)
    assert len(bench["by_key"]) == len(ev.CLASSES) * len(ev.CONDITIONS)


def _new_image(key: tuple[str, str], change):
    """Replace one image file on disk and update its SHA-256 in the manifest."""

    def edit(_manifest: dict, rows: dict[tuple[str, str], dict], folder: Path) -> None:
        path = folder / rows[key]["path"]
        rows[key]["sha256"] = _save(path, change(np.load(path), folder))

    return edit
    


def _with_nan(image: np.ndarray, _folder: Path) -> np.ndarray:
    image[0, 0] = np.nan
    return image


@pytest.mark.parametrize(
    "edit, conditions, expected_groups, match",
    [
        # L282: manifest version
        (lambda m, r, d: m.update(version=1), ev.CONDITIONS, 1, "Unsupported manifest version: 1"),
        # L321: image shape in manifest
        (lambda m, r, d: m.update(shape=[64, 64]), ev.CONDITIONS, 1, r"Unexpected image shape in manifest: \[64, 64\]"),
        # L323: dtype in manifest
        (lambda m, r, d: m.update(dtype="float64"), ev.CONDITIONS, 1, "Unexpected dtype in manifest: 'float64'"),
        # L335: source group count
        (None, ev.CONDITIONS, 100, "Expected 100 source groups, found 1"),
        # L341: streams length matches group count
        (lambda m, r, d: m.update(streams=[{}, {}]), ev.CONDITIONS, 1, r"Manifest streams count \(2\) != group count \(1\)"),
        # L348: image row count
        (lambda m, r, d: m["images"].remove(r[("cdm", "mass_095")]), ev.CONDITIONS, 1, "Expected 21 image rows, found 20"),
        # L359: unique/valid (group, label, condition) key
        (lambda m, r, d: r[("cdm", "mass_095")].update(condition="mass_105"), ev.CONDITIONS, 1, r"Invalid or duplicate manifest key: \(0, 'cdm', 'mass_105'\)"),
        # L362: unique relative file path
        (lambda m, r, d: r[("no_sub", "ring_matched")].update(path=r[("no_sub", "nominal")]["path"]), ev.CONDITIONS, 1, "Duplicate relative path in manifest: 000_no_sub_nominal.npy"),
        # L375: host_mass matches nominal_host * factor
        (lambda m, r, d: r[("cdm", "nominal")].update(host_mass=2e12), ev.CONDITIONS, 1, "Inconsistent host_mass/factor for 000_cdm_nominal.npy"),
        # L385: observational shifts keep nominal factor=1.0 (host_mass updated too so L375 passes)
        (lambda m, r, d: r[("cdm", "bkg_002")].update(factor=0.5, host_mass=5e11), ev.EXTENDED_CONDITIONS, 1, "Observational shift bkg_002 must preserve nominal host factor"),
        # L401: PSF width matches expected condition value
        (lambda m, r, d: r[("cdm", "nominal")].update(psf_fwhm=0.2), ev.CONDITIONS, 1, "Unexpected psf_fwhm for 000_cdm_nominal.npy"),
        # L409: ring_matched residual tolerance (< 1e-6)
        (lambda m, r, d: r[("cdm", "ring_matched")].update(achieved=1.1), ev.CONDITIONS, 1, "Ring-matching residual out of tolerance for 000_cdm_ring_matched.npy"),
        # L416: image file shape and dtype (SHA-256 updated so L371 passes)
        (_new_image(("cdm", "nominal"), lambda img, d: img[:64, :64]), ev.CONDITIONS, 1, r"expected float32 \(150, 150\), got float32 \(64, 64\)"),
        # L420: finite pixels only (SHA-256 updated so L371 passes)
        (_new_image(("cdm", "nominal"), _with_nan), ev.CONDITIONS, 1, "contains non-finite pixels"),
        # L441: distinct digests across non-paired images (SHA-256 updated so L371 passes)
        (_new_image(("cdm", "nominal"), lambda img, d: np.load(d / "000_axion_nominal.npy")), ev.CONDITIONS, 1, "Unexpected duplicate image digest"),
    ],
    ids=[
        "manifest_version",
        "manifest_shape",
        "manifest_dtype",
        "group_count",
        "streams_count",
        "image_row_count",
        "duplicate_manifest_key",
        "duplicate_relative_path",
        "host_mass_factor_mismatch",
        "observational_shift_factor",
        "unexpected_psf_fwhm",
        "ring_match_residual",
        "image_file_shape_dtype",
        "non_finite_pixels",
        "duplicate_image_digest",
    ],
)
def test_invalid_benchmark_is_rejected(
    tmp_path: Path, edit, conditions, expected_groups, match
):
    folder = tmp_path / "bench"
    manifest, rows = _make_benchmark(folder, conditions)
    if edit is not None:
        edit(manifest, rows, folder)
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        ev.load_and_verify_benchmark(folder, expected_groups=expected_groups)