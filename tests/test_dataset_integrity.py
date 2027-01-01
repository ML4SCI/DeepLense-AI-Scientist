"""Regression tests for dataset manifest integrity checks (#829)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from dlens.schemas import ChunkStatus, DatasetClassSpec, DatasetPlan, SubstructureType
from dlens.tools._dataset_integrity import (
    canonical_dataset_sha256,
    dataset_sha256_from_hashes,
    loader_file_sha256s,
)
from dlens.tools._dataset_plan import execute_dataset_plan
from dlens.tools._sim_backends import MockBackend


def _build_manifest(tmp_path: Path, *, hash_files: bool = True):
    plan = DatasetPlan(
        classes=[
            DatasetClassSpec(
                substructure_type=SubstructureType.NO_SUBSTRUCTURE,
                num_images=2,
            ),
            DatasetClassSpec(
                substructure_type=SubstructureType.CDM,
                num_images=2,
            ),
        ],
        seed=0,
    )
    return execute_dataset_plan(
        plan,
        backend=MockBackend(),
        output_root=tmp_path,
        hash_files=hash_files,
    )


def test_canonical_dataset_sha256_rejects_empty_class_names(tmp_path: Path):
    manifest = _build_manifest(tmp_path)

    with pytest.raises(ValueError, match=re.escape("class_names must not be empty.")):
        canonical_dataset_sha256(manifest.output_dir, [])


def test_canonical_dataset_sha256_rejects_classes_without_samples(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    expected = (
        f"No .npy samples found under {manifest.output_dir!r} "
        "for class(es) ['cdmm']."
    )

    with pytest.raises(ValueError, match=re.escape(expected)):
        canonical_dataset_sha256(manifest.output_dir, ["no_sub", "cdmm"])


def test_manifest_rejects_incomplete_chunks(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    chunk = manifest.chunks[0]
    chunk.status = ChunkStatus.PENDING

    expected = f"Manifest chunk {chunk.chunk_index} is not completed (status: pending)."
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=True)


def test_manifest_rejects_undeclared_chunk_classes(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    chunk = manifest.chunks[0]
    chunk.class_name = "axion"

    expected = "Manifest chunk 0 has undeclared class 'axion'."
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=True)


def test_manifest_rejects_generated_count_mismatch(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    chunk = manifest.chunks[0]
    chunk.generated_count = 1

    expected = (
        "Manifest chunk 0 records 2 filename(s), but generated_count is 1."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=True)


def test_manifest_rejects_duplicate_filenames_within_chunk(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    chunk = manifest.chunks[0]
    filename = chunk.filenames[0]
    chunk.filenames.append(filename)
    chunk.generated_count += 1

    expected = (
        f"Manifest contains an invalid or duplicate filename: {filename!r}."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=True)


def test_manifest_rejects_filenames_containing_directories(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    chunk = manifest.chunks[0]
    chunk.filenames[0] = "sub/no_sub_00000.npy"

    expected = (
        "Manifest contains an invalid or duplicate filename: "
        "'sub/no_sub_00000.npy'."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=True)


def test_manifest_rejects_hashes_outside_chunk_inventory(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    chunk = manifest.chunks[0]
    chunk.file_sha256s["no_sub_99999.npy"] = "0" * 64

    expected = (
        "Manifest hash for 'no_sub_99999.npy' is not in chunk "
        "0's filename inventory."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=True)


def test_manifest_rejects_duplicate_filenames_across_chunks(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    first_chunk, second_chunk = manifest.chunks
    filename = first_chunk.filenames[0]

    second_chunk.filenames.append(filename)
    second_chunk.generated_count += 1
    second_chunk.file_sha256s[filename] = first_chunk.file_sha256s[filename]

    expected = f"Manifest records duplicate filename {filename!r}."
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=True)


def test_manifest_rejects_per_class_generated_count_mismatch(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    manifest.per_class_generated = {"no_sub": 3, "cdm": 1}

    expected = (
        "Manifest per_class_generated does not match the loader-visible file "
        "counts: {'no_sub': 3, 'cdm': 1} != {'no_sub': 2, 'cdm': 2}."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=True)


def test_manifest_rejects_total_generated_count_mismatch(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    manifest.total_generated = 400

    expected = (
        "Manifest total_generated does not match the loader-visible file count: "
        "400 != 4."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=True)


def test_manifest_rejects_dataset_digest_without_rule(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    manifest.dataset_sha256_rule = None

    expected = (
        "Manifest dataset_sha256 and dataset_sha256_rule must be present together."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=True)


def test_manifest_rejects_unsupported_dataset_digest_rule(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    manifest.dataset_sha256_rule = "SHA-256 of something else"

    expected = "Unsupported dataset SHA-256 rule: 'SHA-256 of something else'."
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=True)


def test_loader_file_sha256s_matches_manifest_hashes_and_digest(tmp_path: Path):
    manifest = _build_manifest(tmp_path)
    class_names = list(manifest.class_names)
    recorded = {
        name: digest
        for chunk in manifest.chunks
        for name, digest in (chunk.file_sha256s or {}).items()
    }

    hashes = loader_file_sha256s(manifest.output_dir, class_names)

    assert hashes == recorded
    assert dataset_sha256_from_hashes(hashes) == manifest.dataset_sha256
    assert canonical_dataset_sha256(manifest.output_dir, class_names) == manifest.dataset_sha256


@pytest.mark.parametrize("verify", [False, True])
def test_hash_files_manifest_rejects_all_hashes_stripped(tmp_path: Path, verify: bool):
    manifest = _build_manifest(tmp_path)
    missing_files = sorted(
        filename for chunk in manifest.chunks for filename in chunk.filenames
    )
    manifest.dataset_sha256 = None
    manifest.dataset_sha256_rule = None
    for chunk in manifest.chunks:
        chunk.file_sha256s = None

    expected = (
        "Manifest has hash_files=True, but per-file SHA-256 hash(es) are "
        f"missing for: {missing_files!r}."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=verify)


@pytest.mark.parametrize("verify", [False, True])
def test_hash_files_manifest_rejects_partial_missing_file_hashes(
    tmp_path: Path, verify: bool
):
    manifest = _build_manifest(tmp_path)
    manifest.dataset_sha256 = None
    manifest.dataset_sha256_rule = None
    dropped = manifest.chunks[0].filenames[0]
    manifest.chunks[0].file_sha256s.pop(dropped)

    expected = (
        "Manifest has hash_files=True, but per-file SHA-256 hash(es) are "
        f"missing for: {[dropped]!r}."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=verify)


@pytest.mark.parametrize("verify", [False, True])
def test_hash_files_manifest_rejects_missing_single_file_hash_with_digest(
    tmp_path: Path, verify: bool
):
    manifest = _build_manifest(tmp_path)
    dropped = manifest.chunks[0].filenames[0]
    manifest.chunks[0].file_sha256s.pop(dropped)

    expected = (
        "Manifest has hash_files=True, but per-file SHA-256 hash(es) are "
        f"missing for: {[dropped]!r}."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=verify)


@pytest.mark.parametrize("verify", [False, True])
def test_hash_files_manifest_rejects_missing_dataset_digest(
    tmp_path: Path, verify: bool
):
    manifest = _build_manifest(tmp_path)
    manifest.dataset_sha256 = None
    manifest.dataset_sha256_rule = None

    expected = (
        "Manifest has hash_files=True, but dataset_sha256 and "
        "dataset_sha256_rule are missing."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        manifest.to_dataset_ref(verify=verify)


@pytest.mark.parametrize("verify", [False, True])
def test_complete_hash_files_manifest_passes_verification(
    tmp_path: Path, verify: bool
):
    manifest = _build_manifest(tmp_path, hash_files=True)

    ref = manifest.to_dataset_ref(verify=verify)

    assert ref.root == str(Path(manifest.output_dir).resolve())
    assert ref.num_samples == manifest.total_generated


@pytest.mark.parametrize("verify", [False, True])
def test_hashless_manifest_passes_without_hashes(tmp_path: Path, verify: bool):
    manifest = _build_manifest(tmp_path, hash_files=False)
    assert manifest.hash_files is False
    assert manifest.dataset_sha256 is None
    assert all(chunk.file_sha256s is None for chunk in manifest.chunks)

    ref = manifest.to_dataset_ref(verify=verify)

    expected_root = (
        str(Path(manifest.output_dir).resolve()) if verify else manifest.output_dir
    )
    assert ref.root == expected_root
    assert ref.num_samples == manifest.total_generated
