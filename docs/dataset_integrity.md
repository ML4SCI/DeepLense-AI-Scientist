# Dataset integrity and reproducibility

Dataset-plan and simulation generation can optionally record SHA-256 hashes for
the `.npy` files they write. Hashing is disabled by default; enable it with
`hash_files=True`:

```python
manifest = execute_dataset_plan(plan, hash_files=True)
output = execute_simulation(config, hash_files=True)
```

Each recorded per-file SHA-256 covers the serialized `.npy` bytes, including
the NumPy header. Dataset-plan manifests also record a dataset-level digest.
That digest is the SHA-256 of UTF-8 lines ordered by filename:

```text
<file_sha256>  <filename>\n
```

The canonical `canonical_dataset_sha256(dataset_directory, class_names)`
helper hashes the loader-visible, class-prefixed `.npy` files using this same
ordering and format. A published dataset recipe may instead hash every
`*.npy` file in a directory. The digests match when no unrelated `.npy` files
are present; otherwise the recipe may include files outside the loader-visible
class inventory.

## Seeds and splits

Every image's seed comes from the plan's `seed` and its position in the plan,
not from the plan ID or output folder. Two plans with the same seed therefore
use the same random numbers, and with the same settings they write the same
images, so give each split (training, validation, test) its own seed.
`run_experiment_loop.py --write-run-manifest` stops before training when a
validation image is a byte-for-byte copy of a training image; for other
scripts, `scripts/audit_dataset_splits.py --fail-on-cross-split-duplicates`
runs the same check.

## Manifest verification

`DatasetManifest.to_dataset_ref()` preserves the original behavior for a
hashless manifest: it does not scan the file inventory or hash files, and uses
the manifest's `output_dir` as the `DatasetRef.root`. Passing
`to_dataset_ref(verify=True)` requests full inventory verification. If the
manifest records per-file hashes or a dataset digest, or sets
`hash_files: true`, verification runs automatically, even without
`verify=True`.

Verification checks the manifest class order, completed chunks, listed-file
inventory, generated counts, and any recorded hashes. When `hash_files: true`
is set, verification rejects the manifest if any listed file is missing a
recorded SHA-256 hash or if `dataset_sha256` is missing. It rejects missing or
unexpected loader-visible `.npy` files and detects changed files when hashes
are recorded. For verification, the dataset directory is selected in this
order: an explicit `manifest_dir`, the directory recorded when the manifest
was loaded, then `output_dir`. The selected path is resolved before checking.
Hashless explicit verification checks inventory and counts, but cannot provide
cryptographic integrity checks without recorded hashes.

## Interrupted dataset plans

The manifest records `hash_files: true` so hashing remains enabled when an
interrupted plan is resumed, including when interruption occurs before any
chunk hash or dataset digest has been written. The default `false` value is
omitted from serialization and applied when reading hashless or legacy
manifests. Each regenerated chunk receives fresh per-file hashes; stale hashes
are cleared when a chunk is reset. A dataset-level digest is written only after
every chunk has completed successfully and every generated file has a recorded
hash.

Legacy manifests without the `hash_files` field load with hashing disabled.
Optional hash fields with no value are omitted from serialized manifests and
simulation metadata.
