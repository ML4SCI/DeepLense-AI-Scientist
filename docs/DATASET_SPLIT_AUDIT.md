# Dataset Split Integrity Audit

## Overview

The dataset split-integrity audit detects byte-identical `.npy` files within and across named dataset splits.

This helps identify accidental duplicate images that may cause data leakage between training, validation, and test datasets.

The audit is read-only. It does not modify, move, or delete dataset files.

The existing `prepare_deeplense_dataset.py` script already prevents the same file from being linked into multiple splits. This audit complements that protection by detecting separately written copies of identical files.

## Running the Audit

Run the following command, replacing the example paths with actual dataset directories:

```bash
uv run python scripts/audit_dataset_splits.py \
  --split train=/actual/path/to/train \
  --split validation=/actual/path/to/validation
```

Provide at least two named splits. Each split must point to an existing directory.

Split directories must be distinct and must not contain one another. Each split must contain at least one `.npy` file.

The audit searches recursively through subdirectories and considers files with the lowercase `.npy` extension. Reported file paths are relative to their respective split directories.

Dangling `.npy` symbolic links are reported as audit errors. Symbolic directory links are traversed safely without repeatedly visiting the same resolved directory. A symlink from one split into another counts as overlapping splits (exit code 2).

## Duplicate Detection

The audit calculates a SHA-256 hash of each `.npy` file's raw bytes.

It reports:

- Within-split duplicates: identical files appearing more than once in the same split.
- Cross-split duplicates: identical files appearing in different splits.

Each duplicate report includes the SHA-256 hash and the relative paths of all files belonging to that duplicate group.

The audit also prints the number of `.npy` files scanned in each split.

Within-split duplicates are reported but do not cause a nonzero exit code.

## Failing on Cross-Split Duplicates

Use this option to return a nonzero exit code when cross-split duplicates are detected:

```bash
uv run python scripts/audit_dataset_splits.py \
  --split train=/actual/path/to/train \
  --split validation=/actual/path/to/validation \
  --fail-on-cross-split-duplicates
```

Without this option, the audit returns success even when duplicates are found. With this option enabled, only cross-split duplicates cause the audit to fail.

## Exit Codes

- `0`: Audit completed successfully. Duplicates may still have been reported if the failure option was not enabled.
- `1`: Cross-split duplicates were found and the failure option was enabled.
- `2`: Invalid input or an audit error occurred, such as a missing directory, an empty split, overlapping split directories, or a dangling `.npy` symbolic link.

## Limitations

Duplicate detection is based on raw file bytes, not decoded image content.

Files representing the same image will not be detected as duplicates if their NumPy headers, data types, shapes, encodings, or other byte representations differ.
