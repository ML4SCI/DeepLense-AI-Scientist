
# Dataset Split Integrity Audit

## Overview

The dataset split-integrity audit detects byte-identical `.npy` files within and across named dataset splits.

This helps identify accidental duplicate images that may cause data leakage between training, validation, and test datasets.

The audit is read-only. It does not modify, move, or delete dataset files.

## Running the Audit

Run the following command, replacing the example paths with actual dataset directories:

```bash
uv run python scripts/audit_dataset_splits.py \
  --split train=/actual/path/to/train \
  --split validation=/actual/path/to/validation
```

Provide at least two named splits. Each split must point to an existing directory.

## Duplicate Detection

The audit calculates a SHA-256 hash of each `.npy` file's raw bytes.

It reports:

- Within-split duplicates: identical files appearing more than once in the same split.
- Cross-split duplicates: identical files appearing in different splits.

Each duplicate report includes the SHA-256 hash and relative file paths.

## Failing on Cross-Split Duplicates

Use this option to return a nonzero exit code when cross-split duplicates are detected:

```bash
uv run python scripts/audit_dataset_splits.py \
  --split train=/actual/path/to/train \
  --split validation=/actual/path/to/validation \
  --fail-on-cross-split-duplicates
```

## Exit Codes

- `0`: Audit completed successfully.
- `1`: Cross-split duplicates were found and the failure option was enabled.
- `2`: Invalid input or an audit error occurred.

## Limitations

Duplicate detection is based on raw file bytes, not decoded image content.

Files representing the same image will not be detected as duplicates if their NumPy headers, data types, shapes, encodings, or other byte representations differ.