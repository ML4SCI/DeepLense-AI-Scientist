cat > docs/DATASET_SPLIT_AUDIT.md <<'EOF'
# Dataset Split Integrity Audit

## Overview

The dataset split-integrity audit detects byte-identical `.npy` files within and across named dataset splits.

This helps identify accidental duplicate images that may cause data leakage between training, validation, and test datasets.

The audit is read-only. It does not modify, move, or delete dataset files.

## Running the Audit

Run the following command:

```bash
uv run python scripts/audit_dataset_splits.py \
  --split train=/path/to/train \
  --split validation=/path/to/validation \
  --split test=/path/to/testq