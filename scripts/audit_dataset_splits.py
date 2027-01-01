"""Command-line interface for auditing dataset split integrity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dlens.tools._dataset_split_audit import audit_dataset_splits


def parse_split(value: str) -> tuple[str, Path]:
    """Parse a split argument in NAME=DIR format."""
    if "=" not in value:
        raise argparse.ArgumentTypeError("Split must use NAME=DIR format.")

    name, directory = value.split("=", 1)

    if not name.strip() or not directory.strip():
        raise argparse.ArgumentTypeError(
            "Both split name and directory must be provided."
        )

    return name.strip(), Path(directory).expanduser()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit .npy files for duplicate content across dataset splits."
    )

    parser.add_argument(
        "--split",
        action="append",
        type=parse_split,
        required=True,
        metavar="NAME=DIR",
        help="Named dataset split directory. Provide at least two splits.",
    )

    parser.add_argument(
        "--fail-on-cross-split-duplicates",
        action="store_true",
        help="Exit with status 1 if cross-split duplicates are found.",
    )

    args = parser.parse_args(argv)

    splits = {}

    for name, directory in args.split:
        if name in splits:
            parser.error(f"Duplicate split name: {name}")
        splits[name] = directory

    if len(splits) < 2:
        parser.error("At least two named splits must be provided.")

    try:
        report = audit_dataset_splits(splits)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    scanned_files = report["scanned_files"]
    within = report["within_split_duplicates"]
    cross = report["cross_split_duplicates"]

    print("Scanned .npy files:")
    for split_name, count in sorted(scanned_files.items()):
        print(f"  {split_name}: {count}")

    if not within and not cross:
        print("\nNo duplicate .npy files found.")
    else:
        if within:
            print("\nWithin-split duplicates:")
            for group in within:
                print(f"\nSHA-256: {group['sha256']}")
                print(f"Split: {group['split']}")
                for path in group["paths"]:
                    print(f"  - {path}")

        if cross:
            print("\nCross-split duplicates:")
            for group in cross:
                print(f"\nSHA-256: {group['sha256']}")
                for file_info in group["files"]:
                    print(f"  - [{file_info['split']}] {file_info['path']}")

    if args.fail_on_cross_split_duplicates and cross:
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
