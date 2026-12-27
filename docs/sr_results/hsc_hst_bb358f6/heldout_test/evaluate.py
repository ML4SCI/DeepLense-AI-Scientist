"""Reproduce the final HSC/HST evaluation using the frozen checkpoints and pinned source."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import torch
from torch.utils.data import DataLoader

REPORT = Path(__file__).resolve().parent
REFERENCE = json.loads((REPORT / "test_summary.json").read_text())
MANIFEST = json.loads((REPORT.parent / "rerun_manifest.json").read_text())


def load_pinned_sources(workspace: Path) -> None:
    """Use the exact model and metric modules without changing the current checkout."""
    commit = REFERENCE["commit"]
    for name, expected_blob in REFERENCE["source_blobs"].items():
        ref = f"{commit}:{name}"
        blob = subprocess.check_output(["git", "rev-parse", "--verify", ref], text=True).strip()
        if blob != expected_blob:
            raise ValueError(f"Source revision mismatch for {name}")
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(["git", "cat-file", "blob", blob]))
    for package in ("src/dlens", "src/dlens/data", "src/dlens/schemas"):
        (workspace / package / "__init__.py").touch()
    sys.path[:0] = [str(workspace / name) for name in ("src", "baselines/atal_gupta")]


def verify_checkpoint(path: Path, expected_hash: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"Checkpoint mismatch for {path}")


def prepare_test_split(archive_path: Path, workspace: Path) -> list[str]:
    """Verify the original split fingerprints and extract only the held-out pairs."""
    train_val_digest = hashlib.sha256()
    test_digest = hashlib.sha256()
    ids = {}
    with ZipFile(archive_path) as archive:
        files = set(archive.namelist())
        for split, count in MANIFEST["settings"]["pairs"].items():
            names = {
                Path(name).name for name in files
                if name.startswith(f"{split}/LR/") and name.endswith(".npy")
            }
            hr_names = {
                Path(name).name for name in files
                if name.startswith(f"{split}/HR/") and name.endswith(".npy")
            }
            if names != hr_names or len(names) != count:
                raise ValueError(f"Unexpected pairs in {split}")
            ids[split] = [Path(name).stem for name in sorted(names)]
            digest = test_digest if split == "test" else train_val_digest
            for name in sorted(names):
                for side in ("LR", "HR"):
                    relative = f"{split}/{side}/{name}"
                    pixels = archive.read(relative)
                    digest.update(f"{relative}:{len(pixels)}\n".encode())
                    digest.update(pixels)
                    if split == "test":
                        path = workspace / relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(pixels)
    if train_val_digest.hexdigest() != REFERENCE["train_val_sha256"]:
        raise ValueError("Training or validation data differs from the original run")
    if test_digest.hexdigest() != REFERENCE["test_sha256"]:
        raise ValueError("Test data differs from the original evaluation")
    if (set(ids["train"]) | set(ids["val"])) & set(ids["test"]):
        raise ValueError("Test IDs overlap with training or validation")
    return ids["test"]


def evaluate(workspace: Path, archive: Path, run: Path, output: Path) -> None:
    from dlens.data.sr_dataset import SRPairDataset
    from dlens.schemas._super_resolution import SRDatasetRef
    from dlens.sr_metrics import METRIC_POLICY, METRICS, bicubic, score_images, summarize_scores
    from dlens.sr_models import SRArchitecture, build_sr_model
    from iterative_model import SimpleUnet, predict_pair

    if METRIC_POLICY != REFERENCE["metric_policy"]:
        raise ValueError("Metric policy differs from the published evaluation")
    checkpoints = REFERENCE["checkpoint"]
    selected = checkpoints["edsr"]
    baseline = checkpoints["iterative_autoencoder"]
    edsr_path = run / "sr_results" / selected["id"] / "model.pt"
    baseline_path = run / baseline["path"]
    verify_checkpoint(edsr_path, selected["sha256"])
    verify_checkpoint(baseline_path, baseline["sha256"])

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cpu")
    chosen = torch.load(edsr_path, map_location=device, weights_only=True)
    edsr = build_sr_model(SRArchitecture(**chosen["architecture"])).eval()
    edsr.load_state_dict(chosen["model"])
    saved = torch.load(baseline_path, map_location=device, weights_only=True)
    config = saved["config"]
    autoencoder = SimpleUnet(config["base_width"]).eval()
    autoencoder.load_state_dict(saved["model"])

    test_ids = prepare_test_split(archive, workspace)
    pairs = SRPairDataset(SRDatasetRef(
        root=str(workspace / "test"), lr_shape=(64, 64), hr_shape=(128, 128),
        scale_factor=2, num_samples=REFERENCE["pairs"],
    ))
    loader = DataLoader(pairs, batch_size=1, shuffle=False)
    scores = {name: [] for name in ("bicubic", "iterative_autoencoder", "edsr")}
    for index, (lr, hr, sample_id) in enumerate(loader):
        with torch.inference_mode():
            predictions = {
                "bicubic": bicubic(lr, hr),
                "iterative_autoencoder": predict_pair(
                    autoencoder, lr, hr, timesteps=config["timesteps"],
                    steps=baseline["inference_steps"], seed=config["seed"] + index,
                ),
                "edsr": edsr(lr),
            }
            for name, prediction in predictions.items():
                scores[name].extend(score_images(prediction, hr, sample_id))

    if any([r["sample_id"] for r in rows] != test_ids for rows in scores.values()):
        raise ValueError("Scored sample IDs differ from the test split")
    rows = []
    for index, sample_id in enumerate(test_ids):
        row = {"sample_id": sample_id}
        for name, values in scores.items():
            row.update({f"{name}_{key}": values[index][key] for key in METRICS})
        rows.append(row)
    with (output / "test_per_image.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        **REFERENCE,
        "torch": torch.__version__,
        "metrics": {name: summarize_scores(values, extended=True) for name, values in scores.items()},
    }
    (output / "test_summary.json").write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", required=True, type=Path, help="Original paired HSC/HST archive")
    parser.add_argument("--run-dir", required=True, type=Path, help="Extracted Kaggle run with checkpoints")
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for evaluation outputs")
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("Choose a new output directory to preserve the original results")
    if MANIFEST["settings"]["commit"] != REFERENCE["commit"]:
        raise ValueError("The manifest and test summary refer to different commits")
    with tempfile.TemporaryDirectory(prefix="sr_heldout_") as temp:
        workspace = Path(temp)
        load_pinned_sources(workspace)
        args.out_dir.mkdir(parents=True, exist_ok=False)
        evaluate(workspace, args.data_zip, args.run_dir, args.out_dir)


if __name__ == "__main__":
    main()
