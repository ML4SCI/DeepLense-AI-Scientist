# Super Resolution AI Scientist

This workflow extends DLens with x2 grayscale super resolution. It trains and compares candidate models on paired images, checks them against an iterative autoencoder baseline trained on the same data, and writes an experiment report. The validation set chooses models; the test set stays held out.

## Install

Use Python 3.12 or later from the repository root:

```bash
uv sync
```

## Data

Supply matching `.npy` files under these directories:

```text
splits/train/LR/   splits/train/HR/
splits/val/LR/     splits/val/HR/
```

The filename of each LR image must match its HR image. Images must be single channel, and HR must be twice the LR height and width. Use the same `train` and `val` splits for both stages. Dataset arrays are not included in this source package.

## 1. Train and measure the baseline

The Kaggle workflow uses the compact iterative autoencoder from the earlier SR run. Train it for 50 epochs with width 32, batch size 4, and 200 training batches per epoch. A fixed 128-pair validation subset selects the checkpoint. The best checkpoint then generates PSNR and SSIM scores on **every** `val` pair using eight refinement steps.

```bash
python baselines/atal_gupta/iterative_train.py \
  --splits-root /path/to/splits \
  --epochs 50 \
  --out-dir /path/to/iterative_baseline

python baselines/atal_gupta/iterative_evaluate.py \
  --splits-root /path/to/splits \
  --checkpoint /path/to/iterative_baseline/best_model.pt \
  --out-dir /path/to/iterative_baseline
```

Keep the checkpoint and metrics together outside Git. Resume interrupted training with `--resume /path/to/iterative_baseline/last.pt` and the same settings. This model is adapted from the project's earlier `iterative-auto-encoder-kaggle.ipynb`.

On resume, the trainer re-scores the saved best model on the same validation subset
using the current pixel-weighted L1 before comparing it with new epochs. This also
supports checkpoints predating the mixed-size loss fix, without changing their config.
Training continues from the last checkpoint's weights and optimizer, with its RNG state
restored. New checkpoints record `best_epoch` so later resumes do not select a best
model by comparing historical losses computed on different scales. Historical per-epoch
losses remain as originally recorded; the best-model loss and `best_val_l1` are refreshed.

Baseline checkpoints store the full ordered `training_sample_ids` and
`validation_sample_ids` as top-level fields, separate from `config`. Resume rejects
changed IDs or order before re-scoring or writing output, including validation IDs
outside the checkpoint-scoring subset. IDs are filename stems; changing image contents
without changing filenames is not detected. Old checkpoints without either field still
resume with a warning that the original splits cannot be verified. After a successful
legacy resume, both checkpoint files record the current IDs for subsequent checks;
this does not retroactively verify the earlier data. Incomplete or malformed ID metadata
is rejected rather than treated as a legacy checkpoint.

Baseline evaluation also checks the full ordered validation IDs against the checkpoint
passed to `--checkpoint` before scoring or writing results. An ID or ordering mismatch
is rejected. Legacy checkpoints without validation IDs still evaluate with a warning
that the original validation split cannot be verified; evaluation does not modify them.

Validation caps per-image PSNR at 150 dB so exact matches have finite values in CSV summaries and rankings. The standalone bicubic command accepts `--lr-size N` for square inputs other than 75×75. The iterative comparison script reads image sizes from the split and uses the inference steps recorded in the baseline summary.

## 2. Run the scientist

```bash
python scripts/run_sr_scientist.py \
  --splits-root /path/to/splits \
  --baseline-dir /path/to/iterative_baseline \
  --out-dir /path/to/results \
  --train-split train \
  --device auto
```

The runner verifies validation IDs, order, metric settings, and per-image bicubic scores before using the selected baseline. By default, the planner and selection are deterministic. To enable LLM proposals and judging, configure `DLENS_MODEL_PROVIDER` and `DLENS_MODEL` (see `.env.example`) and add `--use-llm`. The runner saves its state as it progresses; use `--resume` with the same output directory after an interruption. Run one round at a time with `--rounds-this-run 1` if desired.

A fresh campaign refuses an output directory containing old trial records (`*/run.json`)
when there is no saved campaign state, before loading data or writing files. Choose a
new output directory rather than deleting the state file to restart. Trial recovery is
only enabled when resuming a validated saved campaign; a trial exported just before an
interruption is then reused without retraining.

Campaign state records the full ordered `validation_sample_ids` actually scored (including
any `--max-val-pairs` limit). Resume requires the same IDs in the same order and rejects
changes before writing campaign output. This checks sample identities, not image-content
hashes; keep the underlying images unchanged too.

For older version-2 campaigns without this field, the runner recovers the IDs from the
existing `bicubic_val_per_image.csv` and checks agreement with saved candidate validation
CSVs, including completed trials recoverable after an interruption. Paths are resolved
under the current output directory, so a campaign can still be moved. Missing, malformed,
or conflicting artifacts prevent resume: restore the original campaign artifacts or use
a new output directory. A successful legacy resume saves the recovered IDs in state.

When starting a fresh campaign with `--prior-run-json`, the prior report's validation
sample IDs must match the IDs scored in the new campaign in the same order. A legacy
report without saved IDs can still be imported if it passes the existing metric and
baseline checks. The runner warns that it cannot verify the validation split.
Prior runs are renamed `prior:<original id>`, and so are their `resumed_from` links, so they
never share an ID with the new campaign's runs. A campaign saved before this change gets the
prefix when it resumes.

With `--use-llm`, the generator proposes `screening_epochs` for each architecture before promotion. After screening, an epoch planner chooses additional promotion epochs for each selected architecture. It then chooses additional tuning epochs before every tuning run, including the first. Set the allowed ranges with `--min-search-epochs`/`--search-epochs`, `--min-promotion-epochs`/`--promotion-epochs`, and `--min-tune-epochs`/`--tune-epochs`. The maximum flags retain their fixed-budget behavior without an LLM. Epoch choices and rationales are saved in the run state and report. Promotion and tuning continue from checkpoints, so their epoch counts are additional training epochs. If a tuning step would train the same setup as a run already measured for that model (same starting checkpoint, architecture, learning rate, loss, L1 weight, augmentation and epochs), it uses that run's result instead of training again, and the report says which run it reused.

The default LLM ranges are 1–10 screening epochs, 1–30 additional promotion epochs, and 1–30 additional tuning epochs. The special-family promotion multiplier defaults to 1, so these ranges apply to every family; `--special-promotion-multiplier` can raise the promotion ceiling when explicitly set.

For an LR size other than 75×75, add `--lr-size N` to the scientist command. The baseline loader reads the paired image dimensions directly.

Create a report from a completed run:

```bash
python scripts/report_sr_scientist.py /path/to/results/sr_scientist_run.json
```

Run checks with `uv run pytest tests`.

## Code locations

- `src/dlens/`: models, data loader, metrics, training, selection, and agents
- `scripts/`: scientist runner, bicubic baseline runner, and report generator
- `baselines/atal_gupta/`: iterative autoencoder model, trainer, and evaluator
- `tests/`: focused code checks

Training datasets, checkpoints, experiment outputs, and cached files are excluded from Git.
The [HSC/HST results package](sr_results/hsc_hst_bb358f6/README.md) is a documented exception for experiment summaries and supporting scores.
