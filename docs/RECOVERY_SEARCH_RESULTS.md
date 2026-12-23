# Recovery Architecture Search Comparison (#475 M5)

- **Mode:** `replay-source` (`docs/paper_run.json`)
- **Pool & budget:** 10 candidates, `top_k=4`, `rounds=1`
- **Data:** train=`train_small` (1800), val=`val` (1800), test=`test` (1800)
- **Epochs:** baseline `4`, halving rungs `[2, 4]`, recheck `12`
- **Recovery knobs:** `explore_k=2`, `time_cap_s=60.0`, `probe_cost=True`, `recheck_top_n=2`

## Results

### Equal-budget comparison (12 vs 12 epochs)

**Headline:** `cnn_medium_s4` finished above `resnet_small_s4` in every 12-epoch copy in this run (0.7883-0.8061 vs 0.6506-0.6933 val).

- **Recovery (`cnn_medium_s4` @ 12 ep):** val 0.7883 [0.769, 0.807], test 0.8033 [0.784, 0.821]
- **Baseline (`resnet_small_s4` @ 12 ep):** val 0.6506 [0.628, 0.672], test 0.6283 [0.606, 0.650]
- **Equal-budget validation delta:** `+0.1378` (95% paired bootstrap CI `[+0.1117, +0.1639]`)
- **Vs recovery recheck's own `resnet_small_s4` copy (`0.6933`):** `+0.0950`
- **Equal-budget test delta:** `+0.1750` (95% paired bootstrap CI `[+0.1489, +0.2022]`, exact McNemar p < 0.0001)

### What each search delivers (12 vs 4 epochs)

| Arm | Winner | Val Accuracy (95% Wilson CI) | Test Accuracy (95% Wilson CI) | History Evals | Recheck Evals | Candidate-Epochs | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (default) | `resnet_small_s4` | 0.6728 [0.651, 0.694] | 0.6806 [0.659, 0.702] | 4 | 0 | 16 | 93.06 |
| Recovery (#475) | `cnn_medium_s4` | 0.7883 [0.769, 0.807] | 0.8033 [0.784, 0.821] | 6 | 2 | 58 | 300.23 |

- **Validation delta:** `+0.1156` (95% paired bootstrap CI `[+0.0911, +0.1411]`)
- **Test delta:** `+0.1228` (95% paired bootstrap CI `[+0.0978, +0.1467]`, exact McNemar p < 0.0001)
- **Explored candidate won:** `False`
- **Recheck flipped winner:** `True`
- **Timed-out candidate evals:** `0`

## Full 10-Candidate Pool at 12 Epochs (Regret)

| Candidate | Judge Rank | Status | Val Accuracy | Train Accuracy | Params (M) | Wall (s) |
|---|---:|---|---:|---:|---:|---:|
| `cnn_medium_s4` | #4 | shortlisted | 0.8061 | 0.9011 | 2.539 | 80.6 |
| `resnet_large_s4` | #10 | rejected | 0.7556 | 0.9056 | 31.460 | 82.0 |
| `cnn_wide_s4` | #7 | rejected | 0.6767 | 0.7628 | 4.651 | 106.3 |
| `resnet_deep_narrow_s4` | #6 | rejected | 0.6756 | 1.0000 | 3.340 | 26.3 |
| `resnet_small_s4` | #2 | shortlisted | 0.6544 | 1.0000 | 2.797 | 85.9 |
| `resnet_mediumplus_s4` | #5 | rejected | 0.6528 | 0.9994 | 4.735 | 26.7 |
| `cnn_small_deep_s4` | #3 | shortlisted | 0.6367 | 0.7122 | 1.911 | 70.5 |
| `resnet_wide_shallow_s3` | #1 | shortlisted | 0.5356 | 0.9406 | 1.227 | 20.0 |
| `resnet_tiny_s3` | #8 | rejected | 0.3839 | 0.7717 | 0.078 | 20.8 |
| `cnn_tiny_s3` | #9 | rejected | 0.3411 | 0.3933 | 0.024 | 14.3 |

- **Pool best at 12 epochs:** `cnn_medium_s4` (`0.8061`)
- **Recovery regret (from pool table):** `0.0000`
- **Baseline regret (from pool table):** `0.1517`

## How to Read This

- **Run-to-run GPU noise:** Same-seed, same-budget replicates varied across runs (`resnet_small_s4` @ 4 ep: 0.6728 vs 0.6872 (26/1800 images); `cnn_small_deep_s4` @ 4 ep: 0.3506 vs 0.3406 (18/1800 images); `cnn_medium_s4` @ 4 ep: 0.3567 vs 0.3428 (25/1800 images); `resnet_small_s4` @ 12 ep: 0.6933 (recheck) vs 0.6506 (equal-budget retrain, 77/1800 images); `resnet_small_s4` @ 12 ep vs validity run: 0.6933 vs 0.6544 (70/1800 images); `cnn_medium_s4` @ 12 ep vs validity run: 0.7883 vs 0.8061 (32/1800 images)).
- **12-epoch replicates (this JSON):** `cnn_medium_s4` scored 0.7883 (recheck), 0.8061 (pool) vs `resnet_small_s4` 0.6933 (recheck), 0.6506 (equal-budget retrain), 0.6544 (pool); `cnn_medium_s4` finished above `resnet_small_s4` in every 12-epoch copy. In an earlier replicate on the same train_small/val files (commit 64322bc in #689), cnn_medium_s4 scored 0.7022 vs resnet_small_s4 0.6689 (equal-budget retrain) and 0.6744 (recheck), for an equal-budget delta of +0.0333 (95% CI [+0.0050, +0.0617]).
- **Which knob did the work:** In this run, the 12-epoch `recheck_top_n=2` stage flipped the winner to `cnn_medium_s4`. Explored candidates (both cut after the 2-epoch rung; neither reached the 4-epoch rung): `resnet_large_s4` (0.3333 at 2 ep, pool #2/10 (0.7556 @ 12 ep)), `resnet_tiny_s3` (0.3272 at 2 ep, pool #9/10 (0.3839 @ 12 ep)).
- **Budget asymmetry:** Baseline ran 16 candidate-epochs (93.06 s), while recovery ran 58 candidate-epochs (300.23 s) across probes, all halving rungs, and rechecks.
- **Interval scope:** Paired bootstrap CIs and McNemar p-values quantify image sampling uncertainty on the fixed checkpoints, not training run-to-run GPU kernel noise.
- **Exploration draw odds:** With `explore_k=2` over 6 unpicked candidates, any specific outside-shortlist model is sampled with probability 33.3%.
- **Baseline settings & replay scope:** Uses default `strategy='fixed'` with `top_k=4` and `rounds=1` on the 10-candidate pool. When replaying `docs/paper_run.json`, this is a fresh draw from the Model I recipe (not the original `paper_run` image files), and `probe_cost=True` logs probe timings without altering the fixed replayed ranking.

## Environment & Dataset Provenance

- **Hardware & stack:** `NVIDIA GeForce RTX 4060 Laptop GPU`, `torch==2.11.0+cu128`, `cuda=12.8`, `python==3.12.10`, `commit=7c7aa08`, `git_dirty=False`
- **Re-summarized at:** `commit=da3537e`, `git_dirty=False`
- **Dataset generator:** scripts/gen_model1_dataset.py outside Docker in a Python 3.10 venv with sandbox/Dockerfile pins (DeepLenseSim a0c0191, pyHalo 64582db, lenstronomy 1.9.2, numpy 1.26.4, scipy 1.13.1, astropy 5.3.4): `python scripts/gen_model1_dataset.py no_sub 1200 <raw> 20261221`, `cdm 1200 <raw> 20261222`, `axion 1200 <raw> 20261223`; split 50/50 via `uv run python scripts/prepare_deeplense_dataset.py --src <raw> --out <model1-data> --classes no_sub,cdm,axion --val-frac 0.5 --seed 0` and rename `<model1-data>/train` to `<model1-data>/train_small` (1,800 train_small, 1,800 val); held-out test generated via `gen_model1_dataset.py no_sub 600 <model1-data>/test 777`, `cdm 600 <model1-data>/test 778`, `axion 600 <model1-data>/test 779` (1,800 test).
- **Canonical split SHA-256 digests (`docs/model1_distribution_shift.md` recipe):**
  - `train_small`: `a45df20b89814704c80571e494547f0cea484b0561f77fc9c8b65b98fad7db8d`
  - `val`: `cde05b5eb4161bcb48345610fae3eb4f6321a5e0a9887e951b2eda111f132985`
  - `test`: `a01aebcd1ac87c6b137da840b514611e50df2ab8b7b163166b99f21940736270`

```sh
uv run python scripts/run_recovery_search_comparison.py --source docs/paper_run.json --data-root <model1-data> --train-dir train_small --val-dir val --test-dir test --top-k 4 --max-rounds 1 --candidate-epochs 4 --explore-k 2 --explore-seed 0 --halving-rungs 2,4 --recheck-top-n 2 --recheck-epochs 12 --probe-cost --time-cap-s 60.0 --equal-budget-baseline --e4-json <e4_12.json> --e3b-json <e3b_12.json> --dataset-generator scripts/gen_model1_dataset.py outside Docker in a Python 3.10 venv with sandbox/Dockerfile pins (DeepLenseSim a0c0191, pyHalo 64582db, lenstronomy 1.9.2, numpy 1.26.4, scipy 1.13.1, astropy 5.3.4): 1,200/class (seeds 20261221/20261222/20261223) split 50/50 via prepare_deeplense_dataset.py (--val-frac 0.5 --seed 0) into train_small (1,800) and val (1,800), plus 600/class held-out test (seeds 777/778/779) --out <out.json> --md-out <out.md>
```

- **Re-summary command:**

```sh
uv run python scripts/run_recovery_search_comparison.py --resummarize docs/recovery_search_comparison.json --e4-json '<e4_12.json>' --e3b-json '<e3b_12.json>' --dataset-generator 'scripts/gen_model1_dataset.py outside Docker in a Python 3.10 venv with sandbox/Dockerfile pins (DeepLenseSim a0c0191, pyHalo 64582db, lenstronomy 1.9.2, numpy 1.26.4, scipy 1.13.1, astropy 5.3.4): `python scripts/gen_model1_dataset.py no_sub 1200 <raw> 20261221`, `cdm 1200 <raw> 20261222`, `axion 1200 <raw> 20261223`; split 50/50 via `uv run python scripts/prepare_deeplense_dataset.py --src <raw> --out <model1-data> --classes no_sub,cdm,axion --val-frac 0.5 --seed 0` and rename `<model1-data>/train` to `<model1-data>/train_small` (1,800 train_small, 1,800 val); held-out test generated via `gen_model1_dataset.py no_sub 600 <model1-data>/test 777`, `cdm 600 <model1-data>/test 778`, `axion 600 <model1-data>/test 779` (1,800 test).' --prior-replicate-note 'In an earlier replicate on the same train_small/val files (commit 64322bc in #689), cnn_medium_s4 scored 0.7022 vs resnet_small_s4 0.6689 (equal-budget retrain) and 0.6744 (recheck), for an equal-budget delta of +0.0333 (95% CI [+0.0050, +0.0617]).' --out '<out.json>' --md-out '<out.md>'
```
