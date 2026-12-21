# Recovery Architecture Search Comparison (#475 M5)

- **Mode:** `replay-source` (`docs/paper_run.json`)
- **Pool & budget:** 10 candidates, `top_k=4`, `rounds=1`
- **Data:** train=`train_small` (1800), val=`val` (1800)
- **Epochs:** baseline `4`, halving rungs `[2, 4]`, recheck `12`
- **Recovery knobs:** `explore_k=2`, `time_cap_s=60.0`, `probe_cost=True`, `recheck_top_n=2`

## Results

### Equal-budget comparison (12 vs 12 epochs)

- **Recovery (`cnn_medium_s4` @ 12 ep):** 0.7022 [0.681, 0.723]
- **Baseline (`resnet_small_s4` @ 12 ep):** 0.6689 [0.647, 0.690]
- **Equal-budget validation delta:** `+0.0333` (95% paired bootstrap CI `[+0.0050, +0.0617]`)

### What each search delivers (12 vs 4 epochs)

| Arm | Winner | Val Accuracy (95% Wilson CI) | Test Accuracy (95% Wilson CI) | History Evals | Recheck Evals | Candidate-Epochs | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (default) | `resnet_small_s4` | 0.6967 [0.675, 0.717] | - | 4 | 0 | 16 | 85.97 |
| Recovery (#475) | `cnn_medium_s4` | 0.7022 [0.681, 0.723] | - | 6 | 2 | 52 | 292.81 |

- **Validation delta:** `+0.0056` (95% paired bootstrap CI `[-0.0222, +0.0328]`)
- **Like-for-like validation at 12 epochs:** `cnn_medium_s4` `0.7022` vs `resnet_small_s4` `0.6689` (`+0.0333`)
- **Explored candidate won:** `False`
- **Recheck flipped winner:** `True`
- **Timed-out candidate evals:** `0`

## How to Read This

- **Run-to-run noise:** Same-seed, same-budget GPU evaluations varied (`resnet_small_s4` @ 4 ep scored 0.6967 (baseline) vs 0.6717 (recovery, 45/1800 images); `cnn_small_deep_s4` @ 4 ep scored 0.3411 (baseline) vs 0.3472 (recovery, 11/1800 images); `cnn_medium_s4` @ 4 ep scored 0.3556 (baseline) vs 0.3511 (recovery, 8/1800 images)).
- **Budget asymmetry:** The baseline ran 16 candidate-epochs (85.97 s), while recovery ran 52 candidate-epochs (292.81 s) across probes, halving, and recheck.
- **Exploration draw odds:** With `explore_k=2` over 6 unpicked candidates, any specific outside-shortlist architecture is sampled with probability 33.3%; unsampled outside-shortlist models are not trained here.
- **Baseline settings:** Uses default `strategy='fixed'` with `top_k=4` and `rounds=1` on the 10-candidate pool.
- **Replay scope:** When replaying `docs/paper_run.json`, the judge ranking was originally generated for the 1,800-image Model I split, and `probe_cost=True` logs probe timings without altering the fixed replayed ranking.

## Environment & Dataset Provenance

- **Hardware & stack:** `NVIDIA GeForce RTX 4060 Laptop GPU`, `torch==2.11.0+cu128`, `cuda=12.8`, `python==3.12.10`, `commit=e57a524`
- **Dataset generator:** scripts/gen_model1_dataset.py (DeepLenseSim a0c0191, pyHalo 64582db, lenstronomy 1.9.2, seeds 20261221/20261222/20261223, split seed 0)
- **Split SHA-256 digests:** `train_small`=`5fc0e225695ddb44...`, `val`=`e1d74a3ec36cd227...`

```sh
uv run python scripts/run_recovery_search_comparison.py --source docs/paper_run.json --data-root <model1-data> --train-dir train_small --val-dir val --top-k 4 --max-rounds 1 --candidate-epochs 4 --explore-k 2 --explore-seed 0 --halving-rungs 2,4 --recheck-top-n 2 --recheck-epochs 12 --probe-cost --time-cap-s 60.0 --equal-budget-baseline --out <out.json> --md-out <out.md>
```
