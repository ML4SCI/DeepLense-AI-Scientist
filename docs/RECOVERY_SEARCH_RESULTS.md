# Recovery Architecture Search Comparison (#475 M5)

- **Mode:** `replay-source`
- **Data:** train=`train` (720), val=`val` (270)
- **Epochs:** baseline `4`, halving rungs `[2, 4]`, recheck `12`
- **Recovery knobs:** `explore_k=2`, `time_cap_s=60.0`, `probe_cost=True`, `recheck_top_n=2`

| Arm | Winner | Val Accuracy | Test Accuracy | History Evals | Recheck Evals | Wall (s) |
|---|---|---:|---:|---:|---:|---:|
| Baseline (default) | `resnet_small_s4` | 0.6741 | 0.6259 | 2 | 0 | 16.59 |
| Recovery (#475) | `resnet_large_s4` | 0.6852 | 0.6815 | 4 | 2 | 93.05 |

- **Validation delta:** `+0.0111`
- **Test delta:** `+0.0556`
- **Explored candidate won:** `True` (`resnet_large_s4`, ranked 10th/last by the judge in `docs/paper_run.json`, was sampled by `explore_k=2`, promoted by halving `[2, 4]`, and reached `0.6852` val / `0.6815` test at `12` epochs vs baseline `resnet_small_s4` at `0.6741` val / `0.6259` test)
- **Recheck flipped winner:** `False`
- **Timed-out candidate evals:** `0`

## Environment & Dataset Provenance
- **Hardware:** `NVIDIA GeForce RTX 4060 Laptop GPU` (8188 MiB VRAM), `torch==2.11.0+cu128` (`cuda: True`)
- **Candidate pool & judge ranking:** Replayed from `docs/paper_run.json` via `--source docs/paper_run.json` (`--n-candidates 6 --top-k 2 --max-rounds 1 --seed 0 --explore-seed 0`), so no live LLM API key is required to reproduce the training/selection run.
- **Dataset:** Seeded (`np.random.default_rng(42)`) 3-class (`no_sub`, `cdm`, `axion`) 150x150 `float32` ray-traced SIE + NFW subhalo / vortex substructure lensing images (720 train, 270 val, 270 test).
- **Raw data:** [`docs/recovery_search_comparison.json`](recovery_search_comparison.json)
