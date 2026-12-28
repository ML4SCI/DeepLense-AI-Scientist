# Budget fairness: does a fixed epoch budget compare architecture families?

**Date: 2026-08-17** · Harnesses: `scripts/run_budget_validity.py`,
`scripts/finish_broader_search.py` · Raw:
`docs/broader_search/e4_*.json`, `docs/broader_search/round3.json`,
`docs/broader_search/tuning*.json`, `docs/broader_search/run_partial.log`

> **CORRECTION 2026-12-27 — the training-cost figures didn't match the raw files.**
> The accuracy, gap, gain and Kendall tau figures are unaffected. So are the
> conclusions: the equivariant models still dominate the cost of the search, and
> parameter count is still a poor proxy for compute. The original text is in the
> [`dlens-aaai-fss-2026`](https://github.com/ML4SCI/DeepLense-AI-Scientist/releases/tag/dlens-aaai-fss-2026)
> release.
>
> - **`equivariant_c4_wider`: "no recorded time" instead of 1,080 s/epoch.**
>   `run_partial.log` ends after 7 of its 10 epochs, without a time, and
>   `round3.json` only has a projection. The message of commit 903dad2 calls the figure
>   a measured cost, but the timing was never committed. Everything built on it is gone:
>   the range up to ~1,080 s/epoch, the factor of ~243, the 39x, the ~3 hours and the
>   36x. As an estimate, not a measurement, the model would take about 150 to 230
>   s/epoch: it needs 13.4 GMACs per image against 23.9 for `equivariant_c4_big`, and a
>   training step took 0.48 to 0.72 times as long on an M4 MacBook Air
>   ([#940](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/940)).
> - **Cost table: all three runs instead of one.** It showed the 25-epoch runs (the
>   10-epoch one for `equivariant_c4_big`), where the ViT (40.3 s/epoch) and the hybrid
>   (42.1) were about two to three times slower than in their other two runs. The range
>   now comes from the 10-epoch runs, so it starts at 4.8 s/epoch instead of 4.4, and
>   `equivariant_c4_mid` is at 2.4x `cnn_deeper_s4` instead of 2.5x.
> - **Equivariant share of the training time in rounds 1 and 2: 77%, not 88%.** In
>   `run_partial.log` it is 3,855.9 of 5,003.3 s. Leaving out the last two candidates
>   of round 2 gives 88%.
> - **Cost against parameter count: "doesn't follow" instead of "anti-correlated".**
>   Over the eight timed models the rank correlation is only -0.19.
> - **Round 3's unevaluated candidate:** "ran out of budget" rested on the projection,
>   so the text now says only that it was never evaluated.
> - **Two slips in the text:** round 1's shortlist isn't the first four rows of the
>   accuracy table, and the discarded seed-1 run would have overstated the paired mean
>   by about a quarter (+0.0244 instead of +0.0197), not by half.
> - **Gain ratios: 702x and 398x are gone (2026-12-28).** They divided by the
>   convolutional models' mean gain from 10 to 25 epochs, a net 2 of 5,400 validation
>   images. One image fewer or more would give about 1,460x or 490x instead of 702x,
>   and from 10 to 50 epochs the same ratio is -16x. The table now gives the three mean
>   gains in percentage points. The conclusion isn't affected
>   ([#987](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/987)).

This document did not exist when the papers first cited it; it is written from the
artifacts so the figures have an in-repo home rather than living only in JSON.

The architecture search prunes its shortlist on a short training run (default 10
epochs) and promotes the winner. With the candidate space broadened from two
families to six (`docs/` — see `src/dlens/tools/_torch_backends.py`), the question
is whether that budget measures architecture quality or merely convergence speed.

All runs: 7,200 train / 1,800 validation, 150x150 single channel, 3 classes,
seed 0, batch 32, cross-entropy, identical to `ArchitectureSearch._evaluate`
except for the epoch budget.

## Validation accuracy at three budgets

| Model | Family | Params | @10 ep | @25 ep | @50 ep | gap @50 |
|---|---|---|---|---|---|---|
| `cnn_deeper_s4` | cnn | 1.367 M | **0.9033** | **0.9039** | 0.8956 | +0.1044 |
| `resnet_deep_narrow` | resnet | 3.277 M | 0.8778 | 0.8922 | 0.8633 | +0.1363 |
| `hybrid_conv2_attn6` | hybrid | 4.838 M | 0.4600 | 0.7406 | **0.8456** | +0.0588 |
| `equivariant_c4_mid` | equivariant | 0.287 M | 0.7206 | 0.7894 | **0.8211** | +0.0321 |
| `resnet_micro_4stage` | resnet | 1.228 M | 0.8433 | 0.8294 | 0.8067 | +0.1933 |
| `mlpmixer_small_8b_d256` | mlpmixer | 2.252 M | 0.6683 | 0.6717 | 0.6456 | +0.3544 |
| `vit_small_8b_d192` | vit | 3.623 M | 0.3967 | 0.6567 | 0.6433 | +0.3567 |

`cnn_deeper_s4`, `resnet_deep_narrow`, `equivariant_c4_mid` and
`resnet_micro_4stage` are round 1's shortlist (what the search trained). The other
three are the non-convolutional candidates the judge ranked 5th, 6th and 7th —
just outside the top-4 cut, so the search never trained them. Without those three
the question cannot be answered at all: round 1's shortlist contains exactly one
non-convolutional model, so any within-shortlist comparison is restricted to what
the filter already promoted.

## Rank by budget

- **@10:** cnn, resnet_deep, resnet_micro, equivariant, mixer, hybrid, vit
- **@25:** cnn, resnet_deep, resnet_micro, equivariant, hybrid, mixer, vit
- **@50:** cnn, resnet_deep, **hybrid**, equivariant, **resnet_micro**, mixer, vit

Kendall tau on the round-1 shortlist: **+1.000** between 10 and 25 epochs,
**+0.667** between 10 and 50. The winner is preserved at every budget. Across all
seven models `hybrid` climbs from 6th to 3rd and `equivariant` overtakes
`resnet_micro_4stage`.

## Mean gain from 10 to 25 epochs, by family group

| Group | n | Mean gain (percentage points) |
|---|---|---|
| convolutional (cnn + resnet) | 3 | **+0.04** |
| attention-based (hybrid + vit) | 2 | **+27.03** |
| all non-convolutional | 4 | +15.32 |

At 10 epochs `vit_small_8b_d192` scored **0.3967** against a **0.333** chance
floor for three balanced classes: the budget had not measured that architecture,
it had failed to train it.

## Three convergence regimes coexist in one candidate pool

1. **Peak early, then decline into overfitting.** Convolutional and residual
   models peak at 25 epochs (or at 10, for `resnet_micro_4stage`) and lose accuracy
   by 50, with gaps of +0.104 to +0.193.
2. **Still improving at 50 epochs.** `hybrid_conv2_attn6` (gap +0.0588) and
   `equivariant_c4_mid` (gap +0.0321) are still underfitting at 50. The hybrid's
   deficit against the leading convolutional model narrows monotonically: **44.3
   points at 10 epochs, 16.3 at 25, 5.0 at 50**, with no sign of flattening.
3. **Converge by 25 and overfit severely.** `mlpmixer` and `vit` reach ~0.64--0.67
   and then overfit hard (gaps ~0.355). For these two the verdict is *not*
   budget-dependent: they are genuinely weaker on this task, not under-trained.

Because regimes 1 and 2 move in opposite directions, **no single fixed budget
compares these families fairly.** No non-convolutional family overtakes the
leading convolutional model at any budget tested, but for the hybrid and
equivariant families the comparison is unresolved rather than settled.

## Per-epoch training cost (7,200 images, MPS)

Seconds per epoch: the recorded time of a run, which includes one validation pass,
divided by its number of epochs.

| Model | Family | Params | 10-epoch run | 25-epoch run | 50-epoch run |
|---|---|---|---|---|---|
| `resnet_micro_4stage` | resnet | 1.228 M | 4.8 | 4.4 | 8.0 |
| `resnet_deep_narrow` | resnet | 3.277 M | 9.5 | 9.0 | 18.3 |
| `mlpmixer_small_8b_d256` | mlpmixer | 2.252 M | 10.1 | 10.7 | 19.4 |
| `vit_small_8b_d192` | vit | 3.623 M | 14.6 | 40.3 | 14.2 |
| `hybrid_conv2_attn6` | hybrid | 4.838 M | 21.8 | 42.1 | 21.3 |
| `cnn_deeper_s4` | cnn | 1.367 M | 28.5 | 27.6 | 41.2 |
| `equivariant_c4_mid` | equivariant | 0.287 M | 69.5 | 68.9 | 68.6 |
| `equivariant_c4_big` | equivariant | 1.920 M | 316.1 | — | — |
| `equivariant_c4_wider` | equivariant | 0.769 M | no recorded time | — | — |

No single column is clean. The ViT and the hybrid were much slower in the 25-epoch
runs than in the other two, and `cnn_deeper_s4`, both ResNets and the mixer were much
slower in the 50-epoch runs. The figures below use the 10-epoch runs, the only ones
that cover all eight timed models.

**Range 4.8 to 316 s/epoch, a factor of about 65** — and it doesn't follow
parameter count: the 0.287 M equivariant model costs 2.4x the 1.367 M CNN, and the
1.920 M one costs 11x. Cause: exact C4 equivariance forbids strided
convolution, so the network holds full 150x150 resolution throughout while
carrying four orientation channels, and the group convolution rebuilds a
four-fold expanded weight tensor on every forward pass.

Consequence for the search: **77% of rounds 1--2 training time went to two
equivariant models**. Parameter count is a poor proxy for compute once the space
spans families.

## Search outcome and the two-seed result

Round 1 best 0.9033; round 2 produced nothing better; round 3 produced
`cnn_s4_mid_w224` at 0.9139, which the tuning loop raised to 0.9222 (seed 0). A
single-round search terminates at 0.9033 and never sees the winner.

Round 3 is **3 of 4 shortlisted candidates evaluated**. The unevaluated one is
`equivariant_c4_wider`, which that round's judge ranked **first**. No claim that
the search rejected equivariant designs is supportable for round 3: this candidate
was never evaluated.

| | seed 0 | seed 1 | mean | spread |
|---|---|---|---|---|
| `cnn_s4_mid_w224` (1.192 M) val | 0.9222 | 0.9211 | 0.9217 | 0.0011 |
| `cnn_s4_mid_w224` **test** | 0.9278 | 0.9250 | **0.9264** | 0.0028 |
| `resnet34` (21.280 M) test | 0.9083 | 0.9050 | 0.9066 | 0.0033 |
| **paired difference** | +0.0195 | +0.0200 | **+0.0197** | — |

Consistent in sign and magnitude, ~7x the winner's own seed spread, at **17.9x**
fewer parameters.

> **Discarded run.** A first seed-1 attempt reported test 0.9344 but hit a Metal
> command-buffer fault mid-training ("operations may not have completed") while
> sharing the GPU with the 50-epoch sweep. The clean re-run reports 0.9250, so the
> faulted run was 0.0094 optimistic and would have overstated the paired mean by
> about a quarter. Retained as `docs/broader_search/tuning_seed1.json`; **do not use.**
