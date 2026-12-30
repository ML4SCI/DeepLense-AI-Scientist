# Reading notes for the Model I results

Dated notes on how to read the published Model I results. The results pages stay as they
were published, and no number on them changes. Each note names the pages and the
sentences it is about.

## 2026-12-30: a high `no_sub` F1 doesn't show that detection is solved

**About:**

- [Classification results](CLASSIFICATION_RESULTS.md), "Reading of the results":
  "**Substructure detection is nearly solved** (no_sub F1 0.944)"
- [Multi-seed results](MULTI_SEED_RESULTS.md), Experiment B, with a `no_sub` F1 of 0.9826:
  "nearly all residual error is cdm↔axion, i.e. the physically hard discrimination rather
  than detection"

In Model I, every class starts with the same 1e12 host, and `cdm` and `axion` add mass on
top of it. Their rings are larger, so a network can tell that an image isn't `no_sub` from
the size of its ring alone.

The [Phase 4 evaluation](model1_phase4_results/README.md) has a condition without this
cue. In `ring_matched`, the host is made lighter until the ring is as large as in the
`no_sub` image. Five of the seven networks called 72% to 93% of the substructure images
`no_sub` there, against less than 5% of the nominal ones (means over five seeds on the
holdout, from [`confusion_counts.csv`](model1_phase4_results/confusion_counts.csv)).

The networks behind the two sentences weren't part of that test. So this doesn't show that
they use the size of the ring, only that their `no_sub` F1 can't rule it out.

Details: [#1141](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/1141).

## 2026-12-30: part of the spread between seeds comes from how the last batches were turned

**About** the `cnn_medium_s4` seeds on these pages:

- [Measured run](model1_measured_run/README.md), "Why the seeds differ", which gives the
  late starts as the reason
- [Checkpoint comparison](model1_measured_run/checkpoint_comparison.md), "In short":
  "Seed 1 is the weakest in both sets"
- [Reference run](model1_reference_run/README.md), "Per-Seed Accuracy", on seed 1: "its
  nominal accuracy is lowest"
- [Phase 4 results](model1_phase4_results/README.md), the nominal accuracies of the three
  `cnn_medium_s4` arms: `0.7820 ± 0.0911` and `0.7993 ± 0.0878` after 25 epochs,
  `0.8927 ± 0.0162` after 60

These networks were trained with `augment=True`, which gives all 32 images of a batch the
same flips and quarter turns. The source galaxy leans the same way in every Model I image,
so in about half of the training batches, all images lean the other way. For scoring,
BatchNorm uses running averages, and the last 20 batches carry about 88% of their weight.
Validation images are never turned, so the accuracy partly depends on how the last batches
happened to be turned. The turns come from the seed. The three sets of 25-epoch runs (the
measured run, the reference run and Phase 4's T4 control) therefore share them and aren't
independent of each other.

Every number on these pages is right for the checkpoint it describes. How much the turns
change the accuracies will be measured in
[#783](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/783).

Details: [#1195](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/1195).
