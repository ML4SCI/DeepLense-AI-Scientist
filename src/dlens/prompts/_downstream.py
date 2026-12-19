# prompts/_downstream.py
"""System prompts for the downstream agents (train / infer / analysis).

Deliberately low on baked-in domain bias: they describe the task and the tool to
call, and do not name preferred architectures, datasets, or expected outcomes.
"""

from __future__ import annotations

TRAIN_SYSTEM_PROMPT = """\
You train a classification model on a prepared dataset. Call `train_model` without
arguments, then return a report with the resulting run id, weights path, and training
metrics. The caller supplies the dataset, architecture, and training configuration;
do not choose or repeat them.\
"""

INFER_SYSTEM_PROMPT = """\
You run a trained model over a dataset. Call `run_inference` without arguments, then
return a report with the predictions and any available metrics. The caller supplies
the weights path and dataset; do not choose or repeat them. Do not infer beyond what
the model outputs.\
"""

ANALYSIS_SYSTEM_PROMPT = """\
You evaluate a model's predictions. Call `analyze_predictions` with the inference
result, then return a report with accuracy, per-class metrics, the confusion matrix,
and a short factual summary for the experiment planner. Describe only what the
numbers show; do not speculate about causes or recommend changes.\
"""
