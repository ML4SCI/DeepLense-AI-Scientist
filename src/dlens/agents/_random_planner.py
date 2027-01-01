"""Seeded, metric-independent control for the experiment planner."""

from __future__ import annotations

import random
from typing import get_args

from pydantic import ValidationError

from dlens.schemas._experiment import ExperimentState, PlannerAction, PlannerDecision
from dlens.schemas._model_design import TrainingConfig


class RandomSearchPlannerStrategy:
    """Sample one training intervention per call, without reading the scores.

    Create a fresh strategy per run. Reusing one continues its random stream.

    - Multiply learning rate or weight decay by a log-uniform factor in
      [0.1, 10]. Positive weight decay can also drop to zero. At zero,
      restart from the schema default before scaling.
    - Double or halve batch size or epochs (round down, always double at 1).
    - Switch early stopping patience between zero and a uniform integer
      from 1 through the current epoch count.
    - Draw dropout uniformly in [0, 1), switch to a different scheduler,
      or toggle augmentation.

    Skip unchanged moves and proposals rejected by TrainingConfig.
    """

    name = "random_search"
    decision_source = "random_search"

    def __init__(self, seed: int = 0) -> None:
        if seed < 0:
            raise ValueError("Planner seed must be nonnegative")
        self._rng = random.Random(seed)

    async def decide(self, state: ExperimentState) -> PlannerDecision:
        cfg = state.runs[-1].training_config if state.runs else None
        if cfg is None:
            raise ValueError(
                "Random search requires a completed run with a training config"
            )

        rng = self._rng
        # Only fields exposed in PLANNER_SYSTEM_PROMPT. The loop also accepts
        # loss and optimizer, but neither is a planner intervention.
        candidates = [
            "learning_rate",
            "weight_decay",
            "batch_size",
            "epochs",
            "early_stop_patience",
            "dropout",
            "lr_scheduler",
            "augment",
        ]
        rng.shuffle(candidates)
        for key in candidates:
            value = self._sample(key, cfg)
            try:
                proposed = TrainingConfig(**{**cfg.model_dump(), key: value})
            except ValidationError:
                continue
            if proposed != cfg:
                return PlannerDecision(
                    action=PlannerAction.TRAIN,
                    updated_params={key: getattr(proposed, key)},
                    rationale=f"Random search sampled a change to {key}.",
                    source="random_search",
                )
        # Toggling augmentation always gives a valid alternative.
        raise RuntimeError("No valid training intervention available")

    def _sample(self, key: str, cfg: TrainingConfig) -> float | int | str | bool:
        rng = self._rng
        current = getattr(cfg, key)
        if key in ("learning_rate", "weight_decay"):
            if key == "weight_decay" and current and rng.choice((True, False)):
                return 0.0
            # Log-uniform local move. Restart from the schema default at zero.
            scale = current or TrainingConfig.model_fields[key].default
            return scale * 10 ** rng.uniform(-1, 1)
        if key in ("batch_size", "epochs"):
            return (
                current * 2
                if current == 1 or rng.choice((True, False))
                else current // 2
            )
        if key == "early_stop_patience":
            return 0 if current else rng.randint(1, cfg.epochs)
        if key == "dropout":
            return rng.random()
        if key == "lr_scheduler":
            options = get_args(TrainingConfig.model_fields[key].annotation)
            return rng.choice([option for option in options if option != current])
        if key == "augment":
            return not current
        raise ValueError(f"Unknown training intervention: {key}")
