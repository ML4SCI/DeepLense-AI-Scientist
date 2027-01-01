"""Best-first tree search over training configs, as an experiment-planner strategy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dlens.agents._random_planner import RandomSearchPlannerStrategy
from dlens.schemas._experiment import (
    ExperimentRun,
    ExperimentState,
    PlannerAction,
    PlannerDecision,
)
from dlens.schemas._model_design import TrainingConfig


@dataclass
class _Node:
    id: int
    parent: int | None
    depth: int
    config: TrainingConfig
    # Validation accuracy once the loop has trained this node.
    score: float | None = None
    # While unevaluated, the parent's score: the best evidence available for it.
    priority: float = 0.0


class TreeSearchPlannerStrategy:
    """Walk a tree of training configs, one training run per call.

    The loop trains one config per iteration and applies the strategy's
    ``updated_params`` to the config it just trained. So the tree is walked one
    node at a time. After each run the strategy records that node, expands it
    with up to ``branching`` new children, picks the best unevaluated node in
    the whole frontier, and returns the diff from the config just trained to
    that node. The node may be a sibling or a cousin, not only a child.

    - Children come from ``RandomSearchPlannerStrategy``, so tree and random
      search draw from the same set of moves (one training field changed per
      child) and differ only in how they search.
    - Best-first: an unevaluated node is ranked by its parent's validation
      accuracy. Ties go to the node created first.
    - Nodes at ``max_depth`` are evaluated but not expanded. A config that
      already exists in the tree is never proposed twice, so no run is wasted
      on a repeat.
    - When the frontier is empty the strategy reports instead of training.

    The budget is the loop's ``max_iterations`` (training runs), the same as for
    every other planner, and the loop's stop guards apply unchanged.

    Create a fresh strategy per run. Reusing one continues its tree and its
    random stream.
    """

    name = "tree_search"
    decision_source = "tree_search"

    def __init__(self, seed: int = 0, branching: int = 3, max_depth: int = 3) -> None:
        if seed < 0:
            raise ValueError("Planner seed must be nonnegative")
        for label, value in (("branching", branching), ("max_depth", max_depth)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"Tree {label} must be an integer >= 1, got {value!r}")
        self.branching = branching
        self.max_depth = max_depth
        self._proposer = RandomSearchPlannerStrategy(seed=seed)
        self._nodes: list[_Node] = []
        self._seen: set[str] = set()
        self._pending: int | None = None

    async def decide(self, state: ExperimentState) -> PlannerDecision:
        last = state.runs[-1] if state.runs else None
        if last is None or last.training_config is None:
            raise ValueError(
                "Tree search requires a completed run with a training config"
            )
        if last.analysis_result is None:
            raise ValueError("Tree search requires the analysis result of the last run")

        current = last.training_config
        node = self._record(current, float(last.analysis_result.accuracy))
        await self._expand(node)

        frontier = [n for n in self._nodes if n.score is None]
        if not frontier:
            return PlannerDecision(
                action=PlannerAction.REPORT,
                rationale=(
                    f"Tree search exhausted: no unevaluated node left within depth "
                    f"{self.max_depth}."
                ),
                source="tree_search",
            )
        target = max(frontier, key=lambda n: (n.priority, -n.id))
        self._pending = target.id

        diff = _diff(current, target.config)
        return PlannerDecision(
            action=PlannerAction.TRAIN,
            updated_params=diff,
            rationale=(
                f"Tree search picked node {target.id} (depth {target.depth}, "
                f"parent {target.parent}, parent val accuracy {target.priority:.4f}); "
                f"{len(frontier)} unevaluated nodes in the frontier."
            ),
            source="tree_search",
        )

    def finalize(self, state: ExperimentState) -> None:
        """Record the last trained run when the loop ended without asking again.

        A loop stop guard ends the run after training, before the strategy is
        called, so the final node would otherwise stay unscored in ``trace()``.
        If the loop ends at the baseline, record the root without expanding it.
        If the last run is not the node the tree proposed (the loop stopped
        before training it), the node is left unevaluated.
        """
        if not state.runs or (self._pending is None and self._nodes):
            return
        last = state.runs[-1]
        if last.training_config is None or last.analysis_result is None:
            return
        if self._pending is not None and self._nodes[self._pending].config != last.training_config:
            return
        self._record(last.training_config, float(last.analysis_result.accuracy))

    def trace(self) -> list[dict[str, Any]]:
        """The tree so far, JSON-ready: each node's change from its parent and score."""
        out = []
        for n in self._nodes:
            parent = self._nodes[n.parent] if n.parent is not None else None
            out.append(
                {
                    "id": n.id,
                    "parent": n.parent,
                    "depth": n.depth,
                    "change": _diff(parent.config, n.config) if parent else {},
                    "val_accuracy": n.score,
                    "parent_val_accuracy": None if parent is None else parent.score,
                    "evaluated": n.score is not None,
                }
            )
        return out

    def _record(self, config: TrainingConfig, score: float) -> _Node:
        if self._pending is None:
            if self._nodes:
                raise RuntimeError("Tree search was asked to decide twice for one run")
            node = _Node(id=0, parent=None, depth=0, config=config, score=score)
            self._nodes.append(node)
            self._seen.add(_key(config))
            return node
        node = self._nodes[self._pending]
        if node.config != config:
            raise RuntimeError(
                "The last run does not match the node the tree search proposed"
            )
        node.score = score
        self._pending = None
        return node

    async def _expand(self, node: _Node) -> None:
        if node.depth >= self.max_depth:
            return
        # The proposer reads only the last run's training config.
        probe = ExperimentState(
            hypothesis="tree expansion",
            runs=[ExperimentRun(iteration=0, training_config=node.config)],
        )
        added = 0
        for _ in range(self.branching * 10):
            if added == self.branching:
                break
            move = await self._proposer.decide(probe)
            child = TrainingConfig(**{**node.config.model_dump(), **move.updated_params})
            if _key(child) in self._seen:
                continue
            self._seen.add(_key(child))
            self._nodes.append(
                _Node(
                    id=len(self._nodes),
                    parent=node.id,
                    depth=node.depth + 1,
                    config=child,
                    priority=float(node.score),
                )
            )
            added += 1


def _key(config: TrainingConfig) -> str:
    return config.model_dump_json()


def _diff(base: TrainingConfig, target: TrainingConfig) -> dict[str, Any]:
    """The training fields to change so that ``base`` becomes ``target``."""
    return {
        key: getattr(target, key)
        for key in TrainingConfig.model_fields
        if getattr(target, key) != getattr(base, key)
    }
