# agents/_architecture_search.py
"""Tree-based architecture exploration for the AI Scientist (prototype).

The design discussed with Michael (2026-07-25):

    for round r in 1..R:
        GENERATE  ~N candidate architectures (LLM, structured ArchitectureSpecs);
                  from round 2 on, the prompt carries EVERY measured result so
                  far, so later rounds are informed rather than blind resampling
        JUDGE     LLM-as-judge ranks them from the specs alone; take the top-k
        RUN       train the top-k for REAL but short (cheap ranking signal)
        PRUNE     keep the best by REAL validation metrics (code-side, not the LLM)
    carry the best architecture seen across all rounds

Restructured 2026-08-13 at the mentor's request. It previously ran one full round
plus a shallow refinement round that could only produce variants of the winner;
the winner now re-enters the full generation stage, so a later round is free to
leave the incumbent's neighbourhood entirely.

The winner then goes to the EXISTING closed-loop hyperparameter tuner
(``ExperimentLoop``) — tree search picks the architecture, the ReAct loop tunes it.

Bias rule: prompts contain no preferred-architecture hints; candidates are
constrained to the torch backend's buildable space and validated code-side.
Every phase is timed (``timings``) for the demo-runtime estimate.
"""

from __future__ import annotations

import inspect
import math
import random
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_serializer
from pydantic_ai.exceptions import ModelAPIError

from dlens.agents._base import BaseAgentConfig, DLensBaseAgent, OutputSchema
from dlens.config import build_llm
from dlens.prompts._arch_search import (
    ARCH_GENERATOR_ITERATIVE_SUFFIX,
    ARCH_GENERATOR_PROMPT,
    ARCH_JUDGE_PROMPT,
)
from dlens.schemas._downstream import DatasetRef
from dlens.schemas._model_design import (
    MAX_EPOCHS,
    ArchFamily,
    ArchitectureSpec,
    TrainingConfig,
)
from dlens.tools._analysis import compute_analysis
from dlens.tools._hashing import ChecksumMismatchError, verify_sha256
from dlens.tools._inference import InferBackend
from dlens.tools._training import TrainBackend


class CandidateProposals(OutputSchema):
    """Generator output: a diverse set of buildable candidate architectures."""

    candidates: list[ArchitectureSpec] = Field(description="The proposed candidates.")


class JudgeVerdict(OutputSchema):
    """Judge output: candidate indices ranked best-first (before training)."""

    ranking: list[int] = Field(description="Candidate indices, most promising first.")


class CandidateEval(BaseModel):
    """Real short-training result for one candidate."""

    name: str
    params_m: float = Field(description="Parameter count in millions.")
    train_accuracy: float
    val_accuracy: float
    gap: float
    macro_auc: Optional[float]
    train_seconds: float
    source: Optional[Literal["judge", "explore"]] = None
    timed_out: Optional[bool] = None
    over_budget: Optional[bool] = None
    epochs_completed: Optional[int] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        for field in ("source", "timed_out", "over_budget", "epochs_completed"):
            if getattr(self, field) is None:
                data.pop(field, None)
        return data


class CandidateFailure(BaseModel):
    """A candidate that raised, and the stage it raised in."""

    name: str
    stage: Literal["build", "probe", "evaluate"]
    error: str = Field(description="Exception class name.")
    message: str


class RoundRecord(BaseModel):
    """Everything one search round did, for the write-up and for auditing."""

    round_index: int = Field(description="1-based round number.")
    proposed: list[ArchitectureSpec] = Field(description="Candidates generated this round.")
    dropped_unbuildable: list[str] = Field(default_factory=list)
    dropped_duplicate: list[str] = Field(
        default_factory=list, description="Structurally identical to something already tried."
    )
    judge_ranking: list[int] = Field(
        description=(
            "Judge order over this round's kept candidates, with out-of-range and repeated "
            "indices removed. Candidates the judge left out are not listed; the shortlist "
            "still fills from them in index order."
        )
    )
    judge_reasoning: str = ""
    shortlist: list[str] = Field(default_factory=list, description="Names the judge promoted.")
    explored: Optional[list[str]] = None
    probe_times_s: Optional[list[float]] = None
    rung_evals: Optional[list[list["CandidateEval"]]] = None
    evals: list["CandidateEval"] = Field(default_factory=list)
    failed: list["CandidateFailure"] = Field(
        default_factory=list, description="Candidates dropped because they raised."
    )
    round_winner: str = ""
    generate_s: float = 0.0
    judge_s: float = 0.0
    train_s: float = 0.0

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        for field in ("explored", "probe_times_s", "rung_evals"):
            if getattr(self, field) is None:
                data.pop(field, None)
        if not self.failed:
            data.pop("failed", None)
        return data


class ArchSearchResult(BaseModel):
    """Full, demo-friendly log of one architecture search."""

    proposed: list[ArchitectureSpec]
    dropped_unbuildable: list[str] = Field(default_factory=list)
    judge_ranking: list[int] = Field(
        description="Round 1's judge_ranking. Candidates the judge left out are not listed."
    )
    judge_reasoning: str
    rounds: list[list[CandidateEval]]
    round_records: list[RoundRecord] = Field(
        default_factory=list, description="Per-round detail; `rounds` is the eval-only view."
    )
    recheck_evals: Optional[list[CandidateEval]] = None
    recheck_failed: list[CandidateFailure] = Field(default_factory=list)
    winner: ArchitectureSpec
    winner_eval: CandidateEval
    timings: dict[str, float]

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        if self.recheck_evals is None:
            data.pop("recheck_evals", None)
        if not self.recheck_failed:
            data.pop("recheck_failed", None)
        return data


class SearchCallError(RuntimeError):
    """A generator or judge model API call failed after at least one finished round.

    Raised ``from`` the API error, with the finished rounds in ``result``, so callers
    still fail loudly but can save what finished.
    """

    def __init__(self, message: str, *, result: ArchSearchResult) -> None:
        super().__init__(message)
        self.result = result


def _partial_result(
    records: list[RoundRecord],
    rounds_evals: list[list[CandidateEval]],
    winner: ArchitectureSpec,
    winner_eval: CandidateEval,
    timings: dict[str, float],
) -> ArchSearchResult:
    """The finished rounds only, as if the search had been run with that many rounds."""
    timings["search_total_s"] = round(
        sum(v for k, v in timings.items() if k != "search_total_s"), 1
    )
    return ArchSearchResult(
        # From the records: the running lists can already hold the unfinished round.
        proposed=[c for r in records for c in r.proposed],
        dropped_unbuildable=[n for r in records for n in r.dropped_unbuildable],
        judge_ranking=records[0].judge_ranking,
        judge_reasoning=records[0].judge_reasoning,
        rounds=rounds_evals,
        round_records=records,
        winner=winner,
        winner_eval=winner_eval,
        timings=timings,
    )


class ArchitectureGenerator(DLensBaseAgent):
    """Proposes candidate ArchitectureSpecs (structured output, no tools)."""

    def __init__(self, *, model: Any | None = None, retries: int = 2) -> None:
        super().__init__(
            config=BaseAgentConfig(
                name="ArchitectureGenerator",
                description="Proposes diverse, buildable candidate CNN architectures for a task.",
                custom_system_prompt=ARCH_GENERATOR_PROMPT,
                model=model or build_llm(),
            ),
            output_type=CandidateProposals,
            retries=retries,
        )


class ArchitectureJudge(DLensBaseAgent):
    """Ranks candidate specs before training (LLM-as-judge)."""

    def __init__(self, *, model: Any | None = None, retries: int = 2) -> None:
        super().__init__(
            config=BaseAgentConfig(
                name="ArchitectureJudge",
                description="Ranks candidate architectures for expected generalization on a task.",
                custom_system_prompt=ARCH_JUDGE_PROMPT,
                model=model or build_llm(),
            ),
            output_type=JudgeVerdict,
            retries=retries,
        )


def _structure_key(spec: ArchitectureSpec) -> tuple:
    """Canonical structural key matching the effective model built by ``build_model()``."""
    from dlens.tools._arch_families import _patch_for
    from dlens.tools._torch_backends import _BLOCKS_BY_NAME

    in_ch = spec.channels or 1
    num_classes = spec.num_classes or 2
    if spec.family in (ArchFamily.RESNET, ArchFamily.CNN):
        if spec.depths is not None:
            depths, widths = tuple(spec.depths), tuple(spec.widths)
        else:
            depths = _BLOCKS_BY_NAME.get(spec.name.lower(), (2, 2, 2, 2))
            widths = (64, 128, 256, 512)[: len(depths)]
        return (spec.family, in_ch, num_classes, depths, widths)

    depths = tuple(spec.depths) if spec.depths else (2, 2)
    widths = tuple(spec.widths) if spec.widths else (64, 128)
    if spec.family in (ArchFamily.VIT, ArchFamily.MLPMIXER):
        h, w = spec.input_shape
        patch = _patch_for(h)
        tokens = math.ceil(h / patch) * math.ceil(w / patch)
        return (spec.family, in_ch, num_classes, patch, tokens, (max(1, sum(depths)),), (int(widths[-1]),))
    if spec.family == ArchFamily.HYBRID:
        conv_d = depths[:-1] if len(depths) > 1 else (2,)
        conv_w = widths[:-1] if len(widths) > 1 else (max(16, int(widths[-1]) // 2),)
        return (spec.family, in_ch, num_classes, (*conv_d, max(1, depths[-1])), (*conv_w, int(widths[-1])))
    return (spec.family, in_ch, num_classes, depths, widths)


def _has_default_size(spec: ArchitectureSpec) -> bool:
    """True if ``build_model`` would pick a default size that ``spec.name`` doesn't describe.

    Without ``depths``, only a cnn/resnet preset name says what gets built. The
    other families have no presets.
    """
    from dlens.tools._torch_backends import _BLOCKS_BY_NAME

    if spec.depths is not None:
        return False
    return (
        spec.family not in (ArchFamily.CNN, ArchFamily.RESNET)
        or spec.name.lower() not in _BLOCKS_BY_NAME
    )


@dataclass
class _Failed:
    """A dropped candidate, its position in the list it came from, and the error."""

    index: int
    record: CandidateFailure
    error: Exception


def _failure_record(
    name: str, stage: Literal["build", "probe", "evaluate"], err: Exception
) -> CandidateFailure:
    return CandidateFailure(
        name=name, stage=stage, error=type(err).__name__, message=str(err)
    )


def _failure(
    index: int, name: str, stage: Literal["build", "probe", "evaluate"], err: Exception
) -> _Failed:
    return _Failed(index=index, record=_failure_record(name, stage, err), error=err)


def _failure_line(spec: ArchitectureSpec, failure: CandidateFailure) -> str:
    """One generator-prompt line for a candidate that failed without a score."""
    # Class name only: the prompt leaves the machine and messages can carry paths.
    return (
        f"- {spec.name} (family={spec.family.value}, depths={spec.depths}, "
        f"widths={spec.widths}): failed at {failure.stage}: {failure.error}"
    )


def _print_failure(tag: str, name: str, err: Exception) -> None:
    detail = str(err).splitlines()[0][:200] if str(err) else ""
    print(f"    [{tag}] {name:<18} FAILED {type(err).__name__}: {detail}", flush=True)


def _params_m(spec: ArchitectureSpec) -> float:
    """Real parameter count (builds the model; torch required)."""
    from dlens.tools._torch_backends import build_model

    return round(sum(p.numel() for p in build_model(spec).parameters()) / 1e6, 3)


class ArchitectureSearch:
    """Iterative beam search: R x (generate -> judge -> short-train -> prune).

    The winner does not merely seed a refinement round; every round after the
    first re-enters full generation with all measured results so far, so the
    search can abandon the incumbent's neighbourhood entirely.
    """

    name = "tree-search"

    def __init__(
        self,
        *,
        generator: ArchitectureGenerator | None = None,
        judge: ArchitectureJudge | None = None,
        train_backend: TrainBackend,
        infer_backend: InferBackend,
        num_candidates: int = 10,
        top_k: int = 4,
        refine_variants: int = 3,   # deprecated: the shallow refinement round is
                                    # gone; kept so existing call sites still work
        rounds: int = 3,
        candidate_epochs: int = 4,
        explore_k: int = 0,
        explore_seed: int | None = None,
        time_cap_s: float | None = None,
        probe_cost: bool = False,
        strategy: Literal["fixed", "halving"] = "fixed",
        halving_rungs: Sequence[int] | None = None,
        halving_eta: int = 2,
        recheck_top_n: int = 0,
        recheck_epochs: int | None = None,
    ) -> None:
        """Configure iterative architecture search.

        Args:
            time_cap_s: Optional soft time cap in seconds for each individual
                training run. Compatible backends check the deadline at epoch
                boundaries, so an epoch already in progress may finish before
                stopping (`timed_out=True`). With `strategy="halving"`, every
                rung starts a new training run and receives its own full cap; a
                candidate reaching all three rungs can therefore consume up to
                three times the configured cap. The cost probe
                (`probe_cost=True`) also has its own independent cap. Completed
                runs whose training time still exceeds `time_cap_s` are flagged
                as `over_budget=True` without being marked `timed_out`.
            probe_cost: If True, run an untuned 1-epoch training call per novel
                candidate into a temporary directory before judge ranking so the
                judge sees measured `probe_call_s` timings.
            strategy: Candidate evaluation strategy, either ``"fixed"``
                (default: train every pooled candidate for ``candidate_epochs``)
                or ``"halving"`` (successive halving across epoch rungs).
            halving_rungs: Optional strictly increasing positive epoch counts
                used when ``strategy="halving"``. Rejected unless
                ``strategy="halving"``. When omitted, rungs are derived by
                integer division by ``halving_eta`` down from
                ``candidate_epochs``.
            halving_eta: Reduction divisor (>= 2, default 2) controlling how
                many survivors advance per rung when ``strategy="halving"``:
                ``max(1, math.ceil(len(eligible) / halving_eta))``. If all of
                them crash, the next best candidates are tried one at a time
                until one finishes or reaches the time cap. Non-default values
                require ``strategy="halving"``.
            recheck_top_n: If > 0, retrain the top ``recheck_top_n`` uncapped
                candidates across round history at ``recheck_epochs`` after
                search rounds finish, and select ``winner`` from those runs.
                When ``time_cap_s`` is set, the per-candidate recheck cap scales
                by ``recheck_epochs / search_final_budget`` so longer recheck
                runs keep the same per-epoch budget.
            recheck_epochs: Explicit epoch budget (>= search final budget, i.e.
                ``candidate_epochs`` under ``strategy="fixed"`` or
                ``_resolve_halving_rungs()[-1]`` under ``strategy="halving"``)
                required when ``recheck_top_n > 0``. Rejected when
                ``recheck_top_n == 0``.
        """
        for name, value in (
            ("top_k", top_k),
            ("num_candidates", num_candidates),
            ("candidate_epochs", candidate_epochs),
            ("rounds", rounds),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
        # Otherwise TrainingConfig rejects it only in _evaluate, after the
        # generator and judge calls.
        if candidate_epochs > MAX_EPOCHS:
            raise ValueError(
                f"candidate_epochs must be <= {MAX_EPOCHS} (the TrainingConfig limit), "
                f"got {candidate_epochs!r}"
            )
        if isinstance(explore_k, bool) or not isinstance(explore_k, int) or explore_k < 0:
            raise ValueError(f"explore_k must be an integer >= 0, got {explore_k!r}")
        if explore_seed is not None and isinstance(explore_seed, bool):
            raise ValueError(f"explore_seed must be an int or None, got {explore_seed!r}")
        if time_cap_s is not None and (
            isinstance(time_cap_s, bool)
            or not isinstance(time_cap_s, (int, float))
            or not math.isfinite(time_cap_s)
            or time_cap_s <= 0
        ):
            raise ValueError(
                f"time_cap_s must be a positive finite number or None, got {time_cap_s!r}"
            )
        if not isinstance(probe_cost, bool):
            raise ValueError(f"probe_cost must be a bool, got {probe_cost!r}")
        if strategy not in ("fixed", "halving"):
            raise ValueError(f"strategy must be 'fixed' or 'halving', got {strategy!r}")
        if isinstance(halving_eta, bool) or not isinstance(halving_eta, int) or halving_eta < 2:
            raise ValueError(f"halving_eta must be an integer >= 2, got {halving_eta!r}")
        validated_rungs: tuple[int, ...] | None = None
        if halving_rungs is not None:
            if isinstance(halving_rungs, (str, bytes)) or not isinstance(halving_rungs, Sequence):
                raise ValueError(
                    f"halving_rungs must be a sequence of positive integers, got {halving_rungs!r}"
                )
            rungs_list = list(halving_rungs)
            if not rungs_list:
                raise ValueError("halving_rungs must not be empty")
            for r in rungs_list:
                if isinstance(r, bool) or not isinstance(r, int) or r < 1:
                    raise ValueError(
                        f"halving_rungs entries must be integers >= 1, got {r!r}"
                    )
                if r > MAX_EPOCHS:
                    raise ValueError(
                        f"halving_rungs entries must be <= {MAX_EPOCHS} (the TrainingConfig limit), "
                        f"got {r!r}"
                    )
            for a, b in zip(rungs_list, rungs_list[1:]):
                if a >= b:
                    raise ValueError(
                        f"halving_rungs must be strictly increasing, got {rungs_list!r}"
                    )
            validated_rungs = tuple(rungs_list)
        if strategy != "halving" and (validated_rungs is not None or halving_eta != 2):
            raise ValueError("halving_rungs and halving_eta require strategy='halving'")
        if isinstance(recheck_top_n, bool) or not isinstance(recheck_top_n, int) or recheck_top_n < 0:
            raise ValueError(f"recheck_top_n must be >= 0, got {recheck_top_n!r}")
        if recheck_epochs is not None and (
            isinstance(recheck_epochs, bool)
            or not isinstance(recheck_epochs, int)
            or recheck_epochs < 1
        ):
            raise ValueError(f"recheck_epochs must be >= 1 or None, got {recheck_epochs!r}")
        if recheck_epochs is not None and recheck_epochs > MAX_EPOCHS:
            raise ValueError(
                f"recheck_epochs must be <= {MAX_EPOCHS} (the TrainingConfig limit), "
                f"got {recheck_epochs!r}"
            )
        if recheck_top_n == 0 and recheck_epochs is not None:
            raise ValueError("recheck_epochs requires recheck_top_n > 0")
        if recheck_top_n > 0 and recheck_epochs is None:
            raise ValueError("recheck_epochs is required when recheck_top_n > 0")
        self.generator = generator or ArchitectureGenerator()
        self.judge = judge or ArchitectureJudge()
        self.train_backend = train_backend
        self.infer_backend = infer_backend
        self.num_candidates = num_candidates
        self.top_k = top_k
        self.refine_variants = refine_variants  # unused; see __init__ signature
        self.rounds = rounds
        self.candidate_epochs = candidate_epochs
        self.explore_k = explore_k
        self.explore_seed = explore_seed
        self.time_cap_s = float(time_cap_s) if time_cap_s is not None else None
        self.probe_cost = probe_cost
        self.strategy = strategy
        self.halving_rungs = validated_rungs
        self.halving_eta = halving_eta
        self.recheck_top_n = recheck_top_n
        self.recheck_epochs = recheck_epochs
        if recheck_top_n > 0 and recheck_epochs is not None:
            final_budget = self._search_final_budget()
            if recheck_epochs < final_budget:
                raise ValueError(
                    f"recheck_epochs ({recheck_epochs}) must be >= search final budget ({final_budget})"
                )

    def _search_final_budget(self) -> int:
        if self.strategy == "halving":
            return self._resolve_halving_rungs()[-1]
        return self.candidate_epochs

    def _resolve_halving_rungs(self) -> tuple[int, ...]:
        if self.halving_rungs is not None:
            return self.halving_rungs
        derived: list[int] = [self.candidate_epochs]
        while derived[-1] > 1:
            nxt = derived[-1] // self.halving_eta
            if nxt < 1 or nxt == derived[-1]:
                break
            derived.append(nxt)
        derived.reverse()
        return tuple(derived)

    def _train_with_cap(
        self,
        dataset: DatasetRef,
        spec: ArchitectureSpec,
        config: TrainingConfig,
        deadline: float | None,
    ):
        if deadline is None:
            return self.train_backend.train(dataset, spec, config)
        try:
            params = inspect.signature(self.train_backend.train).parameters
        except (TypeError, ValueError):
            params = {}
        accepts_deadline = "deadline" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if accepts_deadline:
            return self.train_backend.train(dataset, spec, config, deadline=deadline)
        return self.train_backend.train(dataset, spec, config)

    def _probe_candidates(
        self,
        candidates: list[ArchitectureSpec],
        train_ref: DatasetRef,
        timings: dict[str, float],
        rnd: int,
        failures: list[_Failed] | None = None,
    ) -> list[float]:
        probe_cfg = TrainingConfig(loss="cross_entropy", epochs=1, batch_size=32)
        probe_times: list[float] = []
        round_probe_times: list[float] = []
        has_output_root = hasattr(self.train_backend, "_output_root")
        orig_root = getattr(self.train_backend, "_output_root", None)
        with tempfile.TemporaryDirectory(prefix="dlens_probe_") as tmp_dir:
            if has_output_root:
                self.train_backend._output_root = tmp_dir
            try:
                for i, spec in enumerate(candidates):
                    p0 = time.monotonic()
                    deadline = p0 + self.time_cap_s if self.time_cap_s is not None else None
                    try:
                        self._train_with_cap(train_ref, spec, probe_cfg, deadline)
                    except Exception as err:
                        if failures is None:
                            raise
                        round_probe_times.append(round(time.monotonic() - p0, 3))
                        failures.append(_failure(i, spec.name, "probe", err))
                        _print_failure(f"round{rnd} probe", spec.name, err)
                        continue
                    elapsed = round(time.monotonic() - p0, 3)
                    probe_times.append(elapsed)
                    round_probe_times.append(elapsed)
            finally:
                if has_output_root:
                    self.train_backend._output_root = orig_root
        timings[f"round{rnd}_probe_s"] = round(sum(round_probe_times), 1)
        return probe_times

    async def search(
        self, *, task_description: str, train_ref: DatasetRef, val_ref: DatasetRef
    ) -> ArchSearchResult:
        timings: dict[str, float] = {}
        records: list[RoundRecord] = []
        rounds_evals: list[list[CandidateEval]] = []
        # Keep exploration sampling isolated from global random state and
        # repeatable across search() calls with the same explore_seed.
        explore_rng = random.Random(self.explore_seed) if self.explore_k > 0 else None

        # Everything measured so far, in proposal order, so round r>1 can be told
        # what has already been tried and how it scored.
        history: list[tuple[ArchitectureSpec, CandidateEval]] = []
        failed_later_rung: set[tuple] = set()
        # Failures without a score, by structure: a candidate that failed to build
        # or in the probe may be proposed and tried again.
        unscored: dict[tuple, tuple[ArchitectureSpec, CandidateFailure]] = {}
        evaluated: set[tuple] = set()
        all_proposed: list[ArchitectureSpec] = []
        all_dropped: list[str] = []
        best_spec: ArchitectureSpec | None = None
        best_eval: CandidateEval | None = None
        last_error: Exception | None = None

        for rnd in range(1, self.rounds + 1):
            # --- GENERATE ---
            prompt = f"{task_description}\nPropose exactly {self.num_candidates} candidates."
            if history or unscored:
                lines: list[str] = []
                for sp, ev in history:
                    line = (
                        f"- {sp.name} (family={sp.family.value}, depths={sp.depths}, "
                        f"widths={sp.widths}, {ev.params_m}M params): "
                        f"val_accuracy={ev.val_accuracy:.4f}, train_accuracy={ev.train_accuracy:.4f}, "
                        f"gap={ev.gap:+.4f}"
                    )
                    if ev.timed_out:
                        ep = ev.epochs_completed if ev.epochs_completed is not None else "?"
                        max_ep = (
                            self._resolve_halving_rungs()[-1]
                            if self.strategy == "halving"
                            else self.candidate_epochs
                        )
                        line += f" [TIMED OUT after {ep}/{max_ep} epochs in {ev.train_seconds}s]"
                    else:
                        if self.strategy == "halving" and ev.epochs_completed is not None:
                            max_ep = self._resolve_halving_rungs()[-1]
                            line += f" [epochs={ev.epochs_completed}/{max_ep}]"
                        if ev.over_budget:
                            line += f" [OVER BUDGET: {ev.train_seconds}s]"
                    if self.strategy == "halving" and _structure_key(sp) in failed_later_rung:
                        line += " [FAILED when trained for more epochs]"
                    lines.append(line)
                if unscored:
                    if not lines:
                        lines.append("(no candidate has a score yet)")
                    lines.append("\nTRIED BUT FAILED (no score; repeats are discarded):")
                    lines.extend(_failure_line(sp, failure) for sp, failure in unscored.values())
                table = "\n".join(lines)
                prompt = f"{task_description}" + ARCH_GENERATOR_ITERATIVE_SUFFIX.format(
                    history=table, n=self.num_candidates
                )
            t0 = time.monotonic()
            try:
                gen = await self.generator.arun(prompt)
            except ModelAPIError as exc:
                if best_spec is None or best_eval is None:
                    raise
                # Class name only: error bodies can carry request details.
                raise SearchCallError(
                    f"generator call failed in round {rnd} ({type(exc).__name__})",
                    result=_partial_result(records, rounds_evals, best_spec, best_eval, timings),
                ) from exc
            generate_s = round(time.monotonic() - t0, 1)
            timings[f"round{rnd}_generate_s"] = generate_s
            proposed = gen.output.candidates
            all_proposed.extend(proposed)

            # --- FILTER: buildable, then structurally novel ---
            dropped_unbuildable: list[str] = []
            dropped_duplicate: list[str] = []
            candidates: list[ArchitectureSpec] = []
            round_seen: set[tuple] = set()
            for c in proposed:
                # A default-size candidate would be recorded under a name that doesn't
                # match it, and could push out a real one as its duplicate.
                if not c.is_buildable() or _has_default_size(c):
                    dropped_unbuildable.append(c.name)
                    continue
                # Match TorchTrainBackend without changing the proposals kept for audit.
                updates: dict[str, Any] = {}
                if c.num_classes != train_ref.num_classes:
                    updates["num_classes"] = train_ref.num_classes
                if tuple(c.input_shape) != tuple(train_ref.image_shape):
                    updates["input_shape"] = train_ref.image_shape
                if c.channels != 1:
                    updates["channels"] = 1
                if updates:
                    c = c.model_copy(update=updates)
                key = _structure_key(c)
                if key in evaluated or key in round_seen:
                    dropped_duplicate.append(c.name)
                    continue
                round_seen.add(key)
                candidates.append(c)
            all_dropped.extend(dropped_unbuildable)

            print(f"\n[search] === ROUND {rnd}/{self.rounds} === generated "
                  f"{len(proposed)} ({len(dropped_unbuildable)} unbuildable, "
                  f"{len(dropped_duplicate)} duplicate) in {generate_s}s", flush=True)
            round_failures: list[CandidateFailure] = []
            buildable: list[ArchitectureSpec] = []
            cand_params: list[float] = []
            for c in candidates:
                try:
                    params = _params_m(c)
                except Exception as err:
                    round_failures.append(_failure_record(c.name, "build", err))
                    unscored[_structure_key(c)] = (c, round_failures[-1])
                    last_error = err
                    _print_failure(f"round{rnd}", c.name, err)
                    continue
                cand_params.append(params)
                buildable.append(c)
            candidates = buildable
            for i, c in enumerate(candidates):
                print(f"    [{i}] {c.name:<34} {c.family.value:<12} depths={c.depths} "
                      f"widths={c.widths} (~{cand_params[i]}M)", flush=True)

            # --- PROBE + JUDGE ---
            probe_times: list[float] | None = None
            if self.probe_cost and candidates:
                probe_failures: list[_Failed] = []
                probe_times = self._probe_candidates(
                    candidates, train_ref, timings, rnd, failures=probe_failures
                )
                if probe_failures:
                    dropped = {f.index for f in probe_failures}
                    for f in probe_failures:
                        c = candidates[f.index]
                        unscored[_structure_key(c)] = (c, f.record)
                    round_failures.extend(f.record for f in probe_failures)
                    last_error = probe_failures[-1].error
                    candidates = [c for i, c in enumerate(candidates) if i not in dropped]
                    cand_params = [v for i, v in enumerate(cand_params) if i not in dropped]

            if not candidates:
                # Record the round even if it ends the search; `proposed` already lists it.
                rounds_evals.append([])
                records.append(RoundRecord(
                    round_index=rnd, proposed=proposed,
                    dropped_unbuildable=dropped_unbuildable,
                    dropped_duplicate=dropped_duplicate,
                    judge_ranking=[], judge_reasoning="", shortlist=[],
                    explored=[] if self.explore_k > 0 else None,
                    probe_times_s=probe_times, rung_evals=None, evals=[],
                    failed=round_failures, round_winner="",
                    generate_s=generate_s, judge_s=0.0, train_s=0.0,
                ))
                if not round_failures:
                    print("[search] no usable candidates this round; stopping early", flush=True)
                    break
                print(f"[search] round-{rnd} winner: none (every candidate failed); "
                      "keeping the incumbent", flush=True)
                continue

            t0 = time.monotonic()
            if probe_times is None:
                listing = "\n".join(
                    f"[{i}] name={c.name} family={c.family.value} depths={c.depths} "
                    f"widths={c.widths} params={cand_params[i]}M"
                    for i, c in enumerate(candidates)
                )
                judge_prompt = (
                    f"{task_description}\n\nCandidates:\n{listing}\n\nRank all candidate indices."
                )
            else:
                listing = "\n".join(
                    f"[{i}] name={c.name} family={c.family.value} depths={c.depths} "
                    f"widths={c.widths} params={cand_params[i]}M probe_call_s={probe_times[i]:.3f}s"
                    for i, c in enumerate(candidates)
                )
                judge_prompt = (
                    f"{task_description}\n\n"
                    f"Candidates (probe_call_s = measured 1-epoch training call):\n{listing}\n\n"
                    f"Rank all candidate indices."
                )
            try:
                verdict = await self.judge.arun(judge_prompt)
            except ModelAPIError as exc:
                if best_spec is None or best_eval is None:
                    raise
                # Class name only: error bodies can carry request details.
                raise SearchCallError(
                    f"judge call failed in round {rnd} ({type(exc).__name__})",
                    result=_partial_result(records, rounds_evals, best_spec, best_eval, timings),
                ) from exc
            judged = list(dict.fromkeys(i for i in verdict.output.ranking if 0 <= i < len(candidates)))
            # The judge may omit indices; append anything it left out so the
            # shortlist is always well defined. The record keeps the judge's own order.
            ranking = judged + [i for i in range(len(candidates)) if i not in judged]
            judge_s = round(time.monotonic() - t0, 1)
            timings[f"round{rnd}_judge_s"] = judge_s
            top = [candidates[i] for i in ranking[: self.top_k]]
            explored: list[ArchitectureSpec] = []
            if explore_rng is not None:
                remaining = [candidates[i] for i in ranking[self.top_k :]]
                if remaining:
                    explored = explore_rng.sample(remaining, min(self.explore_k, len(remaining)))
            pool = [*top, *explored]
            print(f"[search] judge ranking: {ranking} -> top-{self.top_k}: "
                  f"{[c.name for c in top]} ({judge_s}s)", flush=True)
            if explored:
                print(f"[search] explore-{self.explore_k}: {[c.name for c in explored]}", flush=True)
            print(f"    judge reasoning: {verdict.output.reasoning[:300]}", flush=True)

            # --- RUN + PRUNE ---
            t0 = time.monotonic()
            eval_failures: list[_Failed] = []
            if self.strategy == "halving":
                evals, rung_evals, winner_indices, eval_indices = await self._run_halving(
                    pool, len(top), train_ref, val_ref, timings, rnd, eval_failures
                )
            else:
                evals = await self._evaluate(
                    pool, train_ref, val_ref, timings, tag=f"round{rnd}",
                    failures=eval_failures,
                )
                dropped = {f.index for f in eval_failures}
                eval_indices = [i for i in range(len(pool)) if i not in dropped]
                if self.explore_k > 0:
                    evals = [
                        ev.model_copy(update={
                            "source": "judge" if eval_indices[j] < len(top) else "explore"
                        })
                        for j, ev in enumerate(evals)
                    ]
                rung_evals = None
                winner_indices = list(eval_indices)
            train_s = round(time.monotonic() - t0, 1)
            if eval_failures:
                round_failures.extend(f.record for f in eval_failures)
                last_error = eval_failures[-1].error
                if self.strategy == "halving":
                    eval_index_set = set(eval_indices)
                    for failure in eval_failures:
                        if failure.index in eval_index_set:
                            failed_later_rung.add(_structure_key(pool[failure.index]))
                for failure in eval_failures:
                    c = pool[failure.index]
                    unscored[_structure_key(c)] = (c, failure.record)
            # A score replaces the failure: later-rung failures are noted in the table.
            for i in eval_indices:
                unscored.pop(_structure_key(pool[i]), None)
            rounds_evals.append(evals)
            history.extend(zip((pool[i] for i in eval_indices), evals, strict=True))
            evaluated.update(_structure_key(c) for c in pool)

            eval_by_index = dict(zip(eval_indices, evals))
            final_specs = [pool[i] for i in winner_indices]
            final_evals = [eval_by_index[i] for i in winner_indices]
            if any(math.isfinite(ev.val_accuracy) and not ev.timed_out for ev in final_evals):
                round_spec, round_eval = self._best(final_specs, final_evals)
                round_winner_name = round_eval.name
                if (
                    best_eval is None
                    or not math.isfinite(best_eval.val_accuracy)
                    or round_eval.val_accuracy > best_eval.val_accuracy
                ):
                    best_spec, best_eval = round_spec, round_eval
                print(
                    f"[search] round-{rnd} winner: {round_eval.name} "
                    f"(val={round_eval.val_accuracy:.4f}); best so far: {best_eval.name} "
                    f"(val={best_eval.val_accuracy:.4f})",
                    flush=True,
                )
            else:
                round_winner_name = ""
                best_summary = (
                    f"{best_eval.name} (val={best_eval.val_accuracy:.4f})"
                    if best_eval is not None
                    else "none"
                )
                print(
                    f"[search] round-{rnd} winner: none (no usable candidate); "
                    f"best so far: {best_summary}",
                    flush=True,
                )

            records.append(RoundRecord(
                round_index=rnd, proposed=proposed,
                dropped_unbuildable=dropped_unbuildable, dropped_duplicate=dropped_duplicate,
                judge_ranking=judged, judge_reasoning=verdict.output.reasoning,
                shortlist=[c.name for c in top],
                explored=[c.name for c in explored] if self.explore_k > 0 else None,
                probe_times_s=probe_times,
                rung_evals=rung_evals,
                evals=evals,
                failed=round_failures,
                round_winner=round_winner_name,
                generate_s=generate_s, judge_s=judge_s, train_s=train_s,
            ))

        if best_spec is None or best_eval is None:
            if last_error is not None:
                raise RuntimeError(
                    "architecture search produced no evaluable candidate"
                ) from last_error
            raise RuntimeError("architecture search produced no evaluable candidate")

        recheck_evals: list[CandidateEval] | None = None
        recheck_failed: list[CandidateFailure] = []
        if self.recheck_top_n > 0:
            recheck_evals, best_spec, best_eval, recheck_failed = await self._recheck_top(
                history,
                train_ref,
                val_ref,
                timings,
                best_spec,
                best_eval,
                failed_later_rung=failed_later_rung,
            )

        timings["search_total_s"] = round(
            sum(v for k, v in timings.items() if k != "search_total_s"), 1
        )
        print(f"\n[search] FINAL winner after {len(records)} round(s): {best_eval.name} "
              f"(val={best_eval.val_accuracy:.4f}, {best_eval.params_m}M params)", flush=True)
        return ArchSearchResult(
            proposed=all_proposed,
            dropped_unbuildable=all_dropped,
            judge_ranking=records[0].judge_ranking if records else [],
            judge_reasoning=records[0].judge_reasoning if records else "",
            rounds=rounds_evals,
            round_records=records,
            recheck_evals=recheck_evals,
            recheck_failed=recheck_failed,
            winner=best_spec,
            winner_eval=best_eval,
            timings=timings,
        )

    async def _recheck_top(
        self,
        history: list[tuple[ArchitectureSpec, CandidateEval]],
        train_ref: DatasetRef,
        val_ref: DatasetRef,
        timings: dict[str, float],
        fallback_spec: ArchitectureSpec,
        fallback_eval: CandidateEval,
        failed_later_rung: set[tuple] | frozenset[tuple] = frozenset(),
    ) -> tuple[list[CandidateEval], ArchitectureSpec, CandidateEval, list[CandidateFailure]]:
        """Retrain top uncapped candidates from ``history`` at full recheck budget."""
        eligible = [
            (sp, ev)
            for sp, ev in history
            if math.isfinite(ev.val_accuracy) and not ev.timed_out
        ]
        # Defensive deduplication; evaluated/round_seen already keep history unique.
        best_by_key: dict[tuple, tuple[ArchitectureSpec, CandidateEval]] = {}
        for sp, ev in eligible:
            key = _structure_key(sp)
            prev = best_by_key.get(key)
            if prev is None or ev.val_accuracy > prev[1].val_accuracy:
                best_by_key[key] = (sp, ev)
        ranked = sorted(
            best_by_key.values(),
            key=lambda item: (
                _structure_key(item[0]) not in failed_later_rung,
                item[1].epochs_completed or 0,
                item[1].val_accuracy,
            ),
            reverse=True,
        )[: self.recheck_top_n]
        recheck_specs = [sp for sp, _ in ranked]
        assert self.recheck_epochs is not None
        target_epochs = self.recheck_epochs
        recheck_cap_s = (
            self.time_cap_s * (target_epochs / self._search_final_budget())
            if self.time_cap_s is not None
            else None
        )

        recheck_failures: list[_Failed] = []
        evals = await self._evaluate(
            recheck_specs,
            train_ref,
            val_ref,
            timings,
            tag="recheck",
            epochs=target_epochs,
            record_epochs=True,
            time_cap_s=recheck_cap_s,
            failures=recheck_failures,
        )
        if recheck_failures:
            dropped = {f.index for f in recheck_failures}
            recheck_specs = [sp for i, sp in enumerate(recheck_specs) if i not in dropped]
            ranked = [item for i, item in enumerate(ranked) if i not in dropped]
        if self.explore_k > 0:
            evals = [
                ev.model_copy(update={"source": prior_ev.source})
                for ev, (_, prior_ev) in zip(evals, ranked, strict=True)
            ]

        recheck_failed = [f.record for f in recheck_failures]
        if any(math.isfinite(ev.val_accuracy) and not ev.timed_out for ev in evals):
            win_spec, win_eval = self._best(recheck_specs, evals)
            return evals, win_spec, win_eval, recheck_failed
        if recheck_failed and evals:
            reason = "all candidates failed or timed out"
        elif recheck_failed:
            reason = "all candidates failed"
        else:
            reason = "all candidates timed out"
        print(
            f"[search] recheck: {reason}; keeping search winner "
            f"{fallback_eval.name} (val={fallback_eval.val_accuracy:.4f})",
            flush=True,
        )
        return evals, fallback_spec, fallback_eval, recheck_failed

    async def _run_halving(
        self,
        pool: list[ArchitectureSpec],
        top_count: int,
        train_ref: DatasetRef,
        val_ref: DatasetRef,
        timings: dict[str, float],
        rnd: int,
        failures: list[_Failed],
    ) -> tuple[list[CandidateEval], list[list[CandidateEval]], list[int], list[int]]:
        """Evaluate ``pool`` via successive halving across epoch rungs."""
        rungs = self._resolve_halving_rungs()
        active_indices = list(range(len(pool)))
        # Eligible candidates that were not promoted, next best first.
        reserve: list[int] = []
        latest_by_idx: dict[int, CandidateEval] = {}
        rung_evals: list[list[CandidateEval]] = []

        for r_idx, rung_epochs in enumerate(rungs):
            while True:
                active_specs = [pool[i] for i in active_indices]
                stage_evals = await self._evaluate(
                    active_specs,
                    train_ref,
                    val_ref,
                    timings,
                    tag=f"round{rnd}_e{rung_epochs}",
                    epochs=rung_epochs,
                    indices=active_indices,
                    record_epochs=True,
                    failures=failures,
                )
                if len(stage_evals) != len(active_indices):
                    dropped = {f.index for f in failures}
                    active_indices = [i for i in active_indices if i not in dropped]
                if active_indices or not reserve:
                    break
                # Every candidate promoted to this rung crashed: try the next best one.
                active_indices = [reserve.pop(0)]
            if self.explore_k > 0:
                stage_evals = [
                    ev.model_copy(
                        update={"source": "judge" if pool_idx < top_count else "explore"}
                    )
                    for pool_idx, ev in zip(active_indices, stage_evals, strict=True)
                ]
            rung_evals.append(stage_evals)
            for pool_idx, ev in zip(active_indices, stage_evals, strict=True):
                latest_by_idx[pool_idx] = ev

            if r_idx == len(rungs) - 1:
                break

            eligible = [
                pool_idx
                for pool_idx, ev in zip(active_indices, stage_evals, strict=True)
                if math.isfinite(ev.val_accuracy) and not ev.timed_out
            ]
            if not eligible:
                # No candidate finished this rung within cap; stop promoting so
                # the round leaves no winner and preserves any prior incumbent.
                active_indices = []
                break
            keep_n = max(1, math.ceil(len(eligible) / self.halving_eta))
            ranked = sorted(
                eligible,
                key=lambda pool_idx: latest_by_idx[pool_idx].val_accuracy,
                reverse=True,
            )
            promoted_set = set(ranked[:keep_n])
            reserve = ranked[keep_n:] + reserve
            active_indices = [i for i in active_indices if i in promoted_set]

        eval_indices = sorted(latest_by_idx)
        latest_evals = [latest_by_idx[i] for i in eval_indices]
        return latest_evals, rung_evals, active_indices, eval_indices

    async def _evaluate(
        self, specs: list[ArchitectureSpec], train_ref: DatasetRef, val_ref: DatasetRef,
        timings: dict[str, float], tag: str,
        *,
        epochs: int | None = None,
        indices: Sequence[int] | None = None,
        record_epochs: bool = False,
        time_cap_s: float | None = None,
        failures: list[_Failed] | None = None,
    ) -> list[CandidateEval]:
        run_epochs = self.candidate_epochs if epochs is None else epochs
        cap_s = self.time_cap_s if time_cap_s is None else time_cap_s
        cfg = TrainingConfig(loss="cross_entropy", epochs=run_epochs, batch_size=32)
        pool_indices = list(range(len(specs))) if indices is None else list(indices)
        evals: list[CandidateEval] = []
        for idx, spec in zip(pool_indices, specs, strict=True):
            t0 = time.monotonic()
            deadline = t0 + cap_s if cap_s is not None else None
            try:
                tr = self._train_with_cap(train_ref, spec, cfg, deadline)
                train_elapsed = time.monotonic() - t0 if cap_s is not None else None
                verify_sha256(tr.weights_path, tr.weights_sha256)
                ir = self.infer_backend.infer(tr.weights_path, val_ref)
                ar = compute_analysis(ir, val_ref.class_names)
                dt = round(time.monotonic() - t0, 1)
                train_acc = float(tr.metrics.get("train_accuracy", float("nan")))
                val_acc = float(ar.accuracy)
                if not math.isfinite(val_acc):
                    raise ValueError(
                        f"candidate {spec.name!r} produced a non-finite validation accuracy"
                    )
                params_m = _params_m(spec)
            except ChecksumMismatchError:
                raise
            except Exception as err:
                if failures is None:
                    raise
                timings[f"{tag}_c{idx}_{spec.name}_s"] = round(time.monotonic() - t0, 1)
                failures.append(_failure(idx, spec.name, "evaluate", err))
                _print_failure(tag, spec.name, err)
                continue
            timed_out: Optional[bool] = None
            over_budget: Optional[bool] = None
            epochs_completed: Optional[int] = None
            if cap_s is not None:
                timed_out = bool(tr.metrics.get("timed_out"))
                over_budget = bool(train_elapsed is not None and train_elapsed > cap_s)
                epochs_completed = tr.epochs_run
            elif record_epochs:
                epochs_completed = tr.epochs_run
            evals.append(CandidateEval(
                name=spec.name, params_m=params_m,
                train_accuracy=train_acc, val_accuracy=val_acc,
                gap=round(train_acc - val_acc, 4), macro_auc=ar.macro_auc,
                train_seconds=dt,
                timed_out=timed_out,
                over_budget=over_budget,
                epochs_completed=epochs_completed,
            ))
            timings[f"{tag}_c{idx}_{spec.name}_s"] = dt
            auc = (
                "n/a"
                if ar.macro_auc is None
                else f"{ar.macro_auc:.4f}" if math.isfinite(ar.macro_auc) else "invalid"
            )
            cap_note = (
                " [TIMED OUT]"
                if timed_out
                else (" [OVER BUDGET]" if over_budget else "")
            )
            print(f"    [{tag}] {spec.name:<18} val={val_acc:.4f} gap={train_acc - val_acc:+.4f} "
                  f"auc={auc} ({dt}s){cap_note}", flush=True)
        return evals

    @staticmethod
    def _best(
        specs: list[ArchitectureSpec], evals: list[CandidateEval]
    ) -> tuple[ArchitectureSpec, CandidateEval]:
        if not specs or not evals:
            raise ValueError("architecture selection requires at least one candidate")
        if len(specs) != len(evals):
            raise ValueError("architecture specifications and evaluations must have the same length")
        valid = [
            i for i, ev in enumerate(evals)
            if math.isfinite(ev.val_accuracy) and not ev.timed_out
        ]
        if not valid:
            raise ValueError("architecture selection requires at least one finite uncapped validation score")
        idx = max(valid, key=lambda i: evals[i].val_accuracy)
        return specs[idx], evals[idx]
