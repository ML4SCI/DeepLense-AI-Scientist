"""Controlled baseline vs #475 recovery ArchitectureSearch comparison (M5).

Compares default ``ArchitectureSearch`` (fixed short budget, judge-only
shortlist, no time cap or final recheck) against the opt-in #475 recovery
configuration (``explore_k``, ``time_cap_s``/``probe_cost``,
``strategy="halving"``, and ``recheck_top_n``/``recheck_epochs``) on the
same dataset splits, candidate pool, and seed.

Supports three modes:
- ``--source <search.json>``: replays the recorded candidates and judge ranking
  from a saved run (such as ``docs/paper_run.json``) through real
  ``ArchitectureSearch`` + ``TorchTrainBackend`` + ``TorchInferBackend`` without
  needing an LLM API key.
- ``--live-llm``: filters unbuildable/duplicate candidates, generates and judges
  round-1 once with live LLM agents, then replays that exact pool and ranking
  into both arms so the comparison stays paired.
- ``--resummarize <saved.json>``: reloads a saved comparison JSON without
  retraining, validates optional ``--e4-json``/``--e3b-json`` pool files,
  recomputes ``comparison`` from saved per-image predictions, and records its
  own git/command provenance.

Usage:
    uv run python scripts/run_recovery_search_comparison.py \\
        --source docs/paper_run.json --data-root <data-root> \\
        --train-dir train_small --val-dir val --out /tmp/m5_comparison.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import random
import re
import shlex
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_search_section(path: str) -> dict[str, Any]:
    """Load the ``search`` section from a saved run or standalone search JSON."""
    with open(os.path.expanduser(path), encoding="utf-8") as fh:
        data = json.load(fh)
    return data["search"] if "search" in data else data


def _specs_from_source(
    section: dict[str, Any],
    *,
    input_shape: tuple[int, int] = (150, 150),
    channels: int = 1,
    num_classes: int = 3,
):
    """Extract round-1 judged ArchitectureSpecs and their judge ranking order."""
    from dlens.schemas._model_design import ArchitectureSpec
    from dlens.tools._rank_validity import judge_ranks

    records = section.get("round_records")
    raw_candidates = (
        records[0]["proposed"]
        if records
        else (section.get("proposed") or section.get("candidates") or [])
    )
    ranks = judge_ranks(section)
    raw_by_name = {raw["name"]: raw for raw in raw_candidates}
    specs: list[ArchitectureSpec] = []
    for name in ranks:
        raw = raw_by_name[name]
        specs.append(
            ArchitectureSpec.model_validate(
                {
                    "name": raw["name"],
                    "family": raw["family"],
                    "input_shape": raw.get("input_shape", list(input_shape)),
                    "channels": raw.get("channels", channels),
                    "num_classes": raw.get("num_classes", num_classes),
                    "depths": raw.get("depths"),
                    "widths": raw.get("widths"),
                    "physics_informed": raw.get("physics_informed", False),
                    "rationale": raw.get("rationale", ""),
                }
            )
        )
    ranked_indices = [
        idx
        for idx, _ in sorted(
            ((i, ranks[s.name]) for i, s in enumerate(specs) if ranks[s.name] is not None),
            key=lambda item: item[1],
        )
    ]
    return specs, ranked_indices


class _ReplayGenerator:
    """Deterministic generator stub returning a fixed candidate list."""

    def __init__(self, specs):
        self._specs = list(specs)

    async def arun(self, prompt: str, **kwargs):
        from dlens.agents._architecture_search import CandidateProposals

        return types.SimpleNamespace(
            output=CandidateProposals(
                candidates=list(self._specs),
                reasoning="Replayed fixed candidate pool.",
            )
        )


_CANDIDATE_LINE_RE = re.compile(r"^\[(\d+)\] name=(.+?) family=", re.MULTILINE)


class _ReplayJudge:
    """Deterministic judge stub returning a fixed ranking order."""

    def __init__(
        self,
        ranking: list[int],
        candidate_names: Optional[Sequence[str]] = None,
    ):
        self._ranking = list(ranking)
        self._candidate_names = (
            list(candidate_names) if candidate_names is not None else None
        )

    async def arun(self, prompt: str, **kwargs):
        from dlens.agents._architecture_search import JudgeVerdict

        if self._candidate_names is None:
            out_ranking = list(self._ranking)
        else:
            # Map original ranked order onto the surviving prompt indices so
            # probe failures do not shift later candidates onto the wrong rank.
            present = {
                name: int(idx_str)
                for idx_str, name in _CANDIDATE_LINE_RE.findall(prompt)
            }
            out_ranking = [
                present[self._candidate_names[i]]
                for i in self._ranking
                if 0 <= i < len(self._candidate_names)
                and self._candidate_names[i] in present
            ]

        return types.SimpleNamespace(
            output=JudgeVerdict(
                ranking=out_ranking,
                reasoning="Replayed fixed judge ranking.",
            )
        )


class _RecordingTrainBackend:
    """Proxy recording checkpoint paths per (architecture, epochs) for downstream eval."""

    def __init__(self, inner):
        self._inner = inner
        self._initial_output_root = getattr(inner, "_output_root", None)
        self.weights_by_key: dict[tuple[str, int], str] = {}
        self.last_weights_by_name: dict[str, str] = {}

    @property
    def _output_root(self):
        return self._inner._output_root

    @_output_root.setter
    def _output_root(self, value):
        self._inner._output_root = value

    def train(self, dataset, architecture, config, *, deadline=None):
        if deadline is None:
            tr = self._inner.train(dataset, architecture, config)
        else:
            tr = self._inner.train(dataset, architecture, config, deadline=deadline)
        # Probe calls run with _output_root redirected to a temp dir that is
        # deleted afterwards, so their checkpoints must not be recorded.
        # A timed-out training can never win either, and recording it could
        # replace the finished checkpoint saved under the same key.
        if (
            getattr(self._inner, "_output_root", None) == self._initial_output_root
            and not tr.metrics.get("timed_out")
        ):
            self.weights_by_key[(architecture.name, config.epochs)] = tr.weights_path
            self.last_weights_by_name[architecture.name] = tr.weights_path
        return tr


def _wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Return 95% Wilson score interval [low, high] for a binomial proportion."""
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def _paired_bootstrap_ci(
    base_correct: list[int],
    rec_correct: list[int],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> list[float]:
    """Return 95% paired bootstrap percentile CI for (rec - base) accuracy."""
    n = len(base_correct)
    if n == 0 or n != len(rec_correct):
        return [0.0, 0.0]
    diffs = [r - b for b, r in zip(base_correct, rec_correct)]
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = max(0, int(0.025 * (n_boot - 1)))
    hi_idx = min(n_boot - 1, int(0.975 * (n_boot - 1)))
    return [round(means[lo_idx], 6), round(means[hi_idx], 6)]


def _mcnemar_exact_p(base_correct: list[int], rec_correct: list[int]) -> Optional[float]:
    """Two-sided exact binomial McNemar p-value on discordant image pairs."""
    if not base_correct or len(base_correct) != len(rec_correct):
        return None
    n01 = sum(1 for b, r in zip(base_correct, rec_correct) if b == 0 and r == 1)
    n10 = sum(1 for b, r in zip(base_correct, rec_correct) if b == 1 and r == 0)
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6)


def _file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _dir_filelist_sha256(directory: Path) -> str:
    """Compute the canonical docs/model1_distribution_shift.md SHA-256 digest."""
    files = sorted(directory.glob("*.npy"), key=lambda p: p.name)
    manifest_lines = [f"{_file_sha256(p)}  {p.name}\n" for p in files]
    return hashlib.sha256("".join(manifest_lines).encode("utf-8")).hexdigest()


def _collect_git_state() -> tuple[Optional[str], Optional[bool]]:
    """Return (short_head_sha, is_dirty) for the repository root."""
    try:
        git_commit = (
            subprocess.check_output(
                ["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        porcelain = (
            subprocess.check_output(
                ["git", "-C", str(_REPO_ROOT), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        return git_commit, bool(porcelain)
    except Exception:
        return None, None


def _collect_environment() -> dict[str, Any]:
    """Collect runtime software, hardware, and git commit/dirty metadata."""
    import torch

    git_commit, git_dirty = _collect_git_state()
    cuda_avail = bool(torch.cuda.is_available())
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda if cuda_avail else None,
        "device": torch.cuda.get_device_name(0) if cuda_avail else "cpu",
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


def _total_candidate_epochs(dump: dict[str, Any], default_epochs: int) -> int:
    """Sum completed epochs across all halving rungs, rounds, and rechecks."""
    total = 0
    records = dump.get("round_records") or []
    if records and any(rec.get("rung_evals") for rec in records):
        for rec in records:
            rung_evals = rec.get("rung_evals") or []
            if rung_evals:
                for rung in rung_evals:
                    for ev in rung:
                        epochs = ev.get("epochs_completed")
                        total += int(epochs) if epochs is not None else int(default_epochs)
            else:
                for ev in rec.get("evals") or []:
                    epochs = ev.get("epochs_completed")
                    total += int(epochs) if epochs is not None else int(default_epochs)
    else:
        for rnd in dump.get("rounds", []):
            for ev in rnd:
                epochs = ev.get("epochs_completed")
                total += int(epochs) if epochs is not None else int(default_epochs)
    for ev in dump.get("recheck_evals") or []:
        epochs = ev.get("epochs_completed")
        total += int(epochs) if epochs is not None else int(default_epochs)
    return total


def _filter_live_candidates(proposed, train_ref):
    """Filter unbuildable and duplicate live proposals identically to
    ArchitectureSearch, and additionally make candidate names unique."""
    from dlens.agents._architecture_search import _has_default_size, _structure_key

    candidates = []
    round_seen: set[tuple] = set()
    taken_names: set[str] = set()
    for c in proposed:
        if not c.is_buildable() or _has_default_size(c):
            continue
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
        if key in round_seen:
            continue
        round_seen.add(key)
        if c.name in taken_names:
            # Checkpoints and the summary are keyed by name, so a repeated
            # label would let one candidate be scored as another. Suffix
            # it instead of dropping the candidate.
            suffix = 2
            while f"{c.name}_{suffix}" in taken_names:
                suffix += 1
            rename: dict[str, Any] = {"name": f"{c.name}_{suffix}"}
            if c.depths is None:
                # A preset name (resnet18/resnet34) carries the size; write
                # it out so the renamed spec still builds the same model.
                rename["depths"] = list(key[3])
                rename["widths"] = list(key[4])
            c = c.model_copy(update=rename)
        taken_names.add(c.name)
        candidates.append(c)
    return candidates


def _load_pool_validity(
    e4_path: Optional[str],
    e3b_path: Optional[str],
    *,
    expected_source: Optional[str] = None,
    expected_seed: Optional[int] = None,
    expected_train_dir: Optional[str] = None,
    expected_val_dir: Optional[str] = None,
    expected_n_train: Optional[int] = None,
    expected_n_val: Optional[int] = None,
    expected_epochs: Optional[int] = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Combine E4/E3b pool measurements and verify provenance matches the run."""
    rows: list[dict[str, Any]] = []
    provenance: dict[str, dict[str, Any]] = {}
    seen_names: dict[str, tuple[str, str]] = {}
    seen_paths: set[Path] = set()
    for label, status_label, raw_path in (
        ("e4", "shortlisted", e4_path),
        ("e3b", "rejected", e3b_path),
    ):
        if not raw_path:
            continue
        resolved_path = Path(raw_path).expanduser().resolve()

        if resolved_path in seen_paths:
            raise ValueError(
                f"The same JSON file was provided for both E4 and E3b pools: "
                f"{raw_path!r}"
            )

        seen_paths.add(resolved_path)

        with open(resolved_path, encoding="utf-8") as fh:
            data = json.load(fh)

        file_mode = data.get("mode")
        if file_mode is not None and file_mode != label:
            raise ValueError(
                f"{label} JSON {raw_path!r} has mode {file_mode!r}; "
                f"expected {label!r}"
            )
        src_val = data.get("source")
        src_norm = None
        if src_val:
            try:
                src_norm = Path(src_val).expanduser().resolve().relative_to(_REPO_ROOT).as_posix()
            except ValueError:
                src_norm = str(src_val)
        meta = {
            "mode": data.get("mode"),
            "source": src_norm,
            "epochs": data.get("epochs"),
            "seed": data.get("seed"),
            "train_dir": data.get("train_dir"),
            "val_dir": data.get("val_dir"),
            "n_train": data.get("n_train"),
            "n_val": data.get("n_val"),
        }
        provenance[label] = meta
        checks = (
            ("source", src_norm, expected_source),
            ("seed", data.get("seed"), expected_seed),
            ("train_dir", data.get("train_dir"), expected_train_dir),
            ("val_dir", data.get("val_dir"), expected_val_dir),
            ("n_train", data.get("n_train"), expected_n_train),
            ("n_val", data.get("n_val"), expected_n_val),
            ("epochs", data.get("epochs"), expected_epochs),
        )
        for key, actual, expected in checks:
            if expected is not None and actual != expected:
                raise ValueError(
                    f"{label} JSON {key}={actual!r} does not match comparison {key}={expected!r}"
                )
        for item in data.get("results", []):
            name = item["name"]

            if name in seen_names:
                first_label, first_status = seen_names[name]

                if first_status != status_label:
                    raise ValueError(
                        f"Candidate {name!r} appears in both the shortlisted and "
                        f"rejected pools ({first_label} and {label} JSON)"
                    )

                raise ValueError(
                    f"Candidate {name!r} appears more than once in the {label} JSON"
                )

            seen_names[name] = (label, status_label)
            rows.append(
                {
                    "name": item["name"],
                    "family": item.get("family"),
                    "judge_rank": item.get("judge_rank"),
                    "status": status_label,
                    "params_m": item.get("params_m"),
                    "val_accuracy": round(float(item["val_accuracy"]), 6),
                    "train_accuracy": round(float(item["train_accuracy"]), 6)
                    if item.get("train_accuracy") is not None
                    else None,
                    "train_seconds": round(float(item["train_seconds"]), 2)
                    if item.get("train_seconds") is not None
                    else None,
                    "epochs": data.get("epochs"),
                }
            )
    rows.sort(key=lambda r: float(r["val_accuracy"]), reverse=True)
    return rows, provenance


def _guard_output_path(
    p: argparse.ArgumentParser,
    flag: str,
    raw_path: Optional[str],
    *,
    allow_docs_new: bool = False,
    overwrite: bool = False,
) -> None:
    """Refuse overwriting existing files and guard docs/ against accidental writes."""
    if not raw_path:
        return
    resolved = Path(raw_path).expanduser().resolve()
    docs_root = (_REPO_ROOT / "docs").resolve()
    in_docs = resolved == docs_root or docs_root in resolved.parents
    if in_docs and not allow_docs_new:
        p.error(
            f"argument {flag}: refusing to write inside docs/ ({resolved}); "
            "pass a path outside docs/ or set --allow-docs-new for a new file"
        )
    if resolved.is_dir():
        p.error(f"argument {flag}: {resolved} is a directory; pass a file path")
    if resolved.exists() and (in_docs or not overwrite):
        p.error(
            f"argument {flag}: refusing to overwrite existing file {resolved}; "
            "pass a new output path"
        )


def _sanitize_cli_args(cli_args: list[str], replacements: dict[str, str]) -> str:
    """Render reproducible CLI command with machine-local paths replaced by placeholders."""
    rendered: list[str] = []
    skip_next = False
    for i, tok in enumerate(cli_args):
        if skip_next:
            skip_next = False
            continue
        if tok == "--allow-docs-new":
            continue
        if tok == "--overwrite":
            continue
        if tok in replacements and i + 1 < len(cli_args):
            rendered.append(tok)
            rendered.append(shlex.quote(replacements[tok]))
            skip_next = True
            continue
        rendered.append(shlex.quote(tok))
    return "uv run python scripts/run_recovery_search_comparison.py " + " ".join(rendered)


def summarize_comparison(
    baseline: dict[str, Any],
    recovery: dict[str, Any],
    *,
    baseline_wall_s: float,
    recovery_wall_s: float,
    baseline_val_correct: Optional[list[int]] = None,
    recovery_val_correct: Optional[list[int]] = None,
    baseline_test_accuracy: Optional[float] = None,
    recovery_test_accuracy: Optional[float] = None,
    baseline_test_correct: Optional[list[int]] = None,
    recovery_test_correct: Optional[list[int]] = None,
    equal_budget_baseline_val: Optional[float] = None,
    equal_budget_baseline_val_correct: Optional[list[int]] = None,
    equal_budget_baseline_test: Optional[float] = None,
    equal_budget_baseline_test_correct: Optional[list[int]] = None,
    pool_rows: Optional[list[dict[str, Any]]] = None,
    probe_count: int = 0,
    probe_default_epochs: int = 0,
) -> dict[str, Any]:
    """Compute a side-by-side summary between baseline and recovery search dumps."""
    base_winner = baseline["winner"]["name"]
    rec_winner = recovery["winner"]["name"]
    base_val = float(baseline["winner_eval"]["val_accuracy"])
    rec_val = float(recovery["winner_eval"]["val_accuracy"])

    test_delta = (
        round(float(recovery_test_accuracy) - float(baseline_test_accuracy), 6)
        if baseline_test_accuracy is not None and recovery_test_accuracy is not None
        else None
    )

    base_evals = [ev for rnd in baseline.get("rounds", []) for ev in rnd]
    rec_evals = [ev for rnd in recovery.get("rounds", []) for ev in rnd]
    explored_names = {
        ev["name"] for ev in rec_evals if ev.get("source") == "explore"
    }
    recheck_evals = recovery.get("recheck_evals") or []
    finished_recheck_evals = [
        ev
        for ev in recheck_evals
        if not ev.get("timed_out") and math.isfinite(float(ev["val_accuracy"]))
    ]
    # The search already picked the pre-recheck winner from the final-rung
    # survivors; recomputing it as a budget-blind max over ``rounds`` can
    # crown an eliminated short-rung candidate and invent (or hide) a flip.
    # Trust ``round_records[].round_winner`` when recorded, and only fall
    # back to the old calculation for dumps without round records.
    pre_recheck_best = None
    round_winners = [
        record.get("round_winner")
        for record in (recovery.get("round_records") or [])
        if isinstance(record, dict) and record.get("round_winner")
    ]
    if round_winners:
        pre_recheck_best = round_winners[-1]
    else:
        finished_history = [
            ev
            for ev in rec_evals
            if not ev.get("timed_out") and math.isfinite(float(ev["val_accuracy"]))
        ]
        if finished_history:
            pre_recheck_best = max(
                finished_history, key=lambda ev: float(ev["val_accuracy"])
            )["name"]

    base_val_ci = (
        _wilson_ci(sum(baseline_val_correct), len(baseline_val_correct))
        if baseline_val_correct
        else None
    )
    rec_val_ci = (
        _wilson_ci(sum(recovery_val_correct), len(recovery_val_correct))
        if recovery_val_correct
        else None
    )
    val_delta_ci = (
        _paired_bootstrap_ci(baseline_val_correct, recovery_val_correct)
        if baseline_val_correct and recovery_val_correct
        else None
    )

    base_test_ci = (
        _wilson_ci(sum(baseline_test_correct), len(baseline_test_correct))
        if baseline_test_correct
        else None
    )
    rec_test_ci = (
        _wilson_ci(sum(recovery_test_correct), len(recovery_test_correct))
        if recovery_test_correct
        else None
    )
    test_delta_ci = (
        _paired_bootstrap_ci(baseline_test_correct, recovery_test_correct)
        if baseline_test_correct and recovery_test_correct
        else None
    )
    test_mcnemar_p = (
        _mcnemar_exact_p(baseline_test_correct, recovery_test_correct)
        if baseline_test_correct and recovery_test_correct
        else None
    )

    raw_recheck_copy_val = None
    for ev in finished_recheck_evals:
        if ev["name"] == base_winner:
            raw_recheck_copy_val = float(ev["val_accuracy"])
            break
    recheck_copy_val = (
        round(raw_recheck_copy_val, 6) if raw_recheck_copy_val is not None else None
    )

    # Equal-budget values compare the baseline at the recheck budget
    # against the recovery winner's recheck eval. Without a finished
    # recheck for the winner there is nothing at the recheck budget to
    # compare against. Without an actual retrain value, the baseline
    # winner's finished recheck copy is that equal-budget value; a
    # timed-out copy supplies none (raw_recheck_copy_val only comes
    # from finished rechecks).
    winner_has_finished_recheck = any(
        ev["name"] == rec_winner for ev in finished_recheck_evals
    )
    if not winner_has_finished_recheck:
        equal_budget_baseline_val = None
        equal_budget_baseline_val_correct = None
        equal_budget_baseline_test = None
        equal_budget_baseline_test_correct = None
    elif equal_budget_baseline_val is None:
        equal_budget_baseline_val = raw_recheck_copy_val

    raw_eq_base_val = (
        float(equal_budget_baseline_val)
        if equal_budget_baseline_val is not None
        else None
    )
    eq_base_val = round(raw_eq_base_val, 6) if raw_eq_base_val is not None else None
    eq_base_val_ci = (
        _wilson_ci(
            sum(equal_budget_baseline_val_correct),
            len(equal_budget_baseline_val_correct),
        )
        if equal_budget_baseline_val_correct
        else None
    )
    eq_val_delta_ci = (
        _paired_bootstrap_ci(equal_budget_baseline_val_correct, recovery_val_correct)
        if equal_budget_baseline_val_correct and recovery_val_correct
        else None
    )

    eq_base_test = (
        round(float(equal_budget_baseline_test), 6)
        if equal_budget_baseline_test is not None
        else None
    )
    eq_base_test_ci = (
        _wilson_ci(
            sum(equal_budget_baseline_test_correct),
            len(equal_budget_baseline_test_correct),
        )
        if equal_budget_baseline_test_correct
        else None
    )
    eq_test_delta = (
        round(float(recovery_test_accuracy) - float(equal_budget_baseline_test), 6)
        if recovery_test_accuracy is not None and equal_budget_baseline_test is not None
        else None
    )
    eq_test_delta_ci = (
        _paired_bootstrap_ci(equal_budget_baseline_test_correct, recovery_test_correct)
        if equal_budget_baseline_test_correct and recovery_test_correct
        else None
    )
    eq_test_mcnemar_p = (
        _mcnemar_exact_p(equal_budget_baseline_test_correct, recovery_test_correct)
        if equal_budget_baseline_test_correct and recovery_test_correct
        else None
    )

    default_epochs = int(probe_default_epochs)
    base_epochs_total = _total_candidate_epochs(baseline, default_epochs)
    rec_epochs_total = _total_candidate_epochs(recovery, default_epochs) + probe_count

    pool_best_name = None
    pool_best_val = None
    baseline_regret = None
    recovery_regret = None
    if pool_rows:
        pool_by_name = {r["name"]: float(r["val_accuracy"]) for r in pool_rows}
        best_row = max(pool_rows, key=lambda r: float(r["val_accuracy"]))
        pool_best_name = best_row["name"]
        pool_best_val = round(float(best_row["val_accuracy"]), 6)
        if rec_winner in pool_by_name:
            recovery_regret = round(pool_best_val - pool_by_name[rec_winner], 6)
        if base_winner in pool_by_name:
            baseline_regret = round(pool_best_val - pool_by_name[base_winner], 6)

    return {
        "baseline_winner": base_winner,
        "recovery_winner": rec_winner,
        "winner_changed": base_winner != rec_winner,
        "baseline_val_accuracy": round(base_val, 6),
        "baseline_val_ci95": base_val_ci,
        "recovery_val_accuracy": round(rec_val, 6),
        "recovery_val_ci95": rec_val_ci,
        "val_accuracy_delta": round(rec_val - base_val, 6),
        "val_delta_ci95": val_delta_ci,
        "baseline_test_accuracy": round(float(baseline_test_accuracy), 6)
        if baseline_test_accuracy is not None
        else None,
        "baseline_test_ci95": base_test_ci,
        "recovery_test_accuracy": round(float(recovery_test_accuracy), 6)
        if recovery_test_accuracy is not None
        else None,
        "recovery_test_ci95": rec_test_ci,
        "test_accuracy_delta": test_delta,
        "test_delta_ci95": test_delta_ci,
        "test_mcnemar_p": test_mcnemar_p,
        "equal_budget_baseline_val_at_recheck": eq_base_val,
        "equal_budget_baseline_val_ci95": eq_base_val_ci,
        "equal_budget_val_delta": round(rec_val - raw_eq_base_val, 6)
        if raw_eq_base_val is not None
        else None,
        "equal_budget_val_delta_ci95": eq_val_delta_ci,
        "recheck_copy_baseline_val": recheck_copy_val,
        "recheck_copy_val_delta": round(rec_val - raw_recheck_copy_val, 6)
        if raw_recheck_copy_val is not None
        else None,
        "equal_budget_baseline_test_accuracy": eq_base_test,
        "equal_budget_baseline_test_ci95": eq_base_test_ci,
        "equal_budget_test_delta": eq_test_delta,
        "equal_budget_test_delta_ci95": eq_test_delta_ci,
        "equal_budget_test_mcnemar_p": eq_test_mcnemar_p,
        "pool_best_name": pool_best_name,
        "pool_best_val_accuracy": pool_best_val,
        "baseline_regret": baseline_regret,
        "recovery_regret": recovery_regret,
        "recovery_explored_won": rec_winner in explored_names,
        "recovery_recheck_flipped_winner": (
            bool(finished_recheck_evals)
            and pre_recheck_best is not None
            and rec_winner != pre_recheck_best
        ),
        "baseline_evals": len(base_evals),
        "recovery_evals": len(rec_evals),
        "recovery_recheck_evals": len(recheck_evals),
        "recovery_timed_out_evals": sum(
            1 for ev in rec_evals if ev.get("timed_out")
        )
        + sum(1 for ev in recheck_evals if ev.get("timed_out")),
        "baseline_candidate_epochs": base_epochs_total,
        "recovery_candidate_epochs": rec_epochs_total,
        "baseline_wall_s": round(float(baseline_wall_s), 3),
        "recovery_wall_s": round(float(recovery_wall_s), 3),
    }


def _fmt_acc_ci(acc: Optional[float], ci: Optional[list[float]]) -> str:
    if acc is None:
        return "-"
    if ci is None:
        return f"{acc:.4f}"
    return f"{acc:.4f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def _fmt_p(p_val: Optional[float]) -> str:
    if p_val is None:
        return ""
    if p_val < 0.0001:
        return "p < 0.0001"
    return f"p={p_val:.4f}"


def format_markdown_report(payload: dict[str, Any]) -> str:
    """Format the full Markdown report directly from the comparison payload."""
    comp = payload["comparison"]
    cfg = payload["config"]
    env = payload.get("environment", {})
    prov = payload.get("provenance", {})
    resum = payload.get("resummarize") or {}
    pool_rows = payload.get("pool_12ep") or []

    recheck_by_name = {
        ev["name"]: float(ev["val_accuracy"])
        for ev in (payload["recovery"].get("recheck_evals") or [])
        if not ev.get("timed_out")
    }
    pool_by_name = {r["name"]: float(r["val_accuracy"]) for r in pool_rows}
    pool_rank_by_name = {r["name"]: idx + 1 for idx, r in enumerate(pool_rows)}

    rec_copy_vals = [
        v
        for v in (
            recheck_by_name.get(comp["recovery_winner"]),
            pool_by_name.get(comp["recovery_winner"]),
        )
        if v is not None
    ]
    base_copy_vals = [
        v
        for v in (
            recheck_by_name.get(comp["baseline_winner"]),
            comp.get("equal_budget_baseline_val_at_recheck"),
            pool_by_name.get(comp["baseline_winner"]),
        )
        if v is not None
    ]
    all_copies_above = bool(
        rec_copy_vals and base_copy_vals and min(rec_copy_vals) > max(base_copy_vals)
    )

    lines = [
        "# Recovery Architecture Search Comparison (#475 M5)",
        "",
        f"- **Mode:** `{payload['mode']}`"
        + (f" (`{payload['source']}`)" if payload.get("source") else ""),
        f"- **Pool & budget:** {cfg['n_candidates']} candidates, `top_k={cfg['top_k']}`, `rounds={cfg['max_rounds']}`",
        f"- **Data:** train=`{cfg['train_dir']}` ({cfg['n_train']}), val=`{cfg['val_dir']}` ({cfg['n_val']})"
        + (f", test=`{cfg['test_dir']}` ({cfg['n_test']})" if cfg.get("test_dir") else ""),
        f"- **Epochs:** baseline `{cfg['candidate_epochs']}`, halving rungs `{cfg['halving_rungs']}`, recheck `{cfg['recheck_epochs']}`",
        f"- **Recovery knobs:** `explore_k={cfg['explore_k']}`, `time_cap_s={cfg['time_cap_s']}`, `probe_cost={cfg['probe_cost']}`, `recheck_top_n={cfg['recheck_top_n']}`",
        "",
        "## Results",
        "",
    ]
    if comp.get("equal_budget_baseline_val_at_recheck") is not None:
        eq_ci = comp.get("equal_budget_baseline_val_ci95")
        eq_delta_ci = comp.get("equal_budget_val_delta_ci95")
        lines.extend(
            [
                f"### Equal-budget comparison ({cfg['recheck_epochs']} vs {cfg['recheck_epochs']} epochs)",
                "",
            ]
        )
        if all_copies_above:
            lines.append(
                f"**Headline:** `{comp['recovery_winner']}` finished above `{comp['baseline_winner']}` "
                f"in every {cfg['recheck_epochs']}-epoch copy in this run "
                f"({min(rec_copy_vals):.4f}-{max(rec_copy_vals):.4f} vs "
                f"{min(base_copy_vals):.4f}-{max(base_copy_vals):.4f} val)."
            )
            lines.append("")
        lines.extend(
            [
                f"- **Recovery (`{comp['recovery_winner']}` @ {cfg['recheck_epochs']} ep):** "
                f"val {_fmt_acc_ci(comp['recovery_val_accuracy'], comp.get('recovery_val_ci95'))}"
                + (
                    f", test {_fmt_acc_ci(comp.get('recovery_test_accuracy'), comp.get('recovery_test_ci95'))}"
                    if comp.get("recovery_test_accuracy") is not None
                    else ""
                ),
                f"- **Baseline (`{comp['baseline_winner']}` @ {cfg['recheck_epochs']} ep):** "
                f"val {_fmt_acc_ci(comp['equal_budget_baseline_val_at_recheck'], eq_ci)}"
                + (
                    f", test {_fmt_acc_ci(comp.get('equal_budget_baseline_test_accuracy'), comp.get('equal_budget_baseline_test_ci95'))}"
                    if comp.get("equal_budget_baseline_test_accuracy") is not None
                    else ""
                ),
                f"- **Equal-budget validation delta:** `{comp['equal_budget_val_delta']:+.4f}`"
                + (
                    f" (95% paired bootstrap CI `[{eq_delta_ci[0]:+.4f}, {eq_delta_ci[1]:+.4f}]`)"
                    if eq_delta_ci
                    else ""
                ),
            ]
        )
        if comp.get("recheck_copy_baseline_val") is not None:
            lines.append(
                f"- **Vs recovery recheck's own `{comp['baseline_winner']}` copy (`{comp['recheck_copy_baseline_val']:.4f}`):** "
                f"`{comp['recheck_copy_val_delta']:+.4f}`"
            )
        if comp.get("equal_budget_test_delta") is not None:
            eq_t_ci = comp.get("equal_budget_test_delta_ci95")
            t_line = f"- **Equal-budget test delta:** `{comp['equal_budget_test_delta']:+.4f}`"
            if eq_t_ci:
                t_line += f" (95% paired bootstrap CI `[{eq_t_ci[0]:+.4f}, {eq_t_ci[1]:+.4f}]`"
                if comp.get("equal_budget_test_mcnemar_p") is not None:
                    t_line += f", exact McNemar {_fmt_p(comp['equal_budget_test_mcnemar_p'])}"
                t_line += ")"
            lines.append(t_line)
        lines.extend(
            [
                "",
                f"### What each search delivers ({cfg['recheck_epochs']} vs {cfg['candidate_epochs']} epochs)",
                "",
            ]
        )
    lines.extend(
        [
            "| Arm | Winner | Val Accuracy (95% Wilson CI) | Test Accuracy (95% Wilson CI) | History Evals | Recheck Evals | Candidate-Epochs | Wall (s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            (
                f"| Baseline (default) | `{comp['baseline_winner']}` | "
                f"{_fmt_acc_ci(comp['baseline_val_accuracy'], comp.get('baseline_val_ci95'))} | "
                f"{_fmt_acc_ci(comp.get('baseline_test_accuracy'), comp.get('baseline_test_ci95'))} | "
                f"{comp['baseline_evals']} | 0 | {comp.get('baseline_candidate_epochs', '-')} | "
                f"{comp['baseline_wall_s']:.2f} |"
            ),
            (
                f"| Recovery (#475) | `{comp['recovery_winner']}` | "
                f"{_fmt_acc_ci(comp['recovery_val_accuracy'], comp.get('recovery_val_ci95'))} | "
                f"{_fmt_acc_ci(comp.get('recovery_test_accuracy'), comp.get('recovery_test_ci95'))} | "
                f"{comp['recovery_evals']} | {comp['recovery_recheck_evals']} | "
                f"{comp.get('recovery_candidate_epochs', '-')} | {comp['recovery_wall_s']:.2f} |"
            ),
            "",
            f"- **Validation delta:** `{comp['val_accuracy_delta']:+.4f}`"
            + (
                f" (95% paired bootstrap CI `[{comp['val_delta_ci95'][0]:+.4f}, {comp['val_delta_ci95'][1]:+.4f}]`)"
                if comp.get("val_delta_ci95")
                else ""
            ),
        ]
    )
    if comp.get("test_accuracy_delta") is not None:
        test_line = f"- **Test delta:** `{comp['test_accuracy_delta']:+.4f}`"
        if comp.get("test_delta_ci95"):
            test_line += (
                f" (95% paired bootstrap CI `[{comp['test_delta_ci95'][0]:+.4f}, "
                f"{comp['test_delta_ci95'][1]:+.4f}]`"
            )
            if comp.get("test_mcnemar_p") is not None:
                test_line += f", exact McNemar {_fmt_p(comp['test_mcnemar_p'])}"
            test_line += ")"
        lines.append(test_line)
    lines.extend(
        [
            f"- **Explored candidate won:** `{comp['recovery_explored_won']}`",
            f"- **Recheck flipped winner:** `{comp['recovery_recheck_flipped_winner']}`",
            f"- **Timed-out candidate evals:** `{comp['recovery_timed_out_evals']}`",
        ]
    )

    if pool_rows:
        lines.extend(
            [
                "",
                f"## Full {len(pool_rows)}-Candidate Pool at {pool_rows[0].get('epochs', cfg['recheck_epochs'])} Epochs (Regret)",
                "",
                "| Candidate | Judge Rank | Status | Val Accuracy | Train Accuracy | Params (M) | Wall (s) |",
                "|---|---:|---|---:|---:|---:|---:|",
            ]
        )
        for row in pool_rows:
            rank_str = f"#{row['judge_rank']}" if row.get("judge_rank") is not None else "-"
            train_str = f"{row['train_accuracy']:.4f}" if row.get("train_accuracy") is not None else "-"
            params_str = f"{row['params_m']:.3f}" if row.get("params_m") is not None else "-"
            wall_str = f"{row['train_seconds']:.1f}" if row.get("train_seconds") is not None else "-"
            lines.append(
                f"| `{row['name']}` | {rank_str} | {row['status']} | "
                f"{row['val_accuracy']:.4f} | {train_str} | {params_str} | {wall_str} |"
            )
        lines.extend(
            [
                "",
                f"- **Pool best at {pool_rows[0].get('epochs', cfg['recheck_epochs'])} epochs:** `{comp['pool_best_name']}` (`{comp['pool_best_val_accuracy']:.4f}`)",
                f"- **Recovery regret (from pool table):** `{comp['recovery_regret']:.4f}`"
                if comp.get("recovery_regret") is not None
                else "- **Recovery regret (from pool table):** `-`",
                f"- **Baseline regret (from pool table):** `{comp['baseline_regret']:.4f}`"
                if comp.get("baseline_regret") is not None
                else "- **Baseline regret (from pool table):** `-`",
            ]
        )

    lines.extend(["", "## How to Read This", ""])
    # Collect same-config replicate noise across baseline, recovery, and pool_rows.
    base_evals = {
        (ev["name"], ev.get("epochs_completed") or cfg["candidate_epochs"]): float(ev["val_accuracy"])
        for rnd in payload["baseline"].get("rounds", [])
        for ev in rnd
        if not ev.get("timed_out")
    }
    noise_notes: list[str] = []
    for rnd in payload["recovery"].get("rounds", []):
        for ev in rnd:
            ep = ev.get("epochs_completed")
            if not ev.get("timed_out") and (ev["name"], ep) in base_evals:
                b_acc = base_evals[(ev["name"], ep)]
                r_acc = float(ev["val_accuracy"])
                diff_imgs = round(abs(r_acc - b_acc) * cfg["n_val"])
                noise_notes.append(
                    f"`{ev['name']}` @ {ep} ep: {b_acc:.4f} vs {r_acc:.4f} ({diff_imgs}/{cfg['n_val']} images)"
                )
    if (
        cfg.get("equal_budget_baseline")
        and comp.get("recheck_copy_baseline_val") is not None
        and comp.get("equal_budget_baseline_val_at_recheck") is not None
    ):
        diff_12 = round(
            abs(comp["recheck_copy_baseline_val"] - comp["equal_budget_baseline_val_at_recheck"])
            * cfg["n_val"]
        )
        noise_notes.append(
            f"`{comp['baseline_winner']}` @ {cfg['recheck_epochs']} ep: "
            f"{comp['recheck_copy_baseline_val']:.4f} (recheck) vs "
            f"{comp['equal_budget_baseline_val_at_recheck']:.4f} (equal-budget retrain, {diff_12}/{cfg['n_val']} images)"
        )
    if pool_rows:
        pool_by_name = {r["name"]: float(r["val_accuracy"]) for r in pool_rows}
        for ev in payload["recovery"].get("recheck_evals") or []:
            nm = ev["name"]
            if not ev.get("timed_out") and nm in pool_by_name:
                diff_p = round(abs(float(ev["val_accuracy"]) - pool_by_name[nm]) * cfg["n_val"])
                noise_notes.append(
                    f"`{nm}` @ {cfg['recheck_epochs']} ep vs validity run: "
                    f"{float(ev['val_accuracy']):.4f} vs {pool_by_name[nm]:.4f} ({diff_p}/{cfg['n_val']} images)"
                )
    if noise_notes:
        lines.append(
            "- **Run-to-run GPU noise:** Same-seed, same-budget replicates varied across runs ("
            + "; ".join(noise_notes)
            + ")."
        )

    unpicked = max(0, cfg["n_candidates"] - cfg["top_k"])
    draw_prob = (
        min(1.0, cfg["explore_k"] / unpicked)
        if cfg["explore_k"] > 0 and unpicked > 0
        else 0.0
    )

    def _replicate_vals(name: str, is_baseline: bool) -> list[str]:
        entries: list[str] = []
        if name in recheck_by_name:
            entries.append(f"{recheck_by_name[name]:.4f} (recheck)")
        if (
            is_baseline
            and cfg.get("equal_budget_baseline")
            and comp.get("equal_budget_baseline_val_at_recheck") is not None
        ):
            entries.append(f"{comp['equal_budget_baseline_val_at_recheck']:.4f} (equal-budget retrain)")
        if name in pool_by_name:
            entries.append(f"{pool_by_name[name]:.4f} (pool)")
        return entries

    rec_reps = _replicate_vals(comp["recovery_winner"], False)
    base_reps = _replicate_vals(comp["baseline_winner"], True)
    if rec_reps and base_reps:
        rep_line = (
            f"- **{cfg['recheck_epochs']}-epoch replicates (this JSON):** "
            f"`{comp['recovery_winner']}` scored {', '.join(rec_reps)} vs "
            f"`{comp['baseline_winner']}` {', '.join(base_reps)}"
        )
        if all_copies_above:
            rep_line += (
                f"; `{comp['recovery_winner']}` finished above "
                f"`{comp['baseline_winner']}` in every {cfg['recheck_epochs']}-epoch copy."
            )
        else:
            rep_line += "."
        if prov.get("prior_replicate_note"):
            rep_line += f" {prov['prior_replicate_note']}"
        lines.append(rep_line)

    # Build a data-driven summary of which stage/knob drove the outcome.
    rec_records = payload["recovery"].get("round_records") or []
    explored_details: list[str] = []
    cut_after_first = False
    first_rung_ep = None
    second_rung_ep = None
    if rec_records:
        explored_set = set(rec_records[0].get("explored") or [])
        rung_evals = rec_records[0].get("rung_evals") or []
        first_rung_by_name = (
            {ev["name"]: (float(ev["val_accuracy"]), ev.get("epochs_completed")) for ev in rung_evals[0]}
            if rung_evals
            else {}
        )
        later_rung_names = (
            {ev["name"] for rung in rung_evals[1:] for ev in rung}
            if len(rung_evals) > 1
            else set()
        )
        if len(rung_evals) > 1 and rung_evals[1]:
            second_rung_ep = rung_evals[1][0].get("epochs_completed")
        if second_rung_ep is None and len(cfg.get("halving_rungs") or []) > 1:
            second_rung_ep = cfg["halving_rungs"][1]
        explored_in_first = [nm for nm in sorted(explored_set) if nm in first_rung_by_name]
        if len(rung_evals) > 1 and explored_in_first:
            cut_after_first = not any(nm in later_rung_names for nm in explored_in_first)
        for nm in explored_in_first:
            r_acc, r_ep = first_rung_by_name[nm]
            if first_rung_ep is None:
                first_rung_ep = r_ep
            rank_note = (
                f", pool #{pool_rank_by_name[nm]}/{len(pool_rows)} ({pool_by_name[nm]:.4f} @ {cfg['recheck_epochs']} ep)"
                if nm in pool_rank_by_name
                else ""
            )
            explored_details.append(f"`{nm}` ({r_acc:.4f} at {r_ep} ep{rank_note})")
    stage_note = (
        f"the {cfg['recheck_epochs']}-epoch `recheck_top_n={cfg['recheck_top_n']}` stage flipped the winner to `{comp['recovery_winner']}`"
        if comp["recovery_recheck_flipped_winner"]
        else f"`{comp['recovery_winner']}` held the lead without a recheck flip"
    )
    if explored_details:
        if cut_after_first and first_rung_ep is not None:
            next_rung_desc = (
                f"the {second_rung_ep}-epoch rung"
                if second_rung_ep is not None
                else "the next rung"
            )
            if len(explored_details) == 2:
                cut_note = f" (both cut after the {first_rung_ep}-epoch rung; neither reached {next_rung_desc})"
            elif len(explored_details) > 2:
                cut_note = f" (all cut after the {first_rung_ep}-epoch rung; none reached {next_rung_desc})"
            else:
                cut_note = f" (cut after the {first_rung_ep}-epoch rung; did not reach {next_rung_desc})"
        else:
            cut_note = ""
        explore_note = f" Explored candidates{cut_note}: " + ", ".join(explored_details) + "."
    else:
        explore_note = ""
    lines.extend(
        [
            f"- **Which knob did the work:** In this run, {stage_note}.{explore_note}",
            f"- **Budget asymmetry:** Baseline ran {comp.get('baseline_candidate_epochs', '?')} candidate-epochs ({comp['baseline_wall_s']:.2f} s), while recovery ran {comp.get('recovery_candidate_epochs', '?')} candidate-epochs ({comp['recovery_wall_s']:.2f} s) across probes, all halving rungs, and rechecks.",
            "- **Interval scope:** Paired bootstrap CIs and McNemar p-values quantify image sampling uncertainty on the fixed checkpoints, not training run-to-run GPU kernel noise.",
            f"- **Exploration draw odds:** With `explore_k={cfg['explore_k']}` over {unpicked} unpicked candidates, any specific outside-shortlist model is sampled with probability {draw_prob:.1%}.",
            f"- **Baseline settings & replay scope:** Uses default `strategy='fixed'` with `top_k={cfg['top_k']}` and `rounds={cfg['max_rounds']}` on the {cfg['n_candidates']}-candidate pool. When replaying `docs/paper_run.json`, this is a fresh draw from the Model I recipe (not the original `paper_run` image files), and `probe_cost=True` logs probe timings without altering the fixed replayed ranking.",
        ]
    )

    if prov.get("command") or env or resum:
        lines.extend(["", "## Environment & Dataset Provenance", ""])
        if env:
            lines.append(
                f"- **Hardware & stack:** `{env.get('device')}`, `torch=={env.get('torch')}`, "
                f"`cuda={env.get('cuda_version')}`, `python=={env.get('python')}`, "
                f"`commit={env.get('git_commit')}`, `git_dirty={env.get('git_dirty')}`"
            )
        if resum:
            lines.append(
                f"- **Re-summarized at:** `commit={resum.get('git_commit')}`, "
                f"`git_dirty={resum.get('git_dirty')}`"
            )
        if prov.get("dataset_generator"):
            lines.append(f"- **Dataset generator:** {prov['dataset_generator']}")
        if prov.get("split_sha256"):
            lines.append("- **Canonical split SHA-256 digests (`docs/model1_distribution_shift.md` recipe):**")
            for k, v in prov["split_sha256"].items():
                lines.append(f"  - `{k}`: `{v}`")
        if prov.get("command"):
            lines.extend(["", "```sh", prov["command"], "```"])
        if resum.get("command"):
            lines.extend(["", "- **Re-summary command:**", "", "```sh", resum["command"], "```"])

    return "\n".join(lines) + "\n"


def _parse_rungs(raw: Optional[str], candidate_epochs: int) -> list[int]:
    if not raw:
        first = max(1, candidate_epochs // 2)
        return [first, candidate_epochs] if first < candidate_epochs else [candidate_epochs]
    rungs = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not rungs or any(r < 1 for r in rungs):
        raise ValueError("--halving-rungs must contain positive integers")
    return rungs


def _correct_and_acc(
    preds: Optional[list[int]],
    labels: Optional[list[int]],
) -> tuple[Optional[list[int]], Optional[float]]:
    """Compute per-sample correctness and exact accuracy from saved predictions."""
    if preds is None or labels is None or len(preds) != len(labels) or not labels:
        return None, None
    corr = [int(int(pv) == int(yv)) for pv, yv in zip(preds, labels)]
    return corr, sum(corr) / len(corr)


def _build_cli_replacements(
    mapping: list[tuple[str, Optional[str], str]],
    *,
    include_data_root: bool = True,
) -> dict[str, str]:
    """Build placeholder map for machine-local CLI arguments."""
    replacements: dict[str, str] = {"--data-root": "<model1-data>"} if include_data_root else {}
    for flag, val, placeholder in mapping:
        if val is not None:
            try:
                rel = Path(val).expanduser().resolve().relative_to(_REPO_ROOT).as_posix()
                replacements[flag] = rel
            except ValueError:
                replacements[flag] = placeholder
    return replacements


def _run_resummarize(
    p: argparse.ArgumentParser,
    args: argparse.Namespace,
    argv: Optional[list[str]],
) -> int:
    """Re-summarize a saved comparison JSON from its recorded runs and predictions."""
    saved_path = Path(args.resummarize).expanduser()
    if not saved_path.is_file():
        p.error(f"--resummarize file does not exist: {saved_path}")
    payload = json.loads(saved_path.read_text(encoding="utf-8"))
    cfg = payload["config"]
    baseline = payload["baseline"]
    recovery = payload["recovery"]
    old_comp = payload.get("comparison") or {}
    details = payload.get("winner_eval_details") or {}

    if args.e4_json or args.e3b_json:
        try:
            pool_rows, pool_provenance = _load_pool_validity(
                args.e4_json,
                args.e3b_json,
                expected_source=payload.get("source"),
                expected_seed=cfg.get("seed"),
                expected_train_dir=cfg.get("train_dir"),
                expected_val_dir=cfg.get("val_dir"),
                expected_n_train=cfg.get("n_train"),
                expected_n_val=cfg.get("n_val"),
                expected_epochs=cfg.get("recheck_epochs"),
            )
        except ValueError as exc:
            p.error(str(exc))
    else:
        pool_rows = payload.get("pool_12ep") or []
        pool_provenance = payload.get("pool_provenance")

    val_labels = details.get("val_true_labels")
    test_labels = details.get("test_true_labels")
    base_val_corr, _ = _correct_and_acc(details.get("baseline_val_predictions"), val_labels)
    rec_val_corr, _ = _correct_and_acc(details.get("recovery_val_predictions"), val_labels)
    eq_val_corr, eq_base_val = _correct_and_acc(
        details.get("equal_budget_baseline_val_predictions"), val_labels
    )
    if eq_base_val is None and cfg.get("equal_budget_baseline"):
        eq_base_val = old_comp.get("equal_budget_baseline_val_at_recheck")

    base_test_corr, base_test_acc = _correct_and_acc(
        details.get("baseline_test_predictions"), test_labels
    )
    if base_test_acc is None:
        base_test_acc = old_comp.get("baseline_test_accuracy")
    rec_test_corr, rec_test_acc = _correct_and_acc(
        details.get("recovery_test_predictions"), test_labels
    )
    if rec_test_acc is None:
        rec_test_acc = old_comp.get("recovery_test_accuracy")
    eq_test_corr, eq_test_acc = _correct_and_acc(
        details.get("equal_budget_baseline_test_predictions"), test_labels
    )
    if eq_test_acc is None and cfg.get("equal_budget_baseline"):
        eq_test_acc = old_comp.get("equal_budget_baseline_test_accuracy")
    if not cfg.get("equal_budget_baseline"):
        # No baseline retrain ran, so any recorded equal-budget value was
        # the recheck copy relabelled; drop it instead of carrying it over.
        eq_val_corr = None
        eq_base_val = None
        eq_test_corr = None
        eq_test_acc = None

    payload["pool_12ep"] = pool_rows or None
    payload["pool_provenance"] = pool_provenance or None
    payload["comparison"] = summarize_comparison(
        baseline,
        recovery,
        baseline_wall_s=old_comp.get("baseline_wall_s", 0.0),
        recovery_wall_s=old_comp.get("recovery_wall_s", 0.0),
        baseline_val_correct=base_val_corr,
        recovery_val_correct=rec_val_corr,
        baseline_test_accuracy=base_test_acc,
        recovery_test_accuracy=rec_test_acc,
        baseline_test_correct=base_test_corr,
        recovery_test_correct=rec_test_corr,
        equal_budget_baseline_val=eq_base_val,
        equal_budget_baseline_val_correct=eq_val_corr,
        equal_budget_baseline_test=eq_test_acc,
        equal_budget_baseline_test_correct=eq_test_corr,
        pool_rows=pool_rows or None,
        probe_count=int(cfg.get("n_candidates", 0)) if cfg.get("probe_cost") else 0,
        probe_default_epochs=int(cfg.get("candidate_epochs", 0)),
    )

    prov = payload.setdefault("provenance", {})
    if args.dataset_generator is not None:
        prov["dataset_generator"] = args.dataset_generator
    if args.prior_replicate_note is not None:
        prov["prior_replicate_note"] = args.prior_replicate_note

    git_commit, git_dirty = _collect_git_state()
    replacements = _build_cli_replacements(
        [
            ("--resummarize", args.resummarize, "<saved.json>"),
            ("--e4-json", args.e4_json, "<e4_12.json>"),
            ("--e3b-json", args.e3b_json, "<e3b_12.json>"),
            ("--out", args.out, "<out.json>"),
            ("--md-out", args.md_out, "<out.md>"),
        ],
        include_data_root=False,
    )
    cli_args = argv if argv is not None else sys.argv[1:]
    payload["resummarize"] = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "command": _sanitize_cli_args(cli_args, replacements),
    }

    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        md_path = Path(args.md_out).expanduser()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_markdown_report(payload), encoding="utf-8")
    print(json.dumps(payload["comparison"], indent=2))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    from dlens.tools._console import escape_unencodable_stdout

    escape_unencodable_stdout()
    p = argparse.ArgumentParser(description=__doc__)
    mode_group = p.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--source", help="Saved search JSON to replay candidates/judge")
    mode_group.add_argument(
        "--live-llm",
        action="store_true",
        help="Generate and judge round-1 once with live LLM, then replay into both arms",
    )
    mode_group.add_argument(
        "--resummarize",
        default=None,
        help="Saved comparison JSON to re-summarize without retraining",
    )
    p.add_argument("--data-root", default=None)
    p.add_argument("--train-dir", default="train_small")
    p.add_argument("--val-dir", default="val")
    p.add_argument("--test-dir", default=None)
    p.add_argument("--classes", default="no_sub,cdm,axion")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--n-candidates",
        type=int,
        default=None,
        help="Candidate count (defaults to source pool size in --source mode, or 10 for --live-llm)",
    )
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--max-rounds", type=int, default=1)
    p.add_argument("--candidate-epochs", type=int, default=4)
    p.add_argument("--explore-k", type=int, default=2)
    p.add_argument("--explore-seed", type=int, default=0)
    p.add_argument("--time-cap-s", type=float, default=None)
    p.add_argument("--probe-cost", action="store_true")
    p.add_argument("--halving-eta", type=int, default=2)
    p.add_argument("--halving-rungs", default=None, help="Comma-separated positive epoch rungs")
    p.add_argument("--recheck-top-n", type=int, default=2)
    p.add_argument("--recheck-epochs", type=int, default=None)
    p.add_argument(
        "--equal-budget-baseline",
        action="store_true",
        help="Also retrain baseline winner at --recheck-epochs for a like-for-like comparison",
    )
    p.add_argument("--e4-json", default=None, help="Optional E4 12-epoch JSON for regret table")
    p.add_argument("--e3b-json", default=None, help="Optional E3b 12-epoch JSON for regret table")
    p.add_argument("--dataset-generator", default=None, help="Dataset generator provenance note")
    p.add_argument(
        "--prior-replicate-note",
        default=None,
        help="Optional note on earlier replicates shown in the report",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--md-out", default=None)
    p.add_argument("--allow-docs-new", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting non-docs outputs")
    args = p.parse_args(argv)

    _guard_output_path(
        p, "--out", args.out, allow_docs_new=args.allow_docs_new, overwrite=args.overwrite
    )
    _guard_output_path(
        p, "--md-out", args.md_out, allow_docs_new=args.allow_docs_new, overwrite=args.overwrite
    )
    if args.md_out:
        out_resolved = Path(args.out).expanduser().resolve()
        md_resolved = Path(args.md_out).expanduser().resolve()
        if out_resolved == md_resolved or (
            out_resolved.exists()
            and md_resolved.exists()
            and os.path.samefile(out_resolved, md_resolved)
        ):
            p.error("--out and --md-out must point to different files")
    output_paths = [
        (flag, Path(raw).expanduser().resolve())
        for flag, raw in (("--out", args.out), ("--md-out", args.md_out))
        if raw
    ]
    input_paths = [
        (flag, Path(raw).expanduser().resolve())
        for flag, raw in (
            ("--source", args.source),
            ("--resummarize", args.resummarize),
            ("--e4-json", args.e4_json),
            ("--e3b-json", args.e3b_json),
        )
        if raw
    ]
    for out_flag, out_resolved in output_paths:
        for in_flag, in_resolved in input_paths:
            if (out_flag, in_flag) == ("--out", "--resummarize"):
                continue  # refreshes a saved report in place; its runs are kept
            if out_resolved == in_resolved or (
                out_resolved.exists()
                and in_resolved.exists()
                and os.path.samefile(out_resolved, in_resolved)
            ):
                p.error(f"{out_flag} and {in_flag} must be different files")
                
    if args.resummarize:
        return _run_resummarize(p, args, argv)
    if not args.data_root:
        p.error("--data-root is required unless --resummarize is set")

    if args.seed < 0:
        p.error("--seed must be nonnegative")
    if args.seed >= 2**64:
        p.error("--seed requires an unsigned 64-bit integer")
    if args.candidate_epochs < 1:
        p.error("--candidate-epochs must be >= 1")
    if args.max_rounds != 1:
        p.error("paired comparison only supports --max-rounds 1 so both arms see the same pool")
    if args.recheck_top_n > 0 and args.recheck_epochs is None:
        args.recheck_epochs = max(args.candidate_epochs * 2, 1)
    if args.recheck_top_n == 0 and args.recheck_epochs is not None:
        p.error("--recheck-epochs requires --recheck-top-n > 0")
    if args.recheck_top_n == 0 and args.equal_budget_baseline:
        p.error("--equal-budget-baseline requires --recheck-top-n > 0")
    try:
        halving_rungs = _parse_rungs(args.halving_rungs, args.candidate_epochs)
    except ValueError as exc:
        p.error(str(exc))

    classes = [c.strip() for c in args.classes.split(",")]
    if not all(classes) or len(set(classes)) != len(classes):
        p.error("--classes must contain unique, nonempty class names")

    from dlens.agents._architecture_search import (
        ArchitectureGenerator,
        ArchitectureJudge,
        ArchitectureSearch,
        _params_m,
    )
    from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig
    from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend
    from dlens.tools._training import build_dataset_ref, require_distinct_dirs

    common_search_kwargs = dict(
        num_candidates=10 if args.n_candidates is None else args.n_candidates,
        top_k=args.top_k,
        rounds=args.max_rounds,
        candidate_epochs=args.candidate_epochs,
    )
    recovery_kwargs = dict(
        explore_k=args.explore_k,
        explore_seed=args.explore_seed,
        time_cap_s=args.time_cap_s,
        probe_cost=args.probe_cost,
        strategy="halving",
        halving_eta=args.halving_eta,
        halving_rungs=halving_rungs,
        recheck_top_n=args.recheck_top_n,
        recheck_epochs=args.recheck_epochs,
    )
    try:
        # Validate both baseline and recovery search configs before dataset access or model calls.
        ArchitectureSearch(
            train_backend=object(),
            infer_backend=object(),
            generator=object(),
            judge=object(),
            **common_search_kwargs,
        )
        ArchitectureSearch(
            train_backend=object(),
            infer_backend=object(),
            generator=object(),
            judge=object(),
            **common_search_kwargs,
            **recovery_kwargs,
        )
    except ValueError as exc:
        p.error(str(exc))

    root = os.path.expanduser(args.data_root)
    train_path = os.path.join(root, args.train_dir)
    val_path = os.path.join(root, args.val_dir)
    require_distinct_dirs(p, "--train-dir", train_path, "--val-dir", val_path)
    train_ref = build_dataset_ref(train_path, classes)
    val_ref = build_dataset_ref(val_path, classes)
    test_ref = None
    test_path = None
    if args.test_dir:
        test_path = os.path.join(root, args.test_dir)
        require_distinct_dirs(p, "--train-dir", train_path, "--test-dir", test_path)
        require_distinct_dirs(p, "--val-dir", val_path, "--test-dir", test_path)
        test_ref = build_dataset_ref(test_path, classes)

    source_label = args.source
    if args.source:
        try:
            source_label = (
                Path(args.source).expanduser().resolve().relative_to(_REPO_ROOT).as_posix()
            )
        except ValueError:
            source_label = args.source

    if args.source:
        mode = "replay-source"
        section = _load_search_section(args.source)
        specs, ranked = _specs_from_source(section, num_classes=len(classes))
        if args.n_candidates is None:
            args.n_candidates = len(specs)
        elif args.n_candidates != len(specs):
            p.error(
                f"--n-candidates ({args.n_candidates}) does not match source pool size ({len(specs)})"
            )
    else:
        mode = "live-llm-paired"

    try:
        pool_rows, pool_provenance = _load_pool_validity(
            args.e4_json,
            args.e3b_json,
            expected_source=source_label if args.source else None,
            expected_seed=args.seed,
            expected_train_dir=args.train_dir,
            expected_val_dir=args.val_dir,
            expected_n_train=train_ref.num_samples,
            expected_n_val=val_ref.num_samples,
            expected_epochs=args.recheck_epochs,
        )
    except ValueError as exc:
        p.error(str(exc))

    split_sha256: dict[str, str] = {
        args.train_dir: _dir_filelist_sha256(Path(train_path)),
        args.val_dir: _dir_filelist_sha256(Path(val_path)),
    }
    if test_path is not None:
        split_sha256[args.test_dir] = _dir_filelist_sha256(Path(test_path))

    task_description = (
        f"Classify {len(classes)}-class gravitational lensing images "
        f"({', '.join(classes)})."
    )

    if args.source:
        generator = _ReplayGenerator(specs)
        judge = _ReplayJudge(ranked, [c.name for c in specs])
    else:
        if args.n_candidates is None:
            args.n_candidates = 10
        live_gen = ArchitectureGenerator()
        live_judge = ArchitectureJudge()
        gen_out = asyncio.run(
            live_gen.arun(
                f"{task_description}\nPropose exactly {args.n_candidates} candidates."
            )
        )
        specs = _filter_live_candidates(gen_out.output.candidates, train_ref)
        if not specs:
            raise RuntimeError("architecture search produced no evaluable candidate")
        args.n_candidates = len(specs)
        listing = "\n".join(
            f"[{i}] name={c.name} family={c.family.value} depths={c.depths} "
            f"widths={c.widths} params={_params_m(c)}M"
            for i, c in enumerate(specs)
        )
        judge_out = asyncio.run(
            live_judge.arun(
                f"{task_description}\n\nCandidates:\n{listing}\n\nRank all candidate indices."
            )
        )
        ranked = list(judge_out.output.ranking)
        generator = _ReplayGenerator(specs)
        judge = _ReplayJudge(ranked, [c.name for c in specs])

    out_path = Path(args.out).expanduser()
    runs_dir = out_path.parent / f"{out_path.stem}_runs"

    def _score_checkpoint(infer_backend, weights_path: Optional[str]) -> dict[str, Any]:
        val_preds: Optional[list[int]] = None
        val_labels: Optional[list[int]] = None
        val_correct: Optional[list[int]] = None
        test_acc: Optional[float] = None
        test_preds: Optional[list[int]] = None
        test_labels: Optional[list[int]] = None
        test_correct: Optional[list[int]] = None
        ckpt_sha256: Optional[str] = None

        if weights_path:
            wp = Path(weights_path)
            if wp.is_file():
                ckpt_sha256 = _file_sha256(wp)
            val_ir = infer_backend.infer(weights_path, val_ref)
            val_preds = [int(x) for x in val_ir.predictions]
            if val_ir.true_labels is not None:
                val_labels = [int(x) for x in val_ir.true_labels]
                val_correct = [int(pv == yv) for pv, yv in zip(val_preds, val_labels)]
            if test_ref is not None:
                test_ir = infer_backend.infer(weights_path, test_ref)
                test_acc = float(test_ir.accuracy)
                test_preds = [int(x) for x in test_ir.predictions]
                if test_ir.true_labels is not None:
                    test_labels = [int(x) for x in test_ir.true_labels]
                    test_correct = [int(pt == yt) for pt, yt in zip(test_preds, test_labels)]

        return {
            "checkpoint_sha256": ckpt_sha256,
            "val_predictions": val_preds,
            "val_true_labels": val_labels,
            "val_correct": val_correct,
            "test_accuracy": test_acc,
            "test_predictions": test_preds,
            "test_true_labels": test_labels,
            "test_correct": test_correct,
        }

    def _run_arm(tag: str, **extra_kwargs) -> dict[str, Any]:
        raw_train_backend = TorchTrainBackend(
            output_root=str(runs_dir / f"m5_{tag}"),
            seed=args.seed,
        )
        train_backend = _RecordingTrainBackend(raw_train_backend)
        infer_backend = TorchInferBackend()
        search = ArchitectureSearch(
            train_backend=train_backend,
            infer_backend=infer_backend,
            generator=generator,
            judge=judge,
            num_candidates=args.n_candidates,
            top_k=args.top_k,
            rounds=args.max_rounds,
            candidate_epochs=args.candidate_epochs,
            **extra_kwargs,
        )
        t0 = time.monotonic()
        result = asyncio.run(
            search.search(
                task_description=task_description,
                train_ref=train_ref,
                val_ref=val_ref,
            )
        )
        wall_s = time.monotonic() - t0
        winner_epochs = result.winner_eval.epochs_completed or args.candidate_epochs
        weights_path = train_backend.weights_by_key.get(
            (result.winner.name, winner_epochs)
        ) or train_backend.last_weights_by_name.get(result.winner.name)

        scored = _score_checkpoint(infer_backend, weights_path)
        return {
            "dump": result.model_dump(exclude_none=True),
            "wall_s": wall_s,
            **scored,
        }

    base_arm = _run_arm("baseline")
    rec_arm = _run_arm("recovery", **recovery_kwargs)

    eq_base_val: Optional[float] = None
    eq_scored: dict[str, Any] = {}
    if args.equal_budget_baseline and args.recheck_epochs is not None:
        eq_train = TorchTrainBackend(
            output_root=str(runs_dir / "m5_eq_baseline"),
            seed=args.seed,
        )
        eq_infer = TorchInferBackend()
        base_spec = ArchitectureSpec.model_validate(base_arm["dump"]["winner"])
        eq_cfg = TrainingConfig(
            loss="cross_entropy",
            epochs=args.recheck_epochs,
            batch_size=32,
        )
        eq_tr = eq_train.train(train_ref, base_spec, eq_cfg)
        eq_val_ir = eq_infer.infer(eq_tr.weights_path, val_ref)
        eq_base_val = float(eq_val_ir.accuracy)
        eq_scored = _score_checkpoint(eq_infer, eq_tr.weights_path)

    replacements = _build_cli_replacements(
        [
            ("--source", source_label, source_label or "<source.json>"),
            ("--out", args.out, "<out.json>"),
            ("--md-out", args.md_out, "<out.md>"),
            ("--e4-json", args.e4_json, "<e4_12.json>"),
            ("--e3b-json", args.e3b_json, "<e3b_12.json>"),
        ]
    )

    cli_args = argv if argv is not None else sys.argv[1:]
    command_str = _sanitize_cli_args(cli_args, replacements)

    winner_details: dict[str, Any] = {
        "baseline_val_predictions": base_arm["val_predictions"],
        "recovery_val_predictions": rec_arm["val_predictions"],
        "equal_budget_baseline_val_predictions": eq_scored.get("val_predictions"),
        "val_true_labels": base_arm["val_true_labels"],
        "baseline_test_predictions": base_arm["test_predictions"],
        "recovery_test_predictions": rec_arm["test_predictions"],
        "equal_budget_baseline_test_predictions": eq_scored.get("test_predictions"),
        "test_true_labels": base_arm["test_true_labels"],
        "checkpoint_sha256": {
            "baseline": base_arm["checkpoint_sha256"],
            "recovery": rec_arm["checkpoint_sha256"],
            "equal_budget_baseline": eq_scored.get("checkpoint_sha256"),
        },
    }

    provenance: dict[str, Any] = {
        "dataset_generator": args.dataset_generator,
        "split_sha256": split_sha256,
        "command": command_str,
    }
    if args.prior_replicate_note is not None:
        provenance["prior_replicate_note"] = args.prior_replicate_note

    payload: dict[str, Any] = {
        "mode": mode,
        "source": source_label,
        "environment": _collect_environment(),
        "provenance": provenance,
        "config": {
            "train_dir": args.train_dir,
            "val_dir": args.val_dir,
            "test_dir": args.test_dir,
            "n_train": train_ref.num_samples,
            "n_val": val_ref.num_samples,
            "n_test": test_ref.num_samples if test_ref else None,
            "seed": args.seed,
            "n_candidates": args.n_candidates,
            "top_k": args.top_k,
            "max_rounds": args.max_rounds,
            "candidate_epochs": args.candidate_epochs,
            "explore_k": args.explore_k,
            "explore_seed": args.explore_seed,
            "time_cap_s": args.time_cap_s,
            "probe_cost": args.probe_cost,
            "halving_eta": args.halving_eta,
            "halving_rungs": halving_rungs,
            "recheck_top_n": args.recheck_top_n,
            "recheck_epochs": args.recheck_epochs,
            "equal_budget_baseline": args.equal_budget_baseline,
        },
        "baseline": base_arm["dump"],
        "recovery": rec_arm["dump"],
        "pool_12ep": pool_rows or None,
        "pool_provenance": pool_provenance or None,
        "winner_eval_details": winner_details,
        "comparison": summarize_comparison(
            base_arm["dump"],
            rec_arm["dump"],
            baseline_wall_s=base_arm["wall_s"],
            recovery_wall_s=rec_arm["wall_s"],
            baseline_val_correct=base_arm["val_correct"],
            recovery_val_correct=rec_arm["val_correct"],
            baseline_test_accuracy=base_arm["test_accuracy"],
            recovery_test_accuracy=rec_arm["test_accuracy"],
            baseline_test_correct=base_arm["test_correct"],
            recovery_test_correct=rec_arm["test_correct"],
            equal_budget_baseline_val=eq_base_val,
            equal_budget_baseline_val_correct=eq_scored.get("val_correct"),
            equal_budget_baseline_test=eq_scored.get("test_accuracy"),
            equal_budget_baseline_test_correct=eq_scored.get("test_correct"),
            pool_rows=pool_rows or None,
            probe_count=len(specs) if args.probe_cost else 0,
            probe_default_epochs=args.candidate_epochs,
        ),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.md_out:
        md_path = Path(args.md_out).expanduser()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_markdown_report(payload), encoding="utf-8")

    print(json.dumps(payload["comparison"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
