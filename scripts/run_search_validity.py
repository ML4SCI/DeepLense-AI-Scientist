"""E3b / E4 — is the search's ranking machinery actually valid?

Two questions the recorded runs cannot answer, because both are about
architectures or epoch budgets the search never evaluated.

E3b (judge filter validity). The judge ranks N candidates and only its top-k are
ever trained, so E3's correlation is restricted to the set the judge already
liked. This trains the candidates the judge REJECTED under the SAME short
protocol as the shortlist, and asks: would any rejected architecture have beaten
the judge's top-k?

E4 (low-fidelity ranking bias). The shortlist is ranked on a short training run.
This retrains those same candidates to the full tuning budget and asks whether
the short-run winner is the full-run winner.

Only round 1 is used: its judge ranking (mapped onto the candidates it actually
judged by dlens.tools._rank_validity.judge_ranks) and its shortlist, read from the
round record when the source has one. Candidates dropped before judging and
candidates from later rounds are left out and listed under "left_out", and so are
shortlisted candidates that failed in training and candidates trained only by
exploration: neither is retrained or compared. A candidate the judge left out of
its ranking is still trained, labelled "unranked", with judge_rank null.

A shortlisted candidate that the time cap stopped is left out too, because its score
comes from fewer epochs than the others. After a search with successive halving the
recorded scores are those of the first rung, the only budget all the picks share, so
E3b then needs --epochs equal to the first rung.

Protocol is copied from ArchitectureSearch._evaluate so the numbers are
comparable to the recorded ones: TrainingConfig(cross_entropy, batch_size=32),
epochs from --epochs, torch backend, seed 0, val accuracy from a fresh inference
pass. Nothing is mocked.

    .venv/bin/python scripts/run_search_validity.py --mode e3b \\
        --source docs/paper_run.json --data-root ~/GSoC/deeplense_data/model1 \\
        --train-dir train_small --val-dir val --epochs 10 \\
        --out /tmp/e3b_paper_run.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLISHED_ARTIFACTS = (
    _REPO_ROOT / "docs" / "agent_reliability" / "e3b_paper_run.json",
    _REPO_ROOT / "docs" / "agent_reliability" / "e4_paper_run.json",
    _REPO_ROOT / "docs" / "agent_reliability" / "e4_expB_pilot.json",
)


def _ref(root: str, classes: list[str]):
    """Same flat {class}_{index}.npy layout the recorded runs used."""
    from dlens.tools._training import build_dataset_ref
    return build_dataset_ref(root, classes)


def _rank_label(rank: int | None) -> str:
    return "unranked" if rank is None else f"judge#{rank:<2}"


def load_search(path: str) -> dict:
    with open(os.path.expanduser(path), encoding="utf-8") as fh:
        d = json.load(fh)
    return d["search"] if "search" in d else d


def main() -> int:
    from dlens.tools._console import escape_unencodable_stdout

    escape_unencodable_stdout()
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["e3b", "e4"], required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--train-dir", default="train_small")
    p.add_argument("--val-dir", default="val")
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--classes", default="no_sub,cdm,axion")
    p.add_argument("--out", type=os.path.expanduser, required=True)
    args = p.parse_args()

    if os.path.isdir(args.out):
        p.error(
            f"argument --out: {args.out} is a directory; "
            f"pass a file path such as {os.path.join(args.out, 'results.json')}"
        )

    out_resolved = Path(args.out).expanduser().resolve()
    for published in PUBLISHED_ARTIFACTS:
        published_resolved = published.resolve()
        if out_resolved == published_resolved or (
            out_resolved.exists()
            and published_resolved.exists()
            and out_resolved.samefile(published_resolved)
        ):
            p.error(
                f"argument --out: refusing to overwrite the published artifact "
                f"{published}; pass a separate output path"
            )
    source_resolved = Path(args.source).expanduser().resolve()
    if out_resolved == source_resolved or (
        out_resolved.exists()
        and source_resolved.exists()
        and out_resolved.samefile(source_resolved)
    ):
        p.error("--out and --source must be different files")
    if not 1 <= args.epochs <= 1000:
        p.error(f"argument --epochs: must be between 1 and 1000 (got {args.epochs})")
    if args.seed < 0:
        p.error(f"argument --seed: must be nonnegative (got {args.seed})")
    if args.seed >= 2**64:
        p.error("--seed requires an unsigned 64-bit integer")
    classes = [c.strip() for c in args.classes.split(",")]
    if not all(classes) or len(set(classes)) != len(classes):
        p.error("--classes must contain unique, nonempty class names")

    from dlens.agents._architecture_search import _params_m
    from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig
    from dlens.tools._analysis import compute_analysis
    from dlens.tools._rank_validity import judge_ranks, kendall_tau_b
    from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend
    from dlens.tools._training import require_distinct_dirs

    sec = load_search(args.source)
    proposed = sec.get("proposed") or sec.get("candidates")
    ranking = sec["judge_ranking"]
    rounds = sec.get("rounds") or sec.get("shortlist_rounds")
    finished = {e["name"]: e for e in rounds[0]}
    ranks = judge_ranks(sec)
    records = sec.get("round_records")
    round1 = {c["name"]: c for c in (records[0]["proposed"] if records else proposed)}
    # The judge's picks come from the round record: round 1's results also hold the
    # explored candidates and lack the picks that failed in training.
    picked = records[0]["shortlist"] if records else list(finished)
    explored = (records[0].get("explored") or []) if records else []
    # After successive halving, round 1's results hold each candidate's last rung, so they
    # mix epoch budgets. Every pick was trained for the first rung.
    if records and records[0].get("rung_evals"):
        finished = {e["name"]: e for e in records[0]["rung_evals"][0]}
    # Read from the same entry as the score: a pick stopped only in a later rung stays in.
    timed_out = [n for n in picked if n in finished and finished[n].get("timed_out")]
    shortlist = {n: finished[n] for n in picked if n in finished and n not in timed_out}
    left_out = {
        "dropped_before_judging": [n for n in round1 if n not in ranks],
        "later_rounds": [c["name"] for c in proposed if c["name"] not in round1],
    }
    # Listed only when present, so a run without them reports as before.
    for why, names in (("shortlisted_but_failed", [n for n in picked if n not in finished]),
                       ("shortlisted_but_timed_out", timed_out),
                       ("explored", list(explored))):
        if names:
            left_out[why] = names
    if not shortlist:
        p.error("no shortlisted candidate finished round 1 "
                f"(failed or timed out: {', '.join(picked)}), "
                "so there is nothing to compare against")

    if args.mode == "e3b":
        pick = [round1[n] for n in ranks if n not in picked and n not in explored]
        label = "REJECTED by the judge (never trained in the recorded run)"
    else:
        pick = [round1[n] for n in ranks if n in shortlist]
        label = "the recorded shortlist, retrained to full budget"

    root = os.path.expanduser(args.data_root)
    train_path = os.path.join(root, args.train_dir)
    val_path = os.path.join(root, args.val_dir)
    require_distinct_dirs(p, "--train-dir", train_path, "--val-dir", val_path)
    train_ref = _ref(train_path, classes)
    val_ref = _ref(val_path, classes)

    print(f"=== {args.mode.upper()} — {label} ===")
    print(f"  source {args.source}")
    print(f"  train {train_ref.num_samples} from {args.train_dir} | "
          f"val {val_ref.num_samples} from {args.val_dir} | epochs {args.epochs} | seed {args.seed}")
    for c in pick:
        print(f"    {_rank_label(ranks[c['name']])} {c['name']}")
    for why, left in left_out.items():
        if left:
            print(f"  left out ({why.replace('_', ' ')}): {left}")

    train_backend = TorchTrainBackend(output_root=os.path.join(root, "e_runs"), seed=args.seed)
    infer_backend = TorchInferBackend()
    cfg = TrainingConfig(loss="cross_entropy", epochs=args.epochs, batch_size=32)

    out = {"mode": args.mode, "source": args.source, "epochs": args.epochs, "seed": args.seed,
           "train_dir": args.train_dir, "val_dir": args.val_dir,
           "n_train": train_ref.num_samples, "n_val": val_ref.num_samples,
           "judge_ranking": ranking, "shortlist_recorded": list(shortlist.values()), "results": []}
    if any(left_out.values()):
        out["left_out"] = left_out
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    for c in pick:
        spec = ArchitectureSpec.model_validate({
            "name": c["name"], "family": c["family"], "input_shape": list(train_ref.image_shape),
            "channels": 1, "num_classes": len(classes), "depths": c["depths"], "widths": c["widths"],
            "physics_informed": False, "rationale": "",
        })
        rank = ranks[spec.name]
        t0 = time.monotonic()
        tr = train_backend.train(train_ref, spec, cfg)
        ir = infer_backend.infer(tr.weights_path, val_ref)
        val_acc = ir.accuracy
        if val_acc is None:
            raise ValueError(f"Missing validation accuracy for {spec.name}.")
        ar = compute_analysis(ir, val_ref.class_names)
        dt = round(time.monotonic() - t0, 1)
        train_acc = float(tr.metrics.get("train_accuracy", float("nan")))
        row = {"name": spec.name, "judge_rank": rank, "params_m": _params_m(spec),
               "train_accuracy": train_acc, "val_accuracy": val_acc,
               "gap": round(train_acc - val_acc, 4), "macro_auc": ar.macro_auc,
               "train_seconds": dt,
               "recorded_short_val": (shortlist.get(spec.name) or {}).get("val_accuracy")}
        out["results"].append(row)
        auc_str = f"{ar.macro_auc:.4f}" if ar.macro_auc is not None else "n/a"
        print(f"    {spec.name:<24} {_rank_label(rank)} val={val_acc:.4f} "
              f"gap={row['gap']:+.4f} auc={auc_str} ({dt}s)", flush=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)

    print("\n=== comparison ===")
    if args.mode == "e3b":
        best_short = max(shortlist.values(), key=lambda e: e["val_accuracy"])
        print(f"  best SHORTLISTED (recorded): {best_short['name']} val "
              f"{best_short['val_accuracy']:.4f}")
        beat = [r for r in out["results"] if r["val_accuracy"] > best_short["val_accuracy"]]
        allshort = sorted(shortlist.values(), key=lambda e: -e["val_accuracy"])
        worst_short = allshort[-1]
        beat_any = [r for r in out["results"] if r["val_accuracy"] > worst_short["val_accuracy"]]
        out["comparison"] = {
            "best_shortlisted": {"name": best_short["name"],
                                 "val_accuracy": best_short["val_accuracy"]},
            "rejected_beating_best_shortlisted": [r["name"] for r in beat],
            "rejected_beating_worst_shortlisted": [r["name"] for r in beat_any],
            "n_rejected_trained": len(out["results"]),
        }
        print(f"  rejected candidates beating the BEST shortlisted: "
              f"{[r['name'] for r in beat] or 'none'}")
        print(f"  rejected candidates beating the WORST shortlisted "
              f"({worst_short['name']} {worst_short['val_accuracy']:.4f}): "
              f"{[r['name'] for r in beat_any] or 'none'}")
    else:
        short_acc = {n: e["val_accuracy"] for n, e in shortlist.items()}
        full_acc = {r["name"]: r["val_accuracy"] for r in out["results"]}
        short_rank = [e["name"] for e in sorted(shortlist.values(), key=lambda e: -e["val_accuracy"])]
        full_rank = [r["name"] for r in sorted(out["results"], key=lambda r: -r["val_accuracy"])]
        # Tau-b on the paired accuracies, not on the two name orderings: sorting breaks a
        # tie by list order, so the orderings no longer show it (#372).
        tau = kendall_tau_b([short_acc[n] for n in short_rank], [full_acc[n] for n in short_rank])
        out["comparison"] = {
            "short_epoch_ranking": short_rank, "full_epoch_ranking": full_rank,
            "kendall_tau": None if math.isnan(tau) else round(tau, 4),
            "short_winner": short_rank[0], "full_winner": full_rank[0],
            "winner_preserved": short_rank[0] == full_rank[0],
        }
        # A tied top score has no single winner, so whether the winner is preserved is
        # undetermined. The key is added only on a tie, so untied output is unchanged.
        tie_at_top = {}
        for budget, rank, acc in (("short", short_rank, short_acc), ("full", full_rank, full_acc)):
            tied = [n for n in rank if acc[n] == acc[rank[0]]]
            if len(tied) > 1:
                tie_at_top[budget] = tied
        if tie_at_top:
            out["comparison"]["winner_preserved"] = None
            out["comparison"]["tie_at_top"] = tie_at_top
        kendall = out["comparison"]["kendall_tau"]
        print(f"  short-budget ranking: {short_rank}")
        print(f"  full-budget  ranking: {full_rank}")
        print(f"  Kendall tau = {'n/a' if kendall is None else f'{kendall:+.4f}'}")
        if tie_at_top:
            print(f"  tie at the top: {tie_at_top}")
        print(f"  short winner == full winner? {out['comparison']['winner_preserved']}")

    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nartifacts -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
