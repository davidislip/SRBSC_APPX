"""Ablation of CMV-RBSC on the chapter's SRBSC-FIX instances: what each ingredient contributes.

For a subset of the instances of the pilot (the first ``--reps`` of every cell) the script
runs one configuration per row of ``CONFIGS`` and records the first-stage cost of the cover
that is cheapest in the reduced instance, the running time and the number of LPs solved.
The configurations vary one ingredient at a time around the reference
``eta = 0.25, budget = 0, selection by LP value`` (three further rows combine two changes):

* the spacing ``1 + eta`` of the guesses of the optimum;
* the exclusion budget (in units of the guess), including the value of the analysis;
* the rule that picks the bundle of a round (``lp``: the paper's; ``ratio``: best rounded ratio
  among the bundles solved in the round), and the option of taking single sets greedily;
* pruning inside a round.

Run from the ``cmv_study`` folder::

    python experiments/run_ablation.py --family thesis --reps 4 --out results/ablation_thesis.csv
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORRECTED = ROOT.parent / "corrected"
sys.path[:0] = [str(ROOT), str(CORRECTED), str(CORRECTED / "experiments"), str(HERE)]

import run_experiments as chapter  # noqa: E402
from run_pilot import CHAPTER_RESULTS, make_instance  # noqa: E402

from cmv_rbsc import cmv_rbsc  # noqa: E402

REFERENCE = dict(eta=0.25, budgets=(0.0,), select="lp", greedy_candidates=False, prune_steps=True)
CONFIGS: dict[str, dict] = {"reference": {}}
for eta in (1.0, 0.5, 0.1):
    CONFIGS[f"eta={eta}"] = dict(eta=eta)
for budget in (0.25, 1.0, 4.0, "theory"):
    CONFIGS[f"budget={budget}"] = dict(budgets=(budget,))
CONFIGS["select=ratio"] = dict(select="ratio")
CONFIGS["greedy-candidates"] = dict(greedy_candidates=True)
CONFIGS["select=ratio,eta=1"] = dict(select="ratio", eta=1.0)
CONFIGS["no-step-pruning"] = dict(prune_steps=False)
CONFIGS["all-budgets"] = dict(budgets=(0.0, 0.25, 1.0, "theory"))
CONFIGS["all-budgets,select=ratio"] = dict(budgets=(0.0, 0.25, 1.0, "theory"), select="ratio")


def run_one(task: dict) -> list[dict]:
    fix = make_instance(task["family"], task["n"], task["scenarios"], task["rep"])
    rbsc = fix.to_rbsc()
    rows = []
    for name, change in CONFIGS.items():
        options = {**REFERENCE, **change}
        t0 = time.perf_counter()
        res = cmv_rbsc(rbsc, **options)
        seconds = time.perf_counter() - t0
        cost = fix.cost(fix.first_stage_of(res.selection))
        rows.append(dict(
            family=task["family"], n=task["n"], scenarios=task["scenarios"], rep=task["rep"], config=name,
            cost=cost, opt=task["opt"], gap=100 * (cost / task["opt"] - 1), cover_cost=res.cost,
            seconds=seconds, lps=res.lps_solved, runs=len(res.runs),
            greedy_cost=task["greedy_cost"], lp_cost=task["lp_cost"], threshold_cost=task["threshold_cost"],
        ))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=sorted(CHAPTER_RESULTS), default="thesis")
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--sets", type=int, nargs="+", default=chapter.SET_SIZES)
    parser.add_argument("--scenarios", type=int, nargs="+", default=chapter.SCENARIO_SIZES)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(CORRECTED / "results" / CHAPTER_RESULTS[args.family], float_precision="round_trip")
    frame = frame[(frame["rep"] < args.reps) & frame["n"].isin(args.sets) & frame["scenarios"].isin(args.scenarios)]
    tasks = frame.to_dict("records")
    t0 = time.perf_counter()
    rows: list[dict] = []
    with mp.Pool(args.workers) as pool:
        for i, part in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1), 1):
            rows.extend(part)
            if i % 20 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} instances, {time.perf_counter() - t0:.0f} s", flush=True)
    out = pd.DataFrame(rows).sort_values(["n", "scenarios", "rep", "config"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    summary = out.groupby("config").agg(mean_gap=("gap", "mean"), median_gap=("gap", "median"),
                                        max_gap=("gap", "max"), optimal=("gap", lambda g: 100 * (g <= 1e-6).mean()),
                                        seconds=("seconds", "mean"), lps=("lps", "mean"))
    print(summary.round(2).to_string())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
