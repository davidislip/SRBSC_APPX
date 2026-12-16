"""S9: Algorithm 1 as an anytime method.  Cost against time for the grid configuration.

Every guess and budget of the grid yields a cover, so the best cover found so far can be
returned at any time.  For the pilot's instances with at least ten first-stage sets (the
first ten of every such cell of Families T and A) the file has one row per run of the grid
configuration (guesses ``lb 1.25^i``, budgets 0, 1/4, 1 and that of Theorem 3.5), in the order
in which ``cmv_rbsc`` makes them (guesses increasing, the four budgets for every guess): the
guess, the budget, the time of the run, the cost of its cover in the reduced instance and the
objective value of its first-stage sets.  ``make_followup_report.py`` derives from it the cost
reached after a share of the time, for this order and for others.

The portfolio part of S9 needs no run: it is computed from the files of S3.

Run from the ``cmv_study`` folder::

    python experiments/run_s9_anytime.py --out results/s9_anytime.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from followup_common import (CMV_CONFIGS, DEFAULT_WORKERS, GRID_BUDGET_LABELS, ROOT, chapter_tasks, recorded_instance,
                             run_tasks)

from cmv_rbsc import cmv_rbsc


def run_one(task: dict) -> list[dict]:
    fix = recorded_instance(task)
    rbsc = fix.to_rbsc()
    res = cmv_rbsc(rbsc, **CMV_CONFIGS["cmvgrid"])
    base = {k: task[k] for k in ("family", "n", "scenarios", "rep", "opt", "lp_cost", "greedy_cost", "threshold_cost")}
    base.update(total_seconds=res.seconds)
    return [
        dict(base, run=i, theta=run.theta, budget=GRID_BUDGET_LABELS.get(run.budget, "bth"), seconds=run.seconds,
             cover_cost=run.cost, fs_cost=fix.cost(fix.first_stage_of(run.selection)), lps=run.lps_solved)
        for i, run in enumerate(res.runs)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--sets", type=int, nargs="+", default=[10, 15, 20])
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "s9_anytime.csv")
    args = parser.parse_args()
    tasks = chapter_tasks(["thesis", "algorithm7"], args.reps, sets=args.sets)
    frame = run_tasks(tasks, run_one, args.out, workers=args.workers, every=40)
    print(frame.groupby(["family", "n"]).agg(runs=("run", "count"), seconds=("seconds", "sum")).round(1))


if __name__ == "__main__":
    main()
