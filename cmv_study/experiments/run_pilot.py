"""Pilot comparison of CMV-RBSC with the algorithms of the chapter on SRBSC-FIX instances.

The instances are those of the corrected chapter (same generator, same seeds), so the exact
optimum and the costs of LP-RBSC, GREEDY-RBSC and the threshold rule are read from the
chapter's result files and only CMV-RBSC is run here.  For every instance the script records
three configurations of CMV-RBSC:

``cmv0``     no exclusion step (budget 0), guesses spaced by a factor 2 (a coarse grid:
             one cover per guess, 4 to 8 covers on these instances);
``cmvth``    the exclusion budget of the analysis (``theory_budget``), guesses spaced by 2;
``cmvgrid``  the best cover over budgets {0, 1/4, 1, theory} and guesses spaced by 1.25.

All costs are costs of the first-stage decision (the objective of SRBSC-FIX), as in the
chapter.  CMV-RBSC produces one cover per guess and budget; ``<config>_cost`` is the
first-stage cost of the cover that is cheapest in the reduced instance (the protocol of
the chapter for GREEDY-RBSC, which also keeps the cheapest of several covers), and
``<config>_fs_cost`` is the smallest first-stage cost over these covers.  For comparison
``greedy_fs_cost`` is the smallest first-stage cost over the covers GREEDY-RBSC builds for
its thresholds, and ``greedy_n_covers`` their number.  The running times of CMV-RBSC are
measured in a pool of ``--workers`` processes (recorded in the column ``workers``), like
those of LP-RBSC and GREEDY-RBSC in the chapter's runs.  Run from the ``cmv_study`` folder::

    python experiments/run_pilot.py --family thesis --reps 10 --out results/pilot_thesis.csv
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
sys.path[:0] = [str(ROOT), str(CORRECTED), str(CORRECTED / "experiments")]

import run_experiments as chapter  # noqa: E402  (the chapter's experiment script: generator and seeds)
from srbsc.generators import estimate_thesis_penalty  # noqa: E402

from srbsc.greedy_rbsc import degree_cap, low_deg  # noqa: E402

from cmv_rbsc import cmv_rbsc  # noqa: E402

BASE_SEED = 20250407
OPTIONS = {"n_elem": 10, "p_max": 0.1, "penalty_multiplier": 2.0}
CHAPTER_RESULTS = {"thesis": "thesis_family.csv", "algorithm7": "algorithm7_family.csv"}
CONFIGS = {
    "cmv0": dict(eta=1.0, budgets=(0.0,)),
    "cmvth": dict(eta=1.0, budgets=("theory",)),
    "cmvgrid": dict(eta=0.25, budgets=(0.0, 0.25, 1.0, "theory")),
}
TOL = 1e-7


def make_instance(family: str, n: int, scenarios: int, rep: int):
    penalty = None
    if family == "thesis":
        seed = int(chapter.cell_seed(BASE_SEED, family, n, scenarios, 0).generate_state(1)[0])
        penalty = estimate_thesis_penalty(
            n, scenarios, replications=30, multiplier=OPTIONS["penalty_multiplier"], seed=seed,
            n_elem=OPTIONS["n_elem"], p_max=OPTIONS["p_max"],
        )
    return chapter.generate(family, n, scenarios, rep, BASE_SEED, penalty, OPTIONS)


def run_one(task: dict) -> dict:
    fix = make_instance(task["family"], task["n"], task["scenarios"], task["rep"])
    rbsc = fix.to_rbsc()
    if fix.n_sets != task["n_sets"] or fix.n_blue_pairs != task["blue_pairs"]:
        raise AssertionError(f"instance {task} does not match the chapter's record")
    opt = task["opt"]
    rec = {k: task[k] for k in ("family", "n", "scenarios", "rep", "n_sets", "blue_pairs", "red_pairs", "opt",
                               "lp_cost", "greedy_cost", "threshold_cost", "time_lp", "time_greedy")}
    rec["rbsc_sets"], rec["rbsc_reds"] = rbsc.n_sets, rbsc.n_reds
    cap = degree_cap(rbsc)
    greedy_covers = [low_deg(rbsc, float(x), cap) for x in sorted(set(float(w) for w in rbsc.weight_levels))]
    rec["greedy_fs_cost"] = min(fix.cost(fix.first_stage_of(c)) for c in greedy_covers if c is not None)
    rec["greedy_n_covers"] = sum(c is not None for c in greedy_covers)
    for name, options in CONFIGS.items():
        t0 = time.perf_counter()
        res = cmv_rbsc(rbsc, **options)
        rec[f"time_{name}"] = time.perf_counter() - t0
        assert rbsc.is_cover(res.selection)
        first = fix.first_stage_of(res.selection)
        cost = fix.cost(first)
        assert opt - TOL <= cost <= res.cost + TOL, (name, opt, cost, res.cost)
        best = res.best_run  # the run whose cover is returned; the columns below describe it
        rec[f"{name}_cost"] = cost
        rec[f"{name}_fs_cost"] = min(fix.cost(fix.first_stage_of(r.selection)) for r in res.runs)
        rec[f"{name}_cover_cost"] = res.cost
        rec[f"{name}_pruned_cost"] = fix.cost(fix.first_stage_of(rbsc.prune(res.selection)))
        rec[f"{name}_n_sets"] = len(first)
        rec[f"{name}_runs"] = len(res.runs)
        rec[f"{name}_lps"] = res.lps_solved
        rec[f"{name}_theta_over_opt"] = res.best_theta / opt if opt > 0 else float("nan")
        rec[f"{name}_budget"] = res.best_budget
        rec[f"{name}_rounds"] = len(best.steps)
        rec[f"{name}_multi_set_rounds"] = sum(1 for s in best.steps if len(s.sets) >= 2)
        rec[f"{name}_light_sets"] = len(best.light_sets)
        rec[f"{name}_excluded_over_opt"] = best.excluded_weight / opt if opt > 0 else float("nan")
        # best first-stage cost for each budget (over the guesses): the effect of the exclusion step
        by_budget: dict[float, float] = {}
        for run in res.runs:
            c = fix.cost(fix.first_stage_of(run.selection))
            by_budget[run.budget] = min(by_budget.get(run.budget, float("inf")), c)
        if name == "cmvgrid":
            fixed = {0.0: "b0", 0.25: "b025", 1.0: "b1"}
            theory_best = float("inf")
            for budget, c in by_budget.items():
                if budget in fixed:
                    rec[f"cmvgrid_{fixed[budget]}_cost"] = c
                else:
                    theory_best = min(theory_best, c)
            rec["cmvgrid_bth_cost"] = theory_best
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=sorted(CHAPTER_RESULTS), default="thesis")
    parser.add_argument("--reps", type=int, default=10, help="instances per cell, the first ones of the chapter")
    parser.add_argument("--sets", type=int, nargs="+", default=chapter.SET_SIZES)
    parser.add_argument("--scenarios", type=int, nargs="+", default=chapter.SCENARIO_SIZES)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="worker processes (default: one fewer than the cores, as in the chapter's runs)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(CORRECTED / "results" / CHAPTER_RESULTS[args.family], float_precision="round_trip")
    frame = frame[(frame["rep"] < args.reps) & frame["n"].isin(args.sets) & frame["scenarios"].isin(args.scenarios)]
    tasks = frame.to_dict("records")
    t0 = time.perf_counter()
    with mp.Pool(args.workers) as pool:
        records = []
        for i, rec in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1), 1):
            records.append(rec)
            if i % 20 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} instances, {time.perf_counter() - t0:.0f} s", flush=True)
    out = pd.DataFrame(records).sort_values(["n", "scenarios", "rep"]).reset_index(drop=True)
    out["workers"] = args.workers
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(out)} instances, {args.workers} worker processes)")


if __name__ == "__main__":
    main()
