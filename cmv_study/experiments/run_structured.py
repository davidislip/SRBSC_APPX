"""Structured and adversarial instances: where the four algorithms differ.

Three small studies, each written to ``results/`` as a CSV file in long format
(one row per instance and algorithm):

``families``     the SRBSC-FIX family that is tight for GREEDY-RBSC (and its variant with
                 halved penalties) and the instance that is tight for the threshold rule;
``planted``      unweighted RBSC instances built from planted Min k-Union instances in the
                 manner of the reduction of Section 5 of the paper (the source of its
                 hardness result); for the grid configuration of CMV-RBSC the best cost of
                 every exclusion budget is recorded as well (rows ``cmvgrid_b...``);
``search``       many random tiny instances of SRBSC-FIX, RRBSC and general 2S-SRBSC with
                 exact optima: the worst and the mean cost ratio of every algorithm.

Run from the ``cmv_study`` folder::

    python experiments/run_structured.py --study families planted search

In all three studies every algorithm returns the cover that is cheapest in the reduced
instance among the covers it builds, and is charged the objective value of the decision that
cover encodes, as in the pilot.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORRECTED = ROOT.parent / "corrected"
sys.path[:0] = [str(ROOT), str(CORRECTED), str(CORRECTED / "tests")]

from helpers import make_robust_feasible, random_fix, random_two_stage  # noqa: E402  (chapter's test helpers)
from srbsc import (  # noqa: E402
    brute_force_two_stage,
    greedy_rbsc,
    lp_rbsc,
    milp_rbsc,
    solve_srbsc_fix_enumeration,
    threshold_rule_rbsc,
    threshold_rule_srbsc_fix,
    threshold_rule_two_stage,
)

from cmv_rbsc import cmv_rbsc  # noqa: E402
from families import greedy_tight_family, planted_min_union, threshold_tight_instance  # noqa: E402

CMV_CONFIGS = {
    "cmv0": dict(eta=1.0, budgets=(0.0,)),
    "cmvgrid": dict(eta=0.25, budgets=(0.0, 0.25, 1.0, "theory")),
}


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def fix_algorithms(fix) -> dict[str, tuple[float, float]]:
    """First-stage cost and running time of every algorithm on one SRBSC-FIX / RRBSC instance."""
    rbsc = fix.to_rbsc()
    first_stage_cost = lambda cover: fix.cost(fix.first_stage_of(cover))  # noqa: E731
    out: dict[str, tuple[float, float]] = {}
    g, t = timed(lambda: greedy_rbsc(rbsc))
    out["greedy"] = (first_stage_cost(g.selection), t)
    lp, t = timed(lambda: lp_rbsc(rbsc))
    out["lp"] = (first_stage_cost(lp.selection), t)
    th, t = timed(lambda: threshold_rule_srbsc_fix(fix))
    out["threshold"] = (th.cost, t)
    for name, options in CMV_CONFIGS.items():
        res, t = timed(lambda: cmv_rbsc(rbsc, **options))
        out[name] = (first_stage_cost(res.selection), t)
    return out


def study_families() -> pd.DataFrame:
    rows = []
    for scale in (1.0, 2.0):
        for n in (1, 2, 3, 5, 8):
            for big_n in (50, 400):
                fix, _ = greedy_tight_family(n, big_n, scale=scale)
                opt, _ = solve_srbsc_fix_enumeration(fix)
                for name, (cost, seconds) in fix_algorithms(fix).items():
                    rows.append(dict(family="greedy-tight", scale=scale, n=n, N=big_n, algorithm=name,
                                     cost=cost, opt=opt, ratio=cost / opt, seconds=seconds))
    for n in (5, 20, 40):
        fix = threshold_tight_instance(n)
        opt = 1.0
        for name, (cost, seconds) in fix_algorithms(fix).items():
            rows.append(dict(family="threshold-tight", scale=math.nan, n=n, N=1, algorithm=name,
                             cost=cost, opt=opt, ratio=cost / opt, seconds=seconds))
    return pd.DataFrame(rows)


def study_planted(seeds: int, time_limit: float) -> pd.DataFrame:
    rows = []
    sizes = [(40, 0.08, 10, 40), (60, 0.06, 14, 80), (80, 0.05, 16, 120)]
    for n_vertices, edge_prob, planted, n_blues in sizes:
        for seed in range(seeds):
            rng = random.Random(1000 * n_vertices + seed)
            inst, cover = planted_min_union(rng, n_vertices, edge_prob, planted, n_blues)
            (opt, _, info), t_opt = timed(lambda: milp_rbsc(inst, time_limit=time_limit))
            base = dict(vertices=n_vertices, edge_prob=edge_prob, planted=planted, blues=n_blues, seed=seed,
                        sets=inst.n_sets, opt=opt, opt_proved=bool(info.get("status") == 0),
                        planted_cost=inst.cost(cover), seconds_milp=t_opt)
            runs = {
                "greedy": lambda: greedy_rbsc(inst).cost,
                "lp": lambda: lp_rbsc(inst).cost,
                "threshold": lambda: threshold_rule_rbsc(inst).cost,
            }
            for name, fn in runs.items():
                cost, seconds = timed(fn)
                rows.append(dict(base, algorithm=name, cost=cost, ratio=cost / opt, seconds=seconds))
            for name, options in CMV_CONFIGS.items():
                res, seconds = timed(lambda: cmv_rbsc(inst, **options))
                rows.append(dict(base, algorithm=name, cost=res.cost, ratio=res.cost / opt, seconds=seconds))
                if name != "cmvgrid":
                    continue
                # cheapest cover of every exclusion budget over the guesses of the grid
                labels = {0.0: "cmvgrid_b0", 0.25: "cmvgrid_b025", 1.0: "cmvgrid_b1"}
                by_budget: dict[str, float] = {}
                for run in res.runs:
                    label = labels.get(run.budget, "cmvgrid_bth")
                    by_budget[label] = min(by_budget.get(label, math.inf), run.cost)
                for label, cost in sorted(by_budget.items()):
                    rows.append(dict(base, algorithm=label, cost=cost, ratio=cost / opt, seconds=math.nan))
            print(f"planted {n_vertices} vertices seed {seed}: opt {opt}", flush=True)
    return pd.DataFrame(rows)


def study_search(samples: int) -> pd.DataFrame:
    rows = []
    rng = random.Random(2026)
    # SRBSC-FIX and RRBSC
    for problem in ("SRBSC-FIX", "RRBSC"):
        done = 0
        while done < samples:
            fix = random_fix(rng)
            if problem == "RRBSC":
                fix = make_robust_feasible(fix, rng)
            if fix.n_blue_pairs == 0:
                continue
            opt, _ = solve_srbsc_fix_enumeration(fix)
            if opt <= 1e-12:
                continue
            for name, (cost, _) in fix_algorithms(fix).items():
                rows.append(dict(problem=problem, instance=done, n=fix.n_sets, scenarios=fix.n_scenarios,
                                 blue_pairs=fix.n_blue_pairs, algorithm=name, cost=cost, opt=opt, ratio=cost / opt))
            done += 1
    # general 2S-SRBSC
    done = 0
    while done < samples:
        inst = random_two_stage(rng)
        opt, _, _ = brute_force_two_stage(inst)
        if opt <= 1e-12:
            continue
        rbsc = inst.to_rbsc()
        costs = {
            "greedy": inst.cost(*inst.split_cover(greedy_rbsc(rbsc).selection)),
            "lp": inst.cost(*inst.split_cover(lp_rbsc(rbsc).selection)),
            "threshold": threshold_rule_two_stage(inst)[0],
        }
        for name, options in CMV_CONFIGS.items():
            costs[name] = inst.cost(*inst.split_cover(cmv_rbsc(rbsc, **options).selection))
        for name, cost in costs.items():
            rows.append(dict(problem="2S-SRBSC", instance=done, n=inst.n_sets, scenarios=inst.n_scenarios,
                             blue_pairs=rbsc.n_blues, algorithm=name, cost=cost, opt=opt, ratio=cost / opt))
        done += 1
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", nargs="+", choices=["families", "planted", "search"],
                        default=["families", "planted", "search"])
    parser.add_argument("--seeds", type=int, default=5, help="planted instances per size")
    parser.add_argument("--time-limit", type=float, default=120.0, help="seconds for the exact MILP (planted)")
    parser.add_argument("--samples", type=int, default=1500, help="random instances per problem (search)")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if "families" in args.study:
        frame = study_families()
        frame.to_csv(args.out / "structured_families.csv", index=False)
        print(frame.pivot_table(index=["family", "scale", "n", "N"], columns="algorithm", values="ratio").round(2))
    if "planted" in args.study:
        frame = study_planted(args.seeds, args.time_limit)
        frame.to_csv(args.out / "structured_planted.csv", index=False)
        print(frame.pivot_table(index=["vertices", "planted", "blues"], columns="algorithm", values="ratio").round(2))
    if "search" in args.study:
        frame = study_search(args.samples)
        frame.to_csv(args.out / "worst_case_search.csv", index=False)
        print(frame.groupby(["problem", "algorithm"])["ratio"].agg(["mean", "max"]).round(3))


if __name__ == "__main__":
    main()
