"""What the configuration A* returns on the instances of the studies S1, S2, S4 and S8.

A* is Algorithm 1 with the exclusion budget of Theorem 3.5 and guesses a factor 2 apart.  On
the instances of these studies it solves next to no linear program, and their tables show its
cost only.  This script records how that cost comes about: for every run whether the budget
is positive, whether the run makes a round and whether it returns every set that the guess
keeps; the largest share of a positive budget ``A* theta`` that the excluded weight uses; the
weight of all red elements of the reduced instance and of those that lie in two sets or more; and
for the returned cover (the cheapest in the reduced instance) the budget of its run, the
number of first-stage sets it contains and whether these are the sets of the threshold rule.

* ``s4``: the 800 robust instances of S4 (Families T and A of the pilot, equal and skewed
  scenario probabilities);
* ``s8``: the 60 instances per family of S8 with equal scenario probabilities and the five
  penalties;
* ``s1``: the 186 instances of S1 (Families T and S, SRBSC-FIX and RRBSC, up to 640 sets);
* ``s2``: the 96 planted instances of S2.

The run takes a few minutes, most of them on the largest instances of S1 and S2.  Run from
the ``cmv_study`` folder::

    python experiments/inspect_theory_budget.py --out results/theory_budget_inspection.csv
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

import run_s1_many_sets as s1
import run_s2_planted as s2
from followup_common import ROOT, chapter, chapter_instance, robust_version, skewed_probabilities
from srbsc import threshold_rule_srbsc_fix

from cmv_rbsc import cmv_rbsc
from families import planted_srbsc_fix

FAMILIES = ("thesis", "algorithm7")
S4_SKEW = {"equal": 0.0, "skewed": 3.0}
S8_MULTIPLIERS = (0.5, 1.0, 2.0, 4.0, 8.0)


def inspect(fix) -> dict:
    """Statistics of the runs of A* on one SRBSC-FIX or RRBSC instance."""
    rbsc = fix.to_rbsc()
    res = cmv_rbsc(rbsc, eta=1.0, budgets=("theory",))
    runs = [r for r in res.runs if r is not None]
    positive = [r for r in runs if r.budget > 0]
    zero = [r for r in runs if r.budget == 0]
    best = res.best_run
    first = sorted(fix.first_stage_of(res.selection))
    threshold = threshold_rule_srbsc_fix(fix)
    degree = np.zeros(rbsc.n_reds, dtype=int)  # number of sets of the reduced instance that contain a red element
    for reds in rbsc.set_reds:
        degree[list(reds)] += 1
    return dict(
        n_sets=fix.n_sets, blue_pairs=fix.n_blue_pairs, runs=len(runs), lps=res.lps_solved,
        red_weight=float(rbsc.weights.sum()), shared_weight=float(rbsc.weights[degree >= 2].sum()),
        positive=len(positive),
        budget_max=max((r.budget for r in positive), default=0.0),
        budget_used=max((r.excluded_weight / (r.budget * r.theta) for r in positive), default=float("nan")),
        positive_no_round=sum(1 for r in positive if not r.steps),
        positive_all_kept=sum(1 for r in positive if not r.steps and set(r.selection) == set(r.light_sets)),
        zero=len(zero),
        zero_single=sum(1 for r in zero if all(s.bundle_size == 1 for s in r.steps)),
        best_budget=best.budget, best_rounds=len(best.steps),
        best_smallest_guess=bool(best.theta == min(r.theta for r in runs)),
        first_sets=len(first), cover_sets=len(set(res.selection)),
        cost=fix.cost(first), threshold_cost=threshold.cost,
        same_as_threshold=bool(first == sorted(threshold.selection)),
        do_nothing=fix.do_nothing_cost() if fix.mu != float("inf") else float("nan"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", nargs="+", choices=["s4", "s8", "s1", "s2"], default=["s4", "s8", "s1", "s2"])
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "theory_budget_inspection.csv")
    args = parser.parse_args()
    rows = []
    for family in FAMILIES if {"s4", "s8"} & set(args.study) else ():
        for n in chapter.SET_SIZES:
            for scenarios in chapter.SCENARIO_SIZES:
                for rep in range(10):
                    original = chapter_instance(family, n, scenarios, rep)
                    if "s4" in args.study:
                        robust = robust_version(original, random.Random(f"s4-{family}-{n}-{scenarios}-{rep}"))
                        for name, power in S4_SKEW.items():
                            fix = skewed_probabilities(robust, random.Random(f"s4-p-{family}-{n}-{scenarios}-{rep}"), power)
                            rows.append(dict(study="s4", family=family, variant=name, n=n, scenarios=scenarios, rep=rep,
                                             **inspect(fix)))
                    if "s8" in args.study and n in (5, 10, 20) and scenarios in (10, 40):
                        for multiplier in S8_MULTIPLIERS:
                            fix = original.with_penalty(original.mu * multiplier / 2.0)
                            rows.append(dict(study="s8", family=family, variant=f"{multiplier:g}", n=n,
                                             scenarios=scenarios, rep=rep, **inspect(fix)))
        print(f"{family}: done", flush=True)
    if "s1" in args.study:
        for family, problems, sets, scenario_counts, reps in s1.CELLS:
            for n in sets:
                for scenarios in scenario_counts:
                    for rep in range(reps):
                        for problem in problems:
                            fix = s1.make_instance(family, problem, n, scenarios, rep)
                            rows.append(dict(study="s1", family=family, variant=problem, n=n, scenarios=scenarios, rep=rep,
                                             **inspect(fix)))
            print(f"s1 {family} {problems} {sets} {scenario_counts}: done", flush=True)
    if "s2" in args.study:
        for vertices, edge_prob, planted, blues, seeds in s2.SIZES:
            for version, options in s2.VERSIONS.items():
                for seed in range(seeds):
                    fix, _, _ = planted_srbsc_fix(random.Random(1000 * vertices + seed), vertices, edge_prob, planted, blues,
                                                  **options)
                    rows.append(dict(study="s2", family="planted", variant=version, n=vertices, scenarios=fix.n_scenarios,
                                     rep=seed, **inspect(fix)))
            print(f"s2 {vertices} vertices: done", flush=True)
    frame = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(frame)} rows)")
    summary = frame.groupby(["study", "family", "variant"], sort=False).agg(
        instances=("n", "size"), lps=("lps", "sum"), positive=("positive", "sum"),
        positive_all_kept=("positive_all_kept", "sum"), zero=("zero", "sum"), zero_single=("zero_single", "sum"),
        best_budget_zero=("best_budget", lambda x: int((x == 0).sum())),
        no_first_set=("first_sets", lambda x: int((x == 0).sum())),
        one_first_set=("first_sets", lambda x: int((x == 1).sum())),
        same_as_threshold=("same_as_threshold", "sum"))
    print(summary.to_string())


if __name__ == "__main__":
    main()
