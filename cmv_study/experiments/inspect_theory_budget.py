"""What the configuration A* returns on the instances of the studies S4 and S8.

A* is Algorithm 1 with the exclusion budget of Theorem 3.5 and guesses a factor 2 apart.  On
instances with tens of sets it solves no linear program, and the tables of S4 and S8 show its
cost only.  This script records how that cost comes about: for every run whether the budget
is positive, whether the run makes a round and whether it returns every set that the guess
keeps; and for the returned cover (the cheapest in the reduced instance) the budget of its
run, the number of first-stage sets it contains and whether these are the sets of the
threshold rule.

* ``s4``: the 800 robust instances of S4 (Families T and A of the pilot, equal and skewed
  scenario probabilities);
* ``s8``: the 60 instances per family of S8 with equal scenario probabilities and the five
  penalties.

No linear program is solved, so the run takes about a minute.  Run from the ``cmv_study``
folder::

    python experiments/inspect_theory_budget.py --out results/theory_budget_inspection.csv
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from followup_common import ROOT, chapter, chapter_instance, robust_version, skewed_probabilities
from srbsc import threshold_rule_srbsc_fix

from cmv_rbsc import cmv_rbsc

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
    return dict(
        n_sets=fix.n_sets, blue_pairs=fix.n_blue_pairs, runs=len(runs), lps=res.lps_solved,
        positive=len(positive),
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
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "theory_budget_inspection.csv")
    args = parser.parse_args()
    rows = []
    for family in FAMILIES:
        for n in chapter.SET_SIZES:
            for scenarios in chapter.SCENARIO_SIZES:
                for rep in range(10):
                    original = chapter_instance(family, n, scenarios, rep)
                    robust = robust_version(original, random.Random(f"s4-{family}-{n}-{scenarios}-{rep}"))
                    for name, power in S4_SKEW.items():
                        fix = skewed_probabilities(robust, random.Random(f"s4-p-{family}-{n}-{scenarios}-{rep}"), power)
                        rows.append(dict(study="s4", family=family, variant=name, n=n, scenarios=scenarios, rep=rep,
                                         **inspect(fix)))
                    if n in (5, 10, 20) and scenarios in (10, 40):
                        for multiplier in S8_MULTIPLIERS:
                            fix = original.with_penalty(original.mu * multiplier / 2.0)
                            rows.append(dict(study="s8", family=family, variant=f"{multiplier:g}", n=n,
                                             scenarios=scenarios, rep=rep, **inspect(fix)))
        print(f"{family}: done", flush=True)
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
