"""S8: penalties and scenario probabilities.

Every instance of the chapter's families (Family T: ``thesis``, Family A: ``algorithm7``; same
generator and seeds) is run with the penalty multiplied by 1/4, 1/2, 1, 2 and 4 (the chapter's
penalty is twice the average number of red elements of a set, so the multipliers of that
average are 1/2, 1, 2, 4 and 8) and with three sets of scenario probabilities: equal, and
proportional to ``u + 0.001`` and to ``u^3 + 0.001`` for uniform ``u``.  Everything else is
the same instance: the comparison is paired.  Optima by enumeration.

Run from the ``cmv_study`` folder::

    python experiments/run_s8_penalties.py --out results/s8_penalties.csv
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from followup_common import (DEFAULT_WORKERS, ROOT, TOL, chapter_instance, fix_methods, long_rows, run_tasks,
                             skewed_probabilities)
from srbsc import solve_srbsc_fix_enumeration

FAMILIES = ("thesis", "algorithm7")
MULTIPLIERS = (0.5, 1.0, 2.0, 4.0, 8.0)
POWERS = (0.0, 1.0, 3.0)


def run_one(task: dict) -> list[dict]:
    """All multipliers and probability sets of one instance of the chapter."""
    family, n, scenarios, rep = task["family"], task["n"], task["scenarios"], task["rep"]
    original = chapter_instance(family, n, scenarios, rep)
    rows = []
    for power in POWERS:
        skewed = skewed_probabilities(original, random.Random(f"s8-{family}-{n}-{scenarios}-{rep}-{power}"), power)
        for multiplier in MULTIPLIERS:
            fix = skewed.with_penalty(original.mu * multiplier / 2.0)
            opt, opt_sets = solve_srbsc_fix_enumeration(fix)
            results = fix_methods(fix, details=True)
            for name, rec in results.items():
                assert name.startswith("_") or rec["cost"] >= opt - TOL * max(1.0, opt), (task, name, rec["cost"], opt)
            base = dict(family=family, n=n, scenarios=scenarios, rep=rep, multiplier=multiplier, power=power,
                        n_sets=fix.n_sets, blue_pairs=fix.n_blue_pairs, mu=fix.mu, opt=opt, opt_n_sets=len(opt_sets),
                        do_nothing=fix.do_nothing_cost())
            rows.extend(long_rows(base, results))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--reps", type=int, default=10, help="instances per cell, the first ones of the chapter")
    parser.add_argument("--sets", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--scenarios", type=int, nargs="+", default=[10, 40])
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "s8_penalties.csv")
    args = parser.parse_args()
    tasks = [
        dict(key=f"{family}-{n}-{scenarios}-{rep}", family=family, n=n, scenarios=scenarios, rep=rep)
        for family in args.family for n in args.sets for scenarios in args.scenarios for rep in range(args.reps)
    ]
    frame = run_tasks(tasks, run_one, args.out, workers=args.workers, every=20)
    frame["ratio"] = frame["cost"] / frame["opt"]
    print(frame.pivot_table(index=["family", "multiplier"], columns="algorithm", values="ratio").round(3))
    print(frame.pivot_table(index=["family", "power"], columns="algorithm", values="ratio").round(3))


if __name__ == "__main__":
    main()
