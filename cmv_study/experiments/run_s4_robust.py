"""S4: the robust problem RRBSC on the instance families of the chapter.

The instances are those of the chapter (Family T: ``thesis``, Family A: ``algorithm7``; same
generator and seeds) without the penalty: every blue element-scenario pair must be covered,
and a pair that lies in no first-stage set is put into one set drawn at random.  The reduced
instance has the first-stage sets only, so no set is private; a cover is a decision and its
cost is the objective value.  Every instance is run twice, with the equal scenario
probabilities of the chapter and with probabilities proportional to ``u^3 + 0.001`` for uniform
``u`` (the red pairs then have very different weights).  Optima by enumeration.

Run from the ``cmv_study`` folder::

    python experiments/run_s4_robust.py --out results/s4_robust.csv
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from followup_common import (DEFAULT_WORKERS, ROOT, TOL, chapter, chapter_instance, fix_methods, long_rows,
                             robust_version, run_tasks, skewed_probabilities, timed)
from srbsc import solve_srbsc_fix_enumeration

FAMILIES = ("thesis", "algorithm7")
SKEW = {"equal": 0.0, "skewed": 3.0}


def run_one(task: dict) -> list[dict]:
    family, n, scenarios, rep = task["family"], task["n"], task["scenarios"], task["rep"]
    fix = robust_version(chapter_instance(family, n, scenarios, rep), random.Random(f"s4-{family}-{n}-{scenarios}-{rep}"))
    fix = skewed_probabilities(fix, random.Random(f"s4-p-{family}-{n}-{scenarios}-{rep}"), SKEW[task["probabilities"]])
    (opt, opt_sets), seconds = timed(lambda: solve_srbsc_fix_enumeration(fix))
    results = fix_methods(fix, details=True)
    for name, rec in results.items():
        assert name.startswith("_") or rec["cost"] >= opt - TOL * max(1.0, opt), (task, name, rec["cost"], opt)
    base = {k: task[k] for k in ("family", "probabilities", "n", "scenarios", "rep")}
    base.update(n_sets=fix.n_sets, blue_pairs=fix.n_blue_pairs, opt=opt, opt_n_sets=len(opt_sets),
                seconds_enumeration=seconds)
    return long_rows(base, results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--reps", type=int, default=10, help="instances per cell, the first ones of the chapter")
    parser.add_argument("--sets", type=int, nargs="+", default=chapter.SET_SIZES)
    parser.add_argument("--scenarios", type=int, nargs="+", default=chapter.SCENARIO_SIZES)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "s4_robust.csv")
    args = parser.parse_args()
    tasks = [
        dict(key=f"{family}-{probabilities}-{n}-{scenarios}-{rep}", family=family, probabilities=probabilities, n=n,
             scenarios=scenarios, rep=rep)
        for family in args.family for probabilities in SKEW for n in args.sets for scenarios in args.scenarios
        for rep in range(args.reps)
    ]
    frame = run_tasks(tasks, run_one, args.out, workers=args.workers, every=100)
    frame["ratio"] = frame["cost"] / frame["opt"]
    print(frame.pivot_table(index=["family", "probabilities", "n"], columns="algorithm", values="ratio").round(3))


if __name__ == "__main__":
    main()
