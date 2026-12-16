"""S1: many first-stage sets.  SRBSC-FIX and RRBSC instances with 30 to 640 first-stage sets.

Two families:

``thesis``  Family T of the chapter (its generator and seeds, 10 elements): the sets are dense,
            a red element-scenario pair lies in a constant fraction of them.  The cells with 30
            and 40 sets and 20 and 40 scenarios are those of the chapter's scaling experiment,
            whose exact optima (``corrected/results/scaling.csv``) are used; beyond 40 sets the
            extensive form is not solved, and the only lower bound is the value of the
            strengthened linear program of LP-RBSC.
``sparse``  ``families.sparse_srbsc_fix``: the ground set grows with the number of sets and an
            element lies in about eight sets.  The value of the strengthened linear program
            is a lower bound here as well, and it is often attained.

The robust versions (``--problem rr``) are the same instances without the penalty, a blue pair
that lies in no set being put into a random one.  For up to ``--milp-max-n`` first-stage sets
the extensive form is solved with a time limit where no optimum is on record.

Columns: ``cost`` and the other columns of ``followup_common.fix_methods`` (with details); ``opt``
is the optimum where it is known (``opt_source``: the chapter's record, the mixed-integer program,
or a cover whose cost equals the lower bound), ``lower`` the best lower bound and ``best`` the
smallest cost found by any method.  Run from the ``cmv_study`` folder::

    python experiments/run_s1_many_sets.py --out results/s1_many_sets.csv
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from followup_common import (CORRECTED, DEFAULT_WORKERS, ROOT, TOL, chapter_instance, fix_methods, long_rows,
                             robust_version, run_tasks, timed)
from srbsc import solve_srbsc_fix_milp

from families import sparse_srbsc_fix

# (family, problems, numbers of sets, numbers of scenarios, instances per cell).  The sizes are bounded by the
# running time of the grid configuration of Algorithm 1: on Family T a linear program of a round has one row for
# every pair of a set and a red element-scenario pair of the bundle, and takes seconds from 320 sets and 40
# scenarios on.
CELLS = [
    ("thesis", ("fix",), (30, 40), (20, 40), 10),
    ("thesis", ("rr",), (30, 40), (20, 40), 5),
    ("thesis", ("fix", "rr"), (80, 160, 320, 640), (20,), 5),
    ("thesis", ("fix", "rr"), (80, 160), (40,), 3),
    ("sparse", ("fix", "rr"), (40, 80, 160, 320, 640), (20,), 5),
    ("sparse", ("fix", "rr"), (40, 80, 160, 320), (40,), 3),
]


def make_instance(family: str, problem: str, n: int, scenarios: int, rep: int):
    if family == "thesis":
        fix = chapter_instance("thesis", n, scenarios, rep)
    else:
        fix = sparse_srbsc_fix(random.Random(f"s1-sparse-{n}-{scenarios}-{rep}"), n, scenarios)
    if problem == "rr":
        fix = robust_version(fix, random.Random(f"s1-rr-{family}-{n}-{scenarios}-{rep}"))
    return fix


def run_one(task: dict) -> list[dict]:
    fix = make_instance(task["family"], task["problem"], task["n"], task["scenarios"], task["rep"])
    if task["expect"] is not None and (fix.n_sets, fix.n_blue_pairs) != tuple(task["expect"]):
        raise AssertionError(f"instance {task['key']} does not match the chapter's record")
    results = fix_methods(fix, lp_method="highs-ipm", details=True)
    best = min(rec["cost"] for name, rec in results.items() if not name.startswith("_"))
    lower = results["lp"]["lp_value"]
    opt, source, milp_seconds = float("nan"), "", float("nan")
    if task["chapter_opt"] is not None:
        opt, source = task["chapter_opt"], "chapter"
    elif task["milp_limit"] > 0:
        (value, _, info), milp_seconds = timed(lambda: solve_srbsc_fix_milp(fix, time_limit=task["milp_limit"]))
        best = min(best, value)
        lower = max(lower, info["dual_bound"])
        if info["status"] == 0:
            opt, source = value, "milp"
    if source == "" and best <= lower * (1 + 1e-7) + 1e-12:
        opt, source = best, "lower bound attained"
    if source:
        assert best >= opt - TOL * max(1.0, opt), (task, best, opt)
    base = {k: task[k] for k in ("family", "problem", "n", "scenarios", "rep")}
    base.update(n_sets=fix.n_sets, blue_pairs=fix.n_blue_pairs, mu=fix.mu, opt=opt, opt_source=source, lower=lower,
                best=min(best, opt) if source else best, milp_seconds=milp_seconds)
    return long_rows(base, results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", nargs="+", choices=["thesis", "sparse"], default=["thesis", "sparse"])
    parser.add_argument("--problem", nargs="+", choices=["fix", "rr"], default=["fix", "rr"])
    parser.add_argument("--max-n", type=int, default=640)
    parser.add_argument("--max-scenarios", type=int, default=80)
    parser.add_argument("--reps", type=int, default=None, help="instances per cell (default: as in CELLS)")
    parser.add_argument("--milp-max-n", type=int, default=40)
    parser.add_argument("--milp-limit", type=float, default=200.0, help="seconds for the extensive form")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "s1_many_sets.csv")
    args = parser.parse_args()

    scaling = pd.read_csv(CORRECTED / "results" / "scaling.csv", float_precision="round_trip")
    assert scaling["milp_optimal"].all()
    recorded = {(int(r.n), int(r.scenarios), int(r.rep)): float(r.milp_cost) for r in scaling.itertuples()}
    shape = {(int(r.n), int(r.scenarios), int(r.rep)): (int(r.n_sets), int(r.blue_pairs)) for r in scaling.itertuples()}
    tasks = []
    for family, problems, sets, scenario_counts, reps in CELLS:
        if family not in args.family:
            continue
        for n in sets:
            for scenarios in scenario_counts:
                if n > args.max_n or scenarios > args.max_scenarios:
                    continue
                for rep in range(reps if args.reps is None else min(reps, args.reps)):
                    for problem in problems:
                        if problem not in args.problem:
                            continue
                        on_record = (family, problem) == ("thesis", "fix")
                        chapter_opt = recorded.get((n, scenarios, rep)) if on_record else None
                        tasks.append(dict(
                            key=f"{family}-{problem}-{n}-{scenarios}-{rep}", family=family, problem=problem, n=n,
                            scenarios=scenarios, rep=rep, chapter_opt=chapter_opt,
                            expect=shape.get((n, scenarios, rep)) if on_record else None,
                            milp_limit=args.milp_limit if n <= args.milp_max_n and chapter_opt is None else 0.0,
                        ))
    # largest instances first, so that the pool is balanced at the end of the run
    order = sorted(range(len(tasks)), key=lambda i: -(tasks[i]["n"] * tasks[i]["scenarios"] ** 2))
    frame = run_tasks([tasks[i] for i in order], run_one, args.out, workers=args.workers)
    frame = frame.sort_values(["family", "problem", "n", "scenarios", "rep", "algorithm"], kind="stable")
    frame.to_csv(args.out, index=False)
    frame["ratio"] = frame["cost"] / frame["best"]
    print(frame.pivot_table(index=["family", "problem", "n"], columns="algorithm", values="ratio").round(3))


if __name__ == "__main__":
    main()
