"""S2: instances with a planted solution, larger and in stochastic versions.

The graphs are those of the pilot's planted study (``families.planted_min_union``: a random
graph with a planted clique; an edge is a set that contains its two endpoints as red elements
and a few blue elements; the clique edges cover every blue element), for the pilot's three
sizes and three larger ones.  Four versions of every graph (``families.planted_srbsc_fix``):

``unweighted``            one scenario, every blue element must be covered: the unweighted RBSC
                          instance of the pilot (for the pilot's sizes and seeds, the same instance);
``stochastic``            8 scenarios with probabilities proportional to ``u^3 + 0.001``; in a
                          scenario an edge contains each endpoint with probability 0.6, so the red
                          elements of the reduced instance are vertex-scenario pairs with unequal
                          weights; every blue element must be covered;
``penalties``             the unweighted instance with a penalty for every uncovered blue element,
                          set so that paying every penalty costs twice the planted solution;
``stochastic+penalties``  both.

The exact solver is the extensive form with a time limit; ``opt`` is its value where it proved
optimality, ``lower`` its bound, ``planted_cost`` the objective value of the clique edges.

Run from the ``cmv_study`` folder::

    python experiments/run_s2_planted.py --out results/s2_planted.csv
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from followup_common import DEFAULT_WORKERS, ROOT, TOL, fix_methods, long_rows, run_tasks, timed
from srbsc import solve_srbsc_fix_milp

from families import planted_srbsc_fix

# (vertices, edge probability, vertices of the planted clique, blue elements, instances)
SIZES = [(40, 0.08, 10, 40, 5), (60, 0.06, 14, 80, 5), (80, 0.05, 16, 120, 5),
         (120, 0.04, 20, 190, 3), (200, 0.03, 26, 320, 3), (300, 0.02, 32, 480, 3)]
VERSIONS = {
    "unweighted": dict(),
    "stochastic": dict(n_scenarios=8, keep=0.6, skew=3.0),
    "penalties": dict(penalty_factor=2.0),
    "stochastic+penalties": dict(n_scenarios=8, keep=0.6, skew=3.0, penalty_factor=2.0),
}


def run_one(task: dict) -> list[dict]:
    rng = random.Random(1000 * task["vertices"] + task["seed"])  # the seeds of the pilot
    fix, clique, planted_cost = planted_srbsc_fix(rng, task["vertices"], task["edge_prob"], task["planted"],
                                                  task["blues"], **VERSIONS[task["version"]])
    results = fix_methods(fix, details=True)
    best = min([planted_cost] + [rec["cost"] for name, rec in results.items() if not name.startswith("_")])
    opt, lower, proved, seconds = math.nan, results["lp"]["lp_value"], False, math.nan
    try:
        (value, _, info), seconds = timed(lambda: solve_srbsc_fix_milp(fix, time_limit=task["time_limit"]))
    except RuntimeError:  # no feasible point within the time limit
        pass
    else:
        best, lower, proved = min(best, value), max(lower, info["dual_bound"]), info["status"] == 0
        if proved:
            opt = value
            assert best >= opt - TOL * max(1.0, opt), (task, best, opt)
    base = {k: task[k] for k in ("version", "vertices", "edge_prob", "planted", "blues", "seed")}
    base.update(sets=fix.n_sets, scenarios=fix.n_scenarios, mu=fix.mu, planted_cost=planted_cost, opt=opt,
                opt_proved=bool(proved), lower=lower, best=best, seconds_milp=seconds)
    return long_rows(base, results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", nargs="+", choices=list(VERSIONS), default=list(VERSIONS))
    parser.add_argument("--max-vertices", type=int, default=300)
    parser.add_argument("--seeds", type=int, default=None, help="instances per size (default: as in SIZES)")
    parser.add_argument("--time-limit", type=float, default=120.0, help="seconds for the extensive form")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "s2_planted.csv")
    args = parser.parse_args()
    tasks = [
        dict(key=f"{version}-{vertices}-{seed}", version=version, vertices=vertices, edge_prob=edge_prob,
             planted=planted, blues=blues, seed=seed, time_limit=args.time_limit)
        for vertices, edge_prob, planted, blues, seeds in SIZES if vertices <= args.max_vertices
        for version in args.version for seed in range(seeds if args.seeds is None else min(seeds, args.seeds))
    ]
    order = sorted(range(len(tasks)), key=lambda i: -tasks[i]["vertices"])
    frame = run_tasks([tasks[i] for i in order], run_one, args.out, workers=args.workers)
    frame = frame.sort_values(["version", "vertices", "seed", "algorithm"], kind="stable")
    frame.to_csv(args.out, index=False)
    frame["ratio"] = frame["cost"] / frame["planted_cost"]
    print(frame.pivot_table(index=["version", "vertices"], columns="algorithm", values="ratio").round(3))


if __name__ == "__main__":
    main()
