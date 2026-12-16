"""S5: general two-stage instances without planted structure.

Random 2S-SRBSC instances (``families.random_two_stage_family``) with 4 or 12 first-stage sets,
2 to 20 second-stage sets per scenario, ten scenarios, recourse factor ``sigma`` in {1, 2, 4},
and a second-stage set containing a red element of its scenario with probability 0.3 or 0.6
(with 20 second-stage sets a red element then lies in 6 or 12 of them).  The instances for the
three values of ``sigma`` are the same apart from ``sigma``.  The algorithms and the protocol
are those of ``run_two_stage.py`` (Section 7.3 of the write-up): all but the threshold rule run
on the reduced instance, and a cover is charged the objective value of the decision it
encodes.  One configuration is added, ``cmvgrid0``: the guesses of the grid with budget 0
alone, so that the comparison with ``cmvgrid`` shows what the positive budgets add.  The
exact solver is the mixed-integer program of the reduced instance with a time limit.

Run from the ``cmv_study`` folder::

    python experiments/run_s5_two_stage.py --out results/s5_two_stage.csv
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from followup_common import DEFAULT_WORKERS, ROOT, TOL, run_tasks, timed
from run_two_stage import run_algorithms
from srbsc import milp_rbsc, threshold_rule_two_stage

from cmv_rbsc import cmv_rbsc
from cmv_two_level import two_stage_blocks
from families import random_two_stage_family

FIRST_STAGE = (4, 12)
SECOND_STAGE = (2, 5, 10, 20)
SIGMAS = (1.0, 2.0, 4.0)
RED_SHARES = (0.3, 0.6)
N_SCENARIOS = 10


def run_one(task: dict) -> list[dict]:
    n, n_xi, share, seed = task["n"], task["n_xi"], task["red_share"], task["seed"]
    rows = []
    for sigma in SIGMAS:
        rng = random.Random(f"s5-{n}-{n_xi}-{share}-{seed}")  # the same draws for every sigma
        ts = random_two_stage_family(rng, n, n_xi, N_SCENARIOS, sigma, red_share=share)
        rbsc, blocks = ts.to_rbsc(), two_stage_blocks(ts)
        (value, _, info), seconds = timed(lambda: milp_rbsc(rbsc, time_limit=task["time_limit"]))
        proved = info["status"] == 0
        charge = lambda cover: ts.cost(*ts.split_cover(cover))  # noqa: E731
        results = run_algorithms(rbsc, blocks, charge, lambda: threshold_rule_two_stage(ts)[0])
        # the guesses of the grid with budget 0 alone: what the positive budgets of the grid add
        res, t = timed(lambda: cmv_rbsc(rbsc, objective=charge, keep_runs=False, eta=0.25, budgets=(0.0,)))
        results["cmvgrid0"] = (charge(res.selection), t)
        best = min([value] + [cost for cost, _ in results.values()])
        assert not proved or best >= value - TOL * max(1.0, value), (task, sigma, best, value)
        base = dict(n=n, n_xi=n_xi, sigma=sigma, red_share=share, scenarios=N_SCENARIOS, seed=seed, sets=rbsc.n_sets,
                    reds=rbsc.n_reds, blues=rbsc.n_blues, opt=value if proved else float("nan"),
                    opt_proved=bool(proved), lower=info["dual_bound"], best=best, seconds_milp=seconds)
        rows.extend(dict(base, algorithm=name, cost=cost, seconds=t) for name, (cost, t) in results.items())
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5, help="instances per cell")
    parser.add_argument("--first-stage", type=int, nargs="+", default=list(FIRST_STAGE))
    parser.add_argument("--second-stage", type=int, nargs="+", default=list(SECOND_STAGE))
    parser.add_argument("--time-limit", type=float, default=60.0, help="seconds for the exact MILP")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "s5_two_stage.csv")
    args = parser.parse_args()
    tasks = [
        dict(key=f"{n}-{n_xi}-{share}-{seed}", n=n, n_xi=n_xi, red_share=share, seed=seed, time_limit=args.time_limit)
        for n in args.first_stage for n_xi in args.second_stage for share in RED_SHARES for seed in range(args.seeds)
    ]
    order = sorted(range(len(tasks)), key=lambda i: -tasks[i]["n_xi"])
    frame = run_tasks([tasks[i] for i in order], run_one, args.out, workers=args.workers)
    frame = frame.sort_values(["n", "n_xi", "red_share", "sigma", "seed"], kind="stable")
    frame.to_csv(args.out, index=False)
    frame["ratio"] = frame["cost"] / frame["best"]
    print(frame.pivot_table(index=["n", "n_xi", "red_share"], columns="algorithm", values="ratio").round(3))
    print(frame.pivot_table(index=["sigma"], columns="algorithm", values="ratio").round(3))
    print(frame.pivot_table(index=["n_xi"], columns="algorithm", values="seconds").round(2))


if __name__ == "__main__":
    main()
