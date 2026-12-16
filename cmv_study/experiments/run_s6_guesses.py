"""S6: the guess of the optimum as a parameter of Algorithm 1.

On the pilot's instances (the first ten of every cell of Families T and A, exact optimum on
record) Algorithm 1 is run with budget 0 for every guess of a fine grid, ``lb 1.05^i`` up to
the cost of the threshold rule.  The file has two kinds of rows.

``kind = "curve"``  one row per instance and guess of the fine grid: the guess divided by the
                    optimum, and the objective value and the cover cost of the cover built.
``kind = "list"``   one row per instance and list of guesses: the objective value of the
                    cover that is cheapest in the reduced instance (``cost``, the protocol of
                    the pilot), the smallest objective value (``fs_cost``), the number of
                    guesses that gave a cover, the linear programs solved and the time.

Lists: geometric grids from ``lb`` with factors 2, 1.5, 1.25, 1.1 and 1.05; ``weights``, the
distinct red weights of the sets of the reduced instance between ``lb`` and the upper end
(the kept sets change only at these values); ``lp``, the value of the linear program of
LP-RBSC times 1, 1.25, 1.5 and 2; ``costs``, the costs in the reduced instance of the covers
of LP-RBSC, GREEDY-RBSC and the threshold rule; ``opt``, the optimum itself; and ``lp+costs``.
The time of a derived list does not include the algorithm that supplies its guesses.

Run from the ``cmv_study`` folder::

    python experiments/run_s6_guesses.py --out results/s6_guesses.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from followup_common import DEFAULT_WORKERS, ROOT, TOL, chapter_tasks, recorded_instance, run_tasks
from srbsc import greedy_rbsc, lp_rbsc, threshold_rule_rbsc

from cmv_rbsc import blue_lower_bound, cmv_cover

FACTORS = {"x2": 2.0, "x1.5": 1.5, "x1.25": 1.25, "x1.1": 1.1, "x1.05": 1.05}


def geometric(lb: float, ub: float, factor: float) -> list[float]:
    """The grid of ``cmv_rbsc``: ``lb``, ``lb * factor``, ... until the upper end is reached."""
    thetas = [lb]
    while thetas[-1] < ub * (1 - 1e-12):
        thetas.append(thetas[-1] * factor)
    return thetas


def run_one(task: dict) -> list[dict]:
    fix = recorded_instance(task)
    rbsc = fix.to_rbsc()
    opt = task["opt"]
    first_stage_cost = lambda cover: fix.cost(fix.first_stage_of(cover))  # noqa: E731
    lb = blue_lower_bound(rbsc)
    threshold = threshold_rule_rbsc(rbsc)
    ub = max(threshold.cost, lb)
    lp, greedy = lp_rbsc(rbsc), greedy_rbsc(rbsc)
    weights = sorted({float(w) for w in rbsc.set_weights if lb * (1 - 1e-12) <= w <= ub * (1 + 1e-12)})
    lists = {name: geometric(lb, ub, factor) for name, factor in FACTORS.items()}
    lists["weights"] = weights
    lists["lp"] = [lp.lp_value * f for f in (1.0, 1.25, 1.5, 2.0)]
    lists["costs"] = sorted({float(lp.cost), float(greedy.cost), float(threshold.cost)})
    lists["lp+costs"] = sorted(set(lists["lp"]) | set(lists["costs"]))
    lists["opt"] = [opt]
    base = {k: task[k] for k in ("family", "n", "scenarios", "rep", "opt")}
    base.update(lb=lb, ub=ub, lp_value=lp.lp_value)
    rows, cache = [], {}
    for name, thetas in lists.items():
        runs = []
        for theta in thetas:
            if theta not in cache:
                run = cmv_cover(rbsc, theta, 0.0)
                cache[theta] = None if run is None else (run.cost, first_stage_cost(run.selection), run.seconds,
                                                         run.lps_solved)
            if cache[theta] is not None:
                runs.append((theta, *cache[theta]))
        if not runs:  # every guess of the list is below the optimum (possible for the list "lp")
            rows.append(dict(base, kind="list", list=name, guesses=0))
            continue
        cheapest = min(range(len(runs)), key=lambda i: (runs[i][1], i))
        cost = runs[cheapest][2]
        assert cost >= opt - TOL * max(1.0, opt)
        rows.append(dict(base, kind="list", list=name, guesses=len(runs), cost=cost,
                         fs_cost=min(r[2] for r in runs), best_theta=runs[cheapest][0],
                         seconds=sum(r[3] for r in runs), lps=sum(r[4] for r in runs)))
        if name == "x1.05":
            for theta, cover_cost, fs_cost, _, _ in runs:
                rows.append(dict(base, kind="curve", list=name, theta=theta, fs_cost=fs_cost, cover_cost=cover_cost))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", nargs="+", choices=["thesis", "algorithm7"], default=["thesis", "algorithm7"])
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "s6_guesses.csv")
    args = parser.parse_args()
    frame = run_tasks(chapter_tasks(args.family, args.reps), run_one, args.out, workers=args.workers, every=50)
    lists = frame[frame["kind"] == "list"].copy()
    lists["gap"] = 100 * (lists["cost"] / lists["opt"] - 1)
    print(lists.groupby(["family", "list"]).agg(gap=("gap", "mean"), guesses=("guesses", "mean"),
                                                seconds=("seconds", "mean")).round(3))


if __name__ == "__main__":
    main()
