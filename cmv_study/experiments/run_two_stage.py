"""The block structure of the stochastic problems: one-level against two-level.

Three studies, each written to ``results/`` as a CSV file in long format (one row per
instance and algorithm):

``families``   the two-stage families Decoy, Hub and Combined of Section 5.5 of the write-up:
               one first-stage set, a few second-stage sets per scenario, a growing number
               of scenarios;
``scenarios``  random 2S-SRBSC instances with fixed numbers of first-stage sets and of
               second-stage sets per scenario and a growing number of scenarios, with the
               exact optimum of the reduced instance (MILP);
``fix``        the SRBSC-FIX families of Section 4.5: the decoy family, rows and columns,
               and the aggregation and exclusion gadgets.

Run from the ``cmv_study`` folder::

    python experiments/run_two_stage.py --study families scenarios fix

Algorithms (all but the threshold rule on the reduced instance; a cover is charged the
objective value of the decision it encodes):

``greedy``, ``lp``                 GREEDY-RBSC and LP-RBSC of the chapter, on the reduced instance;
``threshold``                      the chapter's threshold rule, on the stochastic instance;
``cmv_th``    Algorithm 1 with the budget of Theorem 3.5 only (the configuration that carries
              the guarantee of Corollary 4.1), guesses ``lb 2^i``;
``cmv0``      Algorithm 1 with budget 0, guesses ``lb 2^i``;
``cmvgrid``   Algorithm 1 with budgets 0, 1/4, 1 and that of Theorem 3.5, guesses ``lb 1.25^i``;
``two``       the two-level algorithm (Algorithm 3) with the budget of Algorithm 2;
``two0``      the same with budget 0 offered as a second candidate for every guess.

On the gadget family two further configurations of Algorithm 1 are run for small sizes:
``cmvwide`` (guesses ``lb 1.5^i`` and fourteen budgets; the cheapest cover of all runs) and
``cmvsingle`` (budget 0, guesses ``lb 2^i``, with the option that lets a round take a single
set when its ratio beats that of the rounded bundle; Proposition 4.6 does not cover it).
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORRECTED = ROOT.parent / "corrected"
sys.path[:0] = [str(ROOT), str(CORRECTED)]

from srbsc import (  # noqa: E402
    TwoStageSRBSC,
    greedy_rbsc,
    lp_rbsc,
    milp_rbsc,
    threshold_rule_srbsc_fix,
    threshold_rule_two_stage,
)

from cmv_rbsc import cmv_rbsc, shared_set_count, theorem_guarantee  # noqa: E402
from cmv_two_level import (  # noqa: E402
    srbsc_fix_blocks,
    two_level,
    two_level_guarantee,
    two_stage_blocks,
)
from families import (  # noqa: E402
    aggregation_exclusion,
    combined_two_stage,
    decoy_srbsc_fix,
    decoy_two_stage,
    hub_two_stage,
    rows_and_columns,
)

CMV_CONFIGS = {
    "cmv_th": dict(eta=1.0, budgets=("theory",)),
    "cmv0": dict(eta=1.0, budgets=(0.0,)),
    "cmvgrid": dict(eta=0.25, budgets=(0.0, 0.25, 1.0, "theory")),
}
TWO_CONFIGS = {
    "two": dict(eta=1.0, budgets=("theory",)),
    "two0": dict(eta=1.0, budgets=("theory", 0.0)),
}
WIDE_BUDGETS = (0.0, 0.01, 0.03, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0, "shared", "theory")


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def run_algorithms(rbsc, blocks, charge, threshold, *, skip=(), two_limit=None) -> dict[str, tuple[float, float]]:
    """Cost and running time of every algorithm; ``charge`` maps a cover to the objective value of its decision.

    The covers of Algorithm 1 for the different guesses and budgets are ranked by ``charge``.
    ``two0`` is run only if (number of sets of the largest block) x (number of blue elements)
    is at most ``two_limit``: it calls Algorithm 1 on a block once per guess after every step.
    """
    out: dict[str, tuple[float, float]] = {}
    if "greedy" not in skip:
        g, t = timed(lambda: greedy_rbsc(rbsc))
        out["greedy"] = (charge(g.selection), t)
    if "lp" not in skip:
        lp, t = timed(lambda: lp_rbsc(rbsc))
        out["lp"] = (charge(lp.selection), t)
    cost, t = timed(threshold)
    out["threshold"] = (cost, t)
    for name, options in CMV_CONFIGS.items():
        if name in skip:
            continue
        res, t = timed(lambda: cmv_rbsc(rbsc, objective=charge, keep_runs=False, **options))
        out[name] = (charge(res.selection), t)
    for name, options in TWO_CONFIGS.items():
        if name in skip:
            continue
        if name == "two0" and two_limit is not None and max(map(len, blocks)) * rbsc.n_blues > two_limit:
            continue
        res, t = timed(lambda: two_level(rbsc, blocks, **options))
        out[name] = (charge(res.selection), t)
    return out


# --------------------------------------------------------------------------- the two-stage families
def study_families() -> pd.DataFrame:
    rows = []
    instances = []
    for K in (25, 50, 100, 200, 400):
        ts, opt, P, lower = decoy_two_stage(K, 3)
        instances.append(("decoy", dict(K=K, d=math.nan, P=P), ts, opt, lower))
    for d in (4, 8, 16):
        weight = 1 + (d + 1) * 3
        for factor in (1, 2, 4):
            ts, opt, lower = hub_two_stage(factor * weight, d, 4, d)
            instances.append(("hub", dict(K=factor * weight, d=d, P=math.nan), ts, opt, lower))
    for K, d in ((12, 8), (16, 16), (20, 24)):
        ts, opt, lower_hub, lower_decoy, P = combined_two_stage(K, d, 4, d, K)
        instances.append(("combined", dict(K=K, d=d, P=P), ts, opt, min(lower_hub, lower_decoy)))
    for family, params, ts, opt, lower in instances:
        rbsc, blocks = ts.to_rbsc(), two_stage_blocks(ts)
        # the optimum is known in closed form; it is confirmed by the MILP where that finishes in time
        verified = False
        if rbsc.n_sets <= 1500:
            try:
                exact, _, info = milp_rbsc(rbsc, time_limit=120.0)
            except RuntimeError:  # no feasible point within the time limit
                pass
            else:
                assert exact >= opt - 1e-6 * max(1.0, opt), (family, params, exact, opt)
                verified = bool(info.get("status") == 0)
                assert not verified or abs(exact - opt) <= 1e-6 * max(1.0, opt), (family, params, exact, opt)
        charge = lambda cover: ts.cost(*ts.split_cover(cover))  # noqa: E731
        base = dict(family=family, **params, scenarios=ts.n_scenarios, sets=rbsc.n_sets, blues=rbsc.n_blues,
                    shared=shared_set_count(rbsc), opt=opt, opt_verified=verified, lower=lower,
                    guarantee_one=theorem_guarantee(rbsc.n_sets, shared_set_count(rbsc), rbsc.n_blues, eta=1.0),
                    guarantee_two=two_level_guarantee(rbsc, blocks, eta=1.0))
        results = run_algorithms(rbsc, blocks, charge, lambda: threshold_rule_two_stage(ts)[0])
        for name, (cost, seconds) in results.items():
            rows.append(dict(base, algorithm=name, cost=cost, ratio=cost / opt, seconds=seconds))
        print(family, params, {name: round(cost / opt, 3) for name, (cost, _) in results.items()}, flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- random instances, more and more scenarios
def random_scenarios_instance(rng: random.Random, n: int, n_xi: int, n_scenarios: int) -> TwoStageSRBSC:
    """A random 2S-SRBSC instance with ``n`` first-stage sets and ``n_xi`` second-stage sets in every scenario.

    Every scenario has 8 red and 6 blue elements; a first-stage set contains an element of a
    scenario with probability 0.12 and a second-stage set with probability 0.3; a blue element
    that no set contains is added to a second-stage set.  The scenario probabilities are
    proportional to ``u`` or ``u^3`` for uniform ``u``, and ``sigma`` is 1 or 2.
    """
    reds0 = [f"r{i}" for i in range(3)]
    blues0 = [f"b{i}" for i in range(2)]
    sets0 = [set(e for e in reds0 + blues0 if rng.random() < 0.4) for _ in range(n)]
    for b in blues0:
        if not any(b in s for s in sets0):
            sets0[rng.randrange(n)].add(b)
    power = rng.choice([1, 3])
    reds, blues, sets, recourse = [], [], [[] for _ in range(n)], []
    for _ in range(n_scenarios):
        r = [f"r{i}" for i in range(8)]
        b = [f"b{i}" for i in range(6)]
        first = [set(e for e in r + b if rng.random() < 0.12) for _ in range(n)]
        rec = [set(e for e in r + b if rng.random() < 0.3) for _ in range(n_xi)]
        for e in b:
            if not any(e in s for s in first + rec):
                rec[rng.randrange(n_xi)].add(e)
        reds.append(r), blues.append(b), recourse.append(rec)
        for j in range(n):
            sets[j].append(first[j])
    p = np.array([rng.random() ** power + 1e-3 for _ in range(n_scenarios)])
    return TwoStageSRBSC(reds0, blues0, sets0, p / p.sum(), reds, blues, sets, recourse, sigma=rng.choice([1.0, 2.0]))


def study_scenarios(seeds: int, time_limit: float) -> pd.DataFrame:
    rows = []
    n, n_xi = 4, 5
    for n_scenarios in (2, 5, 10, 20, 40, 80):
        for seed in range(seeds):
            rng = random.Random(7000 * n_scenarios + seed)
            ts = random_scenarios_instance(rng, n, n_xi, n_scenarios)
            rbsc, blocks = ts.to_rbsc(), two_stage_blocks(ts)
            (opt, _, info), t_opt = timed(lambda: milp_rbsc(rbsc, time_limit=time_limit))
            charge = lambda cover: ts.cost(*ts.split_cover(cover))  # noqa: E731
            base = dict(n=n, n_xi=n_xi, scenarios=n_scenarios, seed=seed, sets=rbsc.n_sets, blues=rbsc.n_blues,
                        opt=opt, opt_proved=bool(info.get("status") == 0), seconds_milp=t_opt)
            results = run_algorithms(rbsc, blocks, charge, lambda: threshold_rule_two_stage(ts)[0])
            for name, (cost, seconds) in results.items():
                rows.append(dict(base, algorithm=name, cost=cost, ratio=cost / opt, seconds=seconds))
            print(f"scenarios {n_scenarios} seed {seed}: opt {opt:.4f} "
                  + " ".join(f"{name} {cost / opt:.3f}" for name, (cost, _) in results.items()), flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- SRBSC-FIX families
def study_fix(max_gadget: int, wide_gadget: int, two_limit: int) -> pd.DataFrame:
    rows = []
    instances = []
    for F in (10, 30, 100, 300):
        fix, P, lower = decoy_srbsc_fix(F, 4)
        instances.append(("decoy", dict(size=F, P=P), fix, None, lower))
    for p in (3, 4, 6, 8, 10):
        instances.append(("rows-columns", dict(size=p, P=math.nan), rows_and_columns(p), 2.0, float(p)))
    for n1 in (4, 6, 8, 10, 12, 16):
        if n1 > max_gadget:
            continue
        fix, info = aggregation_exclusion(n1)
        instances.append(("gadgets", dict(size=n1, P=math.nan), fix, info["optimum"], info["lower"]))
    for family, params, fix, opt, lower in instances:
        rbsc, blocks = fix.to_rbsc(), srbsc_fix_blocks(fix)
        # opt_proved: the MILP ran and proved its value optimal.  Where it is not run (large instances)
        # the optimum is the closed form of Section 4.5 of the write-up: opt_source says which.
        proved, source = False, "closed form"
        if opt is None or rbsc.n_sets <= 4000:
            (exact, _, info), _ = timed(lambda: milp_rbsc(rbsc, time_limit=300.0))
            proved, source = bool(info.get("status") == 0), "milp"
            assert opt is None or abs(exact - opt) <= 1e-6 * max(1.0, opt), (family, params, exact, opt)
            opt = exact
        charge = lambda cover: fix.cost(fix.first_stage_of(cover))  # noqa: E731
        base = dict(family=family, **params, n=fix.n_sets, N=fix.n_blue_pairs, shared=shared_set_count(rbsc),
                    opt=opt, opt_proved=proved, opt_source=source, lower=lower)
        skip = ("greedy", "lp") if rbsc.n_sets > 10000 else ()  # minutes each on the largest gadget instance
        results = run_algorithms(rbsc, blocks, charge, lambda: threshold_rule_srbsc_fix(fix).cost,
                                 skip=skip, two_limit=two_limit)
        if family == "gadgets" and params["size"] <= wide_gadget:
            # every guess of a finer grid and fourteen budgets: the cheapest cover of all the runs
            res, t = timed(lambda: cmv_rbsc(rbsc, eta=0.5, budgets=WIDE_BUDGETS, objective=charge))
            results["cmvwide"] = (min(charge(run.selection) for run in res.runs), t)
            res, t = timed(lambda: cmv_rbsc(rbsc, eta=1.0, budgets=(0.0,), greedy_candidates=True,
                                            objective=charge, keep_runs=False))
            results["cmvsingle"] = (charge(res.selection), t)
        for name, (cost, seconds) in results.items():
            rows.append(dict(base, algorithm=name, cost=cost, ratio=cost / opt, seconds=seconds))
        print(family, params, f"n={fix.n_sets} N={fix.n_blue_pairs}",
              {name: round(cost / opt, 3) for name, (cost, _) in results.items()}, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", nargs="+", choices=["families", "scenarios", "fix"],
                        default=["families", "scenarios", "fix"])
    parser.add_argument("--seeds", type=int, default=10, help="random instances per number of scenarios")
    parser.add_argument("--time-limit", type=float, default=120.0, help="seconds for the exact MILP (scenarios)")
    parser.add_argument("--max-gadget", type=int, default=16, help="largest n1 of the gadget family (fix)")
    parser.add_argument("--wide-gadget", type=int, default=10, help="largest n1 run with the wide grid (fix)")
    parser.add_argument("--two-limit", type=int, default=600000,
                        help="largest (first-stage sets) x (blue pairs) for which the two-level algorithm with "
                             "budget 0 is run (fix)")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if "families" in args.study:
        frame = study_families()
        frame.to_csv(args.out / "two_stage_families.csv", index=False)
        print(frame.pivot_table(index=["family", "K", "d"], columns="algorithm", values="ratio").round(2))
    if "scenarios" in args.study:
        frame = study_scenarios(args.seeds, args.time_limit)
        frame.to_csv(args.out / "two_stage_scenarios.csv", index=False)
        print(frame.groupby(["scenarios", "algorithm"])["ratio"].mean().unstack().round(3))
    if "fix" in args.study:
        frame = study_fix(args.max_gadget, args.wide_gadget, args.two_limit)
        frame.to_csv(args.out / "fix_families.csv", index=False)
        print(frame.pivot_table(index=["family", "size"], columns="algorithm", values="ratio").round(2))


if __name__ == "__main__":
    main()
