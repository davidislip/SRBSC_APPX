"""Scaling experiment: instances with more first-stage sets than enumeration can handle.

On the grid of the main experiments the optimum can be found in a fraction of a second
by enumerating the 2^n selections of first-stage sets.  This script looks at larger
numbers of sets (thesis instance family), where the only exact method available here is
the mixed-binary extensive form, solved with HiGHS under a time limit.  For every
instance it records the MILP incumbent, bound, status and time, and the cost and time
of LP-RBSC, GREEDY-RBSC and the threshold rule.

Run from the ``corrected`` folder::

    python experiments/run_scaling.py --out results/scaling.csv
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from run_experiments import cell_seed, generate  # noqa: E402
from srbsc import greedy_rbsc, lp_rbsc, solve_srbsc_fix_milp, threshold_rule_srbsc_fix  # noqa: E402
from srbsc.generators import estimate_thesis_penalty  # noqa: E402

OPTIONS = {"n_elem": 10, "p_max": 0.1, "penalty_multiplier": 2.0}


def run_instance(args) -> dict:
    n_sets, n_scenarios, rep, base_seed, time_limit = args
    penalty_seed = int(cell_seed(base_seed, "thesis", n_sets, n_scenarios, 0).generate_state(1)[0])
    penalty = estimate_thesis_penalty(n_sets, n_scenarios, replications=30, multiplier=2.0, seed=penalty_seed)
    fix = generate("thesis", n_sets, n_scenarios, rep, base_seed, penalty, OPTIONS)
    rec = {"n": n_sets, "scenarios": n_scenarios, "rep": rep, "n_sets": fix.n_sets,
           "blue_pairs": fix.n_blue_pairs, "mu": fix.mu}

    t = time.perf_counter()
    milp_cost, _, info = solve_srbsc_fix_milp(fix, time_limit=time_limit)
    rec.update(time_milp=time.perf_counter() - t, milp_cost=milp_cost, milp_bound=info["dual_bound"],
               milp_optimal=info["status"] == 0, milp_nodes=info["nodes"])

    rbsc = fix.to_rbsc()
    t = time.perf_counter()
    res = lp_rbsc(rbsc, method="highs-ipm")
    rec.update(time_lp=time.perf_counter() - t, lp_cost=fix.cost(fix.first_stage_of(res.selection)),
               lp_value=res.lp_value, lp_rows=res.lp_rows)
    t = time.perf_counter()
    res = greedy_rbsc(rbsc)
    rec.update(time_greedy=time.perf_counter() - t, greedy_cost=fix.cost(fix.first_stage_of(res.selection)))
    t = time.perf_counter()
    res = threshold_rule_srbsc_fix(fix)
    rec.update(time_threshold=time.perf_counter() - t, threshold_cost=res.cost)

    rec["best_known"] = min(rec["milp_cost"], rec["lp_cost"], rec["greedy_cost"], rec["threshold_cost"])
    rec["best_bound"] = max(rec["milp_bound"], rec["lp_value"])
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sets", type=int, nargs="+", default=[30, 40])
    parser.add_argument("--scenarios", type=int, nargs="+", default=[20, 40])
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--time-limit", type=float, default=180.0)
    parser.add_argument("--seed", type=int, default=20250407)
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = parser.parse_args()
    tasks = [(n, s, rep, args.seed, args.time_limit) for n in args.sets for s in args.scenarios for rep in range(args.reps)]
    tasks.sort(key=lambda t: -(t[0] * t[1]))
    start = time.time()
    records = []
    with mp.Pool(args.workers) as pool:
        for done, rec in enumerate(pool.imap_unordered(run_instance, tasks), 1):
            records.append(rec)
            print(f"[{time.time() - start:6.0f}s] n={rec['n']} scenarios={rec['scenarios']} rep={rec['rep']} "
                  f"milp {'optimal' if rec['milp_optimal'] else 'time limit'} in {rec['time_milp']:.0f}s "
                  f"({done}/{len(tasks)})", flush=True)
    frame = pd.DataFrame(records).sort_values(["n", "scenarios", "rep"]).reset_index(drop=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(f"wrote {len(frame)} rows to {out} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
