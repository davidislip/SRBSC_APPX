"""Run the SRBSC-FIX experiments of the chapter with the corrected, open-source code.

For every generated instance the script records

* the exact optimum, obtained twice (enumeration and the HiGHS mixed-binary extensive form),
* LP-RBSC, GREEDY-RBSC and the threshold rule: the cost of the first-stage decision each
  prescribes, the cost of the raw cover of the reduced RBSC instance, the cost after
  removing redundant sets, and the running time,
* the value of the strengthened LP (a lower bound), and
* the instance parameters and the proved guarantees.

Instances are generated from seeds derived from ``--seed`` and the cell, so results do
not depend on the number of worker processes.

Examples (run from the ``corrected`` folder)::

    python experiments/run_experiments.py --family thesis --out results/thesis_family.csv
    python experiments/run_experiments.py --family algorithm7 --out results/algorithm7_family.csv
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from srbsc import (  # noqa: E402
    greedy_rbsc,
    lp_rbsc,
    solve_srbsc_fix_enumeration,
    solve_srbsc_fix_milp,
    threshold_rule_srbsc_fix,
)
from srbsc.bounds import srbsc_fix_ratios  # noqa: E402
from srbsc.generators import algorithm7_instance, estimate_thesis_penalty, thesis_instance  # noqa: E402

SET_SIZES = [3, 5, 10, 15, 20]
SCENARIO_SIZES = [5, 10, 20, 40]
FAMILY_ID = {"thesis": 1, "algorithm7": 2}
TOL = 1e-7


def cell_seed(base_seed: int, family: str, n_sets: int, n_scenarios: int, stream: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([base_seed, FAMILY_ID[family], n_sets, n_scenarios, stream])


def generate(family: str, n_sets: int, n_scenarios: int, rep: int, base_seed: int, penalty: float | None, options: dict):
    """The ``rep``-th instance of a cell (deterministic in the arguments)."""
    seed = cell_seed(base_seed, family, n_sets, n_scenarios, rep + 1)
    if family == "thesis":
        s_py, s_np = seed.generate_state(2)
        raw = thesis_instance(
            n_sets, n_scenarios, penalty,
            n_elem=options["n_elem"], p_max=options["p_max"],
            py_rng=random.Random(int(s_py)), np_rng=np.random.RandomState(int(s_np)),
        )
        return raw.to_srbsc_fix()
    return algorithm7_instance(
        n_sets, n_scenarios, n_elem=options["n_elem"], p_max=options["p_max"],
        penalty_multiplier=options["penalty_multiplier"], rng=np.random.default_rng(seed),
    )


def evaluate(fix, with_milp: bool = True) -> dict:
    """Run every method on one SRBSC-FIX instance and return a flat record."""
    rec: dict = {
        "n_sets": fix.n_sets,
        "blue_pairs": fix.n_blue_pairs,
        "red_pairs": sum(len(r) for r in fix.reds),
        "max_blue_pairs_per_set": fix.max_blue_pairs_per_set,
        "epsilon": fix.epsilon,
        "mu": fix.mu,
        "do_nothing_cost": fix.do_nothing_cost(),
    }
    rec.update({f"bound_{k}": v for k, v in srbsc_fix_ratios(fix).items()})

    t = time.perf_counter()
    opt, opt_sets = solve_srbsc_fix_enumeration(fix)
    rec["time_enumeration"] = time.perf_counter() - t
    rec["opt"] = opt
    rec["opt_n_sets"] = len(opt_sets)
    rec["opt_is_do_nothing"] = abs(opt - rec["do_nothing_cost"]) <= TOL
    rec["opt_covers_all"] = fix.is_robust_feasible(opt_sets)
    if with_milp:
        t = time.perf_counter()
        milp_opt, _, info = solve_srbsc_fix_milp(fix)
        rec["time_milp"] = time.perf_counter() - t
        rec["milp_opt"] = milp_opt
        rec["milp_nodes"] = info["nodes"]
        rec["milp_rows"] = info["rows"]
        rec["milp_cols"] = info["cols"]
        if abs(milp_opt - opt) > 1e-6 * max(1.0, abs(opt)):
            raise AssertionError(f"exact solvers disagree: enumeration {opt}, MILP {milp_opt}")

    t = time.perf_counter()
    rbsc = fix.to_rbsc()
    rec["time_reduction"] = time.perf_counter() - t
    rec["rbsc_sets"] = rbsc.n_sets
    rec["rbsc_incidences"] = rbsc.incidences

    def record(prefix: str, cover: list[int]) -> None:
        assert rbsc.is_cover(cover), f"{prefix}: not a cover"
        first_stage = fix.first_stage_of(cover)
        rec[f"{prefix}_cover_cost"] = rbsc.cost(cover)
        rec[f"{prefix}_cost"] = fix.cost(first_stage)
        rec[f"{prefix}_n_sets"] = len(first_stage)
        rec[f"{prefix}_pruned_cost"] = fix.cost(fix.first_stage_of(rbsc.prune(cover)))
        assert rec[f"{prefix}_cost"] <= rec[f"{prefix}_cover_cost"] + TOL
        assert rec[f"{prefix}_cost"] >= opt - TOL and rec[f"{prefix}_pruned_cost"] >= opt - TOL

    for prefix, method in (("lp", "highs"), ("lp_ipm", "highs-ipm")):
        t = time.perf_counter()
        res = lp_rbsc(rbsc, method=method)
        rec[f"time_{prefix}"] = time.perf_counter() - t
        rec[f"time_{prefix}_build"] = res.timings["build"]
        rec[f"time_{prefix}_solve"] = res.timings["solve"]
        record(prefix, res.selection)
        rec[f"{prefix}_value"] = res.lp_value
        rec[f"{prefix}_repaired"] = res.n_repaired
        if prefix == "lp":
            rec["lp_rows"] = res.lp_rows
            rec["lp_cols"] = res.lp_cols
            rec["lp_high_degree_blues"] = res.n_high_degree_blues
        assert res.lp_value <= opt + 1e-6 * max(1.0, opt), "LP value exceeds the optimum"
        assert res.cost <= res.guarantee * res.lp_value + 1e-6, "LP-RBSC guarantee violated"

    t = time.perf_counter()
    res = greedy_rbsc(rbsc)
    rec["time_greedy"] = time.perf_counter() - t
    record("greedy", res.selection)
    rec["greedy_thresholds"] = res.n_thresholds
    assert res.cost <= res.guarantee * opt + 1e-6, "GREEDY-RBSC guarantee violated"

    t = time.perf_counter()
    res = threshold_rule_srbsc_fix(fix)
    rec["time_threshold"] = time.perf_counter() - t
    rec["threshold_cost"] = res.cost
    rec["threshold_n_sets"] = len(res.selection)
    assert opt - TOL <= res.cost <= fix.n_sets * opt + TOL, "threshold-rule guarantee violated"
    return rec


def run_cell(args) -> list[dict]:
    family, n_sets, n_scenarios, reps, base_seed, options, with_milp = args
    penalty = None
    if family == "thesis":
        penalty_seed = int(cell_seed(base_seed, family, n_sets, n_scenarios, 0).generate_state(1)[0])
        penalty = estimate_thesis_penalty(
            n_sets, n_scenarios, replications=30, multiplier=options["penalty_multiplier"],
            seed=penalty_seed, n_elem=options["n_elem"], p_max=options["p_max"],
        )
    records = []
    for rep in range(reps):
        fix = generate(family, n_sets, n_scenarios, rep, base_seed, penalty, options)
        rec = {"family": family, "n": n_sets, "scenarios": n_scenarios, "rep": rep}
        rec.update(evaluate(fix, with_milp=with_milp))
        records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=sorted(FAMILY_ID), required=True)
    parser.add_argument("--out", required=True, help="CSV file to write")
    parser.add_argument("--reps", type=int, default=30, help="instances per cell (default 30)")
    parser.add_argument("--seed", type=int, default=20250407)
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--sets", type=int, nargs="+", default=SET_SIZES)
    parser.add_argument("--scenarios", type=int, nargs="+", default=SCENARIO_SIZES)
    parser.add_argument("--n-elem", type=int, default=10)
    parser.add_argument("--p-max", type=float, default=0.1)
    parser.add_argument("--penalty-multiplier", type=float, default=2.0)
    parser.add_argument("--no-milp", action="store_true", help="skip the MILP solve (enumeration only)")
    args = parser.parse_args()

    options = {"n_elem": args.n_elem, "p_max": args.p_max, "penalty_multiplier": args.penalty_multiplier}
    cells = [(args.family, n, s, args.reps, args.seed, options, not args.no_milp)
             for n in args.sets for s in args.scenarios]
    cells.sort(key=lambda c: -(c[1] * c[2]))  # largest cells first, for better load balance
    start = time.time()
    records: list[dict] = []
    with mp.Pool(args.workers) as pool:
        for done, cell_records in enumerate(pool.imap_unordered(run_cell, cells), 1):
            records.extend(cell_records)
            first = cell_records[0]
            print(f"[{time.time() - start:7.0f}s] cell n={first['n']:>2} scenarios={first['scenarios']:>2} "
                  f"done ({done}/{len(cells)})", flush=True)
    frame = pd.DataFrame(records).sort_values(["n", "scenarios", "rep"]).reset_index(drop=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(f"wrote {len(frame)} rows to {out} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
