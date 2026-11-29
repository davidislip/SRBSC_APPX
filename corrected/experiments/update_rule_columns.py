"""Recompute the threshold-rule and GREEDY-RBSC columns of committed result files.

The threshold rule and GREEDY-RBSC select every set whose red weight is at most a
threshold.  The committed results were first produced with set weights compared as raw
floating-point sums, so two weights that are equal in exact arithmetic (for instance
1/3 + 4/9 + 2/9 and 3 * 1/3) could fall on different sides of a threshold, and the rules
tried selections that they do not try as stated.  ``srbsc.rbsc.merge_near_ties`` fixes
this.  The instances are generated deterministically from their seeds, so instead of
re-running every method this script regenerates each instance, checks that it is the
instance of the result file (same number of sets, blue pairs, penalty and optimum), and
recomputes the two rules.  The threshold-rule columns (cost, number of sets, running
time) are replaced.  The GREEDY-RBSC columns are replaced only if one of its results
changes; otherwise, including its running time, they are left as they are, as are all
other columns.

Run from the ``corrected`` folder::

    python experiments/update_rule_columns.py --results results
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from run_experiments import cell_seed, generate  # noqa: E402
from srbsc import greedy_rbsc, threshold_rule_srbsc_fix  # noqa: E402
from srbsc.generators import estimate_thesis_penalty  # noqa: E402

OPTIONS = {"n_elem": 10, "p_max": 0.1, "penalty_multiplier": 2.0}
SEED = 20250407
TOL = 1e-7


def _penalty(family: str, n: int, s: int) -> float | None:
    if family != "thesis":
        return None
    penalty_seed = int(cell_seed(SEED, family, n, s, 0).generate_state(1)[0])
    return estimate_thesis_penalty(n, s, replications=30, multiplier=2.0, seed=penalty_seed,
                                   n_elem=OPTIONS["n_elem"], p_max=OPTIONS["p_max"])


def _cell(args) -> list[dict]:
    family, n, s, rows = args
    penalty = _penalty(family, n, s)
    out = []
    for row in rows:
        fix = generate(family, n, s, int(row["rep"]), SEED, penalty, OPTIONS)
        if fix.n_sets != row["n_sets"] or fix.n_blue_pairs != row["blue_pairs"] or abs(fix.mu - row["mu"]) > 1e-9:
            raise AssertionError(f"regenerated instance differs from the result file: {family} {n} {s} {row['rep']}")
        rec = {"n": n, "scenarios": s, "rep": int(row["rep"])}
        rbsc = fix.to_rbsc()
        t = time.perf_counter()
        res = greedy_rbsc(rbsc)
        rec["time_greedy"] = time.perf_counter() - t
        first = fix.first_stage_of(res.selection)
        rec.update(greedy_cover_cost=rbsc.cost(res.selection), greedy_cost=fix.cost(first), greedy_n_sets=len(first),
                   greedy_pruned_cost=fix.cost(fix.first_stage_of(rbsc.prune(res.selection))),
                   greedy_thresholds=res.n_thresholds)
        t = time.perf_counter()
        res = threshold_rule_srbsc_fix(fix)
        rec["time_threshold"] = time.perf_counter() - t
        rec.update(threshold_cost=res.cost, threshold_n_sets=len(res.selection))
        out.append(rec)
    return out


def update(path: Path, family: str, workers: int, scaling: bool = False) -> None:
    frame = pd.read_csv(path, float_precision="round_trip")  # keep the untouched columns bit for bit
    tasks = []
    for (n, s), part in frame.groupby(["n", "scenarios"]):
        tasks.append((family, int(n), int(s), part.to_dict("records")))
    with mp.Pool(workers) as pool:
        new = pd.DataFrame([r for cell in pool.imap_unordered(_cell, tasks) for r in cell])
    merged = frame.merge(new, on=["n", "scenarios", "rep"], suffixes=("", "_new"), validate="one_to_one")
    report = []
    columns = [c for c in new.columns if c not in ("n", "scenarios", "rep") and c in frame.columns]
    greedy_changed = False
    for column in columns:
        if not column.startswith("time_"):
            changed = int((~np.isclose(merged[column], merged[f"{column}_new"], rtol=0, atol=TOL)).sum())
            report.append(f"{column}: {changed} of {len(merged)} rows change")
            greedy_changed |= column.startswith("greedy") and changed > 0
    for column in columns:
        if column.startswith(("threshold", "time_threshold")) or greedy_changed:
            merged[column] = merged[f"{column}_new"]
    if not greedy_changed:
        report.append("GREEDY-RBSC unchanged, its columns are kept")
    merged = merged.drop(columns=[c for c in merged.columns if c.endswith("_new")])
    if "opt" in merged:
        assert (merged["threshold_cost"] >= merged["opt"] - TOL).all()
        assert (merged["threshold_cost"] <= merged["n_sets"] * merged["opt"] + TOL).all()
    if scaling:
        merged["best_known"] = merged[["milp_cost", "lp_cost", "greedy_cost", "threshold_cost"]].min(axis=1)
    merged[frame.columns].to_csv(path, index=False)
    print(f"{path}: " + "; ".join(report))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = parser.parse_args()
    results = Path(args.results)
    update(results / "thesis_family.csv", "thesis", args.workers)
    update(results / "algorithm7_family.csv", "algorithm7", args.workers)
    update(results / "scaling.csv", "thesis", args.workers, scaling=True)


if __name__ == "__main__":
    main()
