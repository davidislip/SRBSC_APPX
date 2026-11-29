"""Before/after comparison on the thesis instance distribution.

For every instance of the thesis family (the same instances as
``run_experiments.py --family thesis``) this script runs

* the *original* code paths, imported unchanged from ``../rbsc.py``:
  ``LowDeg2`` (GREEDY-RBSC) and ``FormAugmentedProblem`` +
  ``CarrApproximationAlgorithm`` (LP-RBSC rounding), and
* the corrected implementations in ``srbsc``,

and records their costs next to the exact optimum.

The original LP was solved with Gurobi.  Here the same linear program (the constraint
set of ``DeterministicRedBlueAugmented``, including its unweighted version of the
"cheapest set" bound) is solved with HiGHS and its solution is handed to the original
rounding routine.  An LP usually has several optimal solutions, so individual numbers
need not coincide with those in the thesis, but the behaviour of the rounding code is
reproduced exactly.

Run from the ``corrected`` folder::

    python experiments/compare_published.py --out results/published_vs_corrected.csv
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import multiprocessing as mp
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from run_experiments import SCENARIO_SIZES, SET_SIZES, cell_seed  # noqa: E402
from srbsc import greedy_rbsc, lp_rbsc, solve_srbsc_fix_enumeration  # noqa: E402
from srbsc.generators import estimate_thesis_penalty, thesis_instance  # noqa: E402

ORIGINAL = HERE.parents[2] / "rbsc.py"


def load_original_module():
    """Import the thesis code ``rbsc.py`` unchanged; Gurobi and seaborn are stubbed if absent
    (the functions used here need neither)."""
    import matplotlib

    matplotlib.use("Agg")
    for name in ("gurobipy", "seaborn"):
        if importlib.util.find_spec(name) is None:
            stub = types.ModuleType(name)
            stub.GRB = types.SimpleNamespace()
            sys.modules[name] = stub
    spec = importlib.util.spec_from_file_location("rbsc_original", ORIGINAL)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # do not leave a .pyc next to the original file
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def original_lp_solution(reds: dict, blues: dict, augmented: dict, weights: dict) -> dict:
    """Solve the LP of ``DeterministicRedBlueAugmented`` (rbsc.py:88-126) with HiGHS.

    Constraints, as in the original: x in [0, 1]; y >= 0; for every blue b,
    sum_r y_r >= min_{S contains b} |S & R| (a count, not a weight); for every red r and
    blue b sharing a set, y_r >= sum of x over the sets containing both; y_r >= x_S for
    every red r of S; and every blue covered.  Rows that are implied by others are not
    written out, which leaves the feasible region unchanged.
    """
    red_index = {r: i for i, r in enumerate(reds)}
    labels = list(augmented)
    n_x, n_r = len(labels), len(red_index)
    rows, cols, vals, lower = [], [], [], []
    row = 0
    pairs: dict = {}
    cover: dict = {b: [] for b in blues}
    fewest_reds = {b: np.inf for b in blues}
    for t, label in enumerate(labels):
        members = set(augmented[label])
        set_reds = [e for e in members if e in red_index]
        set_blues = [e for e in members if e in blues]
        for b in set_blues:
            cover[b].append(t)
            fewest_reds[b] = min(fewest_reds[b], len(set_reds))
            for r in set_reds:
                pairs.setdefault((r, b), []).append(t)
        if not set_blues:  # y_r >= x_S is implied by the pair rows for sets that contain a blue
            for r in set_reds:
                rows += [row, row]
                cols += [n_x + red_index[r], t]
                vals += [1.0, -1.0]
                lower.append(0.0)
                row += 1
    for (r, _b), members in pairs.items():
        rows.append(row)
        cols.append(n_x + red_index[r])
        vals.append(1.0)
        rows.extend([row] * len(members))
        cols.extend(members)
        vals.extend([-1.0] * len(members))
        lower.append(0.0)
        row += 1
    for b in blues:
        rows.extend([row] * len(cover[b]))
        cols.extend(cover[b])
        vals.extend([1.0] * len(cover[b]))
        lower.append(1.0)
        row += 1
    rows.extend([row] * n_r)  # the original adds one such row per blue; only the largest binds
    cols.extend(range(n_x, n_x + n_r))
    vals.extend([1.0] * n_r)
    lower.append(float(max(fewest_reds.values())))
    row += 1
    A = csr_matrix((vals, (rows, cols)), shape=(row, n_x + n_r))
    c = np.concatenate([np.zeros(n_x), [weights[r] for r in reds]])
    bounds = [(0, 1)] * n_x + [(0, None)] * n_r
    res = linprog(c, A_ub=-A, b_ub=-np.asarray(lower), bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return {r: float(res.x[n_x + i]) for r, i in red_index.items()}


def quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


def run_cell(args) -> list[dict]:
    n_sets, n_scenarios, reps, base_seed = args
    original = load_original_module()
    penalty_seed = int(cell_seed(base_seed, "thesis", n_sets, n_scenarios, 0).generate_state(1)[0])
    penalty = estimate_thesis_penalty(n_sets, n_scenarios, replications=30, multiplier=2.0, seed=penalty_seed)
    records = []
    for rep in range(reps):
        s_py, s_np = cell_seed(base_seed, "thesis", n_sets, n_scenarios, rep + 1).generate_state(2)
        raw = thesis_instance(
            n_sets, n_scenarios, penalty, py_rng=random.Random(int(s_py)), np_rng=np.random.RandomState(int(s_np))
        )
        reds, blues, sets, weights = raw.extensive_reds, raw.extensive_blues, raw.scenario_sets, raw.weights
        fix = raw.to_srbsc_fix()
        opt, _ = solve_srbsc_fix_enumeration(fix)
        rec = {
            "n": n_sets, "scenarios": n_scenarios, "rep": rep, "n_sets": fix.n_sets, "mu": fix.mu,
            "blue_pairs": fix.n_blue_pairs, "opt": opt, "do_nothing_cost": fix.do_nothing_cost(),
        }

        # --- original GREEDY-RBSC (rbsc.LowDeg2), unchanged
        cover, cost = quiet(original.LowDeg2, reds, blues, sets, weights)
        rec["published_greedy_cost"] = float(cost)
        rec["published_greedy_is_do_nothing"] = abs(float(cost) - rec["do_nothing_cost"]) < 1e-9
        covered = {e for label in cover for e in sets[label] if e in blues}
        rec["published_greedy_uncovered"] = len(blues) - len(covered)

        # --- original LP-RBSC rounding (rbsc.FormAugmentedProblem + rbsc.CarrApproximationAlgorithm), unchanged
        augmented = original.FormAugmentedProblem(reds, blues, sets)
        y = original_lp_solution(reds, blues, augmented, weights)
        selected_reds, selected_sets, _ = quiet(original.CarrApproximationAlgorithm, reds, blues, augmented, y)
        rec["published_lp_cost"] = float(sum(weights[r] for r in selected_reds))  # what the notebook records
        covered = {e for label in selected_sets for e in augmented[label] if e in blues}
        rec["published_lp_uncovered"] = len(blues) - len(covered)
        n_aug = len(augmented)
        degree = {b: 0 for b in blues}
        for label in augmented:
            for e in augmented[label]:
                if e in degree:
                    degree[e] += 1
        last_blue = [e for e in augmented[list(augmented)[-1]] if e in blues]
        rec["high_degree_blues"] = sum(d > n_aug ** 0.5 + 1e-4 for d in degree.values())
        rec["last_blue_is_high_degree"] = bool(last_blue and degree[last_blue[0]] > n_aug ** 0.5 + 1e-4)

        # --- corrected implementations on the same instance
        rbsc = fix.to_rbsc()
        res = greedy_rbsc(rbsc)
        rec["corrected_greedy_cover_cost"] = res.cost
        rec["corrected_greedy_cost"] = fix.cost(fix.first_stage_of(res.selection))
        res = lp_rbsc(rbsc)
        rec["corrected_lp_cover_cost"] = res.cost
        rec["corrected_lp_cost"] = fix.cost(fix.first_stage_of(res.selection))
        rec["corrected_lp_repaired"] = res.n_repaired
        records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20250407)
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--sets", type=int, nargs="+", default=SET_SIZES)
    parser.add_argument("--scenarios", type=int, nargs="+", default=SCENARIO_SIZES)
    args = parser.parse_args()
    cells = [(n, s, args.reps, args.seed) for n in args.sets for s in args.scenarios]
    cells.sort(key=lambda c: -(c[0] * c[1]))
    start = time.time()
    records: list[dict] = []
    with mp.Pool(args.workers) as pool:
        for done, cell_records in enumerate(pool.imap_unordered(run_cell, cells), 1):
            records.extend(cell_records)
            print(f"[{time.time() - start:7.0f}s] cell n={cell_records[0]['n']:>2} "
                  f"scenarios={cell_records[0]['scenarios']:>2} done ({done}/{len(cells)})", flush=True)
    frame = pd.DataFrame(records).sort_values(["n", "scenarios", "rep"]).reset_index(drop=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(f"wrote {len(frame)} rows to {out} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
