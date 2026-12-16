"""Shared pieces of the follow-up studies S1 to S9 (Section 8 of the write-up).

* ``run_tasks``: a pool of worker processes whose results are appended to a file as they
  arrive, so that an interrupted run continues where it stopped;
* ``chapter_instance``: the SRBSC-FIX instances of the corrected chapter (same generator and
  seeds), for any number of sets and scenarios and any penalty multiplier;
* ``robust_version`` and ``skewed_probabilities``: the variants used in S4 and S8;
* ``fix_methods``: GREEDY-RBSC, LP-RBSC, the threshold rule and the configurations of
  Algorithm 1 on one SRBSC-FIX or RRBSC instance, under the protocol of the pilot.

Protocol (as in the pilot, Section 7.1 of the write-up): every algorithm keeps, among the
covers it builds, the one that is cheapest in the reduced instance, and is charged the
objective value of the first-stage sets of that cover (column ``cost``).  ``fs_cost`` is the
smallest objective value over all the covers the algorithm built.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORRECTED = ROOT.parent / "corrected"
sys.path[:0] = [str(ROOT), str(CORRECTED), str(CORRECTED / "experiments"), str(HERE)]

import run_experiments as chapter  # noqa: E402  (the chapter's experiment script: generator and seeds)
from srbsc import SRBSCFix, greedy_rbsc, lp_rbsc, threshold_rule_srbsc_fix  # noqa: E402
from srbsc.generators import estimate_thesis_penalty  # noqa: E402
from srbsc.greedy_rbsc import degree_cap, low_deg  # noqa: E402

from cmv_rbsc import cmv_rbsc  # noqa: E402

BASE_SEED = 20250407
TOL = 1e-7
DEFAULT_WORKERS = max(1, (os.cpu_count() or 2) - 1)

CMV_CONFIGS = {
    "cmv_th": dict(eta=1.0, budgets=("theory",)),
    "cmv0": dict(eta=1.0, budgets=(0.0,)),
    "cmvgrid": dict(eta=0.25, budgets=(0.0, 0.25, 1.0, "theory")),
}
GRID_BUDGET_LABELS = {0.0: "b0", 0.25: "b025", 1.0: "b1"}


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


# --------------------------------------------------------------------------- restartable pool
def run_tasks(tasks: list[dict], worker, out: Path, workers: int = DEFAULT_WORKERS, every: int = 10) -> pd.DataFrame:
    """Run ``worker(task) -> list of row dicts`` for every task and write the rows to the CSV file ``out``.

    Each task is a dict with a unique string ``"key"``.  Finished tasks are appended to
    ``<out>.part.jsonl`` as they arrive; a rerun skips the keys found there, so an interrupted
    run continues where it stopped.  When every task is done the rows are written to ``out``
    in the order of ``tasks`` and the partial file is removed.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part.jsonl")
    done: dict[str, list[dict]] = {}
    if part.exists():
        for line in part.read_text().splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:  # a line cut off by an interruption
                continue
            done[entry["key"]] = entry["rows"]
    todo = [t for t in tasks if t["key"] not in done]
    print(f"{out.name}: {len(tasks)} tasks, {len(tasks) - len(todo)} already done, {workers} workers", flush=True)
    t0 = time.perf_counter()
    if todo:
        with mp.Pool(workers) as pool, part.open("a") as handle:
            for i, (key, rows) in enumerate(pool.imap_unordered(_call, [(worker, t) for t in todo], chunksize=1), 1):
                done[key] = rows
                handle.write(json.dumps({"key": key, "rows": rows}) + "\n")
                handle.flush()
                if i % every == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)} tasks, {time.perf_counter() - t0:.0f} s", flush=True)
    frame = pd.DataFrame([row for t in tasks for row in done[t["key"]]])
    frame["workers"] = workers
    frame.to_csv(out, index=False)
    part.unlink(missing_ok=True)
    print(f"wrote {out} ({len(frame)} rows)", flush=True)
    return frame


def _call(args):
    worker, task = args
    return task["key"], worker(task)


# --------------------------------------------------------------------------- instances
def chapter_instance(family: str, n: int, scenarios: int, rep: int, multiplier: float = 2.0, n_elem: int = 10) -> SRBSCFix:
    """The ``rep``-th instance of a cell of the chapter's experiments (Family T: ``"thesis"``, Family A: ``"algorithm7"``).

    With ``multiplier = 2`` and ``n_elem = 10`` these are the instances of the chapter.  For
    Family T the penalty is ``multiplier`` times the average number of red elements of a base
    set, estimated from 30 replications with the chapter's seed for the cell, so another
    multiplier changes the penalty and nothing else.  For Family A the generator computes the
    penalty from the instance; another multiplier changes the penalty of the same instance.
    """
    options = {"n_elem": n_elem, "p_max": 0.1, "penalty_multiplier": multiplier}
    penalty = None
    if family == "thesis":
        seed = int(chapter.cell_seed(BASE_SEED, family, n, scenarios, 0).generate_state(1)[0])
        penalty = estimate_thesis_penalty(n, scenarios, replications=30, multiplier=multiplier, seed=seed,
                                          n_elem=n_elem, p_max=0.1)
    return chapter.generate(family, n, scenarios, rep, BASE_SEED, penalty, options)


CHAPTER_RESULTS = {"thesis": "thesis_family.csv", "algorithm7": "algorithm7_family.csv"}


def chapter_tasks(families, reps: int, sets=None, scenarios=None) -> list[dict]:
    """The first ``reps`` instances of every cell of the chapter's experiments, with the chapter's record.

    Each task has the cell, the exact optimum ``opt`` and the costs of LP-RBSC, GREEDY-RBSC and
    the threshold rule as recorded for the chapter (``corrected/results``).
    """
    tasks = []
    for family in families:
        frame = pd.read_csv(CORRECTED / "results" / CHAPTER_RESULTS[family], float_precision="round_trip")
        frame = frame[frame["rep"] < reps]
        if sets is not None:
            frame = frame[frame["n"].isin(sets)]
        if scenarios is not None:
            frame = frame[frame["scenarios"].isin(scenarios)]
        for r in frame.itertuples():
            tasks.append(dict(key=f"{family}-{r.n}-{r.scenarios}-{r.rep}", family=family, n=int(r.n),
                              scenarios=int(r.scenarios), rep=int(r.rep), n_sets=int(r.n_sets),
                              blue_pairs=int(r.blue_pairs), opt=float(r.opt), lp_cost=float(r.lp_cost),
                              lp_value=float(r.lp_value), greedy_cost=float(r.greedy_cost),
                              threshold_cost=float(r.threshold_cost)))
    return tasks


def recorded_instance(task: dict) -> SRBSCFix:
    """The instance of a task of ``chapter_tasks``, checked against the chapter's record."""
    fix = chapter_instance(task["family"], task["n"], task["scenarios"], task["rep"])
    if fix.n_sets != task["n_sets"] or fix.n_blue_pairs != task["blue_pairs"]:
        raise AssertionError(f"instance {task['key']} does not match the chapter's record")
    return fix


def robust_version(fix: SRBSCFix, rng: random.Random) -> SRBSCFix:
    """The instance as an RRBSC instance: no penalty, every blue pair must be covered.

    A blue pair that lies in no first-stage set is put into one set drawn at random, as in the
    helper of the chapter's tests.
    """
    sets = [[set(m) for m in per_scenario] for per_scenario in fix.sets]
    for xi in range(fix.n_scenarios):
        for b in fix.blues[xi]:
            if not any(b in sets[j][xi] for j in range(fix.n_sets)):
                sets[rng.randrange(fix.n_sets)][xi].add(b)
    return SRBSCFix(fix.probs, fix.reds, fix.blues, sets, math.inf)


def skewed_probabilities(fix: SRBSCFix, rng: random.Random, power: float) -> SRBSCFix:
    """The same instance with scenario probabilities proportional to ``u^power + 0.001`` for uniform ``u``.

    ``power = 0`` leaves the instance as it is.  The penalty ``mu`` is kept, so the penalty of a
    blue pair, ``mu p_xi``, and the weight of a red pair, ``p_xi``, change together.
    """
    if power == 0:
        return fix
    p = np.array([rng.random() ** power + 1e-3 for _ in range(fix.n_scenarios)])
    return SRBSCFix(p / p.sum(), fix.reds, fix.blues, fix.sets, fix.mu)


# --------------------------------------------------------------------------- the algorithms on SRBSC-FIX / RRBSC
def fix_methods(fix: SRBSCFix, *, configs=CMV_CONFIGS, lp_method: str = "highs", skip=(), details: bool = False) -> dict:
    """Run every algorithm on one SRBSC-FIX or RRBSC instance; returns ``{name: record}``.

    A record has ``cost`` (objective value of the first-stage sets of the cover that is
    cheapest in the reduced instance), ``fs_cost`` (smallest objective value over the covers
    built), ``covers`` (number of covers built) and ``seconds``.  For LP-RBSC it also has
    ``lp_value`` (a lower bound on the optimum) and the size of the linear program; for the
    configurations of Algorithm 1 the number of linear programs solved and, with ``details``,
    statistics of the rounds and the best cost of every budget of the grid.
    """
    rbsc = fix.to_rbsc()
    first_stage_cost = lambda cover: fix.cost(fix.first_stage_of(cover))  # noqa: E731
    out: dict[str, dict] = {"_instance": dict(rbsc_sets=rbsc.n_sets, rbsc_reds=rbsc.n_reds, rbsc_blues=rbsc.n_blues)}
    if "greedy" not in skip:
        res, t = timed(lambda: greedy_rbsc(rbsc))
        rec = dict(cost=first_stage_cost(res.selection), seconds=t, covers=res.n_thresholds)
        if details:
            cap = degree_cap(rbsc)
            covers = [low_deg(rbsc, float(x), cap) for x in sorted(set(float(w) for w in rbsc.weight_levels))]
            covers = [c for c in covers if c is not None]
            rec.update(fs_cost=min(first_stage_cost(c) for c in covers), covers=len(covers))
        out["greedy"] = rec
    if "lp" not in skip:
        res, t = timed(lambda: lp_rbsc(rbsc, method=lp_method))
        out["lp"] = dict(cost=first_stage_cost(res.selection), seconds=t, covers=1, lp_value=res.lp_value,
                         lp_rows=res.lp_rows, lp_cols=res.lp_cols)
    if "threshold" not in skip:
        res, t = timed(lambda: threshold_rule_srbsc_fix(fix))
        out["threshold"] = dict(cost=res.cost, seconds=t, covers=res.n_candidates)
    for name, options in configs.items():
        if name in skip:
            continue
        res, t = timed(lambda: cmv_rbsc(rbsc, **options))
        assert rbsc.is_cover(res.selection)
        costs = [first_stage_cost(run.selection) for run in res.runs]
        rec = dict(cost=first_stage_cost(res.selection), fs_cost=min(costs), cover_cost=res.cost, seconds=t,
                   covers=len(res.runs), lps=res.lps_solved, guesses=len(res.thetas))
        if details:
            steps = [s for run in res.runs for s in run.steps]
            rec.update(
                rounds=len(steps),
                multi_set_rounds=sum(1 for s in steps if len(s.sets) >= 2),
                max_bundle=max((s.bundle_size for s in steps), default=0),
                mean_bundle=float(np.mean([s.bundle_size for s in steps])) if steps else 0.0,
                best_theta=res.best_theta, best_budget=res.best_budget,
                best_rounds=len(res.best_run.steps),
                best_multi_set_rounds=sum(1 for s in res.best_run.steps if len(s.sets) >= 2),
            )
            if len(options.get("budgets", ())) > 1:
                # cheapest cover (in the reduced instance) and best objective value of every budget
                by_budget: dict[str, list] = {}
                for run, c in zip(res.runs, costs):
                    by_budget.setdefault(GRID_BUDGET_LABELS.get(run.budget, "bth"), []).append((run.cost, c))
                for label, pairs in by_budget.items():
                    cheapest = min(range(len(pairs)), key=lambda i: (pairs[i][0], i))  # the first of the cheapest covers
                    rec[f"{label}_cost"] = pairs[cheapest][1]
                    rec[f"{label}_fs_cost"] = min(c for _, c in pairs)
        out[name] = rec
    return out


def long_rows(base: dict, results: dict) -> list[dict]:
    """One row per algorithm (long format) from the output of ``fix_methods``."""
    base = dict(base, **results.get("_instance", {}))
    return [dict(base, algorithm=name, **rec) for name, rec in results.items() if not name.startswith("_")]
