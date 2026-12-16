"""S7: the analysis in situ.  Where the proof of Theorem 3.5 is loose on actual runs.

Algorithm 1 is run with the guess equal to the exact optimum, for the budgets 0, 1/4, 1 and
that of the theorem, on the pilot's instances of Families T and A (first ten of every cell)
and on the pilot's planted instances.  With this guess every round has to satisfy the
inequalities of Lemmas 3.2 to 3.4; the file records how much room each of them leaves.

For the round that covers ``b`` of ``u`` uncovered blue elements at red weight ``w`` in bin
``t`` (lower end ``rho``), with a bundle of ``|N|`` sets, LP value ``V`` and expectations
``E_red``, ``E_blue`` of the rounding, the progress ratio is ``w u / (Theta b)`` and Lemma 3.4
bounds it by ``A~``.  The quotient ``A~ / (w u / (Theta b))`` is the product of five factors,
each at least one:

``f_derand``  ``(E_red / E_blue) / (w / b)``: the derandomised rounding (and the pruning of the
              round) against the ratio of the expectations;
``f_cover``   ``E_blue / ((1 - 1/e) V)``: the coverage of the rounding against ``1 - 1/e``;
``f_red``     ``min{2 rho |N|, 2 sqrt(2 Theta rho |N|)} / E_red``: the expected red weight against
              its bound (Lemma 3.3);
``f_lp``      ``(V / rho) / (u / (Theta L))``: the value of the best linear program against the
              bound of Lemma 3.2;
``f_degree``  ``max_t min{2 d_t, 2 sqrt(2 Theta d_t / rho_t)} / min{2 |N|, 2 sqrt(2 Theta |N| / rho)}``:
              the size of the bundle against the degree bound of the worst bin.

One row per run with the geometric means of the factors over its rounds, the largest progress
ratio, ``A~``, the sum of ``b / u`` over the rounds against ``H(k)``, and the three parts of
the cost bound of Theorem 3.5 against what the run paid for them.

Run from the ``cmv_study`` folder::

    python experiments/run_s7_in_situ.py --out results/s7_in_situ.csv
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from followup_common import DEFAULT_WORKERS, ROOT, chapter_tasks, recorded_instance, run_tasks
from srbsc import harmonic

from cmv_rbsc import cmv_cover, shared_set_count, theory_budget
from families import planted_min_union

BUDGETS = (0.0, 0.25, 1.0, "theory")
E1 = 1.0 - 1.0 / math.e
PLANTED = ROOT / "results" / "structured_planted.csv"


def describe(rbsc, opt: float, budget) -> dict:
    """One run of Algorithm 1 with the guess ``opt``, and the slack of every inequality of the analysis."""
    kept = [s for s in range(rbsc.n_sets) if rbsc.set_blues[s] and rbsc.set_weights[s] <= opt * (1 + 1e-12)]
    scales = max(1, math.ceil(math.log2(max(len(kept), 1))))
    value = theory_budget(shared_set_count(rbsc, kept), scales, rbsc.n_blues) if budget == "theory" else float(budget)
    run = cmv_cover(rbsc, opt, value)
    assert run is not None and run.n_scales == scales and run.passes_test()
    theta, big_l = run.theta, run.n_scales
    low = {b.index: b.r_low for b in run.bins}

    def degree_term(size: int, rho: float) -> float:
        return min(2.0 * size, 2.0 * math.sqrt(2.0 * theta * size / rho))

    a_tilde = big_l / E1 * max((degree_term(b.degree_cap, b.r_low) for b in run.bins if b.sets), default=0.0)
    factors = {name: [] for name in ("f_derand", "f_cover", "f_red", "f_lp", "f_degree")}
    ratios, harmonic_used = [], 0.0
    for s in run.steps:
        rho, u, b = low[s.bin_index], s.uncovered_before, s.new_blues
        harmonic_used += b / u
        ratio = s.red_weight * u / (theta * b)
        ratios.append(ratio)
        if s.red_weight <= 0 or s.expected_red <= 0:
            continue  # a round without red weight: the quotients are not defined
        f = dict(
            f_derand=(s.expected_red / s.expected_blue) / (s.red_weight / b),
            f_cover=s.expected_blue / (E1 * s.lp_value),
            f_red=degree_term(s.bundle_size, rho) * rho / s.expected_red,
            f_lp=(s.lp_value / rho) / (u / (theta * big_l)),
            f_degree=a_tilde * E1 / big_l / degree_term(s.bundle_size, rho),
        )
        assert all(v >= 1 - 1e-6 for v in f.values()), f
        assert abs(math.prod(f.values()) * ratio / a_tilde - 1.0) <= 1e-6
        for name, v in f.items():
            factors[name].append(v)
    k = rbsc.n_blues
    rec = dict(
        budget=str(budget), budget_value=value, scales=big_l, kept=len(kept), blues=k, harmonic=harmonic(k),
        cost=run.cost, certified=run.certified_bound(), excluded=run.excluded_weight, light=run.light_weight,
        round_weight=sum(s.red_weight for s in run.steps), rounds=len(run.steps),
        multi_set_rounds=sum(1 for s in run.steps if len(s.sets) >= 2), lps=run.lps_solved,
        a_tilde=a_tilde, bound=opt * (value + 1.0 + a_tilde * harmonic(k)),
        max_ratio=max(ratios, default=0.0), harmonic_used=harmonic_used, rounds_with_factors=len(factors["f_lp"]),
    )
    for name, values in factors.items():
        rec[name] = float(np.exp(np.mean(np.log(values)))) if values else float("nan")
    return rec


def run_one(task: dict) -> list[dict]:
    if task["family"] == "planted":
        rng = random.Random(1000 * task["vertices"] + task["seed"])
        rbsc, _ = planted_min_union(rng, task["vertices"], task["edge_prob"], task["planted"], task["n_blues"])
        base = dict(family="planted", n=task["vertices"], scenarios=1, rep=task["seed"], opt=task["opt"])
    else:
        rbsc = recorded_instance(task).to_rbsc()
        base = {k: task[k] for k in ("family", "n", "scenarios", "rep", "opt")}
    base.update(sets=rbsc.n_sets)
    return [dict(base, **describe(rbsc, task["opt"], budget)) for budget in BUDGETS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "s7_in_situ.csv")
    args = parser.parse_args()
    tasks = chapter_tasks(["thesis", "algorithm7"], args.reps)
    planted = pd.read_csv(PLANTED)
    planted = planted[planted["algorithm"] == "greedy"]
    assert planted["opt_proved"].all()
    for r in planted.itertuples():
        tasks.append(dict(key=f"planted-{r.vertices}-{r.seed}", family="planted", vertices=int(r.vertices),
                          edge_prob=float(r.edge_prob), planted=int(r.planted), n_blues=int(r.blues), seed=int(r.seed),
                          opt=float(r.opt)))
    frame = run_tasks(tasks, run_one, args.out, workers=args.workers, every=50)
    frame["ratio"] = frame["cost"] / frame["opt"]
    frame["bound_ratio"] = frame["bound"] / frame["opt"]
    columns = ["ratio", "bound_ratio", "a_tilde", "max_ratio", "harmonic_used", "harmonic", "f_derand", "f_cover",
               "f_red", "f_lp", "f_degree"]
    print(frame.groupby(["family", "budget"])[columns].median().round(2).to_string())


if __name__ == "__main__":
    main()
