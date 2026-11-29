"""LP-RBSC: the LP-rounding algorithm of Carr, Doddi, Konjevod and Marathe (2000).

The algorithm, for a weighted RBSC instance:

1. *Single-blue transform.*  Sets without blue elements are dropped and every other set
   ``S`` is replaced by one copy ``S_b = (S & R) | {b}`` per blue element ``b`` of ``S``.
   The transformed family has ``I = sum_S |S & B|`` sets (the set-blue incidences).
2. *Strengthened LP.*  Minimise ``sum_r q_r y_r`` subject to

   * ``sum_{T contains b} x_T >= 1`` for every blue ``b``;
   * ``y_r >= sum_{T contains r and b} x_T`` for every red ``r`` and blue ``b`` that share
     a set (this implies ``y_r >= x_T`` for every red of ``T``);
   * ``sum_r q_r y_r >= max_b min_{T contains b} q(T & R)``.

3. *Rounding.*  Pay for every red with ``y_r >= 1/sqrt(I)`` and select every set all of
   whose reds are paid for.  Every blue contained in at most ``sqrt(I)`` sets is now
   covered.
4. *Repair.*  For each blue that is still uncovered add the cheapest set containing it.

The returned cover costs at most ``2 sqrt(I)`` times the LP value, hence at most
``2 sqrt(I)`` times the optimum (Lemma A of the corrected chapter, where ``I`` is
written I-hat).

Differences from the implementation used for the thesis experiments (``../rbsc.py``):
the bound in the third constraint uses the red *weights*; the constraint rows are
generated from an index instead of rescanning every set for every red-blue pair; a
numerical tolerance is used in the rounding test; and the repair step adds a set only
for blues that are actually uncovered, and adds the cheapest one.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from .rbsc import RBSCInstance

__all__ = ["LPRBSCResult", "lp_rbsc", "round_lp_solution", "solve_strengthened_lp"]

ROUNDING_TOLERANCE = 1e-9


@dataclass
class LPRBSCResult:
    selection: list[int]
    """Indices of the selected (original) sets."""
    cost: float
    lp_value: float
    """Optimal value of the strengthened LP (a lower bound on the optimum)."""
    n_single_blue_sets: int
    """N: number of sets after the single-blue transform (= set-blue incidences)."""
    n_repaired: int
    """Number of blue elements that needed the repair step."""
    n_high_degree_blues: int
    """Number of blue elements contained in more than sqrt(I) single-blue sets."""
    lp_rows: int = 0
    lp_cols: int = 0
    timings: dict = field(default_factory=dict)
    y: np.ndarray | None = None

    @property
    def guarantee(self) -> float:
        """The proved ratio 2 sqrt(I) for this instance."""
        return 2.0 * math.sqrt(self.n_single_blue_sets)


def _single_blue_sets(instance: RBSCInstance) -> list[tuple[int, int]]:
    """The single-blue family as (original set, blue) pairs."""
    return [(s, b) for s in range(instance.n_sets) for b in instance.set_blues[s]]


def solve_strengthened_lp(instance: RBSCInstance, method: str = "highs"):
    """Build and solve the strengthened LP on the single-blue instance.

    Returns ``(lp_value, y, info)`` where ``y`` has one entry per red element of the
    original instance and ``info`` reports sizes and timings.
    """
    t0 = time.perf_counter()
    singles = _single_blue_sets(instance)
    n_x = len(singles)
    n_reds = instance.n_reds
    if n_x == 0:
        if instance.n_blues:
            raise ValueError("the RBSC instance is infeasible: a blue element is in no set")
        return 0.0, np.zeros(n_reds), {"rows": 0, "cols": 0, "build": 0.0, "solve": 0.0}
    # Index: for every (red, blue) pair that shares a set, the single-blue sets containing both.
    pair_members: dict[tuple[int, int], list[int]] = {}
    cover_members: list[list[int]] = [[] for _ in range(instance.n_blues)]
    cheapest = np.full(instance.n_blues, np.inf)
    for t, (s, b) in enumerate(singles):
        cover_members[b].append(t)
        cheapest[b] = min(cheapest[b], instance.set_weights[s])
        for r in instance.set_reds[s]:
            pair_members.setdefault((r, b), []).append(t)
    if any(not members for members in cover_members):
        raise ValueError("the RBSC instance is infeasible: a blue element is in no set")
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lower: list[float] = []
    row = 0
    for (r, _b), members in pair_members.items():
        rows.append(row)
        cols.append(n_x + r)
        vals.append(1.0)
        rows.extend([row] * len(members))
        cols.extend(members)
        vals.extend([-1.0] * len(members))
        lower.append(0.0)
        row += 1
    for members in cover_members:
        rows.extend([row] * len(members))
        cols.extend(members)
        vals.extend([1.0] * len(members))
        lower.append(1.0)
        row += 1
    # Any cover must pay for one whole set around every blue: sum_r q_r y_r >= max_b min_{T ni b} r(T).
    # The row is implied by the pair rows and the covering rows (sum_r q_r y_r >= sum_{T ni b} r(T) x_T
    # >= min_{T ni b} r(T) for every b), so it never changes the LP value; it is kept as Carr et al. state it.
    bound = float(cheapest.max())
    positive = np.flatnonzero(instance.weights > 0)
    if bound > 0 and len(positive):
        rows.extend([row] * len(positive))
        cols.extend((n_x + positive).tolist())
        vals.extend(instance.weights[positive].tolist())
        lower.append(bound)
        row += 1
    A = csr_matrix((vals, (rows, cols)), shape=(row, n_x + n_reds))
    c = np.concatenate([np.zeros(n_x), instance.weights])
    t1 = time.perf_counter()
    res = linprog(c, A_ub=-A, b_ub=-np.asarray(lower), bounds=(0, None), method=method)
    t2 = time.perf_counter()
    if res.status != 0:
        raise RuntimeError(f"LP solve failed: {res.message}")
    info = {"rows": row, "cols": n_x + n_reds, "build": t1 - t0, "solve": t2 - t1}
    return float(res.fun), np.asarray(res.x[n_x:]), info


def round_lp_solution(instance: RBSCInstance, y: np.ndarray) -> tuple[list[int], int]:
    """Steps 3 and 4 of LP-RBSC: round a fractional solution ``y`` and repair uncovered blues.

    Returns ``(selection, number of blues that needed the repair step)``.  A red is paid
    for when ``y_r >= 1/sqrt(I)``, I the number of set-blue incidences (up to a small
    numerical tolerance); a set is selected when it contains a blue and all of its reds
    are paid for; every blue that is still uncovered then receives the cheapest set
    containing it.
    """
    n_single = instance.incidences
    if n_single == 0:
        if instance.n_blues:
            raise ValueError("the RBSC instance is infeasible: a blue element is in no set")
        return [], 0
    threshold = 1.0 / math.sqrt(n_single)
    paid = np.asarray(y) >= threshold - ROUNDING_TOLERANCE
    selection = [
        s
        for s in range(instance.n_sets)
        if instance.set_blues[s] and all(paid[r] for r in instance.set_reds[s])
    ]
    uncovered = instance.uncovered(selection)
    if not uncovered:
        return selection, 0
    cheapest: dict[int, int] = {}
    for s in range(instance.n_sets):
        for b in instance.set_blues[s]:
            if b in uncovered and (
                b not in cheapest or instance.set_weights[s] < instance.set_weights[cheapest[b]]
            ):
                cheapest[b] = s
    if len(cheapest) < len(uncovered):
        raise ValueError("the RBSC instance is infeasible: a blue element is in no set")
    return sorted(set(selection) | set(cheapest.values())), len(uncovered)


def lp_rbsc(instance: RBSCInstance, method: str = "highs", keep_fractional: bool = False) -> LPRBSCResult:
    """Run LP-RBSC on a weighted RBSC instance and return the cover it produces."""
    lp_value, y, info = solve_strengthened_lp(instance, method=method)
    t0 = time.perf_counter()
    n_single = instance.incidences
    selection, n_repaired = round_lp_solution(instance, y)
    high_degree = int(np.sum(instance.blue_degrees() > math.sqrt(n_single))) if n_single else 0
    info = dict(info, round=time.perf_counter() - t0)
    return LPRBSCResult(
        selection=selection,
        cost=instance.cost(selection),
        lp_value=lp_value,
        n_single_blue_sets=n_single,
        n_repaired=n_repaired,
        n_high_degree_blues=high_degree,
        lp_rows=info["rows"],
        lp_cols=info["cols"],
        timings=info,
        y=y if keep_fractional else None,
    )
