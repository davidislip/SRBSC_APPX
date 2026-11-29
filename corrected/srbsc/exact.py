"""Exact solvers used as ground truth.

Two independent routes to the optimum are provided so that each can check the other:

* enumeration of all sub-collections with a superset-sum transform (exact, no solver,
  practical up to roughly 24 sets), and
* the mixed-binary extensive form solved to a zero optimality gap with HiGHS through
  ``scipy.optimize.milp``.
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from .problems import SRBSCFix, TwoStageSRBSC
from .rbsc import RBSCInstance

__all__ = [
    "brute_force_rbsc",
    "milp_rbsc",
    "solve_srbsc_fix_enumeration",
    "solve_srbsc_fix_milp",
    "brute_force_two_stage",
]

MAX_ENUMERATION_SETS = 24


def _superset_sums(values: np.ndarray, n: int) -> np.ndarray:
    """In place: f[J] <- sum of f[M] over all M containing J (bitmask subsets of [n])."""
    for i in range(n):
        view = values.reshape(-1, 2, 1 << i)
        view[:, 0, :] += view[:, 1, :]
    return values


def _enumerate_subsets(
    n: int,
    red_masks: Sequence[int],
    red_weights: Sequence[float],
    blue_masks: Sequence[int],
    blue_weights: Sequence[float],
    penalty: float,
) -> tuple[float, int]:
    """Minimise, over J subset of [n], (weight of reds hit by J) + penalty * (weight of blues missed by J).

    ``red_masks[e]`` / ``blue_masks[e]`` is the bitmask of the sets containing element
    ``e``.  With ``penalty = inf`` every blue must be hit.  Returns ``(value, J)`` with
    ``J`` as a bitmask.  With ``penalty = inf`` and no ``J`` hitting every blue, the value
    is ``inf``.

    An element is missed by J exactly when J is a subset of the complement of its mask,
    so the missed weight of every J is a superset sum over those complements.
    """
    if n > MAX_ENUMERATION_SETS:
        raise ValueError(f"enumeration is limited to {MAX_ENUMERATION_SETS} sets (got {n})")
    full = (1 << n) - 1
    size = 1 << n
    missed_red = np.zeros(size)
    for mask, w in zip(red_masks, red_weights):
        missed_red[full & ~mask] += w
    missed_blue = np.zeros(size)
    for mask, w in zip(blue_masks, blue_weights):
        missed_blue[full & ~mask] += w
    _superset_sums(missed_red, n)
    _superset_sums(missed_blue, n)
    total_red = float(sum(red_weights))
    cost = total_red - missed_red
    if math.isinf(penalty):
        # Missed weights are sums of positive terms, so they are exactly zero when nothing is
        # missed; no tolerance (a blue of a scenario with a tiny probability still counts).
        cost = np.where(missed_blue > 0.0, np.inf, cost)
    else:
        cost = cost + penalty * missed_blue
    best = int(np.argmin(cost))
    return float(cost[best]), best


def _bits(mask: int) -> list[int]:
    return [i for i in range(mask.bit_length()) if mask >> i & 1]


def brute_force_rbsc(instance: RBSCInstance) -> tuple[float, list[int]]:
    """Exact optimum of a weighted RBSC instance by enumerating all sub-collections."""
    red_masks = [0] * instance.n_reds
    blue_masks = [0] * instance.n_blues
    for s in range(instance.n_sets):
        for r in instance.set_reds[s]:
            red_masks[r] |= 1 << s
        for b in instance.set_blues[s]:
            blue_masks[b] |= 1 << s
    value, mask = _enumerate_subsets(
        instance.n_sets, red_masks, instance.weights, blue_masks, [1.0] * instance.n_blues, math.inf
    )
    if math.isinf(value):
        raise ValueError("the RBSC instance is infeasible")
    return value, _bits(mask)


def solve_srbsc_fix_enumeration(instance: SRBSCFix) -> tuple[float, list[int]]:
    """Exact optimum of SRBSC-FIX (or RRBSC when ``mu = inf``) by enumerating first-stage subsets.

    Raises ``ValueError`` for an infeasible RRBSC instance (a blue pair in no set).
    """
    red_masks, red_weights, blue_masks, blue_weights = [], [], [], []
    for xi in range(instance.n_scenarios):
        membership: dict = {}
        for j in range(instance.n_sets):
            for e in instance.sets[j][xi]:
                membership[e] = membership.get(e, 0) | (1 << j)
        p = float(instance.probs[xi])
        for r in instance.reds[xi]:
            red_masks.append(membership.get(r, 0))
            red_weights.append(p)
        for b in instance.blues[xi]:
            blue_masks.append(membership.get(b, 0))
            blue_weights.append(p)
    value, mask = _enumerate_subsets(
        instance.n_sets, red_masks, red_weights, blue_masks, blue_weights, instance.mu
    )
    if math.isinf(value):
        raise ValueError("the RRBSC instance is infeasible: a blue element is in no set")
    return value, _bits(mask)


def _solve_milp(c, rows, cols, vals, lower, n_vars, n_binary, time_limit, mip_rel_gap):
    A = csr_matrix((vals, (rows, cols)), shape=(len(lower), n_vars))
    integrality = np.zeros(n_vars)
    integrality[:n_binary] = 1
    upper = np.full(n_vars, np.inf)
    upper[:n_binary] = 1.0
    options = {"mip_rel_gap": mip_rel_gap}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)
    start = time.perf_counter()
    res = milp(
        np.asarray(c, dtype=float),
        constraints=LinearConstraint(A, np.asarray(lower, dtype=float), np.inf),
        integrality=integrality,
        bounds=Bounds(np.zeros(n_vars), upper),
        options=options,
    )
    elapsed = time.perf_counter() - start
    if res.x is None:
        raise RuntimeError(f"MILP solve failed: {res.message}")
    info = {
        "status": int(res.status),
        "message": str(res.message),
        "time": elapsed,
        "mip_gap": float(getattr(res, "mip_gap", 0.0) or 0.0),
        "dual_bound": float(getattr(res, "mip_dual_bound", res.fun)),
        "nodes": int(getattr(res, "mip_node_count", 0) or 0),
        "rows": len(lower),
        "cols": n_vars,
    }
    return res, info


def milp_rbsc(
    instance: RBSCInstance, time_limit: float | None = None, mip_rel_gap: float = 0.0
) -> tuple[float, list[int], dict]:
    """Exact optimum of weighted RBSC via the mixed-binary formulation RBSC' and HiGHS."""
    n_sets, n_reds = instance.n_sets, instance.n_reds
    rows, cols, vals, lower = [], [], [], []
    row = 0
    for s in range(n_sets):
        for r in instance.set_reds[s]:
            rows += [row, row]
            cols += [n_sets + r, s]
            vals += [1.0, -1.0]
            lower.append(0.0)
            row += 1
    cover_rows: list[list[int]] = [[] for _ in range(instance.n_blues)]
    for s in range(n_sets):
        for b in instance.set_blues[s]:
            cover_rows[b].append(s)
    for members in cover_rows:
        for s in members:
            rows.append(row)
            cols.append(s)
            vals.append(1.0)
        lower.append(1.0)
        row += 1
    c = np.concatenate([np.zeros(n_sets), instance.weights])
    res, info = _solve_milp(c, rows, cols, vals, lower, n_sets + n_reds, n_sets, time_limit, mip_rel_gap)
    selection = [s for s in range(n_sets) if res.x[s] > 0.5]
    return float(instance.cost(selection)), selection, info


def solve_srbsc_fix_milp(
    instance: SRBSCFix, time_limit: float | None = None, mip_rel_gap: float = 0.0
) -> tuple[float, list[int], dict]:
    """Exact optimum of SRBSC-FIX via its extensive form (binary x_j, continuous y and w) and HiGHS.

    This is the mixed-binary program (SRBSC-FIX) of the thesis with one ``y`` per red
    element-scenario pair and one ``w`` per blue element-scenario pair.  For RRBSC
    (``mu = inf``) the ``w`` variables are dropped and every blue must be covered.
    """
    n = instance.n_sets
    robust = math.isinf(instance.mu)
    col = n
    c = [0.0] * n
    rows, cols, vals, lower = [], [], [], []
    row = 0
    for xi in range(instance.n_scenarios):
        p = float(instance.probs[xi])
        members: dict = {}
        for j in range(n):
            for e in instance.sets[j][xi]:
                members.setdefault(e, []).append(j)
        for r in instance.reds[xi]:
            containing = members.get(r, [])
            if not containing:
                continue
            y = col
            col += 1
            c.append(p)
            for j in containing:
                rows += [row, row]
                cols += [y, j]
                vals += [1.0, -1.0]
                lower.append(0.0)
                row += 1
        for b in instance.blues[xi]:
            containing = members.get(b, [])
            if not robust:
                w = col
                col += 1
                c.append(instance.mu * p)
                rows.append(row)
                cols.append(w)
                vals.append(1.0)
            elif not containing:
                raise ValueError("the RRBSC instance is infeasible: a blue element is in no set")
            for j in containing:
                rows.append(row)
                cols.append(j)
                vals.append(1.0)
            lower.append(1.0)
            row += 1
    res, info = _solve_milp(c, rows, cols, vals, lower, col, n, time_limit, mip_rel_gap)
    selection = [j for j in range(n) if res.x[j] > 0.5]
    return float(instance.cost(selection)), selection, info


def brute_force_two_stage(instance: TwoStageSRBSC) -> tuple[float, list[int], list[list[int]]]:
    """Exact optimum of general 2S-SRBSC straight from its definition (tiny instances only).

    For every first-stage choice the scenarios decouple, so the best recourse is found
    scenario by scenario.
    """
    n = instance.n_sets
    best_value = math.inf
    best_first: list[int] = []
    best_second: list[list[int]] = []
    for size in range(n + 1):
        for first in itertools.combinations(range(n), size):
            union0 = set().union(*(instance.sets0[j] for j in first)) if first else set()
            if not set(instance.blues0) <= union0:
                continue
            value = float(len(union0 & set(instance.reds0)))
            second: list[list[int]] = []
            feasible = True
            for xi in range(instance.n_scenarios):
                base = set().union(*(instance.sets[j][xi] for j in first)) if first else set()
                reds_xi, blues_xi = set(instance.reds[xi]), set(instance.blues[xi])
                best_xi, best_choice = math.inf, None
                m = len(instance.recourse[xi])
                for mask in range(1 << m):
                    chosen = [i for i in range(m) if mask >> i & 1]
                    union = base.union(*(instance.recourse[xi][i] for i in chosen)) if chosen else base
                    if blues_xi <= union:
                        c_xi = len(union & reds_xi)
                        if c_xi < best_xi:
                            best_xi, best_choice = c_xi, chosen
                if best_choice is None:
                    feasible = False
                    break
                value += instance.sigma * float(instance.probs[xi]) * best_xi
                second.append(best_choice)
            if feasible and value < best_value - 1e-12:
                best_value, best_first, best_second = value, list(first), second
    if math.isinf(best_value):
        raise ValueError("the 2S-SRBSC instance is infeasible")
    assert abs(instance.cost(best_first, best_second) - best_value) < 1e-9
    return best_value, best_first, best_second
