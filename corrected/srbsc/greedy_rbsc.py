"""GREEDY-RBSC: the greedy algorithm of Peleg (2007) for weighted red-blue set cover.

For a threshold ``X`` the subroutine ``LowDeg(X)``

1. keeps only the sets whose red weight is at most ``X`` (and gives up if they do not
   cover every blue element);
2. calls a red element *high degree* if it lies in more than ``Y = sqrt(n / H(beta))``
   of the kept sets, where ``n`` is the number of sets, ``beta`` the number of blue
   elements and ``H`` the harmonic number;
3. runs the greedy algorithm for weighted set cover on the blue elements, where the
   weight of a set is the total weight of its *low-degree* reds.

GREEDY-RBSC tries every distinct set weight as the threshold ``X`` and returns the
cheapest cover found, measured by its true cost.  The cover costs at most
``2 sqrt(n H(beta))`` times the optimum.

Differences from the implementation used for the thesis experiments (``../rbsc.py``):
the greedy step uses the red *weights* (the original call dropped them, so every red
element, including the penalty elements of SRBSC-FIX, was priced at one); red degrees
are counted exactly; and every distinct set weight is tried as a threshold.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .rbsc import RBSCInstance, harmonic

__all__ = ["GreedyRBSCResult", "greedy_rbsc", "low_deg", "degree_cap"]


@dataclass
class GreedyRBSCResult:
    selection: list[int]
    cost: float
    best_threshold: float
    """The threshold X whose LowDeg(X) cover was returned."""
    n_thresholds: int
    """Number of distinct thresholds tried."""
    degree_cap: float
    """Y: reds lying in more than Y of the kept sets are treated as high degree."""
    n_sets: int = 0
    n_blues: int = 0
    timings: dict = field(default_factory=dict)

    @property
    def guarantee(self) -> float:
        """The proved ratio 2 sqrt(n H(beta)) for this instance."""
        return 2.0 * math.sqrt(self.n_sets * harmonic(self.n_blues))


def degree_cap(instance: RBSCInstance) -> float:
    """Y = sqrt(n / H(beta)), the degree above which a red element is ignored by the greedy step."""
    return math.sqrt(instance.n_sets / harmonic(instance.n_blues))


def _greedy_weighted_set_cover(blue_masks: dict[int, int], prices: dict[int, float], all_blues: int) -> list[int]:
    """Greedy weighted set cover: repeatedly take the set with the smallest price per newly covered blue.

    Ties are broken towards the set covering more new blues and then the smaller index.
    """
    uncovered = all_blues
    chosen: list[int] = []
    while uncovered:
        best, best_key = None, None
        for s, mask in blue_masks.items():
            gain = (mask & uncovered).bit_count()
            if gain == 0:
                continue
            key = (prices[s] / gain, -gain, s)
            if best_key is None or key < best_key:
                best, best_key = s, key
        if best is None:
            raise ValueError("the sets do not cover every blue element")
        chosen.append(best)
        uncovered &= ~blue_masks[best]
    return chosen


def low_deg(instance: RBSCInstance, threshold: float, cap: float | None = None) -> list[int] | None:
    """Peleg's ``LowDeg(X)``: returns a cover using only sets of red weight at most ``threshold``.

    Returns ``None`` if those sets do not cover every blue element.
    """
    cap = degree_cap(instance) if cap is None else cap
    kept = [s for s in range(instance.n_sets) if instance.weight_levels[s] <= threshold]
    all_blues = (1 << instance.n_blues) - 1
    blue_masks = {s: sum(1 << b for b in instance.set_blues[s]) for s in kept}
    covered = 0
    for mask in blue_masks.values():
        covered |= mask
    if covered != all_blues:
        return None
    degree = np.zeros(instance.n_reds, dtype=int)
    for s in kept:
        degree[list(instance.set_reds[s])] += 1
    low = degree <= cap
    prices = {}
    for s in kept:
        reds = np.asarray(instance.set_reds[s], dtype=int)
        prices[s] = float(instance.weights[reds[low[reds]]].sum()) if len(reds) else 0.0
    return sorted(_greedy_weighted_set_cover(blue_masks, prices, all_blues))


def greedy_rbsc(instance: RBSCInstance) -> GreedyRBSCResult:
    """Run GREEDY-RBSC (Peleg's ``LowDeg2``) on a weighted RBSC instance."""
    t0 = time.perf_counter()
    if instance.n_blues == 0:
        return GreedyRBSCResult([], 0.0, 0.0, 0, 0.0, instance.n_sets, 0)
    if not instance.is_feasible():
        raise ValueError("the RBSC instance is infeasible: a blue element is in no set")
    cap = degree_cap(instance)
    thresholds = sorted(set(float(w) for w in instance.weight_levels))
    best_selection: list[int] | None = None
    best_cost = math.inf
    best_threshold = math.nan
    for threshold in thresholds:
        selection = low_deg(instance, threshold, cap)
        if selection is None:
            continue
        cost = instance.cost(selection)
        if cost < best_cost:
            best_selection, best_cost, best_threshold = selection, cost, threshold
    assert best_selection is not None  # the largest threshold keeps every set
    return GreedyRBSCResult(
        selection=best_selection,
        cost=best_cost,
        best_threshold=best_threshold,
        n_thresholds=len(thresholds),
        degree_cap=cap,
        n_sets=instance.n_sets,
        n_blues=instance.n_blues,
        timings={"total": time.perf_counter() - t0},
    )
