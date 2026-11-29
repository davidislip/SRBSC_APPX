"""The threshold rule: a simple baseline with a guarantee that does not depend on the scenarios.

For a threshold ``X`` select *every* set whose red weight is at most ``X``; try every
distinct set weight as ``X`` and keep the cheapest feasible outcome.  If ``X*`` is the
largest red weight of a set in an optimal solution, the sets of weight at most ``X*``
contain the optimal ones, so they cover at least as much, and together they cost at
most (number of sets) times ``X* <= OPT``.

* weighted RBSC with ``n`` sets: ratio ``n``;
* SRBSC-FIX and RRBSC with ``n`` first-stage sets: ratio ``n``, for every penalty and
  any number of scenarios (the penalty term can only shrink when sets are added);
* general 2S-SRBSC: ratio ``max(n, max_xi n_xi)``, applying the rule to the first
  stage and then, scenario by scenario, to what is left uncovered.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .problems import SRBSCFix, TwoStageSRBSC
from .rbsc import RBSCInstance, merge_near_ties

__all__ = [
    "ThresholdResult",
    "threshold_rule_rbsc",
    "threshold_rule_srbsc_fix",
    "threshold_rule_two_stage",
]


@dataclass
class ThresholdResult:
    selection: list[int]
    cost: float
    best_threshold: float
    """The threshold X that produced the returned selection (nan for the empty selection)."""
    n_candidates: int


def threshold_rule_rbsc(instance: RBSCInstance) -> ThresholdResult:
    """Threshold rule for weighted RBSC (ratio: number of sets)."""
    if instance.n_blues == 0:
        return ThresholdResult([], 0.0, math.nan, 1)
    best: ThresholdResult | None = None
    thresholds = sorted(set(float(w) for w in instance.weight_levels))
    for threshold in thresholds:
        selection = [s for s in range(instance.n_sets) if instance.weight_levels[s] <= threshold]
        if not instance.is_cover(selection):
            continue
        cost = instance.cost(selection)
        if best is None or cost < best.cost:
            best = ThresholdResult(selection, cost, threshold, len(thresholds))
    if best is None:
        raise ValueError("the RBSC instance is infeasible: a blue element is in no set")
    return best


def threshold_rule_srbsc_fix(instance: SRBSCFix) -> ThresholdResult:
    """Threshold rule for SRBSC-FIX / RRBSC on the first-stage sets (ratio: number of first-stage sets).

    Candidates are the empty selection and, for every distinct red mass ``X`` of a
    first-stage set, all first-stage sets of red mass at most ``X``.  Masses that agree up
    to rounding error are treated as equal (see :func:`merge_near_ties`).
    """
    masses = [float(m) for m in merge_near_ties([instance.set_red_mass(j) for j in range(instance.n_sets)])]
    thresholds = sorted(set(masses))
    best = ThresholdResult([], instance.cost([]), math.nan, len(thresholds) + 1)
    for threshold in thresholds:
        selection = [j for j in range(instance.n_sets) if masses[j] <= threshold]
        cost = instance.cost(selection)
        if cost < best.cost:
            best = ThresholdResult(selection, cost, threshold, len(thresholds) + 1)
    if math.isinf(best.cost):
        raise ValueError("the RRBSC instance is infeasible: a blue element is in no set")
    return best


def _residual_recourse(instance: TwoStageSRBSC, xi: int, covered: set) -> tuple[float, list[int]] | None:
    """Threshold rule on the scenario-``xi`` recourse sets, given the elements already covered.

    Reds already covered by the first stage are free.  Returns ``(added red count,
    chosen recourse sets)`` or ``None`` if the leftover blues cannot be covered.
    """
    leftover_blues = set(instance.blues[xi]) - covered
    if not leftover_blues:
        return 0.0, []
    uncovered_reds = set(instance.reds[xi]) - covered
    new_reds = [t & uncovered_reds for t in instance.recourse[xi]]
    best: tuple[float, list[int]] | None = None
    for threshold in sorted(set(len(r) for r in new_reds)):
        chosen = [i for i in range(len(new_reds)) if len(new_reds[i]) <= threshold]
        union = set().union(*(instance.recourse[xi][i] for i in chosen))
        if not leftover_blues <= union:
            continue
        added = float(len(set().union(*(new_reds[i] for i in chosen))))
        if best is None or added < best[0]:
            best = (added, chosen)
    return best


def threshold_rule_two_stage(instance: TwoStageSRBSC) -> tuple[float, list[int], list[list[int]]]:
    """Threshold rule for general 2S-SRBSC (ratio: max(n, max_xi n_xi)).

    Returns ``(cost, first-stage sets, recourse sets per scenario)``.
    """
    weights = [float(w) for w in merge_near_ties([instance.first_stage_weight(j) for j in range(instance.n_sets)])]
    candidates: list[list[int]] = [[]]
    for threshold in sorted(set(weights)):
        candidates.append([j for j in range(instance.n_sets) if weights[j] <= threshold])
    best_cost = math.inf
    best_first: list[int] = []
    best_second: list[list[int]] = []
    for first in candidates:
        union0 = set().union(*(instance.sets0[j] for j in first)) if first else set()
        if not set(instance.blues0) <= union0:
            continue
        second: list[list[int]] = []
        feasible = True
        for xi in range(instance.n_scenarios):
            covered = set().union(*(instance.sets[j][xi] for j in first)) if first else set()
            outcome = _residual_recourse(instance, xi, covered)
            if outcome is None:
                feasible = False
                break
            second.append(outcome[1])
        if not feasible:
            continue
        cost = instance.cost(first, second)
        if cost < best_cost:
            best_cost, best_first, best_second = cost, first, second
    if math.isinf(best_cost):
        raise ValueError("the 2S-SRBSC instance is infeasible")
    return best_cost, best_first, best_second
