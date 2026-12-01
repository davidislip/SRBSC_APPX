"""Closed-form guarantees and the conditions under which one beats another.

Notation for SRBSC-FIX: ``n`` first-stage sets, ``N`` blue element-scenario pairs and
``k`` the largest number of blue pairs in one first-stage set (``epsilon = k / N``).
``H`` is the harmonic number.

All of these are upper bounds on the cost ratio of an algorithm.  Those of LP-RBSC and
GREEDY-RBSC come from guarantees that hold for every RBSC instance and need not be tight
for the reduced instances, so comparing two of them says which bound is smaller, not
which algorithm is better.  (The threshold rule's ratio n is attained.)  For GREEDY-RBSC
they are not tight when the sets are few: ``greedy_rbsc_bounded_degree_ratio``,
``srbsc_fix_greedy_few_sets_ratio`` and ``two_stage_greedy_few_sets_ratio`` give a
smaller bound for instances whose red elements lie in few sets.  For SRBSC-FIX that
bound, n H(N), is attained up to lower-order terms (``tests/test_bounds.py`` has the
instances); whether the ratio of LP-RBSC is attained on reduced instances is open.
"""
from __future__ import annotations

import math

import numpy as np

from .greedy_rbsc import degree_cap
from .problems import SRBSCFix
from .rbsc import RBSCInstance, harmonic

__all__ = [
    "lp_rbsc_ratio",
    "greedy_rbsc_ratio",
    "max_red_degree",
    "greedy_rbsc_bounded_degree_ratio",
    "srbsc_fix_greedy_few_sets_ratio",
    "two_stage_greedy_few_sets_ratio",
    "srbsc_fix_lp_ratio",
    "srbsc_fix_greedy_ratio",
    "srbsc_fix_ratios",
    "lp_beats_greedy_srbsc_fix",
    "lp_threshold_on_sets",
    "greedy_beats_threshold_rule",
    "lp_beats_threshold_rule",
]


def lp_rbsc_ratio(instance: RBSCInstance) -> float:
    """LP-RBSC guarantee 2 sqrt(I), I = number of set-blue incidences."""
    return 2.0 * math.sqrt(instance.incidences)


def greedy_rbsc_ratio(instance: RBSCInstance) -> float:
    """GREEDY-RBSC guarantee 2 sqrt(n H(beta))."""
    return 2.0 * math.sqrt(instance.n_sets * harmonic(instance.n_blues))


def max_red_degree(instance: RBSCInstance) -> int:
    """D: the largest number of sets that contain one red element (0 if no set contains a red)."""
    degree = np.zeros(instance.n_reds, dtype=int)
    for reds in instance.set_reds:
        degree[list(reds)] += 1
    return int(degree.max()) if instance.n_reds else 0


def greedy_rbsc_bounded_degree_ratio(instance: RBSCInstance) -> float | None:
    """GREEDY-RBSC guarantee D H(beta) for instances whose red elements lie in few sets.

    If every red element lies in at most ``D <= sqrt(n / H(beta))`` sets (the degree cap
    of GREEDY-RBSC), no red element is ever high-degree, the algorithm is greedy weighted
    set cover with the sets priced at their full red weight, and its cost is at most
    ``D H(beta)`` times the optimum: the greedy cover weighs at most ``H(beta)`` times
    the optimal cover's sets, which count every red at most ``D`` times.  This is at most
    half of ``greedy_rbsc_ratio``.  Returns ``None`` when the condition does not hold: the
    condition is needed, since red elements of degree above the cap are ignored by the
    greedy step (``2 D H(beta)`` always holds, because the general ratio is below it then).
    ``D`` is taken to be at least one; with no red element in any set every cover is free.
    """
    if instance.n_blues == 0:
        return None
    d = max(max_red_degree(instance), 1)
    if d > degree_cap(instance):
        return None
    return d * harmonic(instance.n_blues)


def srbsc_fix_greedy_few_sets_ratio(n: int, N: int) -> float | None:
    """GREEDY-RBSC on SRBSC-FIX with few first-stage sets: n H(N) if n^2 H(N) <= n + N.

    In the reduced instance (n + N sets, N blues) a red pair lies in at most n sets and a
    penalty red in one, so ``greedy_rbsc_bounded_degree_ratio`` applies with D = n as soon
    as ``n <= sqrt((n + N) / H(N))``.  Returns ``None`` otherwise; ``2 n H(N)`` holds for
    every instance, because the general ratio 2 sqrt((n + N) H(N)) is below it in that case.
    """
    if N < 1 or n < 1:
        return None
    h = harmonic(N)
    return n * h if n * n * h <= n + N else None


def two_stage_greedy_few_sets_ratio(n: int, n_max: int, n_hat: int, beta_hat: int) -> float | None:
    """GREEDY-RBSC on general 2S-SRBSC: (n + n_max) H(beta_hat) if (n + n_max)^2 H(beta_hat) <= n_hat.

    ``n`` first-stage sets, at most ``n_max`` second-stage sets per scenario, and a reduced
    instance with ``n_hat`` sets and ``beta_hat`` blue elements, in which a red element lies
    in at most ``n + n_max`` sets.  Returns ``None`` when the condition fails; twice the
    value holds for every instance.
    """
    d = n + n_max
    if d < 1 or beta_hat < 1:
        return None
    h = harmonic(beta_hat)
    return d * h if d * d * h <= n_hat else None


def srbsc_fix_lp_ratio(n: int, N: int, k: int) -> float:
    """LP-RBSC on SRBSC-FIX: 2 sqrt(N + k n) = 2 sqrt(N (1 + epsilon n))."""
    return 2.0 * math.sqrt(N + k * n)


def srbsc_fix_greedy_ratio(n: int, N: int) -> float:
    """GREEDY-RBSC on SRBSC-FIX: 2 sqrt((n + N) H(N))."""
    return 2.0 * math.sqrt((n + N) * harmonic(N))


def srbsc_fix_ratios(instance: SRBSCFix) -> dict[str, float]:
    """The three guarantees available for an SRBSC-FIX instance.

    ``lp_incidence`` is the instance-specific LP-RBSC guarantee 2 sqrt(I); ``lp`` is its
    closed-form upper bound 2 sqrt(N + k n) used in the thesis.  For RRBSC (``mu = inf``)
    the reduced instance has no penalty sets, and the ratios are those of the RRBSC
    theorem: 2 sqrt(I) with I = sum_j |S'_j & B~| <= k n, 2 sqrt(k n) and 2 sqrt(n H(N)).
    """
    n, N, k = instance.n_sets, instance.n_blue_pairs, instance.max_blue_pairs_per_set
    first_stage_incidences = sum(instance.blue_pairs_in_set(j) for j in range(n))
    if math.isinf(instance.mu):
        return {
            "lp": 2.0 * math.sqrt(k * n),
            "lp_incidence": 2.0 * math.sqrt(first_stage_incidences),
            "greedy": 2.0 * math.sqrt(n * harmonic(N)),
            "threshold": float(n),
        }
    incidences = N + first_stage_incidences
    return {
        "lp": srbsc_fix_lp_ratio(n, N, k),
        "lp_incidence": 2.0 * math.sqrt(incidences),
        "greedy": srbsc_fix_greedy_ratio(n, N),
        "threshold": float(n),
    }


def lp_beats_greedy_srbsc_fix(n: int, N: int, k: int) -> bool:
    """True iff 2 sqrt(N + k n) < 2 sqrt((n + N) H(N)), decided from the closed form.

    The LP-RBSC bound is the smaller one iff ``k <= H(N)`` (and N >= 2), or ``k > H(N)``
    and ``n < N (H(N) - 1) / (k - H(N))``.
    """
    h = harmonic(N)
    if k <= h:
        return N * (h - 1.0) > n * (k - h)  # always true for N >= 2; equality possible only for N = 1
    return n < N * (h - 1.0) / (k - h)


def lp_threshold_on_sets(N: int, k: int) -> float:
    """The largest number of sets for which LP-RBSC has the smaller bound (inf if it always does)."""
    h = harmonic(N)
    if k <= h:
        return math.inf
    return N * (h - 1.0) / (k - h)


def greedy_beats_threshold_rule(n: int, N: int) -> bool:
    """True iff 2 sqrt((n + N) H(N)) < n, i.e. n > 2H + 2 sqrt(H^2 + N H)."""
    h = harmonic(N)
    return n > 2.0 * h + 2.0 * math.sqrt(h * h + N * h)


def lp_beats_threshold_rule(n: int, N: int, k: int) -> bool:
    """True iff 2 sqrt(N + k n) < n, i.e. n > 2k + 2 sqrt(k^2 + N)."""
    return n > 2.0 * k + 2.0 * math.sqrt(k * k + N)
