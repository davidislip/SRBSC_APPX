"""Closed-form guarantees and the conditions under which one beats another.

Notation for SRBSC-FIX: ``n`` first-stage sets, ``N`` blue element-scenario pairs and
``k`` the largest number of blue pairs in one first-stage set (``epsilon = k / N``).
``H`` is the harmonic number.
"""
from __future__ import annotations

import math

from .problems import SRBSCFix
from .rbsc import RBSCInstance, harmonic

__all__ = [
    "lp_rbsc_ratio",
    "greedy_rbsc_ratio",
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
