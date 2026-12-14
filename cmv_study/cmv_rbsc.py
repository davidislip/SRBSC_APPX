"""CMV-RBSC: the red-blue set cover algorithm of Chlamtac, Makarychev and Vakilian, with red weights.

Reference: E. Chlamtac, Y. Makarychev, A. Vakilian, "Approximating Red-Blue Set Cover and
Minimum Monotone Satisfying Assignment", APPROX/RANDOM 2023 (arXiv:2302.00213), Section 3.

The algorithm of the paper is stated for unweighted red elements.  This module implements
it for non-negative red weights; with unit weights it follows the paper step by step, with
the differences listed at the end of this docstring.  For one guess ``theta`` of the
optimal cost and one exclusion budget ``budget * theta`` the routine ``cmv_cover``

1. discards the sets whose red weight exceeds ``theta`` (they are in no cover of cost at
   most ``theta``);
2. bins the remaining sets by red weight, heaviest first (Lemma 3.1 of the paper).  Before
   bin ``t`` is formed, the red elements that lie in the most remaining sets are *excluded*
   (their weight no longer counts), as many degree classes as fit in the budget of that
   bin.  Bin ``t`` then holds the remaining sets whose weight, counted over the red
   elements not yet excluded, lies in ``(theta / 2^(t+1), theta / 2^t]``.  After ``L``
   bins the sets that are left are *light* and are all selected;
3. covers the blue elements in rounds.  A round considers, for every bin and every red
   element ``i0`` of the bin, the sets of the bin that contain ``i0`` (a *bundle*), and
   solves a linear program that selects sets of the bundle fractionally so as to cover as
   many uncovered blue elements as possible while the red elements it touches weigh at
   most ``theta``.  The bundle with the largest value per unit of the bin's weight is
   rounded: every set is kept with probability equal to its LP value, and the choice is
   derandomised by the method of conditional expectations so that the ratio of red weight
   to newly covered blue elements does not exceed the ratio of the expectations.

``cmv_rbsc`` runs ``cmv_cover`` for a geometric grid of guesses and a list of budgets and
returns the cheapest cover, measured by its true cost (excluded red elements included).

Differences from the paper (none affects the analysis; see the write-up of the study):

* red weights; the number of bins is ``ceil(log2(m / light_eps))`` for ``m`` kept sets, and
  the sets below the last bin are selected outright at a total cost of at most
  ``light_eps * theta`` plus excluded weight (the paper bins by cardinality, which gives at
  most ``log2 n`` bins and no light sets);
* the exclusion step removes whole degree classes within a weight budget instead of a fixed
  number of red elements (with a zero budget it still removes the top classes that weigh
  nothing);
* the linear programs are evaluated lazily: their values can only decrease as blue
  elements get covered, so a stale value is an upper bound and only the bundles that can
  still be the best one are re-solved.  The bundle selected in a round is the same as with
  eager evaluation, up to ties;
* red elements with the same neighbourhood inside a bin give the same linear program, which
  is solved once; a bundle whose red elements all fit in the budget needs no LP;
* optionally (``greedy_candidates=True``) a round may take a single set instead of the
  rounded bundle when the single set has the smaller ratio of red weight to new blue
  elements.  Every round still satisfies the inequality the analysis asks for.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from srbsc import RBSCInstance, harmonic, threshold_rule_rbsc

__all__ = [
    "CMVBin",
    "CMVStep",
    "CMVRun",
    "CMVResult",
    "cmv_cover",
    "cmv_rbsc",
    "bin_sets",
    "bundle_lp",
    "round_by_conditional_expectations",
    "shared_set_count",
    "theory_budget",
    "shared_budget",
    "theorem_guarantee",
    "exclusion_guarantee",
    "blue_lower_bound",
]

_SNAP = 1e-9


# --------------------------------------------------------------------------- records
@dataclass
class CMVBin:
    """One bin of the decomposition (a pair (J_alpha, R_alpha) of Lemma 3.1)."""

    index: int
    r_low: float
    """Sets of the bin weigh more than ``r_low`` and at most ``2 * r_low`` over the alive reds."""
    sets: list[int]
    alive: np.ndarray
    """Boolean mask of the red elements not excluded when the bin was formed (R_alpha)."""
    max_red_degree: int
    """Largest number of sets of the bin that contain one alive red element."""
    excluded_weight: float
    """Weight of the red elements excluded just before this bin was formed."""
    degree_cap: int
    """All alive red elements lie in at most this many of the sets not yet binned."""


@dataclass
class CMVStep:
    """One round of the covering phase."""

    bin_index: int
    bundle_size: int
    lp_value: float
    expected_red: float
    expected_blue: float
    sets: list[int]
    red_weight: float
    """Weight of the bin's alive red elements in the selected sets."""
    new_blues: int
    uncovered_before: int
    kind: str
    """'bundle' (rounded LP bundle) or 'single' (single set taken by the greedy option)."""
    best_key: float = 0.0
    """Largest LP value divided by the lower end of the bin, over all bundles, in this round."""


@dataclass
class CMVRun:
    """Outcome of ``cmv_cover`` for one guess and one budget."""

    theta: float
    budget: float
    selection: list[int]
    cost: float
    bins: list[CMVBin]
    light_sets: list[int]
    light_weight: float
    """Alive red weight of the light sets, summed over the sets."""
    excluded_weight: float
    steps: list[CMVStep]
    n_scales: int
    n_kept_sets: int
    lps_solved: int
    lp_shortcuts: int
    seconds: float

    def passes_test(self) -> bool:
        """True iff in every round some bundle had LP value per unit of bin weight above |U| / (theta L).

        The analysis shows that this holds in every round when ``theta`` is at least the
        optimum, so a run that fails the test certifies that ``theta`` is below the optimum.
        """
        return all(
            s.best_key >= s.uncovered_before / (self.theta * self.n_scales) * (1 - 1e-9) for s in self.steps
        )

    def certified_bound(self) -> float:
        """An upper bound on ``cost`` that follows from the run itself.

        Excluded weight, plus the light sets, plus the red weight charged to the rounds.
        """
        return self.excluded_weight + self.light_weight + sum(s.red_weight for s in self.steps)


@dataclass
class CMVResult:
    """Best cover over the grid of guesses and budgets."""

    selection: list[int]
    cost: float
    best_theta: float
    best_budget: float
    runs: list[CMVRun] = field(default_factory=list)
    thetas: list[float] = field(default_factory=list)
    budgets: list[float] = field(default_factory=list)
    lower_bound: float = 0.0
    upper_bound: float = math.inf
    seconds: float = 0.0
    best_run: CMVRun | None = None  # the run whose cover is returned (the first one with the smallest value)

    @property
    def lps_solved(self) -> int:
        return sum(r.lps_solved for r in self.runs)

    def certified_lower_bound(self) -> float:
        """A lower bound on the optimum certified by the runs (needs ``keep_runs=True``).

        The largest guess whose run failed the test of ``CMVRun.passes_test`` is a strict
        lower bound on the optimum; the bound ``lower_bound`` on which the grid starts is
        another one.  Returns the larger of the two.
        """
        failed = [r.theta for r in self.runs if not r.passes_test()]
        return max([self.lower_bound] + failed)


# --------------------------------------------------------------------------- helpers
def blue_lower_bound(instance: RBSCInstance) -> float:
    """max over blue elements of the weight of the cheapest set containing it (a lower bound on OPT)."""
    best = np.full(instance.n_blues, math.inf)
    for s in range(instance.n_sets):
        w = instance.set_weights[s]
        for b in instance.set_blues[s]:
            if w < best[b]:
                best[b] = w
    return float(best.max()) if instance.n_blues else 0.0


def shared_set_count(instance: RBSCInstance, sets=None) -> int:
    """Number of sets that contain a red element lying in at least two of the given sets.

    A set none of whose red elements lies in another set is *private*; the degree bound of
    the binning step depends on the number of sets that are not private.
    """
    sets = range(instance.n_sets) if sets is None else list(sets)
    degree = np.zeros(instance.n_reds, dtype=int)
    for s in sets:
        degree[list(instance.set_reds[s])] += 1
    return sum(1 for s in sets if any(degree[r] >= 2 for r in instance.set_reds[s]))


def _harmonic(k: int) -> float:
    """H(k); the asymptotic expansion is used beyond a million terms (error below 1e-12)."""
    if k <= 1_000_000:
        return harmonic(k)
    return math.log(k) + 0.5772156649015329 + 1.0 / (2 * k) - 1.0 / (12 * k * k)


def theory_budget(n_shared_sets: int, n_scales: int, n_blues: int) -> float:
    """Exclusion budget (in units of the guess) that minimises the bound of the analysis.

    With budget ``A * theta`` the cover costs at most
    ``theta * (A + light_eps + c * L^(3/2) * sqrt(m_c / A) * H(k))`` with ``c = 4 / (1 - 1/e)``
    (when the square-root term exceeds ``2 L H(k) / (1 - 1/e)``).  The sum ``A + c' / sqrt(A)``
    is smallest at ``A = (c' / 2)^(2/3)``, that is
    ``A* = (2 / (1 - 1/e))^(2/3) * L * m_c^(1/3) * H(k)^(2/3)``, where the second term is ``2 A*``.
    Returns 0 when no set shares a red element with another one.
    """
    if n_shared_sets <= 0 or n_blues <= 0:
        return 0.0
    half_c = 2.0 / (1.0 - 1.0 / math.e)
    return (half_c * n_scales**1.5 * math.sqrt(n_shared_sets) * _harmonic(n_blues)) ** (2.0 / 3.0)


def shared_budget(n_shared_sets: int, n_scales: int) -> float:
    """The budget ``L * m_c / 2``, which excludes every red element that lies in two or more sets.

    The red elements of degree at least two weigh at most ``m_c * theta / 2``, so with this
    budget the first exclusion step removes all of them; every bundle is then a single set,
    every remaining red element lies in one set, and the cover costs at most
    ``theta * (light_eps + L m_c / 2 + 2 H(k))`` (Proposition 4.3 of the write-up, with the
    round bound of Section 3.3).
    """
    return n_scales * max(n_shared_sets, 0) / 2.0


def exclusion_guarantee(
    n_sets: int, n_shared_sets: int, n_blues: int, light_eps: float = 1.0, eta: float = 0.0
) -> float:
    """The ratio proved for the budget ``shared_budget``: ``(1 + eta) (eps + L m_c / 2 + 2 H(k))``.

    It is linear in the number of shared sets and smaller than ``theorem_guarantee`` when that
    number is at most ``40 H(k)`` (for many bins the two cross near ``46 H(k)``).
    """
    scales = max(1, math.ceil(math.log2(max(n_sets, 1) / light_eps)))
    a = shared_budget(n_shared_sets, scales)
    return (1.0 + eta) * (light_eps + a + 2.0 * _harmonic(n_blues))


def theorem_guarantee(
    n_sets: int, n_shared_sets: int, n_blues: int, light_eps: float = 1.0, eta: float = 0.0
) -> float:
    """The approximation ratio proved for CMV-RBSC with the budget ``theory_budget``.

    ``(1 + eta) * (light_eps + A* + max(2 A*, 2 L H(k) / (1 - 1/e)))`` with
    ``L = max(1, ceil(log2(n_sets / light_eps)))``, for an instance with ``n_sets`` sets of which
    ``n_shared_sets`` share a red element with another set, and ``n_blues`` blue elements,
    when one guess of the grid lies between the optimum and ``1 + eta`` times the optimum.
    """
    scales = max(1, math.ceil(math.log2(max(n_sets, 1) / light_eps)))
    a = theory_budget(n_shared_sets, scales, n_blues)
    return (1.0 + eta) * (light_eps + a + max(2.0 * a, 2.0 * scales * _harmonic(n_blues) / (1.0 - 1.0 / math.e)))


def bin_sets(
    instance: RBSCInstance, kept: list[int], theta: float, budget: float, light_eps: float = 1.0
) -> tuple[list[CMVBin], list[int], np.ndarray, int]:
    """Weighted version of Lemma 3.1: bins, light sets, final alive mask and number of scales."""
    q = instance.weights
    n_scales = max(1, math.ceil(math.log2(max(len(kept), 1) / light_eps)))
    per_bin = budget * theta / n_scales
    alive = np.ones(instance.n_reds, dtype=bool)
    remaining = list(kept)
    bins: list[CMVBin] = []
    r = float(theta)
    for t in range(n_scales):
        if not remaining:
            break
        degree = np.zeros(instance.n_reds, dtype=int)
        for s in remaining:
            for i in instance.set_reds[s]:
                if alive[i]:
                    degree[i] += 1
        excluded = 0.0
        cap = int(degree.max()) if degree.size else 0
        if cap > 0:
            by_degree = np.bincount(degree[alive], weights=q[alive], minlength=cap + 1)
            # smallest d >= 0 such that the reds of degree > d weigh at most the budget of this bin;
            # with a zero budget this still removes the top degree classes that weigh nothing
            d, above = cap, 0.0
            while d > 0 and above + by_degree[d] <= per_bin * (1 + 1e-12):
                above += by_degree[d]
                d -= 1
            if d < cap:
                drop = alive & (degree > d)
                excluded = float(q[drop].sum())
                alive[drop] = False
                cap = d
        current = {s: float(sum(q[i] for i in instance.set_reds[s] if alive[i])) for s in remaining}
        members = [s for s in remaining if current[s] > r / 2.0]
        if members:
            in_bin = np.zeros(instance.n_reds, dtype=int)
            for s in members:
                for i in instance.set_reds[s]:
                    if alive[i]:
                        in_bin[i] += 1
            bins.append(CMVBin(t, r / 2.0, members, alive.copy(), int(in_bin.max()), excluded, cap))
            member_set = set(members)
            remaining = [s for s in remaining if s not in member_set]
        elif excluded > 0:
            # keep track of the excluded weight even when the bin is empty
            bins.append(CMVBin(t, r / 2.0, [], alive.copy(), 0, excluded, cap))
        r /= 2.0
    return bins, remaining, alive, n_scales


def bundle_lp(
    theta: float,
    n_sets: int,
    red_classes: list[tuple[tuple[int, ...], float]],
    blue_classes: list[tuple[tuple[int, ...], int]],
) -> tuple[float, np.ndarray, bool]:
    """The linear program of the paper for one bundle of ``n_sets`` sets.

    ``red_classes`` lists ``(positions, weight)``: the red elements that lie in exactly the
    sets at ``positions`` of the bundle, and their total weight.  ``blue_classes`` lists
    ``(positions, count)`` for the uncovered blue elements.  Maximise the number of blue
    elements covered, ``sum count * z``, subject to ``sum weight * y <= theta``,
    ``z <= sum of x over positions``, ``x_j <= y`` for every position of a red class, and
    all variables in [0, 1].  Returns ``(value, x, solved)``; ``solved`` is False when the
    value was obtained without calling the LP solver.
    """
    total_blue = float(sum(c for _, c in blue_classes))
    if total_blue == 0:
        return 0.0, np.zeros(n_sets), False
    red_classes = [(p, w) for p, w in red_classes if w > 0]
    if sum(w for _, w in red_classes) <= theta * (1 + 1e-12):
        return total_blue, np.ones(n_sets), False
    n_y, n_z = len(red_classes), len(blue_classes)
    n_var = n_sets + n_y + n_z
    rows, cols, vals, rhs = [], [], [], []
    row = 0
    for c, (_, w) in enumerate(red_classes):
        rows.append(row), cols.append(n_sets + c), vals.append(w)
    rhs.append(theta)
    row += 1
    for g, (positions, _) in enumerate(blue_classes):
        rows.append(row), cols.append(n_sets + n_y + g), vals.append(1.0)
        for j in positions:
            rows.append(row), cols.append(j), vals.append(-1.0)
        rhs.append(0.0)
        row += 1
    for c, (positions, _) in enumerate(red_classes):
        for j in positions:
            rows.append(row), cols.append(j), vals.append(1.0)
            rows.append(row), cols.append(n_sets + c), vals.append(-1.0)
            rhs.append(0.0)
            row += 1
    objective = np.zeros(n_var)
    for g, (_, count) in enumerate(blue_classes):
        objective[n_sets + n_y + g] = -float(count)
    a_ub = csr_matrix((vals, (rows, cols)), shape=(row, n_var))
    res = linprog(objective, A_ub=a_ub, b_ub=np.asarray(rhs), bounds=(0.0, 1.0), method="highs")
    if res.status != 0:  # pragma: no cover - the LP is always feasible and bounded
        raise RuntimeError(f"bundle LP failed: {res.message}")
    x = np.clip(res.x[:n_sets], 0.0, 1.0)
    return float(-res.fun), x, True


def _expectations(x, red_classes, blue_classes) -> tuple[float, float]:
    """Expected red weight and expected number of blue elements under independent rounding."""
    red = 0.0
    for positions, weight in red_classes:
        miss = 1.0
        for j in positions:
            miss *= 1.0 - x[j]
        red += weight * (1.0 - miss)
    blue = 0.0
    for positions, count in blue_classes:
        miss = 1.0
        for j in positions:
            miss *= 1.0 - x[j]
        blue += count * (1.0 - miss)
    return red, blue


def round_by_conditional_expectations(x, red_classes, blue_classes):
    """Derandomised independent rounding of ``x``.

    Fixes the fractional entries one at a time to 0 or 1, each time keeping the value for
    which the ratio (expected red weight) / (expected number of blue elements) is smaller,
    among the values that leave a positive expected number of blue elements.  The ratio of
    the two conditional expectations never increases, so the returned 0/1 vector covers at
    least one blue element and its ratio is at most the ratio of the expectations under
    ``x``.  Returns ``(chosen positions, red weight, blues covered, expected red, expected blue)``.
    """
    x = np.array(x, dtype=float)
    x[x < _SNAP] = 0.0
    x[x > 1.0 - _SNAP] = 1.0
    exp_red, exp_blue = _expectations(x, red_classes, blue_classes)
    if exp_blue <= 0:
        return [], 0.0, 0, exp_red, exp_blue
    order = sorted((j for j in range(len(x)) if 0.0 < x[j] < 1.0), key=lambda j: (-x[j], j))
    for j in order:
        x[j] = 1.0
        red1, blue1 = _expectations(x, red_classes, blue_classes)
        x[j] = 0.0
        red0, blue0 = _expectations(x, red_classes, blue_classes)
        if blue0 <= 1e-12:
            take = True
        elif blue1 <= 1e-12:
            take = False
        else:
            take = red1 * blue0 <= red0 * blue1
        x[j] = 1.0 if take else 0.0
    red, blue = _expectations(x, red_classes, blue_classes)
    chosen = [j for j in range(len(x)) if x[j] == 1.0]
    return chosen, float(red), int(round(blue)), float(exp_red), float(exp_blue)


class _Bundle:
    """The sets of one bin that contain a given red element, with what the LP needs."""

    __slots__ = ("bin_pos", "sets", "red_classes", "blue_masks", "value", "x", "version", "exact")

    def __init__(self, bin_pos: int, sets: tuple[int, ...]):
        self.bin_pos = bin_pos
        self.sets = sets
        self.red_classes = None
        self.blue_masks = None
        self.value = math.inf
        self.x = None
        self.version = -1
        self.exact = False


# --------------------------------------------------------------------------- one guess
def cmv_cover(
    instance: RBSCInstance,
    theta: float,
    budget: float,
    *,
    light_eps: float = 1.0,
    greedy_candidates: bool = False,
    prune_steps: bool = True,
    select: str = "lp",
    lazy: bool = True,
) -> CMVRun | None:
    """Run the algorithm for one guess ``theta`` of the optimum and exclusion budget ``budget * theta``.

    Returns ``None`` when the sets of red weight at most ``theta`` do not cover every blue
    element (the guess is below the optimum).  Otherwise the returned selection is a cover,
    whatever the guess.  With ``prune_steps`` a round drops the sets of the rounded bundle
    that cover no blue element of their own, which leaves the blue elements covered by the
    round unchanged and cannot increase its red weight.  ``select="lp"`` rounds the bundle
    with the largest LP value per unit of bin weight, as in the paper; ``select="ratio"``
    also rounds the other bundles whose LP was solved in the round and keeps the round with
    the smallest ratio of red weight to new blue elements.  ``lazy=False`` re-solves every
    linear program in every round (for testing; with ``select="lp"`` the rounds are the same).
    """
    if select not in ("lp", "ratio"):
        raise ValueError("select must be 'lp' or 'ratio'")
    t0 = time.perf_counter()
    q = instance.weights
    kept = [
        s
        for s in range(instance.n_sets)
        if instance.set_blues[s] and instance.set_weights[s] <= theta * (1 + 1e-12)
    ]
    uncovered = np.ones(instance.n_blues, dtype=bool)
    reachable = np.zeros(instance.n_blues, dtype=bool)
    for s in kept:
        reachable[list(instance.set_blues[s])] = True
    if not reachable.all():
        return None

    bins, light, alive_final, n_scales = bin_sets(instance, kept, theta, budget, light_eps)
    excluded_weight = float(sum(b.excluded_weight for b in bins))
    selection: list[int] = list(light)
    light_weight = float(sum(sum(q[i] for i in instance.set_reds[s] if alive_final[i]) for s in light))
    for s in light:
        uncovered[list(instance.set_blues[s])] = False
    bins = [b for b in bins if b.sets]

    # per bin: alive reds and alive weight of every set, and the bundles (distinct neighbourhoods)
    bin_reds: list[dict[int, tuple[int, ...]]] = []
    bin_weight: list[dict[int, float]] = []
    bundles: list[_Bundle] = []
    for pos, b in enumerate(bins):
        reds_of = {s: tuple(i for i in instance.set_reds[s] if b.alive[i]) for s in b.sets}
        bin_reds.append(reds_of)
        bin_weight.append({s: float(q[list(r)].sum()) for s, r in reds_of.items()})
        neighbourhood: dict[int, list[int]] = {}
        for s in b.sets:
            for i in reds_of[s]:
                neighbourhood.setdefault(i, []).append(s)
        for sets in sorted({tuple(v) for v in neighbourhood.values()}):
            bundles.append(_Bundle(pos, sets))

    def prepare(bundle: _Bundle) -> None:
        index = {s: j for j, s in enumerate(bundle.sets)}
        reds_of = bin_reds[bundle.bin_pos]
        mask: dict[int, list[int]] = {}
        for s in bundle.sets:
            for i in reds_of[s]:
                mask.setdefault(i, []).append(index[s])
        classes: dict[tuple[int, ...], float] = {}
        for i, positions in mask.items():
            key = tuple(positions)
            classes[key] = classes.get(key, 0.0) + float(q[i])
        bundle.red_classes = sorted(classes.items())
        blue_masks: dict[int, list[int]] = {}
        for s in bundle.sets:
            for b in instance.set_blues[s]:
                blue_masks.setdefault(b, []).append(index[s])
        bundle.blue_masks = {b: tuple(p) for b, p in blue_masks.items()}

    def blue_classes_of(bundle: _Bundle) -> list[tuple[tuple[int, ...], int]]:
        classes: dict[tuple[int, ...], int] = {}
        for b, positions in bundle.blue_masks.items():
            if uncovered[b]:
                classes[positions] = classes.get(positions, 0) + 1
        return sorted(classes.items())

    lps_solved = 0
    lp_shortcuts = 0
    heap: list[tuple[float, int]] = []
    for k, bundle in enumerate(bundles):
        prepare(bundle)
        count = sum(1 for b in bundle.blue_masks if uncovered[b])
        bundle.value = float(count)
        if count:
            heapq.heappush(heap, (-count / bins[bundle.bin_pos].r_low, k))

    def round_bundle(bundle: _Bundle, n_uncovered: int) -> CMVStep:
        """Derandomised rounding of the current LP solution of a bundle, then pruning."""
        classes = blue_classes_of(bundle)
        chosen, red, blue, exp_red, exp_blue = round_by_conditional_expectations(
            bundle.x, bundle.red_classes, classes
        )
        step_sets = [bundle.sets[j] for j in chosen]
        if prune_steps and len(step_sets) > 1:
            # drop sets whose uncovered blue elements all lie in other sets of the step:
            # the blue elements covered stay the same and the red weight cannot increase
            reds_of, weight_of = bin_reds[bundle.bin_pos], bin_weight[bundle.bin_pos]
            count: dict[int, int] = {}
            for s in step_sets:
                for bl in instance.set_blues[s]:
                    if uncovered[bl]:
                        count[bl] = count.get(bl, 0) + 1
            for s in sorted(step_sets, key=lambda t: (-weight_of[t], t)):
                mine = [bl for bl in instance.set_blues[s] if uncovered[bl]]
                if all(count[bl] >= 2 for bl in mine):
                    step_sets.remove(s)
                    for bl in mine:
                        count[bl] -= 1
            union: set[int] = set()
            for s in step_sets:
                union.update(reds_of[s])
            red = float(q[sorted(union)].sum()) if union else 0.0
            blue = len(count)
        return CMVStep(
            bins[bundle.bin_pos].index, len(bundle.sets), bundle.value, exp_red, exp_blue,
            step_sets, red, blue, n_uncovered, "bundle",
        )

    steps: list[CMVStep] = []
    version = 0
    while uncovered.any():
        n_uncovered = int(uncovered.sum())
        if not lazy:
            # eager evaluation: re-solve every bundle that can still cover something
            heap = []
            for k, other in enumerate(bundles):
                if other.value <= 0:
                    continue
                classes = blue_classes_of(other)
                value, x, solved = bundle_lp(theta, len(other.sets), other.red_classes, classes)
                lps_solved += int(solved)
                lp_shortcuts += int(not solved)
                other.value, other.x, other.version, other.exact = value, x, version, True
                if value > 0:
                    heap.append((-value / bins[other.bin_pos].r_low, k))
            heapq.heapify(heap)
        # lazy evaluation: stale values are upper bounds because LP values only decrease
        evaluated: list[_Bundle] = []
        while True:
            if not heap:  # pragma: no cover - every uncovered blue lies in a set of some bin
                raise RuntimeError("no bundle can cover the remaining blue elements")
            neg_key, k = heapq.heappop(heap)
            bundle = bundles[k]
            if bundle.exact and bundle.version == version:
                break
            classes = blue_classes_of(bundle)
            value, x, solved = bundle_lp(theta, len(bundle.sets), bundle.red_classes, classes)
            lps_solved += int(solved)
            lp_shortcuts += int(not solved)
            bundle.value, bundle.x, bundle.version, bundle.exact = value, x, version, True
            if value > 0:
                heapq.heappush(heap, (-value / bins[bundle.bin_pos].r_low, k))
                evaluated.append(bundle)
        step = round_bundle(bundle, n_uncovered)
        top_key = bundle.value / bins[bundle.bin_pos].r_low
        if select == "ratio":
            # among the bundles whose LP was solved in this round, keep the one whose rounded
            # ratio of red weight to new blue elements is smallest (the bundle of the paper's
            # rule is one of them, so the round is at least as good as the analysis requires)
            for other in evaluated:
                if other is not bundle:
                    alt = round_bundle(other, n_uncovered)
                    if alt.new_blues > 0 and alt.red_weight * step.new_blues < step.red_weight * alt.new_blues:
                        step = alt
        if greedy_candidates:
            best = None
            for pos, b in enumerate(bins):
                for s in b.sets:
                    new = sum(1 for bl in instance.set_blues[s] if uncovered[bl])
                    if new and (best is None or bin_weight[pos][s] * best[1] < best[0] * new):
                        best = (bin_weight[pos][s], new, s, pos)
            if best is not None and best[0] * step.new_blues < step.red_weight * best[1]:
                step = CMVStep(
                    bins[best[3]].index, 1, float(best[1]), best[0], float(best[1]),
                    [best[2]], best[0], best[1], n_uncovered, "single",
                )
        if step.new_blues <= 0:  # pragma: no cover - the rounding always covers a blue element
            raise RuntimeError("a round covered no blue element")
        step.best_key = top_key
        steps.append(step)
        selection.extend(step.sets)
        for s in step.sets:
            uncovered[list(instance.set_blues[s])] = False
        version += 1
        bundle.exact = False
        heapq.heappush(heap, (neg_key, k))

    selection = sorted(set(selection))
    return CMVRun(
        theta=float(theta),
        budget=float(budget),
        selection=selection,
        cost=instance.cost(selection),
        bins=bins,
        light_sets=sorted(light),
        light_weight=light_weight,
        excluded_weight=excluded_weight,
        steps=steps,
        n_scales=n_scales,
        n_kept_sets=len(kept),
        lps_solved=lps_solved,
        lp_shortcuts=lp_shortcuts,
        seconds=time.perf_counter() - t0,
    )


# --------------------------------------------------------------------------- the algorithm
def cmv_rbsc(
    instance: RBSCInstance,
    *,
    eta: float = 1.0,
    budgets=("theory", 0.0),
    thetas=None,
    light_eps: float = 1.0,
    greedy_candidates: bool = False,
    prune_steps: bool = True,
    select: str = "lp",
    prune: bool = False,
    objective=None,
    keep_runs: bool = True,
) -> CMVResult:
    """CMV-RBSC: best cover over a grid of guesses of the optimum and of exclusion budgets.

    ``thetas`` defaults to the geometric grid ``lb, lb (1 + eta), lb (1 + eta)^2, ...`` up to
    the cost ``ub`` of the threshold rule, where ``lb`` is the largest, over the blue
    elements, weight of the cheapest set containing the element; the optimum lies between
    ``lb`` and ``ub``, so one guess is within a factor ``1 + eta`` above it.  ``budgets``
    lists exclusion budgets in units of the guess; ``"theory"`` stands for the value that
    minimises the bound of the analysis (``theory_budget``), ``"shared"`` for the smallest
    value that is sure to exclude every red element lying in two sets (``shared_budget``),
    and ``0`` leaves only weightless red elements to be excluded.
    With ``prune=True`` redundant sets are removed from every cover before its cost is
    compared (this can only lower the cost).  ``objective`` maps a cover to the value by
    which the covers of the grid are ranked; it defaults to the cost of the cover, and it
    must never exceed that cost for the guarantee to carry over (for SRBSC-FIX: the
    objective value of the first-stage sets of the cover).
    """
    t0 = time.perf_counter()
    if instance.n_blues == 0:
        return CMVResult([], 0.0, 0.0, 0.0)
    if not instance.is_feasible():
        raise ValueError("the RBSC instance is infeasible: a blue element is in no set")
    lb = blue_lower_bound(instance)
    if lb <= 0:
        # every blue element lies in a set without red weight: those sets form a free cover
        free = [s for s in range(instance.n_sets) if instance.set_weights[s] == 0 and instance.set_blues[s]]
        return CMVResult(free, instance.cost(free), 0.0, 0.0, lower_bound=0.0, upper_bound=0.0)
    ub = max(threshold_rule_rbsc(instance).cost, lb)
    if thetas is None:
        thetas = [lb]
        while thetas[-1] < ub * (1 - 1e-12):
            thetas.append(thetas[-1] * (1 + eta))
    useful = [s for s in range(instance.n_sets) if instance.set_blues[s]]
    best: CMVRun | None = None
    best_selection: list[int] = []
    best_value = math.inf
    runs: list[CMVRun] = []
    budget_values: list[float] = []
    for theta in thetas:
        kept = [s for s in useful if instance.set_weights[s] <= theta * (1 + 1e-12)]
        n_scales = max(1, math.ceil(math.log2(max(len(kept), 1) / light_eps)))
        for b in budgets:
            if b == "theory":
                value = theory_budget(shared_set_count(instance, kept), n_scales, instance.n_blues)
            elif b == "shared":
                value = shared_budget(shared_set_count(instance, kept), n_scales)
            else:
                value = float(b)
            run = cmv_cover(
                instance, theta, value,
                light_eps=light_eps, greedy_candidates=greedy_candidates, prune_steps=prune_steps,
                select=select,
            )
            if run is None:
                continue
            budget_values.append(value)
            selection = instance.prune(run.selection) if prune else run.selection
            value = instance.cost(selection) if objective is None else float(objective(selection))
            if keep_runs:
                runs.append(run)
            if value < best_value - 1e-15:
                best, best_selection, best_value = run, selection, value
    assert best is not None  # theta = lb keeps, for every blue element, its cheapest set
    return CMVResult(
        selection=sorted(best_selection),
        cost=instance.cost(best_selection),
        best_theta=best.theta,
        best_budget=best.budget,
        runs=runs,
        thetas=[float(t) for t in thetas],
        budgets=budget_values,
        lower_bound=lb,
        upper_bound=ub,
        seconds=time.perf_counter() - t0,
        best_run=best,
    )
