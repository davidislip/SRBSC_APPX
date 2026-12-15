"""Two-level algorithm for weighted red-blue set cover with a block structure.

This is Section 5 of the write-up.  The sets of the instance are partitioned into *blocks*:
for general 2S-SRBSC the first-stage sets and, for every scenario, its second-stage sets; for
SRBSC-FIX the first-stage sets and every penalty set by itself.  The algorithm is greedy over
the blocks.  One greedy step asks, for every block and for a grid of guesses of what an optimal
solution spends in that block, a *density oracle* (Algorithm 2 of the write-up): the weighted
algorithm of Section 3 (``cmv_cover``) is run on the sets of the block that still contain an
uncovered blue element, with the *residual* red weights (a red element of an already selected
set weighs nothing), and the initial part of that run (the light sets, then the rounds one
after the other) with the smallest residual red weight per newly covered blue element is the
answer.  The step takes the answer of smallest density over all blocks and guesses.

If every red element lies in sets of at most ``f`` blocks, the cover costs at most
``2 f (1 + eta) H(k) max_g Q_g`` times the optimum, where for block ``g`` with ``|J_g|`` sets,
``L_g = max(1, ceil(log2(|J_g| / light_eps)))`` and ``m_g`` sets that share a red element of
positive weight with another set of the block,
``Q_g = light_eps + L_g max(3 c0 m_g^(1/3), 2 / (1 - 1/e))`` and ``c0 = (2 / (1 - 1/e))^(2/3)``
(Theorem 5.3 of the write-up; ``two_level_guarantee``).  For 2S-SRBSC ``f = 2``, so the number
of scenarios enters only through ``H(k)``.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix

from srbsc import RBSCInstance, SRBSCFix, TwoStageSRBSC

from cmv_rbsc import _harmonic, cmv_cover

__all__ = [
    "C0",
    "DensityCandidate",
    "TwoLevelStep",
    "TwoLevelResult",
    "TwoLevelFixResult",
    "density_budget",
    "density_oracle",
    "guess_grid",
    "positive_shared_count",
    "block_overlap",
    "two_level",
    "two_level_guarantee",
    "two_level_ratio",
    "two_stage_blocks",
    "srbsc_fix_blocks",
    "two_level_two_stage",
    "two_level_srbsc_fix",
]

_CE = 1.0 - 1.0 / math.e
C0 = (2.0 / _CE) ** (2.0 / 3.0)
"""``(2 / (1 - 1/e))^(2/3)``, about 2.155: the constant of the exclusion budgets."""


# --------------------------------------------------------------------------- small helpers
def _n_scales(n_kept: int, light_eps: float) -> int:
    return max(1, math.ceil(math.log2(max(n_kept, 1) / light_eps)))


def density_budget(n_shared_sets: int, n_scales: int) -> float:
    """Exclusion budget of the density oracle, ``c0 L m_c^(1/3)`` (0 when no set is shared).

    It minimises ``A + (4 L^(3/2) sqrt(m_c) / (1 - 1/e)) / sqrt(A)``: the budget of the analysis
    of Section 3 without the factor ``H(k)^(2/3)``, because the oracle is judged by a density and
    not by the cost of a whole cover.
    """
    if n_shared_sets <= 0:
        return 0.0
    return C0 * n_scales * n_shared_sets ** (1.0 / 3.0)


def positive_shared_count(weights, set_reds) -> int:
    """Number of the given sets that share a red element of positive weight with another of them."""
    degree: dict[int, int] = {}
    for reds in set_reds:
        for i in reds:
            if weights[i] > 0:
                degree[i] = degree.get(i, 0) + 1
    return sum(1 for reds in set_reds if any(weights[i] > 0 and degree[i] >= 2 for i in reds))


def guess_grid(weights, eta: float, kind: str = "geometric") -> list[float]:
    """Guesses for one block, given the positive residual weights of its live sets.

    ``"weights"`` is the grid of Algorithm 3: ``w (1 + eta)^i`` for every weight ``w`` and
    ``0 <= i <= ceil(log_{1+eta} n)``, ``n`` the number of sets.  ``"geometric"`` is
    ``w_min (1 + eta)^i`` up to the first value that is at least ``n w_max``.  Both contain a
    point of ``[x, (1 + eta) x]`` for every ``x`` that is at least the largest weight of some
    subfamily and at most the sum of its weights, which is all the analysis needs.
    """
    weights = sorted(float(w) for w in weights if w > 0)
    if not weights:
        return []
    n = len(weights)
    if kind == "weights":
        top = max(0, math.ceil(math.log(n) / math.log1p(eta) - 1e-12))
        values = sorted({w * (1.0 + eta) ** i for w in weights for i in range(top + 1)})
    elif kind == "geometric":
        values, stop = [weights[0]], n * weights[-1]
        while values[-1] < stop * (1 - 1e-12):
            values.append(values[-1] * (1.0 + eta))
    else:
        raise ValueError("kind must be 'geometric' or 'weights'")
    out: list[float] = []
    for v in values:
        if not out or v > out[-1] * (1 + 1e-9):
            out.append(v)
    return out


def block_overlap(instance: RBSCInstance, blocks) -> int:
    """Largest number of blocks that have a set containing one and the same red element."""
    seen: dict[int, set[int]] = {}
    for g, block in enumerate(blocks):
        for s in block:
            for i in instance.set_reds[s]:
                seen.setdefault(i, set()).add(g)
    return max((len(v) for v in seen.values()), default=1)


# --------------------------------------------------------------------------- records
@dataclass
class DensityCandidate:
    """Answer of the density oracle for one block, one guess and one budget."""

    block: int
    theta: float
    budget: float
    sets: list[int]
    """The family returned (indices of sets of the whole instance)."""
    cost: float
    """Its residual red weight: the increase of the cost of the cover if it is selected."""
    n_new_blues: int
    density: float
    n_scales: int = 1
    n_shared: int = 0
    a_tilde: float = 0.0
    """``(L / (1 - 1/e)) max_t min(2 d_t, 2 sqrt(2 theta d_t / rho_t))`` of the run, ``d_t`` the largest bundle of bin ``t``."""
    light_sets: list[int] = field(default_factory=list)
    step_sets: list[list[int]] = field(default_factory=list)
    step_keys: list[float] = field(default_factory=list)
    step_red_weights: list[float] = field(default_factory=list)
    """Per round: the weight, over the red elements alive in the round's bin, of the family it selected."""
    step_new_blues: list[int] = field(default_factory=list)
    """Per round: the number of blue elements it covered for the first time."""
    prefix_costs: list[float] = field(default_factory=list)
    prefix_covered: list[int] = field(default_factory=list)


@dataclass
class TwoLevelStep:
    """One greedy step: the family selected and, on request, all the candidates it was chosen from."""

    uncovered_before: int
    chosen: DensityCandidate
    candidates: dict[int, list[DensityCandidate]] = field(default_factory=dict)


@dataclass
class TwoLevelResult:
    selection: list[int]
    cost: float
    steps: list[TwoLevelStep]
    oracle_calls: int
    n_free_sets: int
    """Sets taken because all their red elements were already paid for."""
    seconds: float = 0.0


@dataclass
class TwoLevelFixResult:
    first_stage: list[int]
    cost: float
    """Objective value of SRBSC-FIX for the first-stage sets of the cover."""
    cover_cost: float
    result: TwoLevelResult


# --------------------------------------------------------------------------- the density oracle
class _BlockView:
    """The sets of one block that contain an uncovered blue element, with the residual weights."""

    def __init__(self, instance: RBSCInstance, block: int, block_sets, uncovered, residual):
        self.block = block
        self.live = [s for s in block_sets if any(uncovered[b] for b in instance.set_blues[s])]
        reds = sorted({i for s in self.live for i in instance.set_reds[s]})
        index = {i: j for j, i in enumerate(reds)}
        self.weights = np.asarray(residual, dtype=float)[reds] if reds else np.zeros(0)
        self.set_reds = [tuple(index[i] for i in instance.set_reds[s]) for s in self.live]
        self.set_blues = [tuple(b for b in instance.set_blues[s] if uncovered[b]) for s in self.live]
        # the same expression as RBSCInstance.set_weights, so that both agree on which sets a guess keeps
        self.set_weights = np.array([float(self.weights[list(r)].sum()) if r else 0.0 for r in self.set_reds])

    def call(self, theta: float, budget="theory", *, light_eps: float = 1.0, **cover_options):
        """Algorithm 2: run ``cmv_cover`` on the sets of weight at most ``theta`` and return the best prefix."""
        kept = [p for p in range(len(self.live)) if self.set_weights[p] <= theta * (1 + 1e-12)]
        if not kept:
            return None
        blues = sorted({b for p in kept for b in self.set_blues[p]})
        index = {b: j for j, b in enumerate(blues)}
        sub = RBSCInstance(
            self.weights, len(blues),
            [self.set_reds[p] for p in kept],
            [[index[b] for b in self.set_blues[p]] for p in kept],
        )
        scales = _n_scales(len(kept), light_eps)
        shared = positive_shared_count(self.weights, sub.set_reds)
        value = density_budget(shared, scales) if budget == "theory" else float(budget)
        run = cmv_cover(sub, theta, value, light_eps=light_eps, **cover_options)
        if run is None:  # cannot happen: the kept sets cover the blue elements of the sub-instance
            raise AssertionError("the density oracle was called with a guess that keeps no cover")
        # prefixes: the light sets, then one round after the other
        groups = [list(run.light_sets)] + [list(step.sets) for step in run.steps]
        seen: set[int] = set()
        covered: set[int] = set()
        cost = 0.0
        best = None
        prefix_costs, prefix_covered = [], []
        for pos, group in enumerate(groups):
            for p in group:
                for i in sub.set_reds[p]:
                    if i not in seen:
                        seen.add(i)
                        cost += float(self.weights[i])
                covered.update(sub.set_blues[p])
            prefix_costs.append(cost)
            prefix_covered.append(len(covered))
            if covered and (best is None or cost * best[1] < best[0] * len(covered)):
                best = (cost, len(covered), pos)
        if best is None:
            raise AssertionError("a run of cmv_cover covers every blue element of its instance")
        local = [p for group in groups[: best[2] + 1] for p in group]
        reds = sorted({i for p in local for i in sub.set_reds[p]})
        exact = float(self.weights[reds].sum()) if reds else 0.0
        worst = 0.0
        for b in run.bins:
            if b.sets:
                d = b.max_red_degree
                worst = max(worst, min(2.0 * d, 2.0 * math.sqrt(2.0 * run.theta * d / b.r_low)))
        to_global = [self.live[p] for p in kept]
        return DensityCandidate(
            self.block, float(theta), value, [to_global[p] for p in local], exact, best[1], exact / best[1],
            n_scales=scales, n_shared=shared, a_tilde=run.n_scales / _CE * worst,
            light_sets=[to_global[p] for p in run.light_sets],
            step_sets=[[to_global[p] for p in step.sets] for step in run.steps],
            step_keys=[step.best_key for step in run.steps],
            step_red_weights=[step.red_weight for step in run.steps],
            step_new_blues=[step.new_blues for step in run.steps],
            prefix_costs=prefix_costs, prefix_covered=prefix_covered,
        )


def density_oracle(
    instance: RBSCInstance, block_sets, uncovered, residual, theta: float, budget="theory",
    *, light_eps: float = 1.0, block: int = -1, **cover_options,
) -> DensityCandidate | None:
    """Algorithm 2 of the write-up for one block, one guess ``theta`` and one budget.

    ``uncovered`` is a boolean mask over the blue elements and ``residual`` the residual red
    weights.  Among the sets of ``block_sets`` that contain an uncovered blue element, those of
    residual weight at most ``theta`` are kept; ``cmv_cover`` is run on them with the budget
    ``density_budget`` (``budget="theory"``) or the given number, and the initial part of the
    run with the smallest residual weight per uncovered blue element it covers is returned.
    ``None`` when the guess keeps no set.
    """
    return _BlockView(instance, block, block_sets, uncovered, residual).call(
        theta, budget, light_eps=light_eps, **cover_options
    )


# --------------------------------------------------------------------------- greedy over the blocks
def two_level(
    instance: RBSCInstance,
    blocks,
    *,
    eta: float = 1.0,
    budgets=("theory",),
    light_eps: float = 1.0,
    grid: str = "geometric",
    single_sets: bool = False,
    keep_candidates: bool = False,
    **cover_options,
) -> TwoLevelResult:
    """Algorithm 3 of the write-up: greedy over the blocks with the density oracle.

    ``blocks`` is a list of lists of set indices; every set that contains a blue element must
    lie in exactly one block.  ``budgets`` lists the exclusion budgets tried for every guess
    (``"theory"`` is ``density_budget``); with ``single_sets`` every single set is a candidate
    as well.  Additional candidates keep the guarantee.  ``grid`` selects the guesses of a
    block (see ``guess_grid``).  Options not listed are passed to ``cmv_cover``.
    """
    t0 = time.perf_counter()
    blocks = [list(b) for b in blocks]
    n_sets, n_reds, n_blues = instance.n_sets, instance.n_reds, instance.n_blues
    owner = np.full(n_sets, -1, dtype=int)
    for g, block in enumerate(blocks):
        for s in block:
            if owner[s] != -1:
                raise ValueError(f"set {s} lies in two blocks")
            owner[s] = g
    if any(owner[s] == -1 and instance.set_blues[s] for s in range(n_sets)):
        raise ValueError("a set that contains a blue element lies in no block")
    if not instance.is_feasible():
        raise ValueError("the RBSC instance is infeasible: a blue element is in no set")

    def incidence(lists, n_cols):
        rows = [s for s, members in enumerate(lists) for _ in members]
        cols = [e for members in lists for e in members]
        return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_sets, n_cols))

    red_matrix = incidence(instance.set_reds, n_reds)
    blue_matrix = incidence(instance.set_blues, n_blues)
    red_blocks: list[set[int]] = [set() for _ in range(n_reds)]
    blue_blocks: list[set[int]] = [set() for _ in range(n_blues)]
    for s in range(n_sets):
        if owner[s] >= 0:
            for i in instance.set_reds[s]:
                red_blocks[i].add(int(owner[s]))
            for b in instance.set_blues[s]:
                blue_blocks[b].add(int(owner[s]))

    uncovered = np.ones(n_blues, dtype=bool)
    residual = np.array(instance.weights, dtype=float)
    dirty = [True] * len(blocks)
    cache: list[list[DensityCandidate]] = [[] for _ in blocks]
    selection: list[int] = []
    steps: list[TwoLevelStep] = []
    calls = 0
    n_free = 0

    def take(sets) -> None:
        for s in sets:
            selection.append(int(s))
            for i in instance.set_reds[s]:
                if residual[i] > 0:
                    residual[i] = 0.0
                    for g in red_blocks[i]:
                        dirty[g] = True
            for b in instance.set_blues[s]:
                if uncovered[b]:
                    uncovered[b] = False
                    for g in blue_blocks[b]:
                        dirty[g] = True

    while uncovered.any():
        weight = red_matrix @ residual
        reach = blue_matrix @ uncovered.astype(float)
        free = np.flatnonzero((reach > 0) & (weight <= 0) & (owner >= 0))
        if free.size:
            n_free += int(free.size)
            take(free)
            continue
        best: DensityCandidate | None = None
        for g, block in enumerate(blocks):
            if dirty[g]:
                live = [s for s in block if reach[s] > 0]
                candidates: list[DensityCandidate] = []
                if len(live) == 1:
                    s = live[0]
                    candidates.append(DensityCandidate(
                        g, float(weight[s]), 0.0, [s], float(weight[s]), int(reach[s]),
                        float(weight[s]) / reach[s],
                    ))
                elif live:
                    view = _BlockView(instance, g, block, uncovered, residual)
                    for theta in guess_grid(view.set_weights, eta, grid):
                        for budget in budgets:
                            calls += 1
                            cand = view.call(theta, budget, light_eps=light_eps, **cover_options)
                            if cand is not None:
                                candidates.append(cand)
                    if single_sets:
                        for s in live:
                            candidates.append(DensityCandidate(
                                g, float(weight[s]), 0.0, [s], float(weight[s]), int(reach[s]),
                                float(weight[s]) / reach[s],
                            ))
                cache[g] = candidates
                dirty[g] = False
            for cand in cache[g]:
                if best is None or cand.density < best.density * (1 - 1e-12):
                    best = cand
        if best is None:  # cannot happen on a feasible instance
            raise AssertionError("no block offers a family for the uncovered blue elements")
        steps.append(TwoLevelStep(
            int(uncovered.sum()), best,
            {g: list(c) for g, c in enumerate(cache) if c} if keep_candidates else {},
        ))
        take(best.sets)
    selection = sorted(set(selection))
    return TwoLevelResult(selection, instance.cost(selection), steps, calls, n_free, time.perf_counter() - t0)


# --------------------------------------------------------------------------- guarantees
def two_level_ratio(
    max_block: int, max_shared: int, n_blues: int, overlap: int = 2, eta: float = 0.0, light_eps: float = 1.0
) -> float:
    """``2 f (1 + eta) H(k) (eps + L_M max(3 c0 M_c^(1/3), 2 / (1 - 1/e)))`` (Corollary 5.5 for ``f = 2``).

    ``max_block`` is the largest number of sets of a block and ``max_shared`` the largest
    number of sets of one block that share a red element of positive weight with another set
    of the same block.
    """
    scales = _n_scales(max_block, light_eps)
    q = light_eps + max(3.0 * density_budget(max_shared, scales), 2.0 * scales / _CE)
    return 2.0 * overlap * (1.0 + eta) * _harmonic(n_blues) * q


def two_level_guarantee(instance: RBSCInstance, blocks, eta: float = 0.0, light_eps: float = 1.0) -> float:
    """The ratio of Theorem 5.3 for this instance and block structure: ``2 f (1 + eta) H(k) max_g Q_g``."""
    worst = 0.0
    for block in blocks:
        sets = [s for s in block if instance.set_blues[s]]
        if not sets:
            continue
        scales = _n_scales(len(sets), light_eps)
        shared = positive_shared_count(instance.weights, [instance.set_reds[s] for s in sets])
        worst = max(worst, light_eps + max(3.0 * density_budget(shared, scales), 2.0 * scales / _CE))
    return 2.0 * block_overlap(instance, blocks) * (1.0 + eta) * _harmonic(instance.n_blues) * worst


# --------------------------------------------------------------------------- the stochastic problems
def two_stage_blocks(instance: TwoStageSRBSC) -> list[list[int]]:
    """Blocks of ``instance.to_rbsc()``: the first-stage sets, then the second-stage sets of each scenario."""
    blocks = [list(range(instance.n_sets))]
    offset = instance.n_sets
    for xi in range(instance.n_scenarios):
        size = len(instance.recourse[xi])
        blocks.append(list(range(offset, offset + size)))
        offset += size
    return blocks


def srbsc_fix_blocks(instance: SRBSCFix) -> list[list[int]]:
    """Blocks of ``instance.to_rbsc()``: the first-stage sets, then every penalty set by itself."""
    n = instance.n_sets
    blocks = [list(range(n))]
    if math.isfinite(instance.mu):
        blocks += [[n + pair] for pair in range(instance.n_blue_pairs)]
    return blocks


def two_level_two_stage(instance: TwoStageSRBSC, **options):
    """Two-level algorithm for general 2S-SRBSC.

    Returns ``(cost, first-stage sets, second-stage sets per scenario, TwoLevelResult)``.
    """
    rbsc = instance.to_rbsc()
    result = two_level(rbsc, two_stage_blocks(instance), **options)
    first, second = instance.split_cover(result.selection)
    return instance.cost(first, second), first, second, result


def two_level_srbsc_fix(instance: SRBSCFix, **options) -> TwoLevelFixResult:
    """Two-level algorithm for SRBSC-FIX; the first-stage sets of the cover are the decision."""
    rbsc = instance.to_rbsc()
    result = two_level(rbsc, srbsc_fix_blocks(instance), **options)
    first_stage = instance.first_stage_of(result.selection)
    return TwoLevelFixResult(first_stage, instance.cost(first_stage), result.cost, result)
