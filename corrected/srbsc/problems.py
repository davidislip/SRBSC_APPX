"""Two-stage stochastic red-blue set covering problems and their reductions.

Three problems from the thesis are modelled here, each directly from its definition:

* :class:`SRBSCFix` -- 2S-SRBSC with simple recourse (SRBSC-FIX): first-stage sets are
  chosen once; in every scenario each blue element left uncovered costs a fixed
  penalty ``mu``.  With ``mu = math.inf`` the same class is the scenario-robust
  problem RRBSC (no recourse: every blue must be covered in every scenario).
* :class:`TwoStageSRBSC` -- general 2S-SRBSC with second-stage (recourse) sets.

Each class exposes ``to_rbsc()``, the reduction to a weighted deterministic RBSC
instance used to transfer the approximation algorithms.  The reductions in the other
direction (RBSC -> RRBSC, set cover -> RRBSC, RRBSC -> SRBSC-FIX with a finite penalty)
that are used for the hardness results are provided as functions.
"""
from __future__ import annotations

import math
from typing import Hashable, Iterable, Sequence

import numpy as np

from .rbsc import RBSCInstance

__all__ = [
    "SRBSCFix",
    "TwoStageSRBSC",
    "rrbsc_from_rbsc",
    "rrbsc_from_set_cover",
    "finite_penalty_for_rrbsc",
]


def _ordered_unique(items: Iterable[Hashable]) -> tuple:
    return tuple(dict.fromkeys(items))


class SRBSCFix:
    """SRBSC-FIX: stochastic red-blue set covering with simple (fixed-cost) recourse.

    Parameters
    ----------
    probs:
        Scenario probabilities ``p_xi`` (positive, summing to one).
    reds, blues:
        ``reds[xi]`` / ``blues[xi]`` are the red / blue elements of scenario ``xi``.
    sets:
        ``sets[j][xi]`` is the realisation ``S_j(xi)`` of first-stage set ``j`` in
        scenario ``xi``; it must be a subset of ``reds[xi] | blues[xi]``.
    mu:
        Penalty paid for every blue element left uncovered in a scenario.  Use
        ``math.inf`` for the robust problem RRBSC.
    """

    def __init__(
        self,
        probs: Sequence[float],
        reds: Sequence[Iterable[Hashable]],
        blues: Sequence[Iterable[Hashable]],
        sets: Sequence[Sequence[Iterable[Hashable]]],
        mu: float,
    ) -> None:
        self.probs = np.asarray(probs, dtype=float)
        if self.probs.ndim != 1 or len(self.probs) == 0:
            raise ValueError("at least one scenario is required")
        if np.any(self.probs <= 0) or abs(self.probs.sum() - 1.0) > 1e-9:
            raise ValueError("scenario probabilities must be positive and sum to one")
        if not (len(reds) == len(blues) == self.n_scenarios):
            raise ValueError("reds and blues need one entry per scenario")
        self.reds = tuple(_ordered_unique(r) for r in reds)
        self.blues = tuple(_ordered_unique(b) for b in blues)
        for xi in range(self.n_scenarios):
            if set(self.reds[xi]) & set(self.blues[xi]):
                raise ValueError(f"scenario {xi}: an element is both red and blue")
        self.sets = tuple(tuple(frozenset(members) for members in per_scenario) for per_scenario in sets)
        for j, per_scenario in enumerate(self.sets):
            if len(per_scenario) != self.n_scenarios:
                raise ValueError(f"set {j} needs one realisation per scenario")
            for xi, members in enumerate(per_scenario):
                if not members <= (set(self.reds[xi]) | set(self.blues[xi])):
                    raise ValueError(f"set {j}, scenario {xi}: unknown element")
        if mu < 0:
            raise ValueError("the penalty mu must be non-negative")
        self.mu = float(mu)

    # ------------------------------------------------------------------ sizes
    @property
    def n_sets(self) -> int:
        return len(self.sets)

    @property
    def n_scenarios(self) -> int:
        return int(self.probs.shape[0])

    @property
    def n_blue_pairs(self) -> int:
        """N = total number of blue element-scenario pairs."""
        return sum(len(b) for b in self.blues)

    @property
    def beta_prime(self) -> float:
        """Average number of blue elements per scenario."""
        return self.n_blue_pairs / self.n_scenarios

    def blue_pairs_in_set(self, j: int) -> int:
        return sum(len(self.sets[j][xi] & set(self.blues[xi])) for xi in range(self.n_scenarios))

    @property
    def max_blue_pairs_per_set(self) -> int:
        """k = the largest number of blue element-scenario pairs in one first-stage set."""
        return max((self.blue_pairs_in_set(j) for j in range(self.n_sets)), default=0)

    @property
    def epsilon(self) -> float:
        """Fraction of all blue pairs contained in the first-stage set holding the most."""
        return self.max_blue_pairs_per_set / self.n_blue_pairs if self.n_blue_pairs else 0.0

    # ------------------------------------------------------------------ objective (from the definition)
    def set_red_mass(self, j: int) -> float:
        """r_j = sum_xi p_xi |R(xi) & S_j(xi)|: the red mass of first-stage set j on its own."""
        return float(
            sum(self.probs[xi] * len(self.sets[j][xi] & set(self.reds[xi])) for xi in range(self.n_scenarios))
        )

    def red_mass(self, selection: Iterable[int]) -> float:
        """Expected number of red elements covered by the selected first-stage sets."""
        sel = list(selection)
        total = 0.0
        for xi in range(self.n_scenarios):
            union = set().union(*(self.sets[j][xi] for j in sel)) if sel else set()
            total += self.probs[xi] * len(union & set(self.reds[xi]))
        return float(total)

    def uncovered_mass(self, selection: Iterable[int]) -> float:
        """Expected number of blue elements left uncovered by the selected sets."""
        sel = list(selection)
        total = 0.0
        for xi in range(self.n_scenarios):
            union = set().union(*(self.sets[j][xi] for j in sel)) if sel else set()
            total += self.probs[xi] * len(set(self.blues[xi]) - union)
        return float(total)

    def is_robust_feasible(self, selection: Iterable[int]) -> bool:
        """True iff the selection covers every blue element in every scenario."""
        return self.uncovered_mass(selection) == 0.0

    def cost(self, selection: Iterable[int]) -> float:
        """SRBSC-FIX objective: red mass plus ``mu`` times the uncovered blue mass."""
        sel = list(selection)
        uncovered = self.uncovered_mass(sel)
        penalty = 0.0 if uncovered == 0.0 else self.mu * uncovered
        return self.red_mass(sel) + penalty

    def do_nothing_cost(self) -> float:
        """Cost of selecting no first-stage set (pay the penalty for every blue)."""
        return self.cost([])

    def with_penalty(self, mu: float) -> "SRBSCFix":
        """The same instance with a different penalty."""
        return SRBSCFix(self.probs, self.reds, self.blues, self.sets, mu)

    # ------------------------------------------------------------------ reduction to weighted RBSC
    def to_rbsc(self) -> RBSCInstance:
        """Reduce to weighted RBSC (Lemma: SRBSC-FIX -> weighted RBSC).

        Blue elements are the blue element-scenario pairs.  Red elements are the red
        element-scenario pairs (weight ``p_xi``) plus one *penalty element* per blue
        pair (weight ``mu * p_xi``).  Sets ``0..n-1`` are the first-stage sets; they are
        followed by one two-element *penalty set* per blue pair.  The instance therefore
        has ``n + N`` sets, where ``N`` is the number of blue pairs.

        For RRBSC (``mu = inf``) there is no recourse and the penalty elements and sets
        are omitted, giving an instance with ``n`` sets.
        """
        red_index: dict[tuple, int] = {}
        blue_index: dict[tuple, int] = {}
        weights: list[float] = []
        for xi in range(self.n_scenarios):
            for r in self.reds[xi]:
                red_index[(xi, r)] = len(weights)
                weights.append(float(self.probs[xi]))
            for b in self.blues[xi]:
                blue_index[(xi, b)] = len(blue_index)
        set_reds: list[list[int]] = []
        set_blues: list[list[int]] = []
        labels: list[tuple] = []
        for j in range(self.n_sets):
            reds_j, blues_j = [], []
            for xi in range(self.n_scenarios):
                for e in self.sets[j][xi]:
                    if (xi, e) in red_index:
                        reds_j.append(red_index[(xi, e)])
                    else:
                        blues_j.append(blue_index[(xi, e)])
            set_reds.append(reds_j)
            set_blues.append(blues_j)
            labels.append(("S", j))
        if math.isfinite(self.mu):
            for (xi, b), b_idx in blue_index.items():
                penalty_red = len(weights)
                weights.append(self.mu * float(self.probs[xi]))
                set_reds.append([penalty_red])
                set_blues.append([b_idx])
                labels.append(("P", xi, b))
        inst = RBSCInstance(weights, len(blue_index), set_reds, set_blues, labels)
        inst.n_first_stage = self.n_sets
        return inst

    def first_stage_of(self, cover: Iterable[int]) -> list[int]:
        """First-stage sets used by a cover of the reduced instance ``to_rbsc()``."""
        return sorted(s for s in set(cover) if s < self.n_sets)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"SRBSCFix(n_sets={self.n_sets}, n_scenarios={self.n_scenarios}, "
            f"blue_pairs={self.n_blue_pairs}, mu={self.mu:g})"
        )


class TwoStageSRBSC:
    """General two-stage stochastic red-blue set covering (2S-SRBSC).

    Parameters
    ----------
    reds0, blues0, sets0:
        First-stage red and blue elements and the first-stage sets ``S_j``.
    probs, reds, blues:
        Scenario probabilities and the per-scenario red / blue elements.
    sets:
        ``sets[j][xi]`` is ``S_j(xi)``, the realisation of first-stage set ``j``.
    recourse:
        ``recourse[xi][i]`` is the second-stage set ``T_i(xi)``.
    sigma:
        Cost multiplier (>= 1) applied to second-stage red elements.
    """

    def __init__(
        self,
        reds0: Iterable[Hashable],
        blues0: Iterable[Hashable],
        sets0: Sequence[Iterable[Hashable]],
        probs: Sequence[float],
        reds: Sequence[Iterable[Hashable]],
        blues: Sequence[Iterable[Hashable]],
        sets: Sequence[Sequence[Iterable[Hashable]]],
        recourse: Sequence[Sequence[Iterable[Hashable]]],
        sigma: float = 1.0,
    ) -> None:
        self.reds0 = _ordered_unique(reds0)
        self.blues0 = _ordered_unique(blues0)
        self.sets0 = tuple(frozenset(s) for s in sets0)
        self.probs = np.asarray(probs, dtype=float)
        if np.any(self.probs <= 0) or abs(self.probs.sum() - 1.0) > 1e-9:
            raise ValueError("scenario probabilities must be positive and sum to one")
        self.reds = tuple(_ordered_unique(r) for r in reds)
        self.blues = tuple(_ordered_unique(b) for b in blues)
        self.sets = tuple(tuple(frozenset(m) for m in per_scenario) for per_scenario in sets)
        self.recourse = tuple(tuple(frozenset(m) for m in per_scenario) for per_scenario in recourse)
        if self.probs.ndim != 1 or len(self.probs) == 0:
            raise ValueError("at least one scenario is required")
        if len(self.sets) != len(self.sets0):
            raise ValueError("sets and sets0 must describe the same first-stage sets")
        if not (len(self.reds) == len(self.blues) == len(self.recourse) == self.n_scenarios):
            raise ValueError("one entry per scenario is required")
        # The same consistency checks as SRBSCFix: the reduction to RBSC relies on them.
        if set(self.reds0) & set(self.blues0):
            raise ValueError("first stage: an element is both red and blue")
        known0 = set(self.reds0) | set(self.blues0)
        for j, members in enumerate(self.sets0):
            if not members <= known0:
                raise ValueError(f"first-stage set {j}: unknown element")
        for xi in range(self.n_scenarios):
            if set(self.reds[xi]) & set(self.blues[xi]):
                raise ValueError(f"scenario {xi}: an element is both red and blue")
            known = set(self.reds[xi]) | set(self.blues[xi])
            for j, per_scenario in enumerate(self.sets):
                if len(per_scenario) != self.n_scenarios:
                    raise ValueError(f"set {j} needs one realisation per scenario")
                if not per_scenario[xi] <= known:
                    raise ValueError(f"set {j}, scenario {xi}: unknown element")
            for i, members in enumerate(self.recourse[xi]):
                if not members <= known:
                    raise ValueError(f"recourse set {i}, scenario {xi}: unknown element")
        if sigma < 1:
            raise ValueError("sigma must be at least one")
        self.sigma = float(sigma)

    @property
    def n_sets(self) -> int:
        return len(self.sets0)

    @property
    def n_scenarios(self) -> int:
        return int(self.probs.shape[0])

    @property
    def n_recourse(self) -> tuple[int, ...]:
        return tuple(len(t) for t in self.recourse)

    # ------------------------------------------------------------------ objective (from the definition)
    def is_feasible(self, first: Iterable[int], second: Sequence[Iterable[int]]) -> bool:
        first = list(first)
        union0 = set().union(*(self.sets0[j] for j in first)) if first else set()
        if not set(self.blues0) <= union0:
            return False
        for xi in range(self.n_scenarios):
            chosen = [self.sets[j][xi] for j in first] + [self.recourse[xi][i] for i in second[xi]]
            union = set().union(*chosen) if chosen else set()
            if not set(self.blues[xi]) <= union:
                return False
        return True

    def cost(self, first: Iterable[int], second: Sequence[Iterable[int]]) -> float:
        """2S-SRBSC objective of first-stage choice ``first`` and recourse choices ``second``."""
        first = list(first)
        union0 = set().union(*(self.sets0[j] for j in first)) if first else set()
        total = float(len(union0 & set(self.reds0)))
        for xi in range(self.n_scenarios):
            chosen = [self.sets[j][xi] for j in first] + [self.recourse[xi][i] for i in second[xi]]
            union = set().union(*chosen) if chosen else set()
            total += self.sigma * self.probs[xi] * len(union & set(self.reds[xi]))
        return total

    def first_stage_weight(self, j: int) -> float:
        """w_j: first-stage reds of S_j plus sigma times the expected scenario reds of S_j(xi)."""
        w = float(len(self.sets0[j] & set(self.reds0)))
        for xi in range(self.n_scenarios):
            w += self.sigma * self.probs[xi] * len(self.sets[j][xi] & set(self.reds[xi]))
        return w

    # ------------------------------------------------------------------ reduction to weighted RBSC
    def to_rbsc(self) -> RBSCInstance:
        """Reduce to weighted RBSC (Lemma: general 2S-SRBSC -> weighted RBSC).

        Sets ``0..n-1`` are the first-stage sets (each spanning its first-stage elements
        and its realisation in every scenario); they are followed by the second-stage
        sets, scenario by scenario.  First-stage reds have weight 1 and scenario reds
        weight ``sigma * p_xi``.
        """
        red_index: dict[tuple, int] = {}
        blue_index: dict[tuple, int] = {}
        weights: list[float] = []
        for r in self.reds0:
            red_index[("I", r)] = len(weights)
            weights.append(1.0)
        for b in self.blues0:
            blue_index[("I", b)] = len(blue_index)
        for xi in range(self.n_scenarios):
            for r in self.reds[xi]:
                red_index[(xi, r)] = len(weights)
                weights.append(self.sigma * float(self.probs[xi]))
            for b in self.blues[xi]:
                blue_index[(xi, b)] = len(blue_index)

        def split(stage, members):
            reds, blues = [], []
            for e in members:
                if (stage, e) in red_index:
                    reds.append(red_index[(stage, e)])
                elif (stage, e) in blue_index:
                    blues.append(blue_index[(stage, e)])
                else:
                    raise ValueError(f"unknown element {e!r} in stage {stage!r}")
            return reds, blues

        set_reds, set_blues, labels = [], [], []
        for j in range(self.n_sets):
            reds_j, blues_j = split("I", self.sets0[j])
            for xi in range(self.n_scenarios):
                r, b = split(xi, self.sets[j][xi])
                reds_j += r
                blues_j += b
            set_reds.append(reds_j)
            set_blues.append(blues_j)
            labels.append(("S", j))
        for xi in range(self.n_scenarios):
            for i, members in enumerate(self.recourse[xi]):
                r, b = split(xi, members)
                set_reds.append(r)
                set_blues.append(b)
                labels.append(("T", xi, i))
        inst = RBSCInstance(weights, len(blue_index), set_reds, set_blues, labels)
        inst.n_first_stage = self.n_sets
        return inst

    def split_cover(self, cover: Iterable[int]) -> tuple[list[int], list[list[int]]]:
        """Translate a cover of ``to_rbsc()`` back into first- and second-stage choices."""
        cover = set(cover)
        first = sorted(s for s in cover if s < self.n_sets)
        second: list[list[int]] = []
        offset = self.n_sets
        for xi in range(self.n_scenarios):
            second.append([i for i in range(len(self.recourse[xi])) if offset + i in cover])
            offset += len(self.recourse[xi])
        return first, second


# ---------------------------------------------------------------------- reductions used for hardness
def rrbsc_from_rbsc(instance: RBSCInstance) -> SRBSCFix:
    """RBSC -> RRBSC: an RBSC instance is an RRBSC instance with a single scenario.

    Red weights are not representable in (unweighted) RRBSC, so the instance must have
    unit weights.
    """
    if not np.allclose(instance.weights, 1.0):
        raise ValueError("the reduction is stated for unweighted RBSC (unit red weights)")
    reds = [("r", r) for r in range(instance.n_reds)]
    blues = [("b", b) for b in range(instance.n_blues)]
    sets = [
        [frozenset([("r", r) for r in instance.set_reds[s]] + [("b", b) for b in instance.set_blues[s]])]
        for s in range(instance.n_sets)
    ]
    return SRBSCFix([1.0], [reds], [blues], sets, math.inf)


def rrbsc_from_set_cover(n_elements: int, sets: Sequence[Iterable[int]]) -> SRBSCFix:
    """Set cover -> RRBSC with one scenario per element.

    Scenario ``xi`` has the single blue element ``e_xi`` and one red element per set;
    ``S_j(xi)`` contains its own red element and, if ``e_xi`` belongs to set ``j``, the
    blue element.  With equally likely scenarios the RRBSC objective of a selection
    equals the number of selected sets, and a selection is feasible iff it is a set
    cover.
    """
    m = int(n_elements)
    members = [frozenset(int(e) for e in s) for s in sets]
    probs = [1.0 / m] * m
    reds = [[("r", j) for j in range(len(members))] for _ in range(m)]
    blues = [[("e", xi)] for xi in range(m)]
    scenario_sets = [
        [frozenset([("r", j)] + ([("e", xi)] if xi in members[j] else [])) for xi in range(m)]
        for j in range(len(members))
    ]
    return SRBSCFix(probs, reds, blues, scenario_sets, math.inf)


def finite_penalty_for_rrbsc(instance: SRBSCFix) -> float:
    """A finite penalty that turns a (feasible) RRBSC instance into an equivalent SRBSC-FIX one.

    With ``mu = W / p_min + 1``, where ``W`` is the total red mass and ``p_min`` the
    smallest scenario probability, paying the penalty for even one blue element costs
    more than selecting every first-stage set.  Hence the optimal values coincide, and
    any SRBSC-FIX solution that leaves a blue uncovered can be replaced by "select all
    sets" without increasing its cost.
    """
    total_red_mass = float(sum(instance.probs[xi] * len(instance.reds[xi]) for xi in range(instance.n_scenarios)))
    return total_red_mass / float(instance.probs.min()) + 1.0
