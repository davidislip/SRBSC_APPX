"""Structured instance families used to compare the algorithms."""
from __future__ import annotations

import itertools
import math
import random

from srbsc import RBSCInstance, SRBSCFix, TwoStageSRBSC, harmonic

__all__ = [
    "greedy_tight_family",
    "threshold_tight_instance",
    "planted_min_union",
    "decoy_two_stage",
    "hub_two_stage",
    "combined_two_stage",
    "decoy_srbsc_fix",
    "rows_and_columns",
    "aggregation_exclusion",
    "sparse_srbsc_fix",
    "planted_srbsc_fix",
    "random_two_stage_family",
]

_C0 = (2.0 / (1.0 - 1.0 / math.e)) ** (2.0 / 3.0)


def greedy_tight_family(n: int, big_n: int, delta: float = 1e-3, mu: float = 1.0, scale: float = 1.0):
    """SRBSC-FIX family on which GREEDY-RBSC pays every penalty (corrected chapter, Section 4.3.4).

    ``n`` first-stage sets share one red element (scenario 0); scenario ``k >= 1`` has one blue
    element, in set ``k mod n`` only, and its penalty is
    ``mu p_k = (1 - delta) n p_0 / (scale (k + n - 1))``.  ``scale = 1`` is the family of the
    chapter.  Returns ``(instance, p_0)``; selecting every set costs ``p_0``.
    """
    rel = [(1 - delta) * n / (scale * mu * (k + n - 1)) for k in range(1, big_n + 1)]
    p0 = 1.0 / (1.0 + sum(rel))
    probs = [p0] + [p0 * x for x in rel]
    reds = [["r"]] + [[] for _ in range(big_n)]
    blues = [[]] + [["b"] for _ in range(big_n)]
    sets = [[["r"]] + [(["b"] if k % n == j else []) for k in range(1, big_n + 1)] for j in range(n)]
    return SRBSCFix(probs, reds, blues, sets, mu), p0


def threshold_tight_instance(n: int, mu: float | None = None) -> SRBSCFix:
    """One scenario, one blue element b, sets S_1 = {r_1, b} and S_j = {r_j}: the threshold rule pays n.

    All sets have the same red weight, so the rule compares selecting nothing (cost ``mu``)
    with selecting every set (cost ``n``); the optimum, ``S_1`` alone, costs one.
    """
    mu = float(n) if mu is None else float(mu)
    reds = [[f"r{j}" for j in range(n)]]
    sets = [[[f"r{j}"] + (["b"] if j == 0 else [])] for j in range(n)]
    return SRBSCFix([1.0], reds, [["b"]], sets, mu)


def planted_min_union(
    rng: random.Random, n_vertices: int, edge_prob: float, planted: int, n_blues: int, ell: int | None = None
) -> tuple[RBSCInstance, list[int]]:
    """Unweighted RBSC instance obtained from a planted Min k-Union instance by the reduction of CMV.

    Red elements are the vertices of a random graph ``G(n_vertices, edge_prob)`` to which a
    clique on ``planted`` vertices is added; every edge is a set containing its two
    endpoints and ``ell`` blue elements drawn with replacement from ``n_blues`` (``ell``
    defaults to ``ceil(ln n_blues) + 1``, as in Section 5 of the paper).  The blue elements
    of the clique edges are redrawn until they cover every blue element, so the clique edges
    form a cover that costs ``planted``.  Returns the instance and that cover.
    """
    ell = math.ceil(math.log(n_blues)) + 1 if ell is None else ell
    clique = set(range(planted))
    edges = [
        (u, v)
        for u, v in itertools.combinations(range(n_vertices), 2)
        if (u in clique and v in clique) or rng.random() < edge_prob
    ]
    in_clique = [i for i, (u, v) in enumerate(edges) if u in clique and v in clique]
    if len(in_clique) * ell < n_blues:
        raise ValueError("the planted clique has too few edges to cover the blue elements")
    while True:
        blues = [sorted({rng.randrange(n_blues) for _ in range(ell)}) for _ in edges]
        if len(set().union(*(blues[i] for i in in_clique))) == n_blues:
            break
    instance = RBSCInstance([1.0] * n_vertices, n_blues, [list(e) for e in edges], blues)
    return instance, in_clique


# --------------------------------------------------------------------------- 2S-SRBSC: one first-stage set
def decoy_two_stage(K: int, s: int, P: int | None = None):
    """The family Decoy(K, s, P) of the write-up (Section 5.5): n = 1, at most 4 second-stage sets per scenario.

    One first-stage set (``s`` red elements, one blue element).  ``P`` decoy scenarios of
    probability ``1/(2P)``: two *decoy sets* sharing ``2Ps - 1`` red elements, one blue element
    each, and two cheap private sets for the same blue elements.  ``K - P`` filler scenarios of
    probability ``1/(2(K - P))``: two sets sharing one red element.  The optimum is ``s + 3/2``.
    ``P`` defaults to the largest integer that is at most ``c0 (2K)^(1/3) H(2K+1)^(2/3)``, for
    which the budget of Theorem 3.5 excludes every shared red element.

    Returns ``(instance, optimum, P, lower)``; ``lower = (P + 1) s - 1/2`` is the cost of the
    first-stage set together with all the decoy sets.
    """
    if P is None:
        P = int(math.floor(_C0 * (2 * K) ** (1.0 / 3.0) * harmonic(2 * K + 1) ** (2.0 / 3.0)))
    if not (2 <= P <= K - 1 and s >= 1):
        raise ValueError("need s >= 1 and 2 <= P <= K - 1")
    x = 2 * P * s - 1
    p_decoy, p_filler = 1.0 / (2 * P), 1.0 / (2 * (K - P))
    reds0 = [f"a{i}" for i in range(s)]
    probs, reds, blues, recourse = [], [], [], []
    for _ in range(P):
        shared = [f"x{i}" for i in range(x)]
        probs.append(p_decoy)
        reds.append(shared + ["c1", "c2"])
        blues.append(["b1", "b2"])
        recourse.append([shared + ["b1"], shared + ["b2"], ["c1", "b1"], ["c2", "b2"]])
    for _ in range(K - P):
        probs.append(p_filler)
        reds.append(["x"])
        blues.append(["b1", "b2"])
        recourse.append([["x", "b1"], ["x", "b2"]])
    first = [[[] for _ in range(K)]]
    instance = TwoStageSRBSC(reds0, ["b0"], [reds0 + ["b0"]], probs, reds, blues, first, recourse, sigma=1.0)
    return instance, s + 1.5, P, s + P * x * p_decoy


def hub_two_stage(K: int, d: int, s: int, gamma: int):
    """The family Hub(K, d, s, gamma) of the write-up: n = 1, d + 2 second-stage sets per scenario.

    ``K`` identical scenarios.  A scenario has a red element ``h`` and the sets
    ``G = {h} + (s - 1 reds) + (gamma blues)``, ``B_i = {h} + (s - 1 reds) + {b_i}`` for
    ``i = 1..d`` and ``C = (s reds) + {b_1..b_d}``; ``sigma = K / W`` with
    ``W = 1 + (d + 1)(s - 1)``, so that ``G, B_1, ..., B_d`` together weigh one.  The optimum is
    the first-stage set and ``G`` and ``C`` in every scenario, ``1 + 2 s K / W``.

    Returns ``(instance, optimum, lower)``; ``lower = 1 + K`` is the cost of the first-stage
    set with ``G, B_1, ..., B_d`` in every scenario.
    """
    weight = 1 + (d + 1) * (s - 1)
    if not (d >= 2 and s >= 2 and gamma >= 1 and K >= weight):
        raise ValueError("need d >= 2, s >= 2, gamma >= 1 and K >= 1 + (d + 1)(s - 1)")
    sigma = K / weight
    probs, reds, blues, recourse = [], [], [], []
    for _ in range(K):
        r_g = [f"g{i}" for i in range(s - 1)]
        r_b = [[f"p{i}_{j}" for j in range(s - 1)] for i in range(d)]
        r_c = [f"c{i}" for i in range(s)]
        b_g = [f"G{i}" for i in range(gamma)]
        b_b = [f"B{i}" for i in range(d)]
        probs.append(1.0 / K)
        reds.append(["h"] + r_g + [e for part in r_b for e in part] + r_c)
        blues.append(b_g + b_b)
        recourse.append([["h"] + r_g + b_g] + [["h"] + r_b[i] + [b_b[i]] for i in range(d)] + [r_c + b_b])
    first = [[[] for _ in range(K)]]
    instance = TwoStageSRBSC(["a"], ["b0"], [["a", "b0"]], probs, reds, blues, first, recourse, sigma=sigma)
    return instance, 1.0 + 2 * s * sigma, 1.0 + weight * sigma


def combined_two_stage(K: int, d: int, s: int, gamma: int, F: int, P: int | None = None):
    """Hub scenarios (total probability 1/2), decoy scenarios (1/4) and filler scenarios (1/4) in one instance.

    ``sigma = 1`` and the first-stage set has ``s`` red elements.  ``P`` defaults to the largest
    number of decoy scenarios for which the budget of Theorem 3.5 at the smallest guess still
    covers every shared red element.  The optimum is ``2 s + 3/4``.

    Returns ``(instance, optimum, lower_hub, lower_decoy, P)``: the cost of the first-stage set
    with all hub bundles, and with all decoy sets.
    """
    weight = 1 + (d + 1) * (s - 1)
    if P is None:
        P = 4
        for _ in range(100):
            m_c = K * (d + 1) + 2 * P + 2 * F
            k = 1 + K * (gamma + d) + 2 * P + 2 * F
            new = int(math.floor(_C0 * m_c ** (1.0 / 3.0) * harmonic(k) ** (2.0 / 3.0) - 0.75 / s))
            if new == P:
                break
            P = new
    p_hub, p_decoy, p_filler = 0.5 / K, 0.25 / P, 0.25 / F
    x = 4 * P * s - 1
    reds0 = [f"a{i}" for i in range(s)]
    probs, reds, blues, recourse = [], [], [], []
    for _ in range(K):
        r_g = [f"g{i}" for i in range(s - 1)]
        r_b = [[f"p{i}_{j}" for j in range(s - 1)] for i in range(d)]
        r_c = [f"c{i}" for i in range(s)]
        b_g = [f"G{i}" for i in range(gamma)]
        b_b = [f"B{i}" for i in range(d)]
        probs.append(p_hub)
        reds.append(["h"] + r_g + [e for part in r_b for e in part] + r_c)
        blues.append(b_g + b_b)
        recourse.append([["h"] + r_g + b_g] + [["h"] + r_b[i] + [b_b[i]] for i in range(d)] + [r_c + b_b])
    for _ in range(P):
        shared = [f"x{i}" for i in range(x)]
        probs.append(p_decoy)
        reds.append(shared + ["c1", "c2"])
        blues.append(["b1", "b2"])
        recourse.append([shared + ["b1"], shared + ["b2"], ["c1", "b1"], ["c2", "b2"]])
    for _ in range(F):
        probs.append(p_filler)
        reds.append(["x"])
        blues.append(["b1", "b2"])
        recourse.append([["x", "b1"], ["x", "b2"]])
    first = [[[] for _ in range(K + P + F)]]
    instance = TwoStageSRBSC(reds0, ["b0"], [reds0 + ["b0"]], probs, reds, blues, first, recourse, sigma=1.0)
    optimum = s + K * 2 * s * p_hub + P * 2 * p_decoy + F * p_filler
    return instance, optimum, s + K * weight * p_hub, s + P * x * p_decoy, P


# --------------------------------------------------------------------------- SRBSC-FIX: losses polynomial in n
class _FixBuilder:
    """SRBSC-FIX instances from sets given as lists of (scenario, element) pairs."""

    def __init__(self, probs, mu: float):
        self.probs, self.mu = list(probs), float(mu)
        self.reds = [[] for _ in probs]
        self.blues = [[] for _ in probs]
        self.sets: list[list[tuple]] = []
        self._count = 0

    def red(self, xi: int = 0):
        self._count += 1
        self.reds[xi].append(("r", self._count))
        return xi, ("r", self._count)

    def blue(self, xi: int = 0):
        self._count += 1
        self.blues[xi].append(("b", self._count))
        return xi, ("b", self._count)

    def add(self, members) -> None:
        self.sets.append(list(members))

    def build(self) -> SRBSCFix:
        sets = []
        for members in self.sets:
            per_scenario = [[] for _ in self.probs]
            for xi, e in members:
                per_scenario[xi].append(e)
            sets.append(per_scenario)
        return SRBSCFix(self.probs, self.reds, self.blues, sets, self.mu)


def decoy_srbsc_fix(F: int, s: int):
    """SRBSC-FIX version of the decoy family (Proposition 4.4): the budget of Theorem 3.5 loses about ``c0 n^(1/3) H(N)^(2/3)``.

    Scenario ``a`` (almost all the probability) holds the red elements that matter, scenario
    ``b`` the blue elements with cheap penalties, scenario ``c`` the red elements of the filler
    pairs.  First-stage sets: an anchor (``s`` red elements and a blue element in ``a``); ``P``
    decoy pairs, the two sets of a pair containing the same ``s`` red elements in ``a`` and one
    blue element each in ``b``; ``F`` filler pairs, sharing one red element in ``c``, one blue
    element each in ``b``.  ``P`` is the fixed point of
    ``P = floor(c0 (2P + 2F)^(1/3) H(1 + 2P + 2F)^(2/3) - 0.01)``.

    Returns ``(instance, P, lower)`` with ``lower = (P + 1) s p_a``, the cost of the anchor's
    blue element together with all decoy sets.
    """
    P = 1
    for _ in range(200):
        new = int(math.floor(_C0 * (2 * P + 2 * F) ** (1.0 / 3.0) * harmonic(1 + 2 * P + 2 * F) ** (2.0 / 3.0) - 0.01))
        if new == P:
            break
        P = new
    p_c = 1e-6
    p_b = 0.5 / (20.0 * s * (P + F) + 1.0)
    p_a = 1.0 - p_b - p_c
    builder = _FixBuilder([p_a, p_b, p_c], float(s))
    builder.add([builder.red(0) for _ in range(s)] + [builder.blue(0)])
    for _ in range(P):
        shared = [builder.red(0) for _ in range(s)]
        for _ in range(2):
            builder.add(shared + [builder.blue(1)])
    for _ in range(F):
        shared = [builder.red(2)]
        for _ in range(2):
            builder.add(shared + [builder.blue(1)])
    return builder.build(), P, (P + 1) * s * p_a


def rows_and_columns(p: int, mu: float = 4.0) -> SRBSCFix:
    """The classical instance on which the greedy algorithm for set cover loses a logarithm, as SRBSC-FIX (Proposition 4.5).

    One scenario.  Two *row* sets with ``2^(p+1) - 2`` blue elements each and ``p`` *column*
    sets, column ``i`` holding ``2^i`` blue elements of each row; every set has one red element
    of its own.  ``n = p + 2`` first-stage sets, no set shares a red element, and the optimum is
    the two rows, of cost 2 (for ``mu >= 1`` and ``p >= 2``).
    """
    builder = _FixBuilder([1.0], mu)
    rows: list[list] = [[], []]
    columns = []
    for i in range(1, p + 1):
        column = []
        for row in rows:
            for _ in range(2 ** i):
                b = builder.blue()
                row.append(b)
                column.append(b)
        columns.append(column)
    for row in rows:
        builder.add([builder.red()] + row)
    for column in columns:
        builder.add([builder.red()] + column)
    return builder.build()


def aggregation_exclusion(n1: int):
    """SRBSC-FIX family on which Algorithm 1 loses a factor of order ``n^(1/3)`` for every guess and budget.

    One scenario of probability one, penalty ``mu = 1``, ``n1 >= 4`` even.
    ``K1`` *aggregation gadgets*: ``n1`` sets sharing ``n1^2/4`` red elements, each with
    ``n1^2/4 + 1`` red and ``n1 + 1`` blue elements of its own.
    ``K2`` *exclusion gadgets*: ``n1 + 1`` sets sharing ``n1^2/2`` red elements, each with one
    red and two blue elements of its own (the same set weight ``n1^2/2 + 1``).
    A *pin*: one set with as many private red elements as a whole aggregation gadget weighs
    and so many blue elements that it must be selected.
    In the optimum the pin is selected and all other blue elements are paid by penalties.
    If the exclusion step removes the shared elements of the exclusion gadgets, all their sets
    are selected; if it does not, nothing is excluded and every aggregation gadget is selected
    whole (Proposition 4.6 of the write-up).

    Returns ``(instance, info)`` with ``info`` holding the optimum and the two extra costs.
    """
    if n1 < 4 or n1 % 2:
        raise ValueError("n1 must be even and at least 4")
    a1, w1, b1 = n1 * n1 // 4, n1 * n1 // 4 + 1, n1 + 1
    pin_weight = a1 + n1 * w1
    k1 = math.ceil(pin_weight / (n1 * b1))
    n2, a2 = n1 + 1, n1 * n1 // 2
    k2 = math.ceil(k1 * n1 * b1 / (2 * n2))
    optimum = pin_weight + k1 * n1 * b1 + 2 * k2 * n2
    extra1 = k1 * (a1 + n1 * w1 - n1 * b1)
    extra2 = k2 * (a2 - n2)
    pin_blues = optimum + extra1 + extra2 + pin_weight
    builder = _FixBuilder([1.0], 1.0)
    for _ in range(k1):
        shared = [builder.red() for _ in range(a1)]
        for _ in range(n1):
            builder.add(shared + [builder.red() for _ in range(w1)] + [builder.blue() for _ in range(b1)])
    for _ in range(k2):
        shared = [builder.red() for _ in range(a2)]
        for _ in range(n2):
            builder.add(shared + [builder.red()] + [builder.blue() for _ in range(2)])
    builder.add([builder.red() for _ in range(pin_weight)] + [builder.blue() for _ in range(pin_blues)])
    info = dict(n1=n1, k1=k1, k2=k2, pin_weight=pin_weight, optimum=float(optimum), extra1=float(extra1),
                extra2=float(extra2), lower=float(optimum + min(extra1, extra2)))
    return builder.build(), info


# --------------------------------------------------------------------------- families of the follow-up studies
def sparse_srbsc_fix(
    rng: random.Random,
    n_sets: int,
    n_scenarios: int,
    *,
    elements_per_set: float = 0.5,
    max_size: int = 6,
    p_max: float = 0.2,
    p_drop: float = 0.1,
    penalty_multiplier: float = 2.0,
) -> SRBSCFix:
    """A sparse random SRBSC-FIX family whose ground set grows with the number of first-stage sets (study S1).

    ``round(elements_per_set * n_sets)`` elements.  Element ``e`` is blue in a scenario with
    probability ``p_e``, drawn once uniformly from ``[0, p_max]``, and red otherwise.  A base
    set has between 2 and ``max_size`` elements drawn without replacement, and its realisation
    in a scenario keeps every element with probability ``1 - p_drop``.  The scenarios are
    equally likely and the penalty is ``penalty_multiplier`` times the average number of red
    elements of a set in a scenario, as in the families of the chapter.  With the default
    values an element lies in about eight base sets, whatever ``n_sets``.
    """
    n_elem = max(max_size, round(elements_per_set * n_sets))
    p_blue = [rng.uniform(0.0, p_max) for _ in range(n_elem)]
    blues = [[e for e in range(n_elem) if rng.random() < p_blue[e]] for _ in range(n_scenarios)]
    reds = [sorted(set(range(n_elem)) - set(b)) for b in blues]
    base = [rng.sample(range(n_elem), rng.randint(2, max_size)) for _ in range(n_sets)]
    sets = [[[e for e in members if rng.random() >= p_drop] for _ in range(n_scenarios)] for members in base]
    red_sets = [set(r) for r in reds]
    counts = [len(red_sets[xi].intersection(sets[j][xi])) for j in range(n_sets) for xi in range(n_scenarios)]
    penalty = penalty_multiplier * sum(counts) / len(counts)
    return SRBSCFix([1.0 / n_scenarios] * n_scenarios, reds, blues, sets, penalty)


def planted_srbsc_fix(
    rng: random.Random,
    n_vertices: int,
    edge_prob: float,
    planted: int,
    n_blues: int,
    *,
    n_scenarios: int = 1,
    keep: float = 1.0,
    skew: float = 0.0,
    penalty_factor: float | None = None,
    ell: int | None = None,
):
    """Planted Min k-Union instances as stochastic instances (study S2).

    The graph, the planted clique and the blue elements of an edge are those of
    ``planted_min_union`` (same draws for the same ``rng``).  The first-stage sets are the
    edges.  Every vertex is a red element of every scenario; in a scenario an edge contains
    each of its two endpoints with probability ``keep``, independently.  Blue element ``b``
    belongs to one scenario, drawn uniformly, and an edge that has ``b`` contains it there.
    The scenario probabilities are proportional to ``u^skew + 0.001`` for uniform ``u``
    (equal for ``skew = 0``).  With one scenario and ``keep = 1`` the instance is the
    unweighted RBSC instance of ``planted_min_union``, as an RRBSC instance.

    ``penalty_factor = None`` gives the robust problem (every blue element must be covered).
    Otherwise the penalty is ``mu = penalty_factor * C / B``, where ``C`` is the red mass of
    the planted solution and ``B`` the probability mass of the blue elements: paying every
    penalty then costs ``penalty_factor`` times the planted solution.

    Returns ``(instance, planted_edges, planted_cost)``; the planted cost is the objective
    value of the clique edges, which cover every blue element.
    """
    rbsc, in_clique = planted_min_union(rng, n_vertices, edge_prob, planted, n_blues, ell)
    edges = [tuple(members) for members in rbsc.set_reds]
    if n_scenarios == 1 or skew == 0:
        probs = [1.0 / n_scenarios] * n_scenarios
    else:
        raw = [rng.random() ** skew + 1e-3 for _ in range(n_scenarios)]
        probs = [x / sum(raw) for x in raw]
    home = [rng.randrange(n_scenarios) for _ in range(n_blues)]
    reds = [[("v", v) for v in range(n_vertices)] for _ in range(n_scenarios)]
    blues = [[("b", b) for b in range(n_blues) if home[b] == xi] for xi in range(n_scenarios)]
    sets = []
    for e, (u, v) in enumerate(edges):
        per_scenario = []
        for xi in range(n_scenarios):
            members = [("v", w) for w in (u, v) if keep >= 1.0 or rng.random() < keep]
            members += [("b", b) for b in rbsc.set_blues[e] if home[b] == xi]
            per_scenario.append(members)
        sets.append(per_scenario)
    robust = SRBSCFix(probs, reds, blues, sets, math.inf)
    planted_cost = robust.cost(in_clique)
    if penalty_factor is None:
        return robust, in_clique, planted_cost
    blue_mass = sum(probs[home[b]] for b in range(n_blues))
    return robust.with_penalty(penalty_factor * planted_cost / blue_mass), in_clique, planted_cost


def random_two_stage_family(
    rng: random.Random,
    n: int,
    n_xi: int,
    n_scenarios: int,
    sigma: float,
    *,
    red_share: float = 0.3,
    first_share: float = 0.12,
) -> TwoStageSRBSC:
    """Random 2S-SRBSC instances with ``n`` first-stage and ``n_xi`` second-stage sets per scenario (study S5).

    The first stage has 3 red and 2 blue elements, each in a first-stage set with probability
    0.4.  A scenario has ``max(8, round(1.2 n_xi))`` red and ``max(6, n_xi)`` blue elements; a
    first-stage set contains each of them with probability ``first_share``; a second-stage set
    contains a red element with probability ``red_share`` and a blue element with probability
    0.3.  A blue element that no set contains is put into one set drawn at random (a
    first-stage set for a first-stage element, a second-stage set of its scenario otherwise).
    The scenario probabilities are proportional to ``u + 0.001`` for uniform ``u``.  For
    ``n = 4``, ``n_xi = 5`` and ``red_share = 0.3`` the distribution of a scenario is that of
    the random instances of Section 7.3, apart from the scenario probabilities and ``sigma``.
    """
    reds0 = [f"r{i}" for i in range(3)]
    blues0 = [f"b{i}" for i in range(2)]
    sets0 = [set(e for e in reds0 + blues0 if rng.random() < 0.4) for _ in range(n)]
    for b in blues0:
        if not any(b in s for s in sets0):
            sets0[rng.randrange(n)].add(b)
    n_red, n_blue = max(8, round(1.2 * n_xi)), max(6, n_xi)
    reds, blues, sets, recourse = [], [], [[] for _ in range(n)], []
    for _ in range(n_scenarios):
        r = [f"r{i}" for i in range(n_red)]
        b = [f"b{i}" for i in range(n_blue)]
        first = [set(e for e in r + b if rng.random() < first_share) for _ in range(n)]
        rec = [set(e for e in r if rng.random() < red_share) | set(e for e in b if rng.random() < 0.3)
               for _ in range(n_xi)]
        for e in b:
            if not any(e in s for s in first + rec):
                rec[rng.randrange(n_xi)].add(e)
        reds.append(r), blues.append(b), recourse.append(rec)
        for j in range(n):
            sets[j].append(first[j])
    raw = [rng.random() + 1e-3 for _ in range(n_scenarios)]
    probs = [x / sum(raw) for x in raw]
    return TwoStageSRBSC(reds0, blues0, sets0, probs, reds, blues, sets, recourse, sigma=float(sigma))
