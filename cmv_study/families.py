"""Structured instance families used to compare the algorithms."""
from __future__ import annotations

import itertools
import math
import random

from srbsc import RBSCInstance, SRBSCFix

__all__ = ["greedy_tight_family", "threshold_tight_instance", "planted_min_union"]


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
