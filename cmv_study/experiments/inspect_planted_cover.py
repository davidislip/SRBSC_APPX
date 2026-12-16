"""What the covers look like on planted instances (study S2).

On a few instances of ``run_s2_planted.py`` this looks into the covers: that of GREEDY-RBSC and
those of single runs of Algorithm 1 (one guess, a multiple of the cost of the planted solution,
and one exclusion budget).  For every cover it records how many edges it selects, how many of
them lie in the planted clique, how many vertices outside the clique they bring in, how many
penalty sets it has, the objective value of its decision, which vertices the run excludes, and,
for the rounds of the run, the number of edges that the first ones select (``first_rounds``), how
many of these lie in the clique (``first_rounds_in_clique``), and, over the rounds that select two
sets or more, in how many the vertex that the edges share is a vertex of the clique
(``centres_in_clique``) and in how many every edge joins that vertex to an excluded one
(``rounds_into_excluded``).

The point is how the two algorithms deal with the vertices of the planted clique, which are the
red elements of high degree.  GREEDY-RBSC prices a set by its red elements of low degree only: a
red element that lies in more than ``sqrt(n / H(k))`` of the kept sets is ignored by the greedy
step (``n`` sets, ``k`` blue elements).  Every vertex of the clique is above this cap, so the
edges of the clique are free for the greedy step (the columns ``degree_cap`` and
``clique_degree_min``).  On the instances with 300 vertices no other vertex is above the cap; on
the one with 200 vertices one is (``other_degree_max``, ``other_above_cap``).  Algorithm 1 has
the exclusion step for the same purpose, but a weight budget limits it.  A round of Algorithm 1
selects sets through one red element, so its bundles are stars; their centres are vertices of the
clique (with one exception in these runs), but the stars contain edges that leave the clique, and
a round does not know which vertices earlier rounds have paid for.  A budget that excludes enough
vertices of the clique changes the bundles: on the instance with 200 vertices, five of the six
stars of the run with budget 1 consist of edges between one vertex and excluded ones.  On the
instance with 300 vertices the same budget excludes six vertices and no star is of this kind.

Run from the ``cmv_study`` folder::

    python experiments/inspect_planted_cover.py --out results/planted_cover_inspection.csv
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from followup_common import ROOT
from run_s2_planted import SIZES, VERSIONS
from srbsc import greedy_rbsc
from srbsc.greedy_rbsc import degree_cap

import cmv_rbsc
from families import planted_min_union, planted_srbsc_fix

# (version, vertices, seed): instances of S2 with penalties on which the grid configuration is far from, and close to,
# the best known cost, and the unweighted version of the first
CASES = [("penalties", 300, 1), ("penalties", 200, 0), ("unweighted", 300, 1)]
# (guess as a multiple of the cost of the planted solution, exclusion budget)
RUNS = [(1.0, 0.0), (1.5, 0.0), (1.5, 0.25), (1.5, 1.0)]


def inspect(version: str, vertices: int, seed: int) -> list[dict]:
    size = next(s for s in SIZES if s[0] == vertices)
    _, edge_prob, planted, blues, _ = size
    fix, clique_edges, planted_cost = planted_srbsc_fix(random.Random(1000 * vertices + seed), vertices, edge_prob, planted,
                                                        blues, **VERSIONS[version])
    graph, _ = planted_min_union(random.Random(1000 * vertices + seed), vertices, edge_prob, planted, blues)  # the same draws
    edges = [tuple(members) for members in graph.set_reds]
    in_clique = set(clique_edges)
    instance = fix.to_rbsc()
    n = fix.n_sets
    degree = [0] * vertices
    for u, v in edges:
        degree[u] += 1
        degree[v] += 1
    cap = degree_cap(instance)
    base = dict(version=version, vertices=vertices, seed=seed, sets=n, planted_cost=planted_cost, degree_cap=cap,
                clique_degree_min=min(degree[:planted]), other_degree_max=max(degree[planted:]),
                other_above_cap=sum(1 for d in degree[planted:] if d > cap))

    def describe(selection) -> dict:
        first = sorted(s for s in selection if s < n)
        outside = {v for s in first for v in edges[s] if v >= planted}
        objective = fix.cost(first)
        return dict(edges=len(first), clique_edges=sum(1 for s in first if s in in_clique), outside_vertices=len(outside),
                    penalty_sets=sum(1 for s in selection if s >= n), objective=objective,
                    objective_over_planted=objective / planted_cost)

    nan = float("nan")
    rows = [dict(base, method="greedy", guess=nan, budget=nan, **describe(greedy_rbsc(instance).selection),
                 excluded_weight=nan, excluded_vertices=nan, excluded_clique_vertices=nan, rounds=nan, multi_set_rounds=nan,
                 centres_in_clique=nan, rounds_into_excluded=nan, first_rounds="", first_rounds_in_clique="")]
    for factor, budget in RUNS:
        run = cmv_rbsc.cmv_cover(instance, factor * planted_cost, budget)
        if run is None:
            continue
        sizes = [len(step.sets) for step in run.steps]
        # with one scenario the red elements 0, ..., vertices - 1 of the reduced instance are the vertices
        alive = run.bins[-1].alive if run.bins else [True] * vertices
        excluded = {v for v in range(vertices) if not alive[v]}
        centres_in_clique = into_excluded = 0
        for step in run.steps:
            if len(step.sets) < 2:
                continue
            # the sets of a round share a red element; a penalty set is the only set with its red element, so the
            # sets of such a round are edges, and two edges share one vertex
            (centre,) = set.intersection(*(set(edges[s]) for s in step.sets))
            centres_in_clique += centre < planted
            into_excluded += all(v in excluded for s in step.sets for v in edges[s] if v != centre)
        in_clique_sizes = [sum(1 for s in step.sets if s in in_clique) for step in run.steps]
        rows.append(dict(base, method="algorithm 1", guess=factor, budget=budget, **describe(run.selection),
                         excluded_weight=run.excluded_weight, excluded_vertices=len(excluded),
                         excluded_clique_vertices=sum(1 for v in excluded if v < planted), rounds=len(sizes),
                         multi_set_rounds=sum(1 for s in sizes if s > 1), centres_in_clique=centres_in_clique,
                         rounds_into_excluded=into_excluded, first_rounds=" ".join(str(s) for s in sizes[:5]),
                         first_rounds_in_clique=" ".join(str(s) for s in in_clique_sizes[:5])))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "planted_cover_inspection.csv")
    args = parser.parse_args()
    frame = pd.DataFrame([row for case in CASES for row in inspect(*case)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(frame.drop(columns=["sets"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
