"""Random SRBSC-FIX instance generators.

Two families are provided.

``thesis_instance``
    A line-by-line port of the generator in ``Results - Apx.ipynb`` (the function
    ``defineinstance``), which produced the instances of the thesis experiments.  The
    port takes explicit random-number generators instead of the global ones, and the
    test-suite checks that it reproduces the notebook function draw for draw.  The
    procedure differs from Algorithm 7 of the thesis in three ways, all kept here on
    purpose so that the corrected algorithms can be run on the original distribution:

    * a scenario in which no element is sampled blue gets one forced blue element, and
      it is always the same element (the last one of the random element order);
    * the graphs are on disjoint node sets, and fraud spreads recursively: a blue element
      transmits to its neighbours one at a time, each newly blue neighbour transmits in
      turn, and an element stops at its first failed transmission (Algorithm 7 transmits
      once, independently, to each neighbour of an initially blue element);
    * scenario-specific set membership is produced by a "swap" step: an element of a
      set stays with probability 0.9, and every other element-scenario pair is thrown
      into a uniformly random set (throws into sets that are processed later are
      discarded).  The resulting sets are much denser than the base sets.

``algorithm7_instance``
    Algorithm 7 of the thesis (Section 3.5.1): one-hop propagation, base sets drawn
    until every ever-blue element is covered and ``n`` sets exist, and each element added
    to each scenario copy of a set with probability ``p_add``.  Where the pseudocode is
    ambiguous or undefined, the implementation (and the notebook generator above) reads
    it as follows: a drawn set is kept if it contains an ever-blue element that is not
    yet covered, or any ever-blue element once all are covered, and it removes every
    uncovered ever-blue element it contains (Algorithm 7 removes a single element ``b*``
    and, read literally, accepts any set once everything is covered); the scenario
    colours are redrawn if no element is blue in any scenario; and the penalty is twice
    the average number of red elements per generated set and scenario, so it divides by
    the number of generated sets, which can exceed the nominal ``n``.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

from .problems import SRBSCFix

__all__ = [
    "ThesisInstance",
    "thesis_instance",
    "estimate_thesis_penalty",
    "algorithm7_instance",
]


# ---------------------------------------------------------------------- thesis (notebook) generator
@dataclass
class ThesisInstance:
    """Output of the notebook generator, in the notebook's own (ordered) structures.

    ``base_sets`` are the first-stage sets before the scenario-specific step;
    ``scenario_sets`` maps a set label to its element-scenario pairs and contains the
    first-stage sets (``Set*``) followed by the penalty sets (``Super*``);
    ``extensive_reds`` / ``extensive_blues`` are keyed by ``(element, scenario)`` and
    ``weights`` gives the weight of every red pair, penalty elements included.
    """

    n_scenarios: int
    penalty: float
    elements: list
    base_sets: dict[str, list]
    extensive_reds: dict[tuple, str]
    extensive_blues: dict[tuple, str]
    scenario_sets: dict[str, Any]
    weights: dict[tuple, float]
    red_scenarios: dict[int, dict] = field(default_factory=dict)
    blue_scenarios: dict[int, dict] = field(default_factory=dict)

    @property
    def first_stage_labels(self) -> list[str]:
        return list(self.base_sets)

    def average_reds_per_base_set(self) -> float:
        """Average over base sets and scenarios of the number of red elements in the set.

        This is the quantity the notebook averages over replications to set the penalty.
        """
        count = 0
        for xi in self.red_scenarios:
            reds = set(self.red_scenarios[xi])
            for members in self.base_sets.values():
                count += len(set(members) & reds)
        return count / (len(self.base_sets) * len(self.red_scenarios))

    def to_srbsc_fix(self) -> SRBSCFix:
        """The SRBSC-FIX instance described by the generated data (penalty sets excluded)."""
        s = self.n_scenarios
        blues = [[b for (b, xi) in self.extensive_blues if xi == scen] for scen in range(s)]
        reds = [
            [r for (r, xi), kind in self.extensive_reds.items() if xi == scen and kind == "R"]
            for scen in range(s)
        ]
        sets = []
        for label in self.base_sets:
            per_scenario: list[list] = [[] for _ in range(s)]
            for (e, xi) in self.scenario_sets[label]:
                per_scenario[xi].append(e)
            sets.append(per_scenario)
        return SRBSCFix([1.0 / s] * s, reds, blues, sets, self.penalty)


def _propagate(graph, node, infected: list, p_transmission: float, np_rng) -> list:
    """Port of ``propagate`` in ``rbsc.py``: recursive spread; a node stops at its first failed transmission."""
    for neighbour in graph[node]:
        if np_rng.random_sample() <= p_transmission:
            infected.append(neighbour)
            smaller = graph.copy()
            smaller.remove_node(node)
            _propagate(smaller, neighbour, infected, p_transmission, np_rng)
        else:
            return infected
    return infected


def thesis_instance(
    n_sets: int,
    n_scenarios: int,
    penalty: float,
    n_elem: int = 10,
    p_max: float = 0.1,
    p_transmission: float = 0.9,
    n_nodes: int = 4,
    cover_factor: int = 1,
    py_rng: random.Random | None = None,
    np_rng: np.random.RandomState | None = None,
) -> ThesisInstance:
    """Port of ``defineinstance`` from ``Results - Apx.ipynb``.

    ``py_rng`` and ``np_rng`` play the roles of the global ``random`` and ``numpy.random``
    generators of the notebook; seeding them like the globals reproduces the notebook's
    output exactly.  ``n_sets`` is the *nominal* number of first-stage sets: more are
    created when ``n_sets`` sets do not yet cover every element that is ever blue.
    """
    import networkx as nx  # only this generator needs networkx

    py_rng = py_rng if py_rng is not None else random.Random()
    np_rng = np_rng if np_rng is not None else np.random.RandomState()

    elements = np_rng.permutation(np.arange(n_elem) + 1)
    n_graphs = round(math.sqrt(n_elem) / 2)
    graph_nodes = [elements[n_nodes * i : n_nodes * (i + 1)] for i in range(n_graphs)]
    graphs = [nx.erdos_renyi_graph(n=n_nodes, p=0.5, seed=py_rng) for _ in range(n_graphs)]
    for i in range(n_graphs):
        mapping = {j: graph_nodes[i][j] for j in range(n_nodes)}
        graphs[i] = nx.relabel_nodes(graphs[i], mapping)

    node_probability = {e: np_rng.random_sample() * p_max for e in elements}
    red_scenarios: dict[int, dict] = {}
    blue_scenarios: dict[int, dict] = {}
    for xi in range(n_scenarios):
        blues_xi: dict = {}
        for e in elements:
            if np_rng.random_sample() <= node_probability[e]:
                blues_xi[e] = "B"
        if blues_xi == {}:
            blues_xi[e] = "B"  # forced blue: always the last element of the random order
        for b in list(blues_xi.keys()):
            for i in range(n_graphs):
                if b in graphs[i].nodes():
                    infected: list = []
                    _propagate(graphs[i], b, infected, p_transmission, np_rng)
                    for node in infected:
                        blues_xi[node] = "B"
        blue_scenarios[xi] = blues_xi
        red_scenarios[xi] = {e: "R" for e in elements if e not in blues_xi}

    extensive_blues = {(b, xi): "B" for xi in blue_scenarios for b in blue_scenarios[xi]}
    extensive_reds = {(r, xi): "R" for xi in red_scenarios for r in red_scenarios[xi]}
    weights = {(r, xi): 1 / n_scenarios for xi in red_scenarios for r in red_scenarios[xi]}

    blue_mapping = {}
    last_element = max(elements)
    k = 1
    for (b, xi) in extensive_blues:
        blue_mapping[(b, xi)] = (last_element + k, xi)
        extensive_reds[(last_element + k, xi)] = "Super"
        weights[(last_element + k, xi)] = penalty / n_scenarios
        k += 1

    # First-stage (base) sets: random subsets, accepted while they cover a new ever-blue
    # element; once everything is covered, accepted if they contain any ever-blue element.
    base_sets: dict[str, list] = {}
    k = 0
    ever_blues = set(b for (b, xi) in extensive_blues)
    uncovered = [b for b in ever_blues]
    while k < n_sets or uncovered != []:
        size = py_rng.sample(range(1, (1 + len(elements)) // cover_factor), 1)[0]
        while True:
            candidate = py_rng.sample(list(elements), size)
            if True in [b in candidate for b in ever_blues]:
                break
        if uncovered == []:
            base_sets["Set" + str(k)] = candidate
            k += 1
        covers_new = False
        for element in ever_blues:
            if element in candidate and element in uncovered:
                uncovered.remove(element)
                covers_new = True
        if covers_new:
            base_sets["Set" + str(k)] = candidate
            k += 1

    # Scenario-specific membership ("swap" step).
    pairs = set(product(elements, range(n_scenarios)))
    scenario_sets: dict[str, Any] = {}
    labels = list(base_sets.keys())
    for label in base_sets:
        scenario_sets[label] = set()
        for e, xi in pairs:
            if e in base_sets[label] and 0.1 <= np_rng.random_sample():
                scenario_sets[label].add((e, xi))
            else:
                target = py_rng.choice(labels)
                try:
                    scenario_sets[target].add((e, xi))
                except (KeyError, AttributeError):
                    scenario_sets[target] = []  # a set processed later: the throw is discarded

    k = 0
    for (b, xi) in extensive_blues:
        r, _ = blue_mapping[(b, xi)]
        scenario_sets["Super" + str(k)] = [(b, xi), (r, xi)]
        red_scenarios[xi][r] = "R"
        k += 1

    return ThesisInstance(
        n_scenarios=n_scenarios,
        penalty=penalty,
        elements=list(elements),
        base_sets=base_sets,
        extensive_reds=extensive_reds,
        extensive_blues=extensive_blues,
        scenario_sets=scenario_sets,
        weights=weights,
        red_scenarios=red_scenarios,
        blue_scenarios=blue_scenarios,
    )


def estimate_thesis_penalty(
    n_sets: int,
    n_scenarios: int,
    replications: int = 30,
    multiplier: float = 2.0,
    seed: int = 0,
    **generator_kwargs,
) -> float:
    """Penalty used in the thesis experiments: ``multiplier`` times the average number of
    red elements per base set, estimated by Monte Carlo for the given cell."""
    py_rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)
    values = [
        thesis_instance(n_sets, n_scenarios, 1.0, py_rng=py_rng, np_rng=np_rng, **generator_kwargs)
        .average_reds_per_base_set()
        for _ in range(replications)
    ]
    return multiplier * float(np.mean(values))


# ---------------------------------------------------------------------- Algorithm 7 of the thesis
def algorithm7_instance(
    n_sets: int,
    n_scenarios: int,
    n_elem: int = 10,
    p_max: float = 0.1,
    p_transmission: float = 0.9,
    p_er: float = 0.5,
    p_add: float = 0.1,
    n_graphs: int = 2,
    n_nodes: int = 4,
    penalty_multiplier: float = 2.0,
    rng: np.random.Generator | None = None,
) -> SRBSCFix:
    """Algorithm 7 of the thesis (scenario generation), implemented as written.

    1. ``n_graphs`` Erdos-Renyi graphs on ``n_nodes`` random elements each (edge
       probability ``p_er``).
    2. Each element gets a probability ``p_e ~ U[0, p_max]`` of being blue.  In every
       scenario the initially blue elements are sampled, and each neighbour of an
       initially blue element becomes blue with probability ``p_transmission``.
    3. Base sets of uniformly random size are drawn until every ever-blue element is
       covered and at least ``n_sets`` sets exist; a set is accepted if it contains an
       ever-blue element that is not yet covered (any ever-blue element once all are
       covered).  ``n_sets`` is therefore the nominal number of sets.
    4. In every scenario each element is added to each set with probability ``p_add``.
    5. The penalty is ``penalty_multiplier`` times the average number of red elements
       per set and scenario (the thesis uses 2).

    Scenario colours are redrawn in the (rare) event that no element is blue in any
    scenario, since step 3 is undefined in that case.
    """
    rng = rng if rng is not None else np.random.default_rng()
    neighbours: list[set[int]] = [set() for _ in range(n_elem)]
    for _ in range(n_graphs):
        nodes = rng.choice(n_elem, size=min(n_nodes, n_elem), replace=False)
        for a in range(len(nodes)):
            for b in range(a + 1, len(nodes)):
                if rng.random() < p_er:
                    neighbours[int(nodes[a])].add(int(nodes[b]))
                    neighbours[int(nodes[b])].add(int(nodes[a]))
    p_blue = rng.uniform(0.0, p_max, size=n_elem)

    while True:
        blues: list[list[int]] = []
        for _ in range(n_scenarios):
            initial = [e for e in range(n_elem) if rng.random() < p_blue[e]]
            blue = set(initial)
            for b in initial:
                for u in sorted(neighbours[b]):
                    if rng.random() < p_transmission:
                        blue.add(u)
            blues.append(sorted(blue))
        ever_blue = set().union(*blues)
        if ever_blue:
            break
    reds = [[e for e in range(n_elem) if e not in set(b)] for b in blues]

    base_sets: list[set[int]] = []
    uncovered = set(ever_blue)
    while uncovered or len(base_sets) < n_sets:
        size = int(rng.integers(1, n_elem + 1))
        candidate = set(int(e) for e in rng.choice(n_elem, size=size, replace=False))
        needed = uncovered if uncovered else ever_blue
        if candidate & needed:
            base_sets.append(candidate)
            uncovered -= candidate

    sets = []
    for base in base_sets:
        per_scenario = []
        for _ in range(n_scenarios):
            added = {e for e in range(n_elem) if rng.random() < p_add}
            per_scenario.append(base | added)
        sets.append(per_scenario)

    probs = [1.0 / n_scenarios] * n_scenarios
    red_counts = [
        len(sets[j][xi] & set(reds[xi])) for j in range(len(sets)) for xi in range(n_scenarios)
    ]
    penalty = penalty_multiplier * float(np.mean(red_counts))
    return SRBSCFix(probs, reds, blues, sets, penalty)
