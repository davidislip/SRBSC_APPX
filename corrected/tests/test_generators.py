"""Instance generators: the port reproduces the notebook, Algorithm 7 satisfies its invariants."""
import json
import math
import random
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from srbsc.generators import algorithm7_instance, estimate_thesis_penalty, thesis_instance

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "Results - Apx.ipynb"
ORIGINAL_CODE = REPO / "rbsc.py"


def _notebook_generator():
    """``defineinstance`` exactly as in the notebook, with ``propagate`` exactly as in ``rbsc.py``."""
    nx = pytest.importorskip("networkx")
    source = ORIGINAL_CODE.read_text()
    namespace = {"np": np}
    exec(source[source.index("def propagate") : source.index("def DeterministicRedBlue")], namespace)
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    cell = next("".join(c["source"]) for c in cells if "".join(c["source"]).lstrip().startswith("def defineinstance"))
    namespace.update({"nx": nx, "random": random, "math": math, "product": product, "plt": None, "Graph": None})
    exec(cell, namespace)
    return namespace["defineinstance"]


@pytest.mark.skipif(not (NOTEBOOK.exists() and ORIGINAL_CODE.exists()), reason="original notebook not available")
def test_port_reproduces_the_notebook_generator_draw_for_draw():
    defineinstance = _notebook_generator()
    for seed in range(12):
        for n_sets, n_scen in [(3, 5), (5, 10), (10, 20), (20, 5)]:
            random.seed(seed)
            np.random.seed(seed)
            out = defineinstance(n_sets, 10, n_scen, 0.1, 0.9, 1, 4, 9.5, Plot=False)
            sets, ext_reds, ext_blues, scen_sets, weights = out[0], out[1], out[2], out[3], out[4]
            port = thesis_instance(n_sets, n_scen, 9.5, py_rng=random.Random(seed), np_rng=np.random.RandomState(seed))
            assert list(sets.items()) == list(port.base_sets.items())
            assert list(ext_reds.items()) == list(port.extensive_reds.items())
            assert list(ext_blues.items()) == list(port.extensive_blues.items())
            assert list(weights.items()) == list(port.weights.items())
            assert list(scen_sets.keys()) == list(port.scenario_sets.keys())
            for label in scen_sets:
                assert type(scen_sets[label]) is type(port.scenario_sets[label])
                assert list(scen_sets[label]) == list(port.scenario_sets[label])


def test_thesis_instance_converts_to_a_consistent_srbsc_fix():
    port = thesis_instance(5, 10, 9.0, py_rng=random.Random(3), np_rng=np.random.RandomState(3))
    fix = port.to_srbsc_fix()
    assert fix.n_scenarios == 10 and fix.mu == 9.0
    assert fix.n_sets == len(port.base_sets) >= 5
    assert fix.n_blue_pairs == len(port.extensive_blues)
    assert all(len(fix.reds[xi]) + len(fix.blues[xi]) == 10 for xi in range(10))
    assert all(len(b) >= 1 for b in fix.blues)  # a scenario without blues gets a forced one
    # the reduced instance is the notebook's extensive instance: same sets, same weights
    rbsc = fix.to_rbsc()
    assert rbsc.n_sets == len(port.scenario_sets)
    assert rbsc.n_reds == len(port.extensive_reds)
    assert sorted(rbsc.weights.tolist()) == pytest.approx(sorted(port.weights.values()))
    # first-stage set j is the j-th base set; the notebook's dictionary may list them in another order
    first_stage = list(port.base_sets)
    penalty = [label for label in port.scenario_sets if label.startswith("Super")]
    assert set(port.scenario_sets) == set(first_stage) | set(penalty)
    for index, label in enumerate(first_stage + penalty):
        members = set(port.scenario_sets[label])
        assert len(rbsc.set_reds[index]) + len(rbsc.set_blues[index]) == len(members)
        n_blue = sum(1 for pair in members if pair in port.extensive_blues)
        assert len(rbsc.set_blues[index]) == n_blue


def test_thesis_penalty_is_twice_the_average_number_of_reds():
    mu = estimate_thesis_penalty(5, 10, replications=10, seed=1)
    assert 4.0 < mu < 16.0
    assert mu == estimate_thesis_penalty(5, 10, replications=10, seed=1)


def test_algorithm7_invariants():
    rng = np.random.default_rng(7)
    for n_sets, n_scen in [(3, 5), (10, 10), (20, 20)]:
        for _ in range(20):
            fix = algorithm7_instance(n_sets, n_scen, rng=rng)
            assert fix.n_sets >= n_sets and fix.n_scenarios == n_scen
            assert fix.n_blue_pairs >= 1
            ever_blue = set().union(*fix.blues)
            for xi in range(n_scen):
                assert set(fix.reds[xi]) | set(fix.blues[xi]) == set(range(10))
            for e in ever_blue:  # every ever-blue element belongs to some set in every scenario
                assert all(any(e in fix.sets[j][xi] for j in range(fix.n_sets)) for xi in range(n_scen))
            red_counts = [len(fix.sets[j][xi] & set(fix.reds[xi])) for j in range(fix.n_sets) for xi in range(n_scen)]
            assert fix.mu == pytest.approx(2 * np.mean(red_counts))


def test_algorithm7_is_reproducible():
    a = algorithm7_instance(5, 10, rng=np.random.default_rng(99))
    b = algorithm7_instance(5, 10, rng=np.random.default_rng(99))
    assert a.blues == b.blues and a.sets == b.sets and a.mu == b.mu
