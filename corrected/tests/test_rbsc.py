"""The RBSC instance container."""
import numpy as np
import pytest

from srbsc import RBSCInstance, harmonic


def small():
    # reds 0..3 (weights 1, 2, 0.5, 4), blues 0..2
    return RBSCInstance(
        weights=[1.0, 2.0, 0.5, 4.0],
        n_blues=3,
        set_reds=[[0, 1], [1, 2], [3], []],
        set_blues=[[0, 1], [1, 2], [0, 1, 2], [2]],
    )


def test_basic_quantities():
    inst = small()
    assert (inst.n_sets, inst.n_reds, inst.n_blues) == (4, 4, 3)
    assert inst.incidences == 8
    assert inst.max_blues_per_set == 3
    assert inst.blue_degrees().tolist() == [2, 3, 3]
    assert np.allclose(inst.set_weights, [3.0, 2.5, 4.0, 0.0])
    assert inst.is_feasible()


def test_cost_counts_each_red_once():
    inst = small()
    assert inst.cost([0, 1]) == pytest.approx(3.5)  # red 1 is shared
    assert inst.cost([]) == 0.0
    assert inst.uncovered([0]) == {2}
    assert inst.is_cover([0, 3]) and not inst.is_cover([0])


def test_prune_keeps_a_cover_and_never_costs_more():
    inst = small()
    pruned = inst.prune([0, 1, 2, 3])
    assert inst.is_cover(pruned)
    assert inst.cost(pruned) <= inst.cost([0, 1, 2, 3])
    assert 2 not in pruned  # the heaviest redundant set goes first


def test_from_labeled_and_validation():
    inst = RBSCInstance.from_labeled({"r1": 1.0, "r2": 3.0}, ["b1", "b2"], {"A": ["r1", "b1"], "B": ["r2", "b1", "b2"]})
    assert inst.set_labels == ("A", "B")
    assert inst.cost([1]) == 3.0
    with pytest.raises(ValueError):
        RBSCInstance.from_labeled({"r": 1.0}, ["b"], {"A": ["r", "unknown"]})
    with pytest.raises(ValueError):
        RBSCInstance([-1.0], 1, [[0]], [[0]])


def test_harmonic():
    assert harmonic(1) == 1.0
    assert harmonic(4) == pytest.approx(1 + 1 / 2 + 1 / 3 + 1 / 4)
    assert harmonic(100) <= 1 + np.log(100)
