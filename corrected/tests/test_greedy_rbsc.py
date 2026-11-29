"""GREEDY-RBSC: feasibility, the 2 sqrt(n H(beta)) guarantee and the use of red weights."""
import math
import random

import pytest

from helpers import random_fix, random_rbsc
from srbsc import RBSCInstance, SRBSCFix, brute_force_rbsc, greedy_rbsc, harmonic, low_deg, solve_srbsc_fix_enumeration
from srbsc.greedy_rbsc import degree_cap


def test_guarantee_on_random_instances():
    rng = random.Random(30)
    for _ in range(400):
        inst = random_rbsc(rng)
        optimum, _ = brute_force_rbsc(inst)
        res = greedy_rbsc(inst)
        assert inst.is_cover(res.selection)
        assert res.cost == pytest.approx(inst.cost(res.selection))
        assert res.guarantee == pytest.approx(2 * math.sqrt(inst.n_sets * harmonic(inst.n_blues)))
        assert res.cost <= res.guarantee * optimum + 1e-9


def test_guarantee_on_reduced_srbsc_fix_instances():
    rng = random.Random(31)
    for _ in range(200):
        fix = random_fix(rng)
        if fix.n_blue_pairs == 0:
            continue
        inst = fix.to_rbsc()
        optimum, _ = solve_srbsc_fix_enumeration(fix)
        res = greedy_rbsc(inst)
        assert inst.is_cover(res.selection)
        assert res.cost <= res.guarantee * optimum + 1e-9
        assert fix.cost(fix.first_stage_of(res.selection)) <= res.cost + 1e-9


def test_low_deg_ignores_only_high_degree_reds():
    # red 0 lies in all four sets; with n = 4, beta = 2: Y = sqrt(4 / 1.5) ~ 1.63, so red 0 is high degree
    inst = RBSCInstance([10.0, 1.0, 2.0], 2, [[0, 1], [0, 2], [0], [0]], [[0], [0], [1], [1]])
    assert degree_cap(inst) == pytest.approx(math.sqrt(4 / 1.5))
    cover = low_deg(inst, threshold=math.inf)
    # prices: set 0 -> 1 (red 1), set 1 -> 2 (red 2), sets 2 and 3 -> 0 ; greedy takes a free set for blue 1, then set 0
    assert sorted(cover) in ([0, 2], [0, 3])
    assert low_deg(inst, threshold=5.0) is None  # every set weighs at least 10


def test_greedy_step_uses_red_weights():
    """Regression test for the thesis code, whose greedy step priced every red element at one.

    One first-stage set covers both blue pairs with three reds of weight 1/2; the two
    penalty sets have one red of weight 5 each.  Counting reds (3 versus 1 per blue)
    prefers the penalty sets and "does nothing" at cost 10; with weights the set costs
    0.75 per blue against 5 per blue, and the optimum 1.5 is found.
    """
    fix = SRBSCFix(
        probs=[0.5, 0.5],
        reds=[["a", "c"], ["a"]],
        blues=[["b"], ["b"]],
        sets=[[["a", "c", "b"], ["a", "b"]]],
        mu=10.0,
    )
    inst = fix.to_rbsc()
    assert fix.do_nothing_cost() == pytest.approx(10.0)
    res = greedy_rbsc(inst)
    assert fix.first_stage_of(res.selection) == [0]
    assert res.cost == pytest.approx(1.5)
    assert res.cost == pytest.approx(solve_srbsc_fix_enumeration(fix)[0])


def test_all_distinct_thresholds_are_tried():
    inst = RBSCInstance([1.0, 2.0, 4.0], 2, [[0], [1], [2], [0, 1, 2]], [[0], [1], [0, 1], [0, 1]])
    res = greedy_rbsc(inst)
    assert res.n_thresholds == 4  # set weights 1, 2, 4, 7
    assert res.cost == pytest.approx(3.0)


def test_empty_and_infeasible_instances():
    assert greedy_rbsc(RBSCInstance([1.0], 0, [[0]], [[]])).selection == []
    with pytest.raises(ValueError):
        greedy_rbsc(RBSCInstance([1.0], 2, [[0]], [[0]]))
