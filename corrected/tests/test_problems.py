"""The problem classes compute their objectives straight from the definitions (hand-checked examples)."""
import math

import pytest

from srbsc import SRBSCFix, TwoStageSRBSC


def example_fix(mu=4.0):
    # scenario 0 (p = 1/4): reds {a, c}, blue {b};  scenario 1 (p = 3/4): red {a}, blues {b, d}
    return SRBSCFix(
        probs=[0.25, 0.75],
        reds=[["a", "c"], ["a"]],
        blues=[["b"], ["b", "d"]],
        sets=[[["a", "b"], ["a", "b"]], [["c"], ["d"]]],
        mu=mu,
    )


def test_srbsc_fix_objective():
    fix = example_fix()
    assert fix.cost([]) == pytest.approx(7.0)  # 4 * (1/4 * 1 + 3/4 * 2)
    assert fix.cost([0]) == pytest.approx(1.0 + 4 * 0.75)
    assert fix.cost([1]) == pytest.approx(0.25 + 4 * 1.0)
    assert fix.cost([0, 1]) == pytest.approx(1.25)
    assert fix.do_nothing_cost() == pytest.approx(7.0)
    assert fix.set_red_mass(0) == pytest.approx(1.0) and fix.set_red_mass(1) == pytest.approx(0.25)


def test_srbsc_fix_parameters():
    fix = example_fix()
    assert (fix.n_sets, fix.n_scenarios, fix.n_blue_pairs) == (2, 2, 3)
    assert fix.beta_prime == pytest.approx(1.5)
    assert fix.max_blue_pairs_per_set == 2 and fix.epsilon == pytest.approx(2 / 3)


def test_srbsc_fix_reduction_sizes():
    rbsc = example_fix().to_rbsc()
    assert (rbsc.n_sets, rbsc.n_reds, rbsc.n_blues, rbsc.incidences) == (5, 6, 3, 6)
    assert rbsc.set_labels[:2] == (("S", 0), ("S", 1))
    # penalty elements weigh mu * p_xi
    assert sorted(rbsc.weights.tolist()) == pytest.approx([0.25, 0.25, 0.75, 1.0, 3.0, 3.0])


def test_rrbsc_is_the_infinite_penalty_case():
    rr = example_fix(mu=math.inf)
    assert math.isinf(rr.cost([0])) and rr.cost([0, 1]) == pytest.approx(1.25)
    assert rr.is_robust_feasible([0, 1]) and not rr.is_robust_feasible([1])
    assert rr.to_rbsc().n_sets == 2  # no penalty sets without recourse


def test_two_stage_objective_and_reduction():
    inst = TwoStageSRBSC(
        reds0=["r"], blues0=["b"], sets0=[["r", "b"]],
        probs=[1.0], reds=[["u", "v"]], blues=[["c"]],
        sets=[[["u"]]], recourse=[[["c", "v"], ["c", "u"]]], sigma=2.0,
    )
    assert not inst.is_feasible([], [[0]])  # the first-stage blue is uncovered
    assert not inst.is_feasible([0], [[]])  # the scenario blue is uncovered
    assert inst.cost([0], [[0]]) == pytest.approx(1 + 2 * 2)
    assert inst.cost([0], [[1]]) == pytest.approx(1 + 2 * 1)
    assert inst.first_stage_weight(0) == pytest.approx(3.0)
    rbsc = inst.to_rbsc()
    assert (rbsc.n_sets, rbsc.n_reds, rbsc.n_blues) == (3, 3, 2)
    assert rbsc.cost([0, 2]) == pytest.approx(3.0)
    assert inst.split_cover([0, 2]) == ([0], [[1]])


def test_validation():
    with pytest.raises(ValueError):
        SRBSCFix([0.5, 0.6], [[], []], [[], []], [], 1.0)
    with pytest.raises(ValueError):
        SRBSCFix([1.0], [["a"]], [["a"]], [], 1.0)
    with pytest.raises(ValueError):
        SRBSCFix([1.0], [["a"]], [["b"]], [[["zzz"]]], 1.0)


def test_two_stage_validation():
    with pytest.raises(ValueError):  # an element both red and blue in a scenario
        TwoStageSRBSC([], [], [[]], [1.0], [["a"]], [["a"]], [[["a"]]], [[]])
    with pytest.raises(ValueError):  # an element both red and blue in the first stage
        TwoStageSRBSC(["a"], ["a"], [["a"]], [1.0], [[]], [[]], [[[]]], [[]])
    with pytest.raises(ValueError):  # unknown element in a first-stage set
        TwoStageSRBSC(["a"], [], [["zzz"]], [1.0], [[]], [[]], [[[]]], [[]])
    with pytest.raises(ValueError):  # unknown element in a recourse set
        TwoStageSRBSC([], [], [[]], [1.0], [["r"]], [["b"]], [[["b"]]], [[["zzz"]]])
    with pytest.raises(ValueError):  # a first-stage set without a realisation in every scenario
        TwoStageSRBSC([], [], [[]], [0.5, 0.5], [["r"], ["r"]], [[], []], [[["r"]]], [[], []])
