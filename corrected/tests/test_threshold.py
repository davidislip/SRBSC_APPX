"""The threshold rule and its scenario-independent guarantees."""
import math
import random
from fractions import Fraction

import pytest

from helpers import make_robust_feasible, random_fix, random_rbsc, random_two_stage
from srbsc import (
    RBSCInstance,
    SRBSCFix,
    brute_force_rbsc,
    brute_force_two_stage,
    solve_srbsc_fix_enumeration,
    threshold_rule_rbsc,
    threshold_rule_srbsc_fix,
    threshold_rule_two_stage,
)
from srbsc.problems import TwoStageSRBSC
from srbsc.rbsc import merge_near_ties
from srbsc.threshold import _residual_recourse


def test_rbsc_ratio_is_at_most_the_number_of_sets():
    rng = random.Random(40)
    for _ in range(300):
        inst = random_rbsc(rng)
        optimum, _ = brute_force_rbsc(inst)
        res = threshold_rule_rbsc(inst)
        assert inst.is_cover(res.selection)
        assert res.cost <= inst.n_sets * optimum + 1e-9


def test_srbsc_fix_ratio_is_at_most_the_number_of_first_stage_sets():
    rng = random.Random(41)
    for _ in range(400):
        fix = random_fix(rng)
        optimum, _ = solve_srbsc_fix_enumeration(fix)
        res = threshold_rule_srbsc_fix(fix)
        assert res.cost == pytest.approx(fix.cost(res.selection))
        assert res.cost <= fix.n_sets * optimum + 1e-9


def test_rrbsc_ratio_is_at_most_the_number_of_first_stage_sets():
    rng = random.Random(42)
    for _ in range(200):
        rr = make_robust_feasible(random_fix(rng), rng)
        optimum, _ = solve_srbsc_fix_enumeration(rr)
        res = threshold_rule_srbsc_fix(rr)
        assert rr.is_robust_feasible(res.selection)
        assert res.cost <= rr.n_sets * optimum + 1e-9


def test_two_stage_ratio_is_at_most_the_largest_number_of_sets_in_a_stage():
    rng = random.Random(43)
    checked = 0
    for _ in range(200):
        inst = random_two_stage(rng)
        try:
            optimum, _, _ = brute_force_two_stage(inst)
        except ValueError:
            continue
        cost, first, second = threshold_rule_two_stage(inst)
        assert inst.is_feasible(first, second)
        assert cost == pytest.approx(inst.cost(first, second))
        assert cost <= max(inst.n_sets, max(inst.n_recourse)) * optimum + 1e-9
        checked += 1
    assert checked > 100


def test_the_ratio_n_is_attained():
    """n disjoint unit-cost sets of which only one is useful: the rule selects them all.

    Each set j has its own red element; only set 0 contains the single blue element, and
    all sets have the same red mass.  The only threshold selects every set (cost n) while
    the optimum selects set 0 (cost 1), provided the penalty exceeds n.
    """
    n = 5
    reds = [[("r", j) for j in range(n)]]
    blues = [["b"]]
    sets = [[[("r", j)] + (["b"] if j == 0 else [])] for j in range(n)]
    fix = SRBSCFix([1.0], reds, blues, sets, mu=100.0)
    assert solve_srbsc_fix_enumeration(fix)[0] == pytest.approx(1.0)
    assert threshold_rule_srbsc_fix(fix).cost == pytest.approx(float(n))


def test_empty_selection_is_a_candidate():
    fix = SRBSCFix([1.0], [["r1", "r2"]], [["b"]], [[["r1", "r2", "b"]]], mu=0.5)
    res = threshold_rule_srbsc_fix(fix)
    assert res.selection == [] and res.cost == pytest.approx(0.5)
    assert math.isnan(res.best_threshold)


def test_weights_equal_up_to_rounding_form_one_threshold():
    """Masses 1/3 + 4/9 + 2/9 and 3 * 1/3 are both one, but differ as floats."""
    probs = [1 / 3, 4 / 9, 2 / 9]
    reds = [["a", "b", "c"], ["d", "e"], ["f"]]
    blues = [[], [], []]
    sets = [
        [[], ["d", "e"], []],     # mass 8/9
        [["a", "b", "c"], [], []],  # mass 3 * (1/3)
        [["a"], ["d"], ["f"]],    # mass 1/3 + 4/9 + 2/9
    ]
    fix = SRBSCFix(probs, reds, blues, sets, mu=1.0)
    raw = [fix.set_red_mass(j) for j in range(3)]
    assert raw[1] != raw[2] and raw[1] == pytest.approx(raw[2])
    assert list(merge_near_ties(raw)) == [raw[0], max(raw[1:]), max(raw[1:])]
    assert threshold_rule_srbsc_fix(fix).n_candidates == 3  # the empty selection and two thresholds


def _exact_threshold_rule_cost(fix: SRBSCFix) -> float:
    """The rule of the chapter with exact rational set masses (probabilities have small denominators)."""
    probs = [Fraction(p).limit_denominator(1000) for p in fix.probs]
    masses = [
        sum(probs[xi] * len(fix.sets[j][xi] & set(fix.reds[xi])) for xi in range(fix.n_scenarios))
        for j in range(fix.n_sets)
    ]
    candidates = [[]] + [[j for j in range(fix.n_sets) if masses[j] <= x] for x in set(masses)]
    return min(fix.cost(c) for c in candidates)


def test_matches_the_rule_in_exact_arithmetic():
    rng = random.Random(44)
    for _ in range(3000):
        s = rng.randint(2, 5)
        weights = [rng.randint(1, 4) for _ in range(s)]
        probs = [w / sum(weights) for w in weights]
        e = rng.randint(2, 5)
        reds = [[x for x in range(e) if rng.random() < 0.6] for _ in range(s)]
        blues = [[x for x in range(e) if x not in reds[xi]] for xi in range(s)]
        n = rng.randint(1, 6)
        sets = [[[x for x in range(e) if rng.random() < 0.4] for _ in range(s)] for _ in range(n)]
        fix = SRBSCFix(probs, reds, blues, sets, mu=rng.choice([0.5, 2.0, 10.0]))
        assert threshold_rule_srbsc_fix(fix).cost == pytest.approx(_exact_threshold_rule_cost(fix), abs=1e-12)


def test_merging_is_relative_and_does_not_chain():
    assert list(merge_near_ties([0.0, 5e-10])) == [0.0, 5e-10]
    assert list(merge_near_ties([0.0, 0.0, 1e-300])) == [0.0, 0.0, 1e-300]
    values = [1.0 + i * 0.9e-9 for i in range(12)]
    merged = merge_near_ties(values)
    assert len(set(merged)) > 1  # neighbours closer than the tolerance do not merge a long run
    assert max(merged) - min(merged) <= max(values) - min(values)
    for v, m in zip(values, merged):
        assert m >= v and m - v <= 1e-9 * m


def test_zero_weight_set_is_not_merged_with_a_tiny_positive_one():
    inst = RBSCInstance([0.0, 5e-10], 1, [[0], [1]], [[0], []])
    res = threshold_rule_rbsc(inst)
    assert res.selection == [0] and res.cost == 0.0


def test_two_stage_completion_counts_each_added_red_once():
    """Two recourse sets that share their only red element add one red, not two."""
    inst = TwoStageSRBSC([], [], [[]], [1.0], [["r"]], [["b1", "b2"]], [[[]]], [[["b1", "r"], ["b2", "r"]]])
    assert _residual_recourse(inst, 0, set()) == (1.0, [0, 1])
    cost, first, second = threshold_rule_two_stage(inst)
    assert cost == pytest.approx(1.0) and second == [[0, 1]]
    assert cost == pytest.approx(brute_force_two_stage(inst)[0])
