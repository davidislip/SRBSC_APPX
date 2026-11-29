"""The threshold rule and its scenario-independent guarantees."""
import math
import random

import pytest

from helpers import make_robust_feasible, random_fix, random_rbsc, random_two_stage
from srbsc import (
    SRBSCFix,
    brute_force_rbsc,
    brute_force_two_stage,
    solve_srbsc_fix_enumeration,
    threshold_rule_rbsc,
    threshold_rule_srbsc_fix,
    threshold_rule_two_stage,
)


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
