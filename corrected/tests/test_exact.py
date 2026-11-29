"""The two exact routes (enumeration and MILP) agree with each other and with naive brute force."""
import itertools
import math
import random

import pytest

from helpers import make_robust_feasible, random_fix, random_rbsc
from srbsc import (
    SRBSCFix,
    brute_force_rbsc,
    milp_rbsc,
    solve_srbsc_fix_enumeration,
    solve_srbsc_fix_milp,
)


def naive_rbsc_optimum(inst):
    best = math.inf
    for size in range(inst.n_sets + 1):
        for sel in itertools.combinations(range(inst.n_sets), size):
            if inst.is_cover(sel):
                best = min(best, inst.cost(sel))
    return best


def test_rbsc_enumeration_matches_naive_and_milp():
    rng = random.Random(1)
    for _ in range(150):
        inst = random_rbsc(rng)
        value, selection = brute_force_rbsc(inst)
        assert inst.is_cover(selection)
        assert inst.cost(selection) == pytest.approx(value, abs=1e-9)
        assert value == pytest.approx(naive_rbsc_optimum(inst), abs=1e-9)
        milp_value, milp_selection, _ = milp_rbsc(inst)
        assert inst.is_cover(milp_selection)
        assert milp_value == pytest.approx(value, abs=1e-7)


def test_srbsc_fix_enumeration_matches_naive_and_milp():
    rng = random.Random(2)
    for _ in range(150):
        inst = random_fix(rng)
        value, selection = solve_srbsc_fix_enumeration(inst)
        naive = min(
            inst.cost([j for j in range(inst.n_sets) if mask >> j & 1]) for mask in range(1 << inst.n_sets)
        )
        assert value == pytest.approx(naive, abs=1e-9)
        assert inst.cost(selection) == pytest.approx(value, abs=1e-9)
        milp_value, _, info = solve_srbsc_fix_milp(inst)
        assert milp_value == pytest.approx(value, abs=1e-7)
        assert info["status"] == 0


def test_rrbsc_enumeration_matches_naive_and_milp():
    rng = random.Random(3)
    for _ in range(100):
        inst = make_robust_feasible(random_fix(rng), rng)
        value, selection = solve_srbsc_fix_enumeration(inst)
        assert inst.is_robust_feasible(selection)
        naive = min(
            inst.cost([j for j in range(inst.n_sets) if mask >> j & 1]) for mask in range(1 << inst.n_sets)
        )
        assert math.isfinite(value) and value == pytest.approx(naive, abs=1e-9)
        milp_value, milp_selection, _ = solve_srbsc_fix_milp(inst)
        assert inst.is_robust_feasible(milp_selection)
        assert milp_value == pytest.approx(value, abs=1e-7)


def test_zero_penalty_optimum_is_zero():
    rng = random.Random(4)
    inst = random_fix(rng, mu=0.0)
    assert solve_srbsc_fix_enumeration(inst)[0] == pytest.approx(0.0)


def test_rrbsc_blue_of_a_tiny_probability_scenario_must_be_covered():
    fix = SRBSCFix([1 - 1e-13, 1e-13], [["r"], []], [["b0"], ["b1"]],
                   [[["r", "b0"], ["b1"]], [["b0"], []]], math.inf)
    value, selection = solve_srbsc_fix_enumeration(fix)
    assert selection == [0] and fix.is_robust_feasible(selection)
    assert value == pytest.approx(solve_srbsc_fix_milp(fix)[0])


def test_infeasible_rrbsc_raises():
    fix = SRBSCFix([1.0], [["r"]], [["b"]], [[["r"]]], math.inf)
    with pytest.raises(ValueError):
        solve_srbsc_fix_enumeration(fix)
