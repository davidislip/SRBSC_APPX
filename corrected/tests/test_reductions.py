"""Numerical checks of the reductions (lemmas) between the problems."""
import math
import random

import pytest

from helpers import make_robust_feasible, random_fix, random_rbsc, random_two_stage
from srbsc import (
    brute_force_rbsc,
    brute_force_two_stage,
    finite_penalty_for_rrbsc,
    rrbsc_from_rbsc,
    rrbsc_from_set_cover,
    solve_srbsc_fix_enumeration,
)


def test_srbsc_fix_reduces_to_weighted_rbsc():
    """SRBSC-FIX -> weighted RBSC: n + N sets, N blues, same optimum, cost-preserving both ways."""
    rng = random.Random(10)
    for _ in range(150):
        inst = random_fix(rng, max_sets=5, max_scenarios=3, max_elem=4)
        n, big_n = inst.n_sets, inst.n_blue_pairs
        rbsc = inst.to_rbsc()
        assert rbsc.n_sets == n + big_n  # not n + |Xi|
        assert rbsc.n_blues == big_n
        assert rbsc.n_reds == sum(len(r) for r in inst.reds) + big_n
        assert rbsc.incidences == big_n + sum(inst.blue_pairs_in_set(j) for j in range(n))
        assert rbsc.incidences <= big_n * (1 + inst.epsilon * n) + 1e-9
        if big_n == 0:
            continue
        # every first-stage selection J maps to a cover of the same cost
        for mask in range(1 << n):
            selection = [j for j in range(n) if mask >> j & 1]
            cover = selection + [s for s in range(n, n + big_n) if rbsc.set_blues[s][0] in rbsc.uncovered(selection)]
            assert rbsc.is_cover(cover)
            assert rbsc.cost(cover) == pytest.approx(inst.cost(selection), abs=1e-9)
        # optimal values coincide, and an optimal cover maps back to an optimal J
        value, cover = brute_force_rbsc(rbsc)
        assert value == pytest.approx(solve_srbsc_fix_enumeration(inst)[0], abs=1e-9)
        assert inst.cost(inst.first_stage_of(cover)) <= value + 1e-9


def test_two_stage_reduces_to_weighted_rbsc():
    """General 2S-SRBSC -> weighted RBSC: the optimum from the definition equals the RBSC optimum."""
    rng = random.Random(11)
    for _ in range(120):
        inst = random_two_stage(rng)
        rbsc = inst.to_rbsc()
        assert rbsc.n_sets == inst.n_sets + sum(inst.n_recourse)
        assert rbsc.n_blues == len(inst.blues0) + sum(len(b) for b in inst.blues)
        assert rbsc.n_reds == len(inst.reds0) + sum(len(r) for r in inst.reds)
        try:
            value, first, second = brute_force_two_stage(inst)
        except ValueError:
            # Selecting every set is feasible if anything is, so both are infeasible together.
            assert not rbsc.is_feasible()
            continue
        assert rbsc.is_feasible()
        rvalue, cover = brute_force_rbsc(rbsc)
        assert rvalue == pytest.approx(value, abs=1e-9)
        f, s = inst.split_cover(cover)
        assert inst.is_feasible(f, s)
        assert inst.cost(f, s) == pytest.approx(rvalue, abs=1e-9)


def test_rbsc_is_single_scenario_rrbsc():
    rng = random.Random(12)
    for _ in range(100):
        rbsc = random_rbsc(rng, weighted=False)
        rr = rrbsc_from_rbsc(rbsc)
        assert rr.n_sets == rbsc.n_sets and rr.n_scenarios == 1
        assert solve_srbsc_fix_enumeration(rr)[0] == pytest.approx(brute_force_rbsc(rbsc)[0], abs=1e-9)


def test_set_cover_reduces_to_rrbsc():
    """The RRBSC objective counts the selected sets, and feasibility is the set-cover condition."""
    rng = random.Random(13)
    for _ in range(100):
        m, n = rng.randint(1, 6), rng.randint(1, 6)
        sets = [[e for e in range(m) if rng.random() < 0.5] for _ in range(n)]
        for e in range(m):
            if not any(e in s for s in sets):
                sets[rng.randrange(n)].append(e)
        rr = rrbsc_from_set_cover(m, sets)
        assert rr.n_scenarios == m and rr.n_sets == n
        assert all(len(b) == 1 for b in rr.blues)
        best = math.inf
        for mask in range(1 << n):
            sel = [j for j in range(n) if mask >> j & 1]
            is_cover = set().union(*(sets[j] for j in sel)) >= set(range(m)) if sel else m == 0
            assert rr.is_robust_feasible(sel) == is_cover
            if is_cover:
                assert rr.cost(sel) == pytest.approx(len(sel), abs=1e-9)
                best = min(best, len(sel))
        assert solve_srbsc_fix_enumeration(rr)[0] == pytest.approx(best, abs=1e-9)


def test_rrbsc_reduces_to_srbsc_fix_with_a_finite_penalty():
    """With mu = W/p_min + 1 the optima coincide and every solution maps to a robust one that costs no more."""
    rng = random.Random(14)
    for _ in range(150):
        rr = make_robust_feasible(random_fix(rng), rng)
        mu = finite_penalty_for_rrbsc(rr)
        assert math.isfinite(mu)
        fix = rr.with_penalty(mu)
        assert solve_srbsc_fix_enumeration(fix)[0] == pytest.approx(solve_srbsc_fix_enumeration(rr)[0], abs=1e-9)
        everything = list(range(rr.n_sets))
        for mask in range(1 << rr.n_sets):
            sel = [j for j in range(rr.n_sets) if mask >> j & 1]
            robust = sel if rr.is_robust_feasible(sel) else everything
            assert rr.is_robust_feasible(robust)
            assert rr.cost(robust) <= fix.cost(sel) + 1e-9
