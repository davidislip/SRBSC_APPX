"""The closed-form comparisons agree with comparing the guarantees directly."""
import math
import random

import pytest

from helpers import make_robust_feasible, random_fix
from srbsc import harmonic
from srbsc.bounds import (
    greedy_beats_threshold_rule,
    greedy_rbsc_ratio,
    lp_beats_greedy_srbsc_fix,
    lp_beats_threshold_rule,
    lp_rbsc_ratio,
    lp_threshold_on_sets,
    srbsc_fix_greedy_ratio,
    srbsc_fix_lp_ratio,
    srbsc_fix_ratios,
)


def test_closed_forms_match_direct_comparison():
    for big_n in list(range(2, 60)) + [100, 250, 1000]:
        for k in sorted(set(list(range(1, min(big_n, 12) + 1)) + [big_n // 2, big_n])):
            if k < 1:
                continue
            for n in list(range(1, 80)) + [150, 400, 2000]:
                lp, greedy = srbsc_fix_lp_ratio(n, big_n, k), srbsc_fix_greedy_ratio(n, big_n)
                if not math.isclose(lp, greedy, rel_tol=1e-12):
                    assert lp_beats_greedy_srbsc_fix(n, big_n, k) == (lp < greedy)
                    assert (n < lp_threshold_on_sets(big_n, k)) == (lp < greedy)
                if not math.isclose(greedy, n, rel_tol=1e-12):
                    assert greedy_beats_threshold_rule(n, big_n) == (greedy < n)
                if not math.isclose(lp, n, rel_tol=1e-12):
                    assert lp_beats_threshold_rule(n, big_n, k) == (lp < n)


def test_instance_ratios_match_the_reduced_instance():
    rng = random.Random(50)
    for _ in range(100):
        fix = random_fix(rng)
        if fix.n_blue_pairs == 0:
            continue
        ratios = srbsc_fix_ratios(fix)
        rbsc = fix.to_rbsc()
        assert ratios["lp_incidence"] == pytest.approx(lp_rbsc_ratio(rbsc))
        assert ratios["lp_incidence"] <= ratios["lp"] + 1e-12
        assert ratios["greedy"] == pytest.approx(greedy_rbsc_ratio(rbsc))
        assert ratios["threshold"] == fix.n_sets
        n, big_n, k = fix.n_sets, fix.n_blue_pairs, fix.max_blue_pairs_per_set
        assert ratios["lp"] == pytest.approx(2 * math.sqrt(big_n * (1 + fix.epsilon * n)))
        assert ratios["greedy"] == pytest.approx(2 * math.sqrt((n + big_n) * harmonic(big_n)))
        assert k == round(fix.epsilon * big_n)


def test_rrbsc_ratios_match_the_reduced_instance():
    rng = random.Random(51)
    checked = 0
    for _ in range(200):
        fix = make_robust_feasible(random_fix(rng, mu=math.inf), rng)
        if fix.n_blue_pairs == 0:
            continue
        ratios = srbsc_fix_ratios(fix)
        rbsc = fix.to_rbsc()
        assert rbsc.n_sets == fix.n_sets
        assert ratios["lp_incidence"] == pytest.approx(lp_rbsc_ratio(rbsc))
        assert ratios["greedy"] == pytest.approx(greedy_rbsc_ratio(rbsc))
        assert ratios["lp_incidence"] <= ratios["lp"] + 1e-12
        checked += 1
    assert checked > 50
