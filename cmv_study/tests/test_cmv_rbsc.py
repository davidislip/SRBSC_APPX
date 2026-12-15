"""Tests of CMV-RBSC: every inequality the analysis uses is checked on instances with a known optimum."""
import math
import random

import numpy as np
import pytest
from scipy.optimize import linprog

from srbsc import RBSCInstance, SRBSCFix, brute_force_rbsc, greedy_rbsc, harmonic, solve_srbsc_fix_enumeration

from cmv_rbsc import (
    bin_sets,
    blue_lower_bound,
    bundle_lp,
    cmv_cover,
    cmv_rbsc,
    round_by_conditional_expectations,
    exclusion_guarantee,
    shared_budget,
    shared_set_count,
    theorem_guarantee,
    theory_budget,
)
from cmv_stochastic import cmv_srbsc_fix


def random_instance(rng: random.Random, weighted: bool = True, law: str = "levels") -> RBSCInstance:
    """A feasible random instance; ``law`` selects the red weights when ``weighted`` is true.

    ``levels``: 0.5, 1, 2 or 3; ``zeros``: as ``levels`` with 40% of the weights set to zero;
    ``heavy``: log-uniform over six orders of magnitude.
    """
    m, n_red, k = rng.randint(3, 11), rng.randint(3, 12), rng.randint(2, 9)
    if not weighted:
        weights = [1.0] * n_red
    elif law == "zeros":
        weights = [0.0 if rng.random() < 0.4 else rng.choice([0.5, 1.0, 2.0, 3.0]) for _ in range(n_red)]
    elif law == "heavy":
        weights = [10 ** rng.uniform(-3, 3) for _ in range(n_red)]
    else:
        weights = [rng.choice([0.5, 1.0, 2.0, 3.0]) for _ in range(n_red)]
    while True:
        set_reds = [[r for r in range(n_red) if rng.random() < rng.choice([0.15, 0.3, 0.5])] for _ in range(m)]
        set_blues = [[b for b in range(k) if rng.random() < 0.3] for _ in range(m)]
        inst = RBSCInstance(weights, k, set_reds, set_blues)
        if inst.is_feasible():
            return inst


# --------------------------------------------------------------------------- the binning lemma
@pytest.mark.parametrize("budget", [0.0, 0.5, 2.0, 10.0])
def test_bins_satisfy_the_weighted_binning_lemma(budget):
    rng = random.Random(7)
    for trial in range(120):
        inst = random_instance(rng, weighted=trial % 2 == 0)
        theta = max(inst.set_weights) * rng.choice([0.6, 1.0])
        kept = [s for s in range(inst.n_sets) if inst.set_blues[s] and inst.set_weights[s] <= theta]
        if not kept:
            continue
        bins, light, alive, n_scales = bin_sets(inst, kept, theta, budget)
        assert n_scales == max(1, math.ceil(math.log2(len(kept))))
        # the bins and the light sets partition the kept sets
        members = [s for b in bins for s in b.sets] + light
        assert sorted(members) == sorted(kept)
        # the alive masks are nested and the excluded weight respects the budget, bin by bin
        previous = np.ones(inst.n_reds, dtype=bool)
        for b in bins:
            assert not np.any(b.alive & ~previous)
            assert inst.weights[previous & ~b.alive].sum() == pytest.approx(b.excluded_weight)
            assert b.excluded_weight <= budget * theta / n_scales + 1e-12
            previous = b.alive
        m_shared = shared_set_count(inst, kept)
        binned: set[int] = set()
        for b in bins:
            # weights of the sets of a bin, over the alive reds, lie in (r_low, 2 r_low]
            for s in b.sets:
                w = sum(inst.weights[i] for i in inst.set_reds[s] if b.alive[i])
                assert b.r_low < w <= 2 * b.r_low * (1 + 1e-12)
            # an alive red lies in at most degree_cap of the sets not binned before this bin
            unbinned = [s for s in kept if s not in binned]
            degree = np.zeros(inst.n_reds, dtype=int)
            for s in unbinned:
                for i in inst.set_reds[s]:
                    if b.alive[i]:
                        degree[i] += 1
            assert degree.max(initial=0) <= b.degree_cap
            assert b.max_red_degree <= b.degree_cap
            if budget > 0:
                # the degree bound of the lemma, with the number of shared sets in place of m
                per_bin = budget * theta / n_scales
                assert b.degree_cap <= max(1, math.floor(m_shared * 2 * b.r_low / per_bin + 1e-9))
            binned.update(b.sets)
        # light sets weigh at most theta / 2^L each over the final alive reds
        for s in light:
            w = sum(inst.weights[i] for i in inst.set_reds[s] if alive[i])
            assert w <= theta / 2**n_scales * (1 + 1e-12)


# --------------------------------------------------------------------------- the linear program
def _direct_lp(theta, n_sets, set_reds, red_weight, set_blues):
    """The LP written with one variable per red and blue element (no aggregation)."""
    reds = sorted({i for r in set_reds for i in r})
    blues = sorted({b for bl in set_blues for b in bl})
    ny, nz = len(reds), len(blues)
    c = np.concatenate([np.zeros(n_sets + ny), -np.ones(nz)])
    rows, rhs = [], []
    row = np.zeros(n_sets + ny + nz)
    for a, i in enumerate(reds):
        row[n_sets + a] = red_weight[i]
    rows.append(row), rhs.append(theta)
    for g, b in enumerate(blues):
        row = np.zeros(n_sets + ny + nz)
        row[n_sets + ny + g] = 1
        for j in range(n_sets):
            if b in set_blues[j]:
                row[j] = -1
        rows.append(row), rhs.append(0)
    for j in range(n_sets):
        for i in set_reds[j]:
            row = np.zeros(n_sets + ny + nz)
            row[j], row[n_sets + reds.index(i)] = 1, -1
            rows.append(row), rhs.append(0)
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=(0, 1), method="highs")
    return -res.fun


def test_bundle_lp_agrees_with_the_unaggregated_lp():
    rng = random.Random(11)
    solved = 0
    for _ in range(150):
        n_sets, n_red, n_blue = rng.randint(1, 6), rng.randint(1, 8), rng.randint(1, 8)
        weight = [rng.choice([0.5, 1.0, 2.0]) for _ in range(n_red)]
        set_reds = [[i for i in range(n_red) if rng.random() < 0.5] for _ in range(n_sets)]
        set_blues = [[b for b in range(n_blue) if rng.random() < 0.4] for _ in range(n_sets)]
        theta = rng.choice([0.5, 1.0, 2.0, 4.0, 50.0])
        red_classes, blue_classes = {}, {}
        for i in range(n_red):
            key = tuple(j for j in range(n_sets) if i in set_reds[j])
            if key:
                red_classes[key] = red_classes.get(key, 0.0) + weight[i]
        for b in range(n_blue):
            key = tuple(j for j in range(n_sets) if b in set_blues[j])
            if key:
                blue_classes[key] = blue_classes.get(key, 0) + 1
        value, x, was_solved = bundle_lp(theta, n_sets, sorted(red_classes.items()), sorted(blue_classes.items()))
        solved += was_solved
        assert value == pytest.approx(_direct_lp(theta, n_sets, set_reds, weight, set_blues), abs=1e-7)
        assert np.all((x >= 0) & (x <= 1))
    assert solved > 20  # both the solver and the shortcut are exercised


# --------------------------------------------------------------------------- the rounding
def test_derandomised_rounding_never_exceeds_the_ratio_of_expectations():
    rng = random.Random(3)
    for _ in range(400):
        n_sets = rng.randint(1, 7)
        x = [rng.choice([0.0, 1.0, rng.random(), rng.random()]) for _ in range(n_sets)]
        red_classes = [
            (tuple(sorted(rng.sample(range(n_sets), rng.randint(1, n_sets)))), rng.choice([0.5, 1.0, 3.0]))
            for _ in range(rng.randint(1, 6))
        ]
        blue_classes = [
            (tuple(sorted(rng.sample(range(n_sets), rng.randint(1, n_sets)))), rng.randint(1, 4))
            for _ in range(rng.randint(1, 6))
        ]
        chosen, red, blue, exp_red, exp_blue = round_by_conditional_expectations(x, red_classes, blue_classes)
        if exp_blue <= 0:
            assert chosen == []
            continue
        assert blue >= 1
        assert red * exp_blue <= exp_red * blue + 1e-9
        # the reported red weight and blue count are those of the chosen positions
        chosen_set = set(chosen)
        assert red == pytest.approx(sum(w for p, w in red_classes if chosen_set & set(p)))
        assert blue == sum(c for p, c in blue_classes if chosen_set & set(p))


# --------------------------------------------------------------------------- the rounds
@pytest.mark.parametrize("budget", [0.0, 1.0, 5.0])
@pytest.mark.parametrize("law", ["levels", "zeros", "heavy"])
def test_every_round_satisfies_the_inequalities_of_the_analysis(budget, law):
    """With a guess at least the optimum, check the facts the analysis rests on and its conclusion."""
    rng = random.Random(1)
    rounds = 0
    for trial in range(90):
        inst = random_instance(rng, weighted=trial % 3 != 0, law=law)
        opt, _ = brute_force_rbsc(inst)
        if opt <= 1e-9:
            continue
        # the brute-force optimum carries rounding noise of relative size up to about 1e-10
        theta = opt * (1 + 1e-9) * rng.choice([1.0, 1.0, 1.4, 2.0])
        run = cmv_cover(inst, theta, budget)
        assert run is not None and inst.is_cover(run.selection)
        assert run.excluded_weight <= budget * theta + 1e-9
        assert run.light_weight <= theta + 1e-9
        assert run.cost <= run.certified_bound() + 1e-9
        assert run.passes_test()
        r_low = {b.index: b.r_low for b in run.bins}
        degree = {b.index: b.max_red_degree for b in run.bins}
        scales = run.n_scales
        # A-tilde of Lemma 3.4 with the degrees of this run
        a_tilde = max(
            (min(2 * degree[t], 2 * math.sqrt(2 * theta * degree[t] / r_low[t])) for t in r_low), default=0.0
        ) * scales / (1 - 1 / math.e)
        for step in run.steps:
            rounds += 1
            r, d = r_low[step.bin_index], degree[step.bin_index]
            # (1) Lemma 3.2: some bundle has LP value above |U| rho / (theta L)
            assert step.lp_value / r >= step.uncovered_before / (theta * scales) * (1 - 1e-9)
            # (2) Lemma 3.3: expected coverage and expected red weight of independent rounding
            assert step.expected_blue >= (1 - 1 / math.e) * step.lp_value - 1e-9
            assert step.expected_red <= min(2 * r * d, 2 * math.sqrt(2 * theta * r * d)) * (1 + 1e-9) + 1e-12
            # (3) the derandomised round is no worse than the ratio of the expectations
            assert step.red_weight * step.expected_blue <= step.expected_red * step.new_blues * (1 + 1e-9) + 1e-12
            # (4) Lemma 3.4: red weight of the round at most A-tilde * theta * (new blue) / |U|
            assert step.red_weight <= a_tilde * theta * step.new_blues / step.uncovered_before * (1 + 1e-9) + 1e-12
        # (5) inequality (6) of Theorem 3.5 with slack 1
        assert run.cost <= theta * (budget + 1.0 + a_tilde * harmonic(inst.n_blues)) * (1 + 1e-9)
    # a large budget excludes most red elements, so most sets are light and few rounds remain
    assert rounds > (60 if budget <= 1.0 else 0)


def test_lazy_and_eager_evaluation_take_the_same_rounds():
    rng = random.Random(5)
    for trial in range(60):
        inst = random_instance(rng, weighted=trial % 2 == 0)
        theta = blue_lower_bound(inst) * rng.choice([1.0, 1.5, 3.0])
        if theta <= 0:
            continue
        lazy = cmv_cover(inst, theta, 1.0)
        eager = cmv_cover(inst, theta, 1.0, lazy=False)
        assert [s.sets for s in lazy.steps] == [s.sets for s in eager.steps]
        assert lazy.lps_solved + lazy.lp_shortcuts <= eager.lps_solved + eager.lp_shortcuts


def test_a_guess_below_the_blue_lower_bound_is_rejected_and_any_other_guess_gives_a_cover():
    rng = random.Random(9)
    for _ in range(60):
        inst = random_instance(rng)
        lb = blue_lower_bound(inst)
        if lb > 0:
            assert cmv_cover(inst, lb * 0.999, 0.0) is None
        for factor in (1.0, 2.0, 100.0):
            run = cmv_cover(inst, max(lb, 1e-9) * factor, 0.5)
            assert run is not None and inst.is_cover(run.selection)


def test_cmv_rbsc_returns_a_cover_between_the_optimum_and_the_grid_guarantee():
    rng = random.Random(2)
    worst = 0.0
    for trial in range(120):
        inst = random_instance(rng, weighted=trial % 3 != 0)
        opt, _ = brute_force_rbsc(inst)
        res = cmv_rbsc(inst, eta=0.5, budgets=("theory", 0.0, 1.0))
        assert inst.is_cover(res.selection)
        assert res.cost == pytest.approx(inst.cost(res.selection))
        assert res.cost >= opt - 1e-9
        assert res.lower_bound <= opt + 1e-9 <= res.upper_bound + 2e-9
        if opt > 0:
            worst = max(worst, res.cost / opt)
        else:
            assert res.cost == 0
    assert worst < 3.0  # far below the worst-case guarantee on these small instances


def test_zero_weight_sets_and_single_set_instances():
    free = RBSCInstance([1.0], 2, [[], [], [0]], [[0], [1], [0, 1]])
    res = cmv_rbsc(free)
    assert res.cost == 0 and free.is_cover(res.selection)
    single = RBSCInstance([2.0, 1.0], 1, [[0, 1]], [[0]])
    res = cmv_rbsc(single)
    assert res.selection == [0] and res.cost == 3.0
    assert cmv_rbsc(RBSCInstance([1.0], 0, [[0]], [[]])).selection == []
    with pytest.raises(ValueError):
        cmv_rbsc(RBSCInstance([1.0], 1, [[0]], [[]]))


# --------------------------------------------------------------------------- structure of the reduced instances
def _greedy_tight_family(n: int, big_n: int, delta: float = 1e-3, mu: float = 1.0, scale: float = 1.0):
    """The SRBSC-FIX family on which GREEDY-RBSC pays every penalty (see the corrected chapter).

    ``n`` first-stage sets share one red element (scenario 0); scenario ``k >= 1`` has one blue
    element, in set ``k mod n`` only, and penalty ``mu p_k = (1 - delta) n p_0 / (scale (k + n - 1))``.
    """
    rel = [(1 - delta) * n / (scale * mu * (k + n - 1)) for k in range(1, big_n + 1)]
    p0 = 1.0 / (1.0 + sum(rel))
    probs = [p0] + [p0 * x for x in rel]
    reds = [["r"]] + [[] for _ in range(big_n)]
    blues = [[]] + [["b"] for _ in range(big_n)]
    sets = [[["r"]] + [(["b"] if k % n == j else []) for k in range(1, big_n + 1)] for j in range(n)]
    return SRBSCFix(probs, reds, blues, sets, mu), p0


@pytest.mark.parametrize("n, big_n", [(3, 200), (5, 400)])
@pytest.mark.parametrize("eta", [1.0, 0.5])
def test_cmv_is_optimal_on_the_family_that_is_tight_for_greedy(n, big_n, eta):
    """One bundle through the shared red element covers every blue pair at the optimal cost.

    The bundle of all n first-stage sets costs p_0 for the m uncovered blue pairs, n times
    less per pair than a single set and than the cheapest penalty set, which is more than
    the factor two lost by measuring a bundle against the lower end of its bin.
    """
    fix, p0 = _greedy_tight_family(n, big_n)
    rbsc = fix.to_rbsc()
    assert shared_set_count(rbsc) == n
    assert greedy_rbsc(rbsc).cost > 3 * p0
    out = cmv_srbsc_fix(fix, eta=eta, budgets=(0.0,))
    assert out.cost == pytest.approx(p0)
    assert out.first_stage == list(range(n))


@pytest.mark.parametrize("big_n", [50, 400])
@pytest.mark.parametrize("eta", [1.0, 0.5, 0.25])
def test_cmv_pays_every_penalty_when_one_set_faces_halved_penalties(big_n, eta):
    """A single first-stage set and penalties (1 - delta) p_0 / (2 k): a loss of about H(N) / 2.

    The set covers the m uncovered blue pairs at cost p_0, that is p_0 / m per pair, and the
    penalty set of the last pair costs less than half of that.  A bundle is measured against
    the lower end of its bin, which is at least half its weight, so the penalty set wins in
    every round, for every guess.  The optimum is p_0 (selecting the set); the threshold rule
    and LP-RBSC find it.
    """
    fix, p0 = _greedy_tight_family(1, big_n, scale=2.0)
    penalties = fix.do_nothing_cost()
    assert penalties == pytest.approx((1 - 1e-3) * harmonic(big_n) / 2 * p0)
    assert penalties > p0
    out = cmv_srbsc_fix(fix, eta=eta, budgets=(0.0,))
    assert out.first_stage == []
    assert out.cost == pytest.approx(penalties)


def test_penalty_sets_of_srbsc_fix_are_private():
    rng = random.Random(4)
    for _ in range(30):
        s = rng.randint(2, 5)
        n = rng.randint(2, 5)
        probs = [1.0 / s] * s
        reds = [[f"r{i}" for i in range(rng.randint(1, 4))] for _ in range(s)]
        blues = [[f"b{i}" for i in range(rng.randint(0, 3))] for _ in range(s)]
        sets = [[[e for e in reds[xi] + blues[xi] if rng.random() < 0.5] for xi in range(s)] for _ in range(n)]
        fix = SRBSCFix(probs, reds, blues, sets, mu=rng.choice([0.5, 2.0]))
        rbsc = fix.to_rbsc()
        assert shared_set_count(rbsc) <= n  # only first-stage sets can share a red element
        if rbsc.n_blues == 0:
            continue
        opt, _ = solve_srbsc_fix_enumeration(fix)
        out = cmv_srbsc_fix(fix, eta=0.5, budgets=("theory", 0.0))
        assert out.cost >= opt - 1e-9 and out.cost <= out.cover_cost + 1e-9


def test_theory_budget_minimises_the_bound_of_the_analysis():
    c = 4 / (1 - 1 / math.e)
    for m_c, scales, k in [(5, 3, 10), (40, 7, 200), (1000, 12, 5000)]:
        a = theory_budget(m_c, scales, k)
        bound = lambda x: x + c * scales**1.5 * math.sqrt(m_c / x) * harmonic(k)  # noqa: E731
        assert c * scales**1.5 * math.sqrt(m_c / a) * harmonic(k) == pytest.approx(2 * a)
        assert bound(a) == pytest.approx(3 * a)
        assert bound(a) <= min(bound(a * 0.9), bound(a * 1.1))
    assert theory_budget(0, 5, 10) == 0.0


def test_theorem_guarantee_closed_form():
    # 20 first-stage sets and 200 penalty sets, 200 blue pairs: L = ceil(log2 220) = 8
    a = theory_budget(20, 8, 200)
    assert a == pytest.approx((2 / (1 - 1 / math.e)) ** (2 / 3) * 8 * 20 ** (1 / 3) * harmonic(200) ** (2 / 3))
    assert theorem_guarantee(220, 20, 200) == pytest.approx(1 + 3 * a)
    # without shared sets only the greedy term remains
    assert theorem_guarantee(16, 0, 10) == pytest.approx(1 + 2 * 4 * harmonic(10) / (1 - 1 / math.e))
    assert theorem_guarantee(220, 20, 200, eta=0.25) == pytest.approx(1.25 * (1 + 3 * a))


def test_a_failed_test_certifies_a_guess_below_the_optimum():
    """With a guess at least the optimum every round passes the LP test; so failures are lower bounds."""
    rng = random.Random(8)
    certified = 0
    for trial in range(120):
        inst = random_instance(rng, weighted=trial % 2 == 0)
        opt, _ = brute_force_rbsc(inst)
        if opt <= 1e-9:
            continue
        for factor in (1.0, 1.3, 2.0):
            run = cmv_cover(inst, opt * factor, 0.0)
            assert run.passes_test()
        res = cmv_rbsc(inst, eta=0.1, budgets=(0.0,))
        bound = res.certified_lower_bound()
        assert res.lower_bound <= bound <= opt + 1e-9
        certified += 1
    assert certified > 50


def test_the_lp_test_can_fail_below_the_optimum():
    """Twelve disjoint sets, each with one blue element and one private red element of weight 1.

    The optimum is 12.  A guess of 1 keeps every set and still yields a cover, but the run
    fails the test, which certifies that the guess is below the optimum.
    """
    k = 12
    # blue b is covered only by set b, whose red element lies in no other set; OPT = k
    inst = RBSCInstance([1.0] * k, k, [[b] for b in range(k)], [[b] for b in range(k)])
    run = cmv_cover(inst, 1.0, 0.0)  # guess 1 < OPT = 12
    assert inst.is_cover(run.selection) and run.cost == k
    # in the first round |U| / (theta L) = 12 / 4 = 3, while the best bundle covers one blue
    # element at bin weight 1/2: key 2 < 3, so the guess is certified to be below the optimum
    assert not run.passes_test()
    assert cmv_cover(inst, float(k), 0.0).passes_test()


def test_exclusion_at_zero_budget_removes_the_weightless_red_elements_of_high_degree():
    """Algorithm 1 with budget 0 still excludes the top degree classes that weigh nothing.

    32 sets P_i, each with one blue element and a private red element of weight 1/32, share a
    red element h of weight zero; the set Z covers all 700 blue elements at red weight 1, and
    is the optimum.  If h is not excluded, the bundle through h (all the P_i) is selected first
    and the cover costs 2.
    """
    n_p, k = 32, 700
    weights = [0.0] + [1.0 / n_p] * n_p + [1.0]
    set_reds = [[0, 1 + i] for i in range(n_p)] + [[1 + n_p]]
    set_blues = [[i] for i in range(n_p)] + [list(range(k))]
    inst = RBSCInstance(weights, k, set_reds, set_blues)
    bins, light, alive, _ = bin_sets(inst, list(range(n_p + 1)), 1.0, 0.0)
    assert not alive[0] and alive[1:].all()
    assert all(b.degree_cap == 1 and b.excluded_weight == 0.0 for b in bins)
    run = cmv_cover(inst, 1.0, 0.0)
    assert run.cost == pytest.approx(1.0) and run.selection == [n_p]


def test_light_sets_follow_the_slack():
    rng = random.Random(21)
    for _ in range(40):
        inst = random_instance(rng, law="heavy")
        theta = max(inst.set_weights)
        kept = [s for s in range(inst.n_sets) if inst.set_blues[s]]
        for eps in (1.0, 0.25, 0.05):
            bins, light, alive, n_scales = bin_sets(inst, kept, theta, 0.0, eps)
            assert n_scales == max(1, math.ceil(math.log2(len(kept) / eps)))
            weight = sum(sum(inst.weights[i] for i in inst.set_reds[s] if alive[i]) for s in light)
            assert weight <= eps * theta * (1 + 1e-12)
            run = cmv_cover(inst, theta, 0.0, light_eps=eps)
            assert run.n_scales == n_scales and run.light_weight <= eps * theta * (1 + 1e-12)


def test_the_grid_of_guesses_and_the_budget_of_the_analysis():
    """The grid starts at the lower bound, grows by 1 + eta, reaches the upper bound, and brackets the optimum;
    the budget ``"theory"`` is the one of Theorem 3.5 for the sets kept by the guess."""
    rng = random.Random(13)
    positive_budgets = 0
    for trial in range(80):
        inst = random_instance(rng, weighted=trial % 2 == 0)
        opt, _ = brute_force_rbsc(inst)
        if opt <= 1e-9:
            continue
        eta = rng.choice([1.0, 0.5, 0.1])
        res = cmv_rbsc(inst, eta=eta, budgets=("theory",))
        assert res.thetas[0] == pytest.approx(res.lower_bound)
        assert all(b == pytest.approx(a * (1 + eta)) for a, b in zip(res.thetas, res.thetas[1:]))
        assert res.thetas[-1] >= res.upper_bound * (1 - 1e-9)
        assert len(res.thetas) == 1 or res.thetas[-2] < res.upper_bound
        assert any(opt * (1 - 1e-9) <= t <= (1 + eta) * opt * (1 + 1e-9) for t in res.thetas)
        assert len(res.thetas) <= math.log(res.upper_bound / res.lower_bound, 1 + eta) + 2 + 1e-9
        assert len(res.runs) == len(res.thetas)
        for run in res.runs:
            kept = [s for s in range(inst.n_sets) if inst.set_blues[s] and inst.set_weights[s] <= run.theta * (1 + 1e-12)]
            expected = theory_budget(shared_set_count(inst, kept), run.n_scales, inst.n_blues)
            assert run.budget == pytest.approx(expected)
            positive_budgets += expected > 0
        both = cmv_rbsc(inst, eta=eta, budgets=("theory", 0.0))
        assert sorted({r.budget for r in both.runs if r.theta == both.runs[0].theta}) == sorted({both.runs[0].budget, 0.0})
        assert both.cost <= res.cost + 1e-12
    assert positive_budgets > 50


def test_certified_lower_bound_is_the_largest_failed_guess():
    """Twelve disjoint unit sets: the optimum is 12 and the low guesses of a fine grid fail the test."""
    k = 12
    inst = RBSCInstance([1.0] * k, k, [[b] for b in range(k)], [[b] for b in range(k)])
    res = cmv_rbsc(inst, eta=0.1, budgets=(0.0,))
    failed = [r.theta for r in res.runs if not r.passes_test()]
    assert len(failed) >= 2
    assert res.certified_lower_bound() == max(failed)
    assert res.lower_bound < res.certified_lower_bound() <= k


def test_a_budget_of_half_the_shared_sets_per_scale_excludes_every_shared_red_element():
    """Proposition 4.3: with A >= L m_c / 2 no red element of degree two or more survives the first step."""
    rng = random.Random(17)
    checked = 0
    for trial in range(80):
        inst = random_instance(rng, weighted=trial % 2 == 0, law=rng.choice(["levels", "heavy"]))
        theta = max(inst.set_weights)
        kept = [s for s in range(inst.n_sets) if inst.set_blues[s]]
        m_c = shared_set_count(inst, kept)
        if m_c == 0:
            continue
        scales = max(1, math.ceil(math.log2(len(kept))))
        bins, light, alive, _ = bin_sets(inst, kept, theta, scales * m_c / 2)
        degree = np.zeros(inst.n_reds, dtype=int)
        for s in kept:
            degree[list(inst.set_reds[s])] += 1
        assert not np.any(alive & (degree >= 2))
        checked += 1
    assert checked > 40


def test_rrbsc_and_srbsc_fix_against_the_exact_optimum_and_the_guarantee():
    """Corollary 4.1 on small instances: at most (1 + eta) G times the optimum, and at most n shared sets."""
    from helpers import make_robust_feasible, random_fix

    rng = random.Random(23)
    for trial in range(60):
        fix = random_fix(rng)
        if trial % 2:
            fix = make_robust_feasible(fix, rng)
        if fix.n_blue_pairs == 0:
            continue
        rbsc = fix.to_rbsc()
        assert shared_set_count(rbsc) <= fix.n_sets
        opt, _ = solve_srbsc_fix_enumeration(fix)
        out = cmv_srbsc_fix(fix, eta=0.5, budgets=("theory", 0.0))
        assert out.cost >= opt - 1e-9
        assert out.cost <= 1.5 * theorem_guarantee(rbsc.n_sets, fix.n_sets, rbsc.n_blues) * opt + 1e-9


def test_the_budget_that_excludes_every_shared_red_element_gives_its_own_guarantee():
    """With A = L m_c / 2 every bundle is a single set and cost <= theta (eps + A + 2 H(k))."""
    rng = random.Random(29)
    checked = 0
    for trial in range(120):
        inst = random_instance(rng, weighted=trial % 3 != 0, law=rng.choice(["levels", "zeros", "heavy"]))
        opt, _ = brute_force_rbsc(inst)
        if opt <= 1e-9:
            continue
        theta = opt * (1 + 1e-9) * rng.choice([1.0, 1.5])
        res = cmv_rbsc(inst, thetas=[theta], budgets=("shared",))
        run = res.runs[0]
        kept = [s for s in range(inst.n_sets) if inst.set_blues[s] and inst.set_weights[s] <= theta * (1 + 1e-12)]
        m_c = shared_set_count(inst, kept)
        assert run.budget == pytest.approx(shared_budget(m_c, run.n_scales)) == pytest.approx(run.n_scales * m_c / 2)
        assert all(b.max_red_degree <= 1 for b in run.bins)
        assert all(len(step.sets) == 1 for step in run.steps)
        bound = theta * (1.0 + run.budget + 2 * harmonic(inst.n_blues))
        assert run.cost <= bound * (1 + 1e-9)
        assert run.cost <= 1.5 * (1 + 1e-9) * exclusion_guarantee(len(kept), m_c, inst.n_blues) * opt * (1 + 1e-9)
        checked += 1
    assert checked > 80
    # the closed form is below that of Theorem 3.5 up to 40 H(k) shared sets, whatever the number of bins,
    # and above it from 46.5 H(k) shared sets on
    for n_sets in (2, 8, 1000, 10 ** 6):
        for k in (2, 200, 10 ** 5):
            h = harmonic(k)
            for m_c in {1, 2, int(h), int(10 * h), int(40 * h)}:
                assert exclusion_guarantee(n_sets, m_c, k) < theorem_guarantee(n_sets, m_c, k)
            assert exclusion_guarantee(n_sets, math.ceil(46.5 * h), k) > theorem_guarantee(n_sets, math.ceil(46.5 * h), k)


@pytest.mark.parametrize("budget", [0.0, 0.1, 1.0, "shared"])
@pytest.mark.parametrize("law", ["levels", "zeros", "heavy"])
@pytest.mark.parametrize("eps,prune", [(1.0, True), (0.5, False), (0.2, True)])
def test_rounds_satisfy_the_sharper_bounds_of_section_3_3(budget, law, eps, prune):
    """Lemmas 3.9 and 3.10 and Proposition 3.11: lambda in place of L, and 2 in place of 2 / (1 - 1/e) for single sets.

    ``eps`` is the slack of the light sets; ``prune`` switches the pruning of a round's family, which is
    not part of Algorithm 1, on and off.
    """
    rng = random.Random(31)
    rounds = single = 0
    for trial in range(150):
        inst = random_instance(rng, weighted=trial % 3 != 0, law=law)
        opt, opt_sets = brute_force_rbsc(inst)
        if opt <= 1e-9:
            continue
        theta = opt * (1 + 1e-9) * rng.choice([1.0, 1.0, 1.4, 2.0])
        kept = [s for s in range(inst.n_sets) if inst.set_blues[s] and inst.set_weights[s] <= theta * (1 + 1e-12)]
        scales = max(1, math.ceil(math.log2(len(kept) / eps)))
        value = shared_budget(shared_set_count(inst, kept), scales) if budget == "shared" else budget
        run = cmv_cover(inst, theta, value, light_eps=eps, prune_steps=prune)
        assert run is not None and run.n_scales == scales
        q = inst.weights
        # lambda: the largest number of bins in which one red element of positive weight is present
        # and lies in a set of the optimal cover that was placed in that bin
        count: dict[int, int] = {}
        for b in run.bins:
            members = set(b.sets) & set(opt_sets)
            for i in {i for s in members for i in inst.set_reds[s] if b.alive[i] and q[i] > 0}:
                count[i] = count.get(i, 0) + 1
        lam = max(1, max(count.values(), default=1))
        in_opt: dict[int, int] = {}
        for s in opt_sets:
            for i in inst.set_reds[s]:
                if q[i] > 0:
                    in_opt[i] = in_opt.get(i, 0) + 1
        assert lam <= max(1, min(scales, max(in_opt.values(), default=1)))
        r_low = {b.index: b.r_low for b in run.bins}
        g = {}
        for b in run.bins:
            if b.sets:
                d = b.max_red_degree
                g[b.index] = 2.0 if d <= 1 else min(2 * d, 2 * math.sqrt(2 * theta * d / b.r_low)) / (1 - 1 / math.e)
        for step in run.steps:
            rounds += 1
            t = step.bin_index
            assert step.lp_value / r_low[t] >= step.uncovered_before / (lam * theta) * (1 - 1e-9)
            assert step.red_weight <= lam * g[t] * theta * step.new_blues / step.uncovered_before * (1 + 1e-9) + 1e-12
            if g[t] == 2.0:
                single += 1
                assert len(step.sets) == 1 and step.red_weight <= 2 * r_low[t] * (1 + 1e-12)
        k = inst.n_blues
        assert run.cost <= theta * (value + eps + lam * max(g.values(), default=0.0) * harmonic(k)) * (1 + 1e-9) + 1e-12
        degree = np.zeros(inst.n_reds, dtype=int)
        for s in kept:
            degree[list(inst.set_reds[s])] += 1
        top = int(max((degree[i] for i in range(inst.n_reds) if q[i] > 0), default=0))
        if budget == "shared" or top <= 1:
            # (a) no red element of positive weight in two sets, or every such element excluded
            assert lam == 1 and all(v == 2.0 for v in g.values())
            assert run.cost <= theta * (value + eps + 2 * harmonic(k)) * (1 + 1e-9) + 1e-12
        if budget == 0.0 and top >= 1:
            # (b) budget 0: degrees at most the largest degree of a red element of positive weight
            assert all(b.max_red_degree <= top for b in run.bins)
            assert run.cost <= theta * (eps + 2 / (1 - 1 / math.e) * min(scales, top) * top * harmonic(k)) * (1 + 1e-9) + 1e-12
    # with a positive budget many sets lose all their weight and are selected without a round
    assert rounds > (100 if budget == 0.0 else 0) and (budget != "shared" or single == rounds)


def test_without_shared_sets_the_ratio_is_twice_the_harmonic_number():
    """Proposition 3.11(a) on weighted set cover instances: cost <= theta (eps + 2 H(k)) for budget 0."""
    rng = random.Random(37)
    worst = 0.0
    for _ in range(150):
        m, k = rng.randint(3, 10), rng.randint(2, 9)
        weights = [10 ** rng.uniform(-2, 2) if rng.random() < 0.5 else rng.choice([0.5, 1.0, 2.0]) for _ in range(m)]
        while True:
            set_blues = [[b for b in range(k) if rng.random() < 0.35] for _ in range(m)]
            inst = RBSCInstance(weights, k, [[s] for s in range(m)], set_blues)
            if inst.is_feasible():
                break
        assert shared_set_count(inst) == 0
        opt, _ = brute_force_rbsc(inst)
        theta = opt * (1 + 1e-9) * rng.choice([1.0, 1.3, 2.0])
        run = cmv_cover(inst, theta, 0.0)
        assert run.cost <= theta * (1.0 + 2 * harmonic(k)) * (1 + 1e-9)
        worst = max(worst, run.cost / opt)
        res = cmv_rbsc(inst, eta=0.5, budgets=("theory",))
        assert res.cost <= 1.5 * (1.0 + 2 * harmonic(k)) * opt * (1 + 1e-9)
    assert worst > 1.0
