"""The closed-form comparisons agree with comparing the guarantees directly."""
import math
import random

import pytest

from helpers import make_robust_feasible, random_fix, random_two_stage
from srbsc import (
    RBSCInstance,
    SRBSCFix,
    TwoStageSRBSC,
    brute_force_rbsc,
    greedy_rbsc,
    harmonic,
    lp_rbsc,
    solve_srbsc_fix_enumeration,
    threshold_rule_srbsc_fix,
)
from srbsc.bounds import (
    greedy_beats_threshold_rule,
    greedy_rbsc_bounded_degree_ratio,
    greedy_rbsc_ratio,
    lp_beats_greedy_srbsc_fix,
    lp_beats_threshold_rule,
    lp_rbsc_ratio,
    lp_threshold_on_sets,
    max_red_degree,
    srbsc_fix_greedy_few_sets_ratio,
    srbsc_fix_greedy_ratio,
    srbsc_fix_lp_ratio,
    srbsc_fix_ratios,
    two_stage_greedy_few_sets_ratio,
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


def _few_sets_instance(rng: random.Random) -> SRBSCFix:
    """Few first-stage sets and many scenarios, with rational probabilities and frequent ties."""
    n, s, e = rng.randint(1, 3), rng.randint(2, 7), rng.randint(2, 5)
    w = [rng.randint(1, 4) for _ in range(s)]
    probs = [x / sum(w) for x in w]
    reds, blues, sets = [], [], [[] for _ in range(n)]
    for _ in range(s):
        b = [x for x in range(e) if rng.random() < rng.choice([0.3, 0.6, 0.9])]
        reds.append([x for x in range(e) if x not in b])
        blues.append(b)
        for j in range(n):
            sets[j].append([x for x in range(e) if rng.random() < 0.5])
    return SRBSCFix(probs, reds, blues, sets, rng.choice([0.05, 0.3, 1.0, 2.5, 8.0, 40.0]))


def test_greedy_ratio_with_few_sets_holds_on_srbsc_fix():
    """Where n^2 H(N) <= n + N, GREEDY-RBSC costs at most n H(N) times the optimum (Proposition B)."""
    rng = random.Random(52)
    applied = 0
    for _ in range(4000):
        fix = _few_sets_instance(rng)
        if fix.n_blue_pairs == 0:
            continue
        n, big_n = fix.n_sets, fix.n_blue_pairs
        closed = srbsc_fix_greedy_few_sets_ratio(n, big_n)
        assert (closed is not None) == (n * n * harmonic(big_n) <= n + big_n)
        rbsc = fix.to_rbsc()
        exact = greedy_rbsc_bounded_degree_ratio(rbsc)
        assert max_red_degree(rbsc) <= max(n, 1)  # a red pair lies in at most n sets, a penalty red in one
        optimum, _ = solve_srbsc_fix_enumeration(fix)
        cost = greedy_rbsc(rbsc).cost
        # 2 n H(N) holds for every instance: outside the few-sets regime the general ratio is below it
        assert cost <= 2 * n * harmonic(big_n) * optimum + 1e-9
        if closed is None:
            assert greedy_rbsc_ratio(rbsc) < 2 * n * harmonic(big_n)
            continue
        applied += 1
        assert exact is not None and exact <= closed + 1e-12
        assert closed <= greedy_rbsc_ratio(rbsc) / 2 + 1e-12  # at most half of the general guarantee
        assert cost <= exact * optimum + 1e-9
    assert applied > 500


def test_greedy_ratio_with_bounded_red_degree_holds_on_two_stage_instances():
    """General 2S-SRBSC: a red lies in at most n + n_max sets; D H(beta) holds when D <= Y (Lemma C)."""
    rng = random.Random(53)
    applied = 0
    for _ in range(1500):
        inst = random_two_stage(rng)
        rbsc = inst.to_rbsc()
        assert max_red_degree(rbsc) <= inst.n_sets + max(inst.n_recourse)
        ratio = greedy_rbsc_bounded_degree_ratio(rbsc)
        if ratio is None or not rbsc.is_feasible() or rbsc.n_sets > 20:
            continue
        applied += 1
        optimum, _ = brute_force_rbsc(rbsc)
        assert greedy_rbsc(rbsc).cost <= ratio * optimum + 1e-9
    assert applied > 50


def test_few_sets_ratio_closed_form():
    assert srbsc_fix_greedy_few_sets_ratio(3, 40) == pytest.approx(3 * harmonic(40))  # 9 H(40) = 38.5 <= 43
    assert srbsc_fix_greedy_few_sets_ratio(4, 40) is None                             # 16 H(40) = 68.5 > 44
    assert srbsc_fix_greedy_few_sets_ratio(1, 1) == pytest.approx(1.0)
    # for a fixed number of sets the condition holds for every large enough N, and the ratio is logarithmic
    assert all(srbsc_fix_greedy_few_sets_ratio(10, big_n) is not None for big_n in (1000, 10**4, 10**5))
    assert srbsc_fix_greedy_few_sets_ratio(10, 10**5) < 2 * math.sqrt(10**5)  # below the smallest possible LP-RBSC ratio


def test_two_stage_few_sets_ratio():
    """General 2S-SRBSC: 2 (n + n_max) H(beta) always, (n + n_max) H(beta) under the condition."""
    rng = random.Random(54)
    conditional = 0
    for _ in range(120):
        s = rng.randint(8, 14)
        w = [rng.randint(1, 3) for _ in range(s)]
        probs = [x / sum(w) for x in w]
        reds, blues, first, recourse = [], [], [[]], []
        for _ in range(s):
            b = ["b"] if rng.random() < 0.8 else []
            r = ["r1", "r2"]
            reds.append(r)
            blues.append(b)
            first[0].append([x for x in r + b if rng.random() < 0.5])
            recourse.append([b + [x for x in r if rng.random() < 0.5]])   # one recourse set covering the blue
        inst = TwoStageSRBSC([], [], [[]], probs, reds, blues, first, recourse, sigma=rng.choice([1.0, 2.0]))
        rbsc = inst.to_rbsc()
        if rbsc.n_blues == 0:
            continue
        n, n_max = inst.n_sets, max(inst.n_recourse)
        assert max_red_degree(rbsc) <= n + n_max
        optimum, _ = brute_force_rbsc(rbsc)
        cost = greedy_rbsc(rbsc).cost
        h = harmonic(rbsc.n_blues)
        assert cost <= 2 * (n + n_max) * h * optimum + 1e-9
        closed = two_stage_greedy_few_sets_ratio(n, n_max, rbsc.n_sets, rbsc.n_blues)
        assert (closed is not None) == ((n + n_max) ** 2 * h <= rbsc.n_sets)
        if closed is not None:
            conditional += 1
            assert closed == pytest.approx((n + n_max) * h)
            assert cost <= closed * optimum + 1e-9
    assert conditional > 5


def test_condition_of_the_bounded_degree_ratio_is_needed():
    """With D just above the degree cap, D H(beta) fails while 2 D H(beta) and the general ratio hold.

    35 blues.  Sets {h_(i div 3), b_i} for i < 33 share eleven reds h of weight 1, three
    sets each; two sets {g} + even blues and {g} + odd blues share the red g (the optimum,
    cost 1); two sets {s, b_33}, {s', b_34} cost 0.999 each.  D = 3 exceeds the cap
    sqrt(37 / H(35)) = 2.987, so the reds h are ignored by the greedy step, which then
    takes the 33 "free" sets and pays for all eleven of them.
    """
    weights = [1.0] * 11 + [1.0, 0.999, 0.999]
    set_reds = [[i // 3] for i in range(33)] + [[11], [11], [12], [13]]
    set_blues = [[i] for i in range(33)] + [list(range(0, 35, 2)), list(range(1, 35, 2)), [33], [34]]
    inst = RBSCInstance(weights, 35, set_reds, set_blues)
    optimum = inst.cost([33, 34])
    assert optimum == pytest.approx(1.0) and inst.is_cover([33, 34])
    d, h = max_red_degree(inst), harmonic(35)
    assert d == 3 and d > math.sqrt(inst.n_sets / h)
    assert greedy_rbsc_bounded_degree_ratio(inst) is None
    cost = greedy_rbsc(inst).cost
    assert cost == pytest.approx(12.998)
    assert cost > d * h * optimum                     # the sharper bound does not hold here
    assert cost <= 2 * d * h * optimum and cost <= greedy_rbsc_ratio(inst) * optimum


def test_bounded_degree_ratio_is_never_below_one():
    """With no red element in any set, D is taken as 1 (Lemma C assumes D >= 1), not 0."""
    inst = RBSCInstance([], 1, [[], []], [[0], [0]])
    assert max_red_degree(inst) == 0
    assert greedy_rbsc_bounded_degree_ratio(inst) == pytest.approx(1.0)
    assert greedy_rbsc(inst).cost == 0.0


def _tight_family(n: int, big_n: int, delta: float = 1e-3, mu: float = 1.0) -> tuple[SRBSCFix, float]:
    """n sets sharing one red in scenario 0; scenario k has one blue, in set k mod n only.

    Penalties mu p_k = (1 - delta) n p_0 / (k + n - 1): at every greedy step the penalty set
    of the last uncovered blue is cheaper per blue than any first-stage set.
    """
    rel = [(1 - delta) * n / (mu * (k + n - 1)) for k in range(1, big_n + 1)]
    p0 = 1.0 / (1.0 + sum(rel))
    probs = [p0] + [p0 * x for x in rel]
    reds = [["r"]] + [[] for _ in range(big_n)]
    blues = [[]] + [["b"] for _ in range(big_n)]
    sets = [[["r"]] + [(["b"] if k % n == j else []) for k in range(1, big_n + 1)] for j in range(n)]
    return SRBSCFix(probs, reds, blues, sets, mu), p0


@pytest.mark.parametrize("n, big_n", [(1, 50), (2, 120), (3, 200)])
def test_few_sets_ratio_is_attained(n, big_n):
    """GREEDY-RBSC pays every penalty: n (1 - delta) (H(N + n - 1) - H(n - 1)) times the optimum.

    LP-RBSC and the threshold rule return the optimum (every first-stage set) on the same instances.
    """
    fix, p0 = _tight_family(n, big_n)
    optimum, opt_sets = solve_srbsc_fix_enumeration(fix)
    assert optimum == pytest.approx(p0) and opt_sets == list(range(n))
    bound = srbsc_fix_greedy_few_sets_ratio(n, big_n)
    assert bound == pytest.approx(n * harmonic(big_n))
    rbsc = fix.to_rbsc()
    greedy = greedy_rbsc(rbsc)
    assert fix.first_stage_of(greedy.selection) == []
    predicted = n * (1 - 1e-3) * (harmonic(big_n + n - 1) - harmonic(n - 1))
    assert greedy.cost / optimum == pytest.approx(predicted)
    assert predicted <= bound and predicted >= 0.7 * bound
    lp = lp_rbsc(rbsc)
    assert fix.cost(fix.first_stage_of(lp.selection)) == pytest.approx(optimum)
    assert threshold_rule_srbsc_fix(fix).cost == pytest.approx(optimum)
