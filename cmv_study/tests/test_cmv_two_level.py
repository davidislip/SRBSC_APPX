"""Tests of the two-level algorithm (Section 5 of the write-up) and of the families of Sections 4.5 and 5.5.

The inequalities of the analysis are replayed on instances with a known optimum: the grid of
guesses, the lemma on partial covers, the density lemma, the averaging over the blocks and the
final bound.  The families are checked against the costs the write-up proves for them.
"""
import math
import random

import numpy as np
import pytest

from helpers import random_fix, random_two_stage  # the chapter's test helpers
from srbsc import (
    TwoStageSRBSC,
    brute_force_two_stage,
    harmonic,
    lp_rbsc,
    milp_rbsc,
    solve_srbsc_fix_enumeration,
    threshold_rule_srbsc_fix,
    threshold_rule_two_stage,
)

from cmv_rbsc import bin_sets, bundle_lp, cmv_rbsc, round_by_conditional_expectations, shared_set_count
from cmv_two_level import (
    C0,
    block_overlap,
    density_budget,
    density_oracle,
    guess_grid,
    positive_shared_count,
    srbsc_fix_blocks,
    two_level,
    two_level_guarantee,
    two_level_ratio,
    two_level_srbsc_fix,
    two_level_two_stage,
    two_stage_blocks,
)
from families import (
    aggregation_exclusion,
    combined_two_stage,
    decoy_srbsc_fix,
    decoy_two_stage,
    hub_two_stage,
    rows_and_columns,
)

CE = 1.0 - 1.0 / math.e


def small_two_stage(rng: random.Random) -> TwoStageSRBSC:
    """A random 2S-SRBSC instance small enough for the brute-force optimum, with unequal probabilities."""
    n = rng.randint(1, 3)
    n_scenarios = rng.randint(1, 4)
    reds0 = [f"r{i}" for i in range(rng.randint(0, 3))]
    blues0 = [f"b{i}" for i in range(rng.randint(0, 2))]
    sets0 = [set(e for e in reds0 + blues0 if rng.random() < 0.5) for _ in range(n)]
    for b in blues0:
        if not any(b in s for s in sets0):
            sets0[rng.randrange(n)].add(b)
    reds, blues, sets, recourse = [], [], [[] for _ in range(n)], []
    for _ in range(n_scenarios):
        r = [f"r{i}" for i in range(rng.randint(1, 5))]
        b = [f"b{i}" for i in range(rng.randint(1, 4))]
        density = rng.choice([0.3, 0.5, 0.7])
        first = [set(e for e in r + b if rng.random() < density * 0.6) for _ in range(n)]
        n_xi = rng.randint(0, 3)
        rec = [set(e for e in r + b if rng.random() < density) for _ in range(n_xi)]
        for e in b:
            if not any(e in s for s in first + rec):
                (first + rec)[rng.randrange(n + n_xi)].add(e)
        reds.append(r), blues.append(b), recourse.append(rec)
        for j in range(n):
            sets[j].append(first[j])
    p = np.array([rng.random() ** rng.choice([1, 3]) + 1e-3 for _ in range(n_scenarios)])
    return TwoStageSRBSC(reds0, blues0, sets0, p / p.sum(), reds, blues, sets, recourse,
                         sigma=rng.choice([1.0, 1.5, 3.0]))


def _take_free_sets(inst, uncovered, residual) -> None:
    while True:
        free = [s for s in range(inst.n_sets) if any(uncovered[b] for b in inst.set_blues[s])
                and sum(residual[i] for i in inst.set_reds[s]) <= 0.0]
        if not free:
            return
        for s in free:
            uncovered[list(inst.set_blues[s])] = False


def replay(inst, blocks, opt, opt_sets, eta, budgets, grid, prefer_first, eps=1.0):
    """Run the two-level algorithm and check every inequality of the proof of Theorem 5.3 along the run.

    Returns the cost.  ``opt_sets`` is an optimal cover; an uncovered blue element is assigned to
    a block of the optimal cover that contains it (to the first block first if ``prefer_first``).
    ``eps`` is the slack of the light sets.
    """
    k = inst.n_blues
    overlap = block_overlap(inst, blocks)
    block_of = {s: g for g, block in enumerate(blocks) for s in block}
    res = two_level(inst, blocks, eta=eta, budgets=budgets, grid=grid, light_eps=eps, keep_candidates=True)
    assert inst.is_cover(res.selection)
    assert res.cost == pytest.approx(inst.cost(res.selection))
    assert sum(step.chosen.cost for step in res.steps) == pytest.approx(res.cost, abs=1e-9)
    assert len(res.steps) <= k

    uncovered = np.ones(k, dtype=bool)
    residual = np.array(inst.weights, dtype=float)
    worst_alpha = 0.0
    for step in res.steps:
        _take_free_sets(inst, uncovered, residual)
        u_all = [b for b in range(k) if uncovered[b]]
        assert len(u_all) == step.uncovered_before
        assigned: dict[int, set[int]] = {}
        for b in u_all:
            owners = sorted((s for s in opt_sets if b in inst.set_blues[s]),
                            key=lambda s: (block_of[s] != 0) if prefer_first else (block_of[s] == 0))
            assigned.setdefault(block_of[owners[0]], set()).add(b)
        ratios = []
        for g, u_g in assigned.items():
            opt_g = [s for s in opt_sets if block_of[s] == g]
            theta_g = inst.cost(opt_g)
            ratios.append(theta_g / len(u_g))
            ref = [s for s in opt_g if any(b in u_g for b in inst.set_blues[s])]
            reds = sorted({i for s in ref for i in inst.set_reds[s]})
            theta_ref = float(residual[reds].sum())
            assert 0 < theta_ref <= theta_g + 1e-12
            u_star = len(u_g)
            window = [c for c in step.candidates.get(g, [])
                      if theta_ref * (1 - 1e-9) <= c.theta <= (1 + eta) * theta_ref * (1 + 1e-9)]
            assert window, "the grid has a guess in [Theta_ref, (1 + eta) Theta_ref]"
            for c in window:
                if not c.step_sets and not c.light_sets:  # a block with a single live set
                    assert len(c.sets) == 1 and c.density <= theta_ref / u_star * (1 + 1e-9)
                    continue
                # Lemma 5.1 with J_ref = ref, in every round of the call that starts with U_ref non-empty:
                # the largest key exceeds |U_ref| / (Theta L), and the family selected satisfies (5.1)
                ref_blues = {b for s in ref for b in inst.set_blues[s] if uncovered[b]}
                assert u_g <= ref_blues
                covered: set[int] = set()
                for s in c.light_sets:
                    covered.update(b for b in inst.set_blues[s] if uncovered[b])
                target = math.ceil(u_star / 2)
                assert len(c.step_sets) == len(c.step_keys) == len(c.step_red_weights) == len(c.step_new_blues)
                for r, (key, sets) in enumerate(zip(c.step_keys, c.step_sets)):
                    u_ref = len(ref_blues - covered)
                    if u_ref:
                        assert key > u_ref / (c.theta * c.n_scales) * (1 - 1e-9)
                        assert c.step_red_weights[r] <= c.a_tilde * c.theta * c.step_new_blues[r] / u_ref * (1 + 1e-9) + 1e-12
                    before = len(covered)
                    for s in sets:
                        covered.update(b for b in inst.set_blues[s] if uncovered[b])
                    assert len(covered) - before == c.step_new_blues[r] >= 1
                assert len(u_g & covered) >= target
                # Lemma 5.2
                alpha = 2.0 * (c.budget + eps + c.a_tilde)
                assert c.density <= alpha * c.theta / u_star * (1 + 1e-9)
                worst_alpha = max(worst_alpha, alpha)
                if c.n_shared >= 1 and c.budget == pytest.approx(density_budget(c.n_shared, c.n_scales)):
                    assert alpha <= 2.0 * (eps + 3.0 * c.budget) * (1 + 1e-9)
                if c.n_shared == 0 and c.budget == 0.0:
                    assert alpha <= 2.0 * (eps + 2.0 * c.n_scales / CE) * (1 + 1e-9)
                    # Remark 5.4(v): without shared sets the rounds take single sets and lambda = 1
                    assert c.density <= 2.0 * (eps + 2.0) * c.theta / u_star * (1 + 1e-9)
        # inequality (5.2): some block is at most f times as expensive per element as the optimum
        assert min(ratios) <= overlap * opt / len(u_all) * (1 + 1e-9)
        # the step is at least as good as every candidate
        assert all(step.chosen.density <= c.density * (1 + 1e-9) for cs in step.candidates.values() for c in cs)
        for s in step.chosen.sets:
            residual[list(inst.set_reds[s])] = 0.0
            uncovered[list(inst.set_blues[s])] = False
    _take_free_sets(inst, uncovered, residual)
    assert not uncovered.any()
    if "theory" in budgets:
        assert res.cost <= two_level_guarantee(inst, blocks, eta, eps) * opt * (1 + 1e-9) + 1e-12
        if worst_alpha > 0:
            assert res.cost <= overlap * (1 + eta) * worst_alpha * harmonic(k) * opt * (1 + 1e-9) + 1e-12
    return res.cost


# --------------------------------------------------------------------------- small pieces
@pytest.mark.parametrize("kind", ["geometric", "weights"])
@pytest.mark.parametrize("eta", [1.0, 0.5, 0.1])
def test_grid_has_a_guess_in_every_window(kind, eta):
    rng = random.Random(3)
    for _ in range(300):
        weights = [10 ** rng.uniform(-3, 3) if rng.random() < 0.5 else rng.choice([0.5, 1.0, 3.0])
                   for _ in range(rng.randint(1, 9))]
        grid = guess_grid(weights, eta, kind)
        assert grid == sorted(grid) and grid[0] >= min(weights) * (1 - 1e-12)
        for _ in range(20):
            sub = rng.sample(weights, rng.randint(1, len(weights)))
            x = rng.uniform(max(sub), sum(sub))  # the weight of a family lies between these two numbers
            assert any(x * (1 - 1e-9) <= g <= (1 + eta) * x * (1 + 1e-9) for g in grid)
    assert guess_grid([0.0, 0.0], eta, kind) == []


def test_shared_sets_are_counted_over_red_elements_of_positive_weight():
    weights = [1.0, 0.0, 2.0, 1.0]
    sets = [(0, 1), (1, 2), (3,), (0,)]
    assert positive_shared_count(weights, sets) == 2  # sets 0 and 3 share element 0; element 1 weighs nothing
    assert positive_shared_count(weights, sets[1:3]) == 0
    assert density_budget(0, 5) == 0.0
    assert density_budget(8, 3) == pytest.approx(C0 * 3 * 2.0)
    assert C0 == pytest.approx((2.0 / CE) ** (2.0 / 3.0))
    # the budget balances A against the bound on A~ of Lemma 3.4 without the factor H(k)
    for m_c, scales in [(1, 1), (8, 3), (1000, 10)]:
        a = density_budget(m_c, scales)
        assert 4.0 * scales / CE * math.sqrt(m_c * scales / a) == pytest.approx(2.0 * a)
        assert 2.0 * scales / CE <= 2.0 * a


def test_block_structures_of_the_stochastic_problems():
    rng = random.Random(11)
    for _ in range(40):
        ts = random_two_stage(rng)
        inst, blocks = ts.to_rbsc(), two_stage_blocks(ts)
        assert sorted(s for block in blocks for s in block) == list(range(inst.n_sets))
        assert block_overlap(inst, blocks) <= 2
        fix = random_fix(rng)
        inst, blocks = fix.to_rbsc(), srbsc_fix_blocks(fix)
        assert sorted(s for block in blocks for s in block) == list(range(inst.n_sets))
        assert block_overlap(inst, blocks) == 1
        assert all(len(block) == 1 for block in blocks[1:])


def test_oracle_returns_a_prefix_of_the_run_with_its_exact_density():
    rng = random.Random(5)
    checked = 0
    while checked < 60:
        ts = small_two_stage(rng)
        inst = ts.to_rbsc()
        if inst.n_blues == 0:
            continue
        uncovered = np.array([rng.random() < 0.8 for _ in range(inst.n_blues)])
        residual = np.array([0.0 if rng.random() < 0.2 else w for w in inst.weights])
        for block in two_stage_blocks(ts):
            live = [s for s in block if any(uncovered[b] for b in inst.set_blues[s])]
            if not live:
                continue
            theta = max(float(residual[list(inst.set_reds[s])].sum()) for s in live) * rng.choice([1.0, 2.0])
            if theta <= 0:
                continue
            for budget in ("theory", 0.0, 0.7):
                cand = density_oracle(inst, block, uncovered, residual, theta, budget)
                assert cand is not None and set(cand.sets) <= set(live)
                reds = {i for s in cand.sets for i in inst.set_reds[s]}
                blues = {b for s in cand.sets for b in inst.set_blues[s] if uncovered[b]}
                assert cand.cost == pytest.approx(float(residual[sorted(reds)].sum()))
                assert cand.n_new_blues == len(blues) >= 1
                assert cand.density == pytest.approx(cand.cost / len(blues))
                # the family is the light sets and an initial part of the rounds, and no other initial part is denser
                groups = [cand.light_sets] + cand.step_sets
                prefixes = [sorted(s for group in groups[: r + 1] for s in group) for r in range(len(groups))]
                assert sorted(cand.sets) in prefixes
                for cost, covered in zip(cand.prefix_costs, cand.prefix_covered):
                    assert covered == 0 or cand.density <= cost / covered * (1 + 1e-9)
                assert cand.prefix_covered[-1] == len({b for s in live for b in inst.set_blues[s] if uncovered[b]
                                                       and float(residual[list(inst.set_reds[s])].sum())
                                                       <= theta * (1 + 1e-12)})
                checked += 1


# --------------------------------------------------------------------------- Theorem 5.3
@pytest.mark.parametrize("eta,budgets,grid,eps", [
    (1.0, ("theory",), "geometric", 1.0),
    (1.0, ("theory",), "weights", 1.0),
    (0.5, ("theory",), "geometric", 1.0),
    (1.0, ("theory", 0.0), "geometric", 1.0),
    (0.25, (0.0, 0.5), "weights", 1.0),
    (1.0, ("theory", 0.0), "geometric", 0.25),
    (0.5, ("theory",), "weights", 0.5),
])
def test_every_step_of_the_proof_on_random_two_stage_instances(eta, budgets, grid, eps):
    rng = random.Random(int(100 * eta) + len(budgets) + int(1000 * (1.0 - eps)))
    done, optimal = 0, 0
    while done < 120:
        ts = small_two_stage(rng) if done % 3 else random_two_stage(rng)
        inst, blocks = ts.to_rbsc(), two_stage_blocks(ts)
        if inst.n_blues == 0:
            continue
        opt, first, second = brute_force_two_stage(ts)
        opt_sets = list(first) + [blocks[xi + 1][i] for xi, chosen in enumerate(second) for i in chosen]
        assert inst.is_cover(opt_sets) and inst.cost(opt_sets) == pytest.approx(opt)
        cost = replay(inst, blocks, opt, opt_sets, eta, budgets, grid, prefer_first=bool(done % 2), eps=eps)
        assert cost >= opt - 1e-9
        optimal += cost <= opt + 1e-9
        done += 1
    assert optimal >= 60  # the algorithm is optimal on most instances of this size


@pytest.mark.parametrize("eta", [1.0, 0.5])
def test_every_step_of_the_proof_on_random_srbsc_fix_instances(eta):
    rng = random.Random(17)
    done = 0
    while done < 150:
        fix = random_fix(rng)
        inst, blocks = fix.to_rbsc(), srbsc_fix_blocks(fix)
        if inst.n_blues == 0:
            continue
        opt, selection = solve_srbsc_fix_enumeration(fix)
        covered = {b for s in selection for b in inst.set_blues[s]}
        opt_sets = list(selection) + [s for s in range(fix.n_sets, inst.n_sets) if not set(inst.set_blues[s]) <= covered]
        assert inst.is_cover(opt_sets) and inst.cost(opt_sets) == pytest.approx(opt)
        replay(inst, blocks, opt, opt_sets, eta, ("theory",), "geometric", prefer_first=bool(done % 2))
        out = two_level_srbsc_fix(fix, eta=eta)
        assert out.cost <= out.cover_cost + 1e-9
        assert out.cost == pytest.approx(fix.cost(out.first_stage))
        assert out.cost >= opt - 1e-9
        done += 1


def test_two_stage_wrapper_and_closed_form():
    rng = random.Random(23)
    for _ in range(40):
        ts = small_two_stage(rng)
        inst, blocks = ts.to_rbsc(), two_stage_blocks(ts)
        if inst.n_blues == 0:
            continue
        cost, first, second, result = two_level_two_stage(ts)
        assert cost == pytest.approx(ts.cost(first, second))
        assert cost <= result.cost + 1e-9
        opt = brute_force_two_stage(ts)[0]
        size = max(len(block) for block in blocks)
        # Corollary 5.5 with M_c <= M, and the instance-wise form of Theorem 5.3
        assert two_level_guarantee(inst, blocks) <= two_level_ratio(size, size, inst.n_blues) * (1 + 1e-12)
        assert cost <= two_level_ratio(size, size, inst.n_blues, eta=1.0) * opt * (1 + 1e-9) + 1e-12
    assert two_level_ratio(100, 100, 10 ** 4) == pytest.approx(
        4 * harmonic(10 ** 4) * (1.0 + 7 * 3 * C0 * 100 ** (1.0 / 3.0)))
    assert two_level_ratio(5, 0, 7, overlap=1) == pytest.approx(2 * harmonic(7) * (1.0 + 3 * 2.0 / CE))


def test_extra_candidates_never_break_the_guarantee_and_single_blocks_need_no_run():
    rng = random.Random(29)
    for _ in range(30):
        ts = small_two_stage(rng)
        inst, blocks = ts.to_rbsc(), two_stage_blocks(ts)
        if inst.n_blues == 0:
            continue
        opt = brute_force_two_stage(ts)[0]
        bound = two_level_guarantee(inst, blocks, eta=1.0) * opt * (1 + 1e-9) + 1e-12
        for options in (dict(single_sets=True), dict(budgets=("theory", 0.0, 0.3)), dict(grid="weights")):
            assert two_level(inst, blocks, **options).cost <= bound
        # every set as a block of its own: the greedy algorithm for weighted set cover with residual weights
        single = two_level(inst, [[s] for s in range(inst.n_sets)])
        assert single.oracle_calls == 0 and inst.is_cover(single.selection)
    with pytest.raises(ValueError):
        two_level(inst, [[0], [0]])


# --------------------------------------------------------------------------- Proposition 5.7 (known block costs)
def _one_pass_with_block_costs(inst, blocks, thetas, budget, eps=1.0):
    """The algorithm of Proposition 5.7; returns the cover's cost and the quantities its proof bounds."""
    q, k = inst.weights, inst.n_blues
    uncovered = np.ones(k, dtype=bool)
    selection: list[int] = []
    bundles = []
    excluded = light = rounds = 0.0
    scales_theta = 0.0
    core, max_scales = 0.0, 1
    for g, block in enumerate(blocks):
        theta = thetas[g]
        kept = [s for s in block if inst.set_blues[s] and inst.set_weights[s] <= theta * (1 + 1e-12)]
        if theta <= 0:
            selection += kept
            for s in kept:
                uncovered[list(inst.set_blues[s])] = False
            continue
        if not kept:
            continue
        bins, light_sets, alive_final, n_scales = bin_sets(inst, kept, theta, budget, eps)
        max_scales = max(max_scales, n_scales)
        scales_theta += n_scales * theta
        block_excluded = sum(b.excluded_weight for b in bins)
        assert block_excluded <= budget * theta * (1 + 1e-9) + 1e-12
        excluded += block_excluded
        light_weight = sum(sum(q[i] for i in inst.set_reds[s] if alive_final[i]) for s in light_sets)
        assert light_weight <= eps * theta * (1 + 1e-9) + 1e-12
        light += light_weight
        selection += list(light_sets)
        for s in light_sets:
            uncovered[list(inst.set_blues[s])] = False
        for b in bins:
            if not b.sets:
                continue
            neighbours: dict[int, list[int]] = {}
            for s in b.sets:
                for i in inst.set_reds[s]:
                    if b.alive[i]:
                        neighbours.setdefault(i, []).append(s)
            d = max(len(v) for v in neighbours.values())
            core = max(core, min(2.0 * d, 2.0 * math.sqrt(2.0 * theta * d / b.r_low)))
            for sets in sorted({tuple(v) for v in neighbours.values()}):
                bundles.append((g, b.r_low, b.alive, sets))
    theta_hat = float(sum(thetas))
    a_tilde = max_scales / CE * core
    while uncovered.any():
        u = int(uncovered.sum())
        best = None
        for g, r_low, alive, sets in bundles:
            index = {s: j for j, s in enumerate(sets)}
            red_columns: dict[tuple, float] = {}
            by_red: dict[int, list[int]] = {}
            for s in sets:
                for i in inst.set_reds[s]:
                    if alive[i]:
                        by_red.setdefault(i, []).append(index[s])
            for i, positions in by_red.items():
                red_columns[tuple(positions)] = red_columns.get(tuple(positions), 0.0) + float(q[i])
            by_blue: dict[int, list[int]] = {}
            for s in sets:
                for b in inst.set_blues[s]:
                    if uncovered[b]:
                        by_blue.setdefault(b, []).append(index[s])
            blue_columns: dict[tuple, int] = {}
            for positions in by_blue.values():
                blue_columns[tuple(positions)] = blue_columns.get(tuple(positions), 0) + 1
            if not blue_columns:
                continue
            value, x, _ = bundle_lp(thetas[g], len(sets), sorted(red_columns.items()), sorted(blue_columns.items()))
            if best is None or value / r_low > best[0]:
                best = (value / r_low, sets, x, sorted(red_columns.items()), sorted(blue_columns.items()))
        assert best is not None
        key, sets, x, red_columns, blue_columns = best
        assert key > u / scales_theta * (1 - 1e-9)  # the largest key exceeds |U| / (L theta-hat)
        chosen, red_weight, n_blue, _, _ = round_by_conditional_expectations(x, red_columns, blue_columns)
        assert n_blue >= 1
        assert red_weight <= a_tilde * theta_hat * n_blue / u * (1 + 1e-9) + 1e-12
        rounds += red_weight
        for j in chosen:
            selection.append(sets[j])
            uncovered[list(inst.set_blues[sets[j]])] = False
    cost = inst.cost(sorted(set(selection)))
    assert cost <= excluded + light + rounds + 1e-9
    return cost, theta_hat * (budget + eps + a_tilde * harmonic(k)), max_scales


@pytest.mark.parametrize("eta", [1.0, 0.25])
def test_one_pass_with_known_block_costs(eta):
    rng = random.Random(41)
    done = 0
    while done < 150:
        ts = small_two_stage(rng)
        inst, blocks = ts.to_rbsc(), two_stage_blocks(ts)
        if inst.n_blues == 0:
            continue
        opt, first, second = brute_force_two_stage(ts)
        opt_sets = list(first) + [blocks[xi + 1][i] for xi, chosen in enumerate(second) for i in chosen]
        block_of = {s: g for g, block in enumerate(blocks) for s in block}
        costs = [inst.cost([s for s in opt_sets if block_of[s] == g]) for g in range(len(blocks))]
        assert sum(costs) <= 2 * opt + 1e-9
        thetas = [c * (1 + eta * rng.random()) for c in costs]
        k = inst.n_blues
        shared = max(positive_shared_count(inst.weights, [inst.set_reds[s] for s in block]) for block in blocks)
        size = max(len(block) for block in blocks)
        scales = max(1, math.ceil(math.log2(size)))
        a_star = C0 * scales * shared ** (1.0 / 3.0) * harmonic(k) ** (2.0 / 3.0) if shared else 0.0
        for budget in (0.0, 0.3, 1.0, a_star):
            cost, bound, max_scales = _one_pass_with_block_costs(inst, blocks, thetas, budget)
            assert max_scales <= scales
            assert cost <= bound * (1 + 1e-9) + 1e-12
            if budget == a_star and shared >= 1:
                closed = 2 * (1 + eta) * (1.0 + a_star + max(2 * a_star, 2 * scales * harmonic(k) / CE))
                assert cost <= closed * opt * (1 + 1e-9) + 1e-12
        done += 1


# --------------------------------------------------------------------------- the families of Section 5.5
@pytest.mark.parametrize("K,s", [(25, 2), (25, 6), (40, 3)])
def test_decoy_family(K, s):
    ts, optimum, P, lower = decoy_two_stage(K, s)
    inst, blocks = ts.to_rbsc(), two_stage_blocks(ts)
    assert optimum == pytest.approx(s + 1.5) and lower == pytest.approx((P + 1) * s - 0.5)
    assert milp_rbsc(inst)[0] == pytest.approx(optimum)
    assert ts.n_sets == 1 and max(len(r) for r in ts.recourse) == 4
    assert inst.n_sets == 1 + 2 * K + 2 * P and inst.n_blues == 2 * K + 1 and shared_set_count(inst) == 2 * K
    assert P <= C0 * (2 * K) ** (1.0 / 3.0) * harmonic(2 * K + 1) ** (2.0 / 3.0) < P + 1
    decoys = {1 + 4 * xi + i for xi in range(P) for i in (0, 1)}
    # the budget of Theorem 3.5 and the budget that excludes every shared red element: every run keeps the decoys
    for budgets in (("theory",), ("shared",)):
        res = cmv_rbsc(inst, eta=1.0, budgets=budgets)
        assert res.runs and all(decoys <= set(run.selection) and run.cost >= lower - 1e-9 for run in res.runs)
        assert res.cost >= lower - 1e-9
    assert cmv_rbsc(inst, eta=1.0, budgets=(0.0,)).cost == pytest.approx(optimum)
    assert two_level(inst, blocks).cost == pytest.approx(optimum)
    assert two_level(inst, blocks, grid="weights").cost == pytest.approx(optimum)
    # Proposition 5.9 asks for a budget of at least P s per bin: just below it the decoys are not excluded
    scales = max(1, math.ceil(math.log2(inst.n_sets)))
    below = cmv_rbsc(inst, budgets=(0.99 * P * s * scales / s,), thetas=[float(s)])
    assert below.cost < lower


@pytest.mark.parametrize("d,s,gamma", [(2, 2, 1), (4, 4, 4), (8, 3, 2)])
def test_hub_family(d, s, gamma):
    weight = 1 + (d + 1) * (s - 1)
    K = 2 * weight
    ts, optimum, lower = hub_two_stage(K, d, s, gamma)
    inst, blocks = ts.to_rbsc(), two_stage_blocks(ts)
    assert optimum == pytest.approx(1 + 2 * s * K / weight) and lower == pytest.approx(1 + K)
    assert milp_rbsc(inst)[0] == pytest.approx(optimum)
    for eta in (1.0, 0.25):
        res = cmv_rbsc(inst, eta=eta, budgets=(0.0,))
        hubs = {1 + (d + 2) * xi + i for xi in range(K) for i in range(d + 1)}
        assert res.runs and all(hubs <= set(run.selection) and run.cost >= lower - 1e-9 for run in res.runs)
    cost, first, second, _ = two_level_two_stage(ts, budgets=("theory", 0.0))
    assert cost == pytest.approx(optimum) and first == [0]
    assert all(sorted(chosen) == [0, d + 1] for chosen in second)
    alone = two_level(inst, blocks).cost
    if d >= 4:
        assert alone == pytest.approx(optimum)
    else:
        # a scenario this small is excluded as a whole by the budget of Algorithm 2: all its sets are returned
        assert alone == pytest.approx(1 + K * (weight + s) / weight)
        assert optimum < alone <= two_level_guarantee(inst, blocks, eta=1.0) * optimum


def test_combined_family_defeats_both_budgets_but_not_the_two_level_algorithm():
    ts, optimum, lower_hub, lower_decoy, P = combined_two_stage(12, 8, 4, 8, 12)
    inst, blocks = ts.to_rbsc(), two_stage_blocks(ts)
    assert milp_rbsc(inst)[0] == pytest.approx(optimum)
    assert cmv_rbsc(inst, eta=1.0, budgets=(0.0,)).cost >= lower_hub - 1e-9
    assert cmv_rbsc(inst, eta=1.0, budgets=("theory",)).cost >= lower_decoy - 1e-9
    assert min(lower_hub, lower_decoy) > 2 * optimum
    assert two_level(inst, blocks).cost == pytest.approx(optimum)
    assert threshold_rule_two_stage(ts)[0] >= optimum - 1e-9


# --------------------------------------------------------------------------- the families of Section 4.5
def test_decoy_family_for_srbsc_fix():
    fix, P, lower = decoy_srbsc_fix(20, 3)
    inst = fix.to_rbsc()
    n = fix.n_sets
    assert n == 1 + 2 * P + 40
    assert P == math.floor(C0 * (n - 1) ** (1.0 / 3.0) * harmonic(inst.n_blues) ** (2.0 / 3.0) - 0.01)
    optimum = milp_rbsc(inst)[0]
    decoys = set(range(1, 2 * P + 1))
    for eta, prune in ((1.0, True), (0.25, True), (1.0, False)):  # the pruning of a round is not part of Algorithm 1
        res = cmv_rbsc(inst, eta=eta, budgets=("theory",), prune_steps=prune)
        assert res.runs and all(decoys <= set(run.selection) and run.cost >= lower - 1e-9 for run in res.runs)
        assert res.cost / optimum > 0.9 * (P + 1)
    assert cmv_rbsc(inst, eta=1.0, budgets=(0.0,)).cost <= 1.02 * optimum
    assert two_level_srbsc_fix(fix).cover_cost <= 1.02 * optimum
    assert threshold_rule_srbsc_fix(fix).cost <= 1.02 * optimum


@pytest.mark.parametrize("p", [3, 4, 6])
def test_rows_and_columns_cost_every_budget_the_classical_logarithm(p):
    fix = rows_and_columns(p)
    inst = fix.to_rbsc()
    assert fix.n_sets == p + 2 and inst.n_blues == 2 ** (p + 2) - 4
    assert shared_set_count(inst) == 0
    assert solve_srbsc_fix_enumeration(fix)[0] == pytest.approx(2.0) if p <= 4 else True
    assert milp_rbsc(inst)[0] == pytest.approx(2.0)
    for eta, budgets, prune in ((1.0, ("theory", 0.0), True), (0.25, (0.0, 0.25, 1.0, "theory"), True),
                                (0.5, (3.0, 30.0), True), (1.0, ("theory", 0.0), False), (0.5, (0.3, 3.0), False)):
        res = cmv_rbsc(inst, eta=eta, budgets=budgets, prune_steps=prune)
        assert res.cost == pytest.approx(float(p))
        assert all(run.cost >= p - 1e-9 for run in res.runs)
    assert two_level_srbsc_fix(fix).cost == pytest.approx(float(p))
    assert threshold_rule_srbsc_fix(fix).cost == pytest.approx(float(p + 2))
    assert fix.cost(fix.first_stage_of(lp_rbsc(inst).selection)) == pytest.approx(2.0)


@pytest.mark.parametrize("n1", [4, 6])
def test_aggregation_and_exclusion_gadgets_cost_every_guess_and_budget(n1):
    fix, info = aggregation_exclusion(n1)
    inst = fix.to_rbsc()
    assert milp_rbsc(inst)[0] == pytest.approx(info["optimum"])
    assert info["lower"] == info["optimum"] + min(info["extra1"], info["extra2"])
    for eta, budgets, prune in ((1.0, ("theory", 0.0), True), (0.25, (0.0, 0.25, 1.0, "theory"), True),
                                (0.5, (0.05, 0.5, 2.0, 5.0, 20.0, 100.0), True),
                                (1.0, ("theory", 0.0, 0.5, 5.0), False)):
        res = cmv_rbsc(inst, eta=eta, budgets=budgets, prune_steps=prune)
        # Proposition 4.6 is about the decision that a cover encodes, which costs at most as much as the cover
        assert res.runs and all(
            fix.cost(fix.first_stage_of(run.selection)) >= info["lower"] - 1e-9 for run in res.runs
        )
    assert cmv_rbsc(inst, eta=1.0).cost == pytest.approx(info["lower"])
    # the proposition does not cover the option that lets a round take a single set: with it the run is optimal
    single = cmv_rbsc(inst, eta=1.0, budgets=(0.0,), greedy_candidates=True)
    assert fix.cost(fix.first_stage_of(single.selection)) == pytest.approx(info["optimum"])
    # the two-level algorithm with its own budget alone takes every set in one step ...
    alone = two_level_srbsc_fix(fix)
    assert alone.cover_cost == pytest.approx(info["optimum"] + info["extra1"] + info["extra2"])
    assert len(alone.result.steps) == 1
    # ... and is optimal once the budget 0 is offered as well: the pin is then offered by itself
    if n1 == 4:
        both = two_level_srbsc_fix(fix, budgets=("theory", 0.0))
        assert both.cost == pytest.approx(info["optimum"])
        assert both.result.steps[0].chosen.sets == [fix.n_sets - 1]
