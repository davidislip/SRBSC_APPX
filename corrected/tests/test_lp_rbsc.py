"""LP-RBSC: validity of the LP, feasibility of the output and the 2 sqrt(I) guarantee."""
import math
import random

import numpy as np
import pytest
from scipy.optimize import linprog

from helpers import random_fix, random_rbsc
from srbsc import RBSCInstance, brute_force_rbsc, lp_rbsc, round_lp_solution, solve_strengthened_lp


def test_guarantee_on_random_instances():
    rng = random.Random(20)
    worst = 0.0
    for _ in range(300):
        inst = random_rbsc(rng)
        optimum, _ = brute_force_rbsc(inst)
        res = lp_rbsc(inst, keep_fractional=True)
        assert inst.is_cover(res.selection)
        assert res.cost == pytest.approx(inst.cost(res.selection))
        assert res.n_single_blue_sets == inst.incidences
        assert res.lp_value <= optimum + 1e-7  # the LP is a relaxation
        assert res.cost <= res.guarantee * res.lp_value + 1e-7  # 2 sqrt(N) LP*
        assert res.cost <= 2 * math.sqrt(inst.max_blues_per_set * inst.n_sets) * optimum + 1e-7
        # every blue of degree at most sqrt(N) is covered by the rounding alone
        threshold = 1 / math.sqrt(inst.incidences)
        paid = res.y >= threshold - 1e-9
        rounded = [s for s in range(inst.n_sets) if inst.set_blues[s] and all(paid[r] for r in inst.set_reds[s])]
        still_uncovered = inst.uncovered(rounded)
        degrees = inst.blue_degrees()
        assert all(degrees[b] > math.sqrt(inst.incidences) for b in still_uncovered)
        if optimum > 1e-12:
            worst = max(worst, res.cost / optimum)
    assert worst < 5  # far below the worst-case factor on such small instances


def test_guarantee_on_reduced_srbsc_fix_instances():
    rng = random.Random(21)
    for _ in range(150):
        fix = random_fix(rng)
        if fix.n_blue_pairs == 0:
            continue
        inst = fix.to_rbsc()
        optimum, _ = brute_force_rbsc(inst) if inst.n_sets <= 20 else (None, None)
        res = lp_rbsc(inst)
        assert inst.is_cover(res.selection)
        assert res.cost <= res.guarantee * res.lp_value + 1e-7
        if optimum is not None:
            assert res.lp_value <= optimum + 1e-7
        # mapping the cover back to first-stage sets never costs more than the cover
        assert fix.cost(fix.first_stage_of(res.selection)) <= res.cost + 1e-9


def _lp_with_explicit_rows(inst):
    """The same LP with the rows y_r >= x_T written out, to confirm they are implied."""
    singles = [(s, b) for s in range(inst.n_sets) for b in inst.set_blues[s]]
    n_x, n_r = len(singles), inst.n_reds
    A, lo = [], []
    pairs = {}
    for t, (s, b) in enumerate(singles):
        for r in inst.set_reds[s]:
            pairs.setdefault((r, b), []).append(t)
            row = np.zeros(n_x + n_r); row[n_x + r] = 1; row[t] = -1
            A.append(row); lo.append(0.0)
    for (r, b), members in pairs.items():
        row = np.zeros(n_x + n_r); row[n_x + r] = 1; row[members] = -1
        A.append(row); lo.append(0.0)
    for b in range(inst.n_blues):
        row = np.zeros(n_x + n_r)
        row[[t for t, (s, bb) in enumerate(singles) if bb == b]] = 1
        A.append(row); lo.append(1.0)
    bound = max(min(inst.set_weights[s] for s in range(inst.n_sets) if b in inst.set_blues[s]) for b in range(inst.n_blues))
    row = np.zeros(n_x + n_r); row[n_x:] = inst.weights
    A.append(row); lo.append(bound)
    c = np.concatenate([np.zeros(n_x), inst.weights])
    res = linprog(c, A_ub=-np.array(A), b_ub=-np.array(lo), bounds=(0, None), method="highs")
    assert res.status == 0
    return res.fun


def test_rows_y_ge_x_are_implied():
    rng = random.Random(22)
    for _ in range(60):
        inst = random_rbsc(rng, max_sets=6, max_reds=6, max_blues=4)
        value, _, _ = solve_strengthened_lp(inst)
        assert value == pytest.approx(_lp_with_explicit_rows(inst), abs=1e-7)


def test_lp_value_dominates_cheapest_set_bound():
    # sum_r q_r y_r >= max_b min_{T ni b} r(T) holds for the LP optimum.  The row is implied by the
    # pair rows and the covering rows, so this checks the LP, not the presence of the row.
    rng = random.Random(23)
    for _ in range(200):
        inst = random_rbsc(rng, max_sets=6, max_reds=6, max_blues=4)
        value, _, _ = solve_strengthened_lp(inst)
        bound = max(min(inst.set_weights[s] for s in range(inst.n_sets) if b in inst.set_blues[s])
                    for b in range(inst.n_blues))
        assert value >= bound - 1e-7


def test_pair_rows_strengthen_the_relaxation():
    # Single-blue instance with unit weights: the plain relaxation (y_r >= x_T) has value 8/3,
    # the strengthened LP with y_r >= sum_{T ni r, b} x_T has value 3.
    inst = RBSCInstance([1.0] * 4, 2, [[0, 1, 2, 3], [0, 1, 3], [0, 1], [1, 2]], [[0], [0], [0], [1]])
    value, _, _ = solve_strengthened_lp(inst)
    assert value == pytest.approx(3.0)
    n_sets, n_reds = inst.n_sets, inst.n_reds
    rows = []
    for s in range(n_sets):
        for r in inst.set_reds[s]:
            row = np.zeros(n_sets + n_reds)
            row[n_sets + r], row[s] = 1.0, -1.0
            rows.append((row, 0.0))
    for b in range(inst.n_blues):
        row = np.zeros(n_sets + n_reds)
        row[[s for s in range(n_sets) if b in inst.set_blues[s]]] = 1.0
        rows.append((row, 1.0))
    A = np.array([r for r, _ in rows])
    lb = np.array([v for _, v in rows])
    c = np.concatenate([np.zeros(n_sets), inst.weights])
    plain = linprog(c, A_ub=-A, b_ub=-lb, bounds=[(0, 1)] * n_sets + [(0, None)] * n_reds, method="highs")
    assert plain.fun == pytest.approx(8 / 3)


def test_repair_step_covers_an_uncovered_high_degree_blue_with_its_cheapest_set():
    # blue 0 lies in three sets (reds 0, 1, 2 with weights 3, 1, 2); blue 1 lies in one set (red 3).
    inst = RBSCInstance([3.0, 1.0, 2.0, 1.0], 2, [[0], [1], [2], [3]], [[0], [0], [0], [1]])
    assert inst.incidences == 4  # sqrt(N) = 2, blue 0 has degree 3 > 2
    y = np.array([1 / 3, 1 / 3, 1 / 3, 1.0])  # a feasible fractional point with no red of blue 0 above 1/2
    selection, repaired = round_lp_solution(inst, y)
    assert repaired == 1
    assert inst.is_cover(selection)
    assert selection == [1, 3]  # the cheapest set around blue 0 (weight 1) is added


def test_no_set_is_added_when_rounding_already_covers_everything():
    inst = RBSCInstance([3.0, 1.0, 2.0, 1.0], 2, [[0], [1], [2], [3]], [[0], [0], [0], [1]])
    selection, repaired = round_lp_solution(inst, np.array([0.0, 1.0, 0.0, 1.0]))
    assert repaired == 0 and selection == [1, 3]


def test_rounding_tolerance_accepts_values_at_the_threshold():
    # N = 9 -> threshold 1/3; 1/3 computed in floating point must count as paid
    inst = RBSCInstance([1.0] * 3, 3, [[0], [1], [2]], [[0, 1, 2], [0, 1, 2], [0, 1, 2]])
    y = np.array([1.0 / 3.0 - 1e-12, 0.0, 0.0])
    selection, repaired = round_lp_solution(inst, y)
    assert selection == [0] and repaired == 0


def test_empty_and_infeasible_instances():
    assert lp_rbsc(RBSCInstance([1.0], 0, [[0]], [[]])).selection == []
    with pytest.raises(ValueError):
        lp_rbsc(RBSCInstance([1.0], 2, [[0]], [[0]]))
    with pytest.raises(ValueError):  # no set contains any blue element
        lp_rbsc(RBSCInstance([1.0], 2, [[0]], [[]]))
