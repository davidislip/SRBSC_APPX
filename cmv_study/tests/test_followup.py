"""Tests of the generators and helpers of the follow-up studies S1 to S9 (Section 8 of the write-up)."""
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from srbsc import greedy_rbsc, lp_rbsc, solve_srbsc_fix_enumeration, threshold_rule_srbsc_fix

from cmv_rbsc import cmv_rbsc
from families import planted_min_union, planted_srbsc_fix, random_two_stage_family, sparse_srbsc_fix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import followup_common as common  # noqa: E402
import inspect_planted_cover as planted_cover  # noqa: E402
import inspect_theory_budget as inspection  # noqa: E402
import run_s7_in_situ as in_situ  # noqa: E402


# --------------------------------------------------------------------------- generators
def test_sparse_family_has_the_sizes_and_the_penalty_of_its_description():
    n, scenarios = 40, 6
    fix = sparse_srbsc_fix(random.Random(3), n, scenarios)
    assert fix.n_sets == n and fix.n_scenarios == scenarios
    assert fix.probs == pytest.approx([1 / scenarios] * scenarios)
    for xi in range(scenarios):
        assert len(fix.reds[xi]) + len(fix.blues[xi]) == n // 2  # half as many elements as sets
    for j in range(n):  # a base set has at most six elements and its realisations are subsets of it
        assert len(frozenset().union(*fix.sets[j])) <= 6
    counts = [len(fix.sets[j][xi] & set(fix.reds[xi])) for j in range(n) for xi in range(scenarios)]
    assert fix.mu == pytest.approx(2.0 * sum(counts) / len(counts))
    # the generator is a function of the seed, and the multiplier changes the penalty only
    other = sparse_srbsc_fix(random.Random(3), n, scenarios, penalty_multiplier=1.0)
    assert other.sets == fix.sets and other.blues == fix.blues
    assert other.mu == pytest.approx(fix.mu / 2)


def test_sparse_family_keeps_the_number_of_sets_of_an_element():
    """An element lies in about eight base sets whatever the number of sets."""
    for n in (80, 320):
        fix = sparse_srbsc_fix(random.Random(1), n, 2, p_drop=0.0)
        degree = sum(len(fix.sets[j][0]) for j in range(n)) / (n // 2)
        assert 7.0 <= degree <= 9.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_unweighted_planted_version_is_the_instance_of_planted_min_union(seed):
    args = (40, 0.08, 10, 40)
    rbsc, clique = planted_min_union(random.Random(seed), *args)
    fix, planted, cost = planted_srbsc_fix(random.Random(seed), *args)
    assert planted == clique and cost == 10.0
    assert math.isinf(fix.mu) and fix.n_scenarios == 1
    reduced = fix.to_rbsc()
    assert reduced.n_sets == rbsc.n_sets and reduced.n_blues == rbsc.n_blues
    assert reduced.set_reds == rbsc.set_reds and reduced.set_blues == rbsc.set_blues
    assert np.array_equal(reduced.weights, rbsc.weights)


@pytest.mark.parametrize("penalty_factor", [None, 2.0])
def test_stochastic_planted_version(penalty_factor):
    scenarios, n_blues = 8, 40
    fix, planted, cost = planted_srbsc_fix(random.Random(5), 40, 0.08, 10, n_blues, n_scenarios=scenarios, keep=0.6,
                                           skew=3.0, penalty_factor=penalty_factor)
    assert fix.n_scenarios == scenarios and fix.probs.sum() == pytest.approx(1.0)
    assert len(set(np.round(fix.probs, 12))) > 1  # the probabilities are not equal
    assert sum(len(b) for b in fix.blues) == n_blues  # every blue element has one home scenario
    assert fix.is_robust_feasible(planted)  # the clique edges cover every blue element
    assert fix.cost(planted) == pytest.approx(cost)
    assert 9.0 <= cost <= 10.0 + 1e-12  # a clique vertex is an endpoint of nine clique edges: it is almost always covered
    for xi in range(scenarios):  # a set has at most two red elements in a scenario
        assert max(len(fix.sets[j][xi] & set(fix.reds[xi])) for j in range(fix.n_sets)) <= 2
    if penalty_factor is None:
        assert math.isinf(fix.mu) and fix.to_rbsc().n_sets == fix.n_sets
    else:
        assert fix.do_nothing_cost() == pytest.approx(penalty_factor * cost)  # paying every penalty
        assert fix.to_rbsc().n_sets == fix.n_sets + n_blues


@pytest.mark.parametrize("n,n_xi,sigma", [(4, 2, 1.0), (4, 5, 2.0), (12, 10, 4.0)])
def test_two_stage_family(n, n_xi, sigma):
    scenarios = 5
    inst = random_two_stage_family(random.Random(11), n, n_xi, scenarios, sigma, red_share=0.6)
    assert inst.n_sets == n and inst.n_scenarios == scenarios and inst.sigma == sigma
    assert inst.n_recourse == (n_xi,) * scenarios
    assert inst.probs.sum() == pytest.approx(1.0)
    for xi in range(scenarios):
        assert len(inst.reds[xi]) == max(8, round(1.2 * n_xi)) and len(inst.blues[xi]) == max(6, n_xi)
    rbsc = inst.to_rbsc()
    assert rbsc.is_feasible()  # every blue element lies in a set
    assert rbsc.n_sets == n + scenarios * n_xi
    # the same draws for another sigma: the instance differs in sigma only
    again = random_two_stage_family(random.Random(11), n, n_xi, scenarios, 2 * sigma, red_share=0.6)
    assert again.sets == inst.sets and again.recourse == inst.recourse and np.array_equal(again.probs, inst.probs)


# --------------------------------------------------------------------------- helpers of the experiments
def test_chapter_instance_reproduces_the_record_of_the_chapter():
    tasks = common.chapter_tasks(["thesis", "algorithm7"], reps=2, sets=[5], scenarios=[5])
    assert len(tasks) == 4
    for task in tasks:
        fix = common.recorded_instance(task)  # checks the number of sets and of blue pairs
        opt, _ = solve_srbsc_fix_enumeration(fix)
        assert opt == pytest.approx(task["opt"], abs=1e-9)
        assert threshold_rule_srbsc_fix(fix).cost == pytest.approx(task["threshold_cost"], abs=1e-9)


def test_robust_version_and_skewed_probabilities():
    fix = common.chapter_instance("thesis", 5, 5, 0)
    robust = common.robust_version(fix, random.Random(0))
    assert math.isinf(robust.mu)
    assert robust.is_robust_feasible(range(robust.n_sets))  # every blue pair lies in a first-stage set
    for j in range(fix.n_sets):  # elements are added, none is removed, and only blue ones
        for xi in range(fix.n_scenarios):
            assert fix.sets[j][xi] <= robust.sets[j][xi]
            assert robust.sets[j][xi] - fix.sets[j][xi] <= set(fix.blues[xi])
    assert common.skewed_probabilities(fix, random.Random(0), 0) is fix
    skewed = common.skewed_probabilities(fix, random.Random(0), 3.0)
    assert skewed.probs.sum() == pytest.approx(1.0) and skewed.mu == fix.mu and skewed.sets == fix.sets
    assert not np.allclose(skewed.probs, fix.probs)


def test_fix_methods_follows_the_protocol_of_the_pilot():
    fix = common.chapter_instance("algorithm7", 10, 10, 1)
    opt, _ = solve_srbsc_fix_enumeration(fix)
    results = common.fix_methods(fix, details=True)
    rbsc = fix.to_rbsc()
    assert results["_instance"] == dict(rbsc_sets=rbsc.n_sets, rbsc_reds=rbsc.n_reds, rbsc_blues=rbsc.n_blues)
    charge = lambda cover: fix.cost(fix.first_stage_of(cover))  # noqa: E731
    assert results["greedy"]["cost"] == pytest.approx(charge(greedy_rbsc(rbsc).selection))
    assert results["lp"]["cost"] == pytest.approx(charge(lp_rbsc(rbsc).selection))
    assert results["lp"]["lp_value"] <= opt + 1e-9
    assert results["threshold"]["cost"] == pytest.approx(threshold_rule_srbsc_fix(fix).cost)
    for name, options in common.CMV_CONFIGS.items():
        rec, res = results[name], cmv_rbsc(rbsc, **options)
        assert rec["cost"] == pytest.approx(charge(res.selection))
        assert rec["fs_cost"] == pytest.approx(min(charge(run.selection) for run in res.runs))
        assert opt - 1e-9 <= rec["fs_cost"] <= rec["cost"] + 1e-12
        assert rec["covers"] == len(res.runs) and rec["lps"] == res.lps_solved
    grid = results["cmvgrid"]
    per_budget = [grid[f"{label}_fs_cost"] for label in ("b0", "b025", "b1", "bth") if f"{label}_fs_cost" in grid]
    assert min(per_budget) == pytest.approx(grid["fs_cost"])  # the grid is the union of its budgets
    rows = common.long_rows(dict(rep=1), results)
    assert [r["algorithm"] for r in rows] == ["greedy", "lp", "threshold", "cmv_th", "cmv0", "cmvgrid"]
    assert all(r["rep"] == 1 and r["rbsc_sets"] == rbsc.n_sets for r in rows)


def _square(task):  # a worker of run_tasks (module level, so that the pool can call it)
    return [dict(key=task["key"], value=task["x"] ** 2)]


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")  # the pool forks
def test_run_tasks_continues_an_interrupted_run(tmp_path, capsys):
    out = tmp_path / "squares.csv"
    tasks = [dict(key=f"t{x}", x=x) for x in (3, 1, 2)]
    part = out.with_name(out.name + ".part.jsonl")
    # the first task is on file, and so is a line that an interruption cut off
    part.write_text('{"key": "t3", "rows": [{"key": "t3", "value": -1}]}\n{"key": "t1", "rows": [{"ke')
    frame = common.run_tasks(tasks, _square, out, workers=1)
    assert "3 tasks, 1 already done" in capsys.readouterr().out
    assert list(frame["key"]) == ["t3", "t1", "t2"]  # the order of the tasks
    assert list(frame["value"]) == [-1, 1, 4]  # the task on file is not run again
    assert not part.exists()
    assert list(pd.read_csv(out)["value"]) == [-1, 1, 4]


@pytest.mark.parametrize("budget", [0.0, 0.25, 1.0, "theory"])
def test_factors_of_the_analysis_multiply_to_the_slack_of_the_progress_bound(budget):
    """S7: ``describe`` asserts that every factor is at least one and that their product is A~ / (progress ratio)."""
    for family, n in (("thesis", 10), ("algorithm7", 15)):
        fix = common.chapter_instance(family, n, 5, 0)
        opt, _ = solve_srbsc_fix_enumeration(fix)
        rec = in_situ.describe(fix.to_rbsc(), opt, budget)
        assert rec["max_ratio"] <= rec["a_tilde"] * (1 + 1e-9)  # Lemma 3.4
        assert rec["harmonic_used"] <= rec["harmonic"] * (1 + 1e-9)
        assert opt - 1e-9 <= rec["cost"] <= rec["certified"] + 1e-9 <= rec["bound"] + 2e-9  # Theorem 3.5
        if rec["rounds_with_factors"]:
            product = math.prod(rec[f] for f in ("f_derand", "f_cover", "f_red", "f_lp", "f_degree"))
            assert product >= 1.0  # geometric means of factors that are at least one


def test_inspection_of_the_budget_of_the_theorem():
    """The record of ``inspect_theory_budget`` on a penalty instance and on its robust version."""
    fix = common.chapter_instance("thesis", 10, 10, 0)
    rec = inspection.inspect(fix)
    assert rec["runs"] == rec["positive"] + rec["zero"] and rec["lps"] == 0
    assert rec["positive_all_kept"] <= rec["positive_no_round"] <= rec["positive"]
    assert rec["zero_single"] <= rec["zero"]
    assert 0 <= rec["first_sets"] <= fix.n_sets and rec["cover_sets"] <= fix.n_sets + fix.n_blue_pairs
    opt, _ = solve_srbsc_fix_enumeration(fix)
    assert rec["cost"] >= opt - 1e-9 and rec["do_nothing"] >= opt - 1e-9
    # a run with a positive budget that makes no round and returns the sets it keeps, on this instance
    assert rec["positive_all_kept"] >= 1
    assert rec["budget_max"] > 0 and 0 <= rec["budget_used"] <= 1 + 1e-9  # the excluded weight is within the budget
    robust = common.robust_version(fix, random.Random(1))
    rec = inspection.inspect(robust)
    assert math.isnan(rec["do_nothing"]) and rec["cover_sets"] == rec["first_sets"]
    assert rec["cost"] <= rec["threshold_cost"] + 1e-9 or not rec["same_as_threshold"]
    if rec["same_as_threshold"]:
        assert abs(rec["cost"] - rec["threshold_cost"]) <= 1e-9


def test_inspection_of_the_covers_of_a_planted_instance():
    """``inspect_planted_cover`` on the smaller of its instances gives the rows on record, and they are consistent."""
    version, vertices, seed = "penalties", 200, 0
    assert (version, vertices, seed) in planted_cover.CASES
    rows = pd.DataFrame(planted_cover.inspect(version, vertices, seed))
    record = pd.read_csv(Path(__file__).resolve().parents[1] / "results" / "planted_cover_inspection.csv")
    record = record[(record["version"] == version) & (record["vertices"] == vertices) & (record["seed"] == seed)]
    assert len(rows) == len(record) == 1 + len(planted_cover.RUNS)  # GREEDY-RBSC and every run of Algorithm 1
    for column in record.columns:
        if column in ("first_rounds", "first_rounds_in_clique"):
            assert list(rows[column]) == list(record[column].fillna(""))
        elif not pd.api.types.is_numeric_dtype(record[column]):
            assert list(rows[column]) == list(record[column])
        else:
            assert np.allclose(rows[column].astype(float), record[column].astype(float), equal_nan=True)
    # every vertex of the clique is above the degree cap of GREEDY-RBSC, and on this instance one other vertex
    assert (rows["degree_cap"] < rows["clique_degree_min"]).all() and (rows["other_above_cap"] == 1).all()
    assert (rows["other_degree_max"] > rows["degree_cap"]).all()
    greedy = rows[rows["method"] == "greedy"].iloc[0]
    assert greedy["clique_edges"] == greedy["edges"] and greedy["outside_vertices"] == 0  # a cover inside the clique
    runs = rows[rows["method"] == "algorithm 1"]
    assert (runs["clique_edges"] <= runs["edges"]).all() and (runs["multi_set_rounds"] <= runs["rounds"]).all()
    assert (runs["excluded_clique_vertices"] <= runs["excluded_vertices"]).all()
    # unit weights of the red elements: the excluded weight is the number of excluded vertices, within the budget
    assert np.allclose(runs["excluded_weight"], runs["excluded_vertices"])
    assert (runs["excluded_weight"] <= runs["budget"] * runs["guess"] * runs["planted_cost"] + 1e-9).all()
    assert (runs.loc[runs["budget"] == 0.0, "excluded_vertices"] == 0).all()
    # the rounds with two sets or more are stars; here all centres are in the clique, and with budget 1 the run
    # excludes 11 vertices of the clique and five of its six stars consist of edges into excluded vertices
    assert (runs["centres_in_clique"] == runs["multi_set_rounds"]).all()
    assert (runs["rounds_into_excluded"] <= runs["multi_set_rounds"]).all()
    assert (runs.loc[runs["excluded_vertices"] == 0, "rounds_into_excluded"] == 0).all()
    last = runs[(runs["guess"] == 1.5) & (runs["budget"] == 1.0)].iloc[0]
    assert (last["excluded_clique_vertices"], last["multi_set_rounds"], last["rounds_into_excluded"]) == (11, 6, 5)
    for sizes, inside in zip(runs["first_rounds"], runs["first_rounds_in_clique"]):
        assert all(int(b) <= int(a) for a, b in zip(sizes.split(), inside.split(), strict=True))
    assert (rows["objective"] >= 0).all() and np.allclose(rows["objective_over_planted"], rows["objective"] / rows["planted_cost"])


def test_the_summary_on_record_is_what_the_report_script_writes(tmp_path, monkeypatch, capsys):
    """``results/summary_followup.md`` is the output of ``make_followup_report`` on the result files next to it."""
    import make_followup_report as report

    monkeypatch.setattr(sys, "argv", ["make_followup_report.py", "--summary", str(tmp_path / "summary.md"),
                                      "--tex-dir", str(tmp_path / "tex")])
    monkeypatch.setattr(report, "RESULTS", report.RESULTS)  # main() rebinds the module's directory of results
    report.main()
    capsys.readouterr()
    on_record = Path(__file__).resolve().parents[1] / "results" / "summary_followup.md"
    assert (tmp_path / "summary.md").read_text() == on_record.read_text()
    tables = {p.stem for p in (tmp_path / "tex").glob("*.tex")}
    assert {"s1_ratios", "s2_planted", "s2_covers", "s3_gaps", "s4_robust", "s5_two_stage", "s6_lists", "s7_in_situ",
            "s8_penalties", "s9_portfolio"} <= tables
