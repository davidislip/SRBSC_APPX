"""The headline numbers of Section 8.10 of the write-up, recomputed from the result files.

The numbers of Section 8 are produced by ``experiments/make_followup_report.py``.  These tests
compute the ones on which the conclusions of the section rest a second time, directly from the
result files and without that script, so that an error in the report script, or a result file
that no longer matches the text, shows up as a failing test.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"
TOL = 1e-9


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


def versus(x, y) -> tuple[int, int, int]:
    """Number of entries in which ``x`` is smaller than, equal to and larger than ``y``."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    tol = TOL * np.maximum(1.0, np.abs(y))
    return int((x < y - tol).sum()), int((np.abs(x - y) <= tol).sum()), int((x > y + tol).sum())


def gap(cost, opt):
    return 100.0 * (cost / opt - 1.0)


def wide(frame: pd.DataFrame, index: list[str], value: str = "cost") -> pd.DataFrame:
    return frame.pivot_table(index=index, columns="algorithm", values=value, aggfunc="first")


# --------------------------------------------------------------------------- the budget of the theorem
def test_the_budget_of_the_theorem_is_degenerate_on_the_inspected_instances():
    d = read("theory_budget_inspection.csv")
    assert d.groupby("study").size().to_dict() == {"s1": 186, "s2": 96, "s4": 800, "s8": 600}
    assert int(d["positive"].sum()) == 4788 and int(d["positive_all_kept"].sum()) == 4595
    assert int(d["lps"].sum()) == 88
    assert d["budget_used"].max() < 0.5  # no run excludes half of its budget in weight
    s4 = d[d["study"] == "s4"]
    assert int(s4["positive"].sum()) == int(s4["positive_all_kept"].sum()) == 1592
    assert int(s4["same_as_threshold"].sum()) == 798 and int((s4["positive"] == 0).sum()) == 33


# --------------------------------------------------------------------------- S1
def test_s1_grid_against_greedy_and_positive_budgets():
    d = read("s1_many_sets.csv")
    index = ["family", "problem", "n", "scenarios", "rep"]
    cost = wide(d, index)
    assert len(cost) == 186
    assert versus(cost["cmvgrid"], cost["greedy"]) == (74, 26, 86)
    by = {key: versus(part["cmvgrid"], part["greedy"]) for key, part in cost.groupby(level=["family", "problem"])}
    assert by == {("sparse", "fix"): (5, 4, 28), ("sparse", "rr"): (27, 0, 10),
                  ("thesis", "fix"): (20, 17, 29), ("thesis", "rr"): (22, 5, 19)}
    grid = d[d["algorithm"] == "cmvgrid"]
    assert versus(grid[["b025_fs_cost", "b1_fs_cost"]].min(axis=1), grid["b0_fs_cost"]) == (78, 80, 28)
    # the cheapest cover of the runs with the budget of the theorem is dearer than that of the other budgets, always
    others = grid[["b0_cost", "b025_cost", "b1_cost"]].min(axis=1)
    assert (grid["bth_cost"] > others * (1 + TOL)).all()
    assert round(float((grid["bth_cost"] / others).max()), 2) == 2.73


# --------------------------------------------------------------------------- S2
def test_s2_planted_instances():
    d = read("s2_planted.csv")
    index = ["version", "vertices", "seed"]
    cost = wide(d, index)
    assert len(cost) == 96
    assert versus(cost["cmvgrid"], cost["greedy"]) == (33, 4, 59)
    assert versus(cost.loc["unweighted", "cmvgrid"], cost.loc["unweighted", "greedy"]) == (12, 3, 9)
    stochastic = cost.loc[["stochastic", "stochastic+penalties"]]
    assert versus(stochastic["cmvgrid"], stochastic["greedy"]) == (11, 0, 37)
    grid = d[d["algorithm"] == "cmvgrid"]
    assert versus(grid[["b025_fs_cost", "b1_fs_cost"]].min(axis=1), grid["b0_fs_cost"]) == (62, 33, 1)
    # only the incumbent of the mixed-integer program attains the best known cost on 91 instances
    one = d.drop_duplicates(index).set_index(index)
    best = one["best"].reindex(cost.index)
    assert int(((cost.min(axis=1) > best * (1 + TOL)) & (one["planted_cost"].reindex(cost.index) > best * (1 + TOL))).sum()) == 91
    # where the optimum is proved, the smallest mean ratio of an algorithm to it
    proved = one["opt_proved"].reindex(cost.index).astype(bool)
    assert int(proved.sum()) == 50
    ratio = cost[proved].div(one["opt"].reindex(cost.index)[proved], axis=0)
    smallest = ratio.groupby(level="version").mean().min(axis=1).round(2).to_dict()
    assert smallest == {"penalties": 1.44, "stochastic": 1.17, "stochastic+penalties": 1.16, "unweighted": 1.40}


# --------------------------------------------------------------------------- S3 and the portfolio of S9
@pytest.mark.parametrize("family, held_out, against_greedy, against_best3, budgets, portfolio", [
    ("thesis", 1.9, (143, 179, 78), (56, 225, 119), (123, 441, 36), (1.11, 0.59)),
    ("algorithm7", 1.1, (97, 259, 44), (23, 294, 83), (84, 491, 25), (0.37, 0.17)),
])
def test_s3_held_out_instances_and_portfolio(family, held_out, against_greedy, against_best3, budgets, portfolio):
    d = read(f"full_{family}.csv")
    assert len(d) == 600
    held = d[d["rep"] >= 10]
    assert len(held) == 400
    assert round(float(gap(held["cmvgrid_cost"], held["opt"]).mean()), 1) == held_out
    assert float(gap(held["cmvgrid_cost"], held["opt"]).median()) < 1e-9
    assert versus(held["cmvgrid_cost"], held["greedy_cost"]) == against_greedy
    three = ["lp_cost", "greedy_cost", "threshold_cost"]
    assert versus(held["cmvgrid_cost"], held[three].min(axis=1)) == against_best3
    assert versus(d[["cmvgrid_b025_cost", "cmvgrid_b1_cost"]].min(axis=1), d["cmvgrid_b0_cost"]) == budgets
    without = float(gap(d[three].min(axis=1), d["opt"]).mean())
    with_grid = float(gap(d[three + ["cmvgrid_cost"]].min(axis=1), d["opt"]).mean())
    assert (round(without, 2), round(with_grid, 2)) == portfolio


# --------------------------------------------------------------------------- S4
def test_s4_robust_problem():
    d = read("s4_robust.csv")
    index = ["family", "probabilities", "n", "scenarios", "rep"]
    cost = wide(d, index)
    assert len(cost) == 800
    opt = d.drop_duplicates(index).set_index(index)["opt"].reindex(cost.index)
    mean_gap = gap(cost["cmvgrid"], opt).groupby(level=["family", "probabilities"]).mean().round(1).to_dict()
    assert mean_gap == {("algorithm7", "equal"): 1.5, ("algorithm7", "skewed"): 1.4,
                        ("thesis", "equal"): 1.5, ("thesis", "skewed"): 2.1}
    assert versus(cost["cmv_th"], cost["threshold"]) == (2, 798, 0)  # the budget of the theorem gives the threshold rule
    assert versus(cost["cmvgrid"], cost["threshold"])[2] == 0


# --------------------------------------------------------------------------- S5
def test_s5_two_stage_instances():
    d = read("s5_two_stage.csv")
    index = ["n", "n_xi", "red_share", "sigma", "seed"]
    cost = wide(d, index)
    assert len(cost) == 240
    assert versus(cost["cmvgrid"], cost["greedy"]) == (108, 36, 96)
    large = cost[cost.index.get_level_values("n_xi") == 20]
    assert versus(large["two0"], large["cmvgrid"]) == (48, 0, 12)
    assert versus(large["two0"], large["greedy"]) == (46, 0, 14)
    ratio = cost.div(d.drop_duplicates(index).set_index(index)["best"].reindex(cost.index), axis=0)
    cells = ratio.groupby(level=["n", "n_xi", "red_share"]).mean()
    assert len(cells) == 16
    at_twenty = cells[cells.index.get_level_values("n_xi") == 20]
    assert (at_twenty["two0"] < at_twenty.drop(columns="two0").min(axis=1)).all()  # the best algorithm in these four cells
    assert (at_twenty["two0"].round(2).min(), at_twenty["two0"].round(2).max()) == (1.07, 1.10)
    assert (cells["two"] > cells["greedy"]).all()  # with its own budget alone it is behind GREEDY-RBSC in every cell
    # what the positive budgets of the grid add to its guesses with budget 0 alone
    assert versus(cost["cmvgrid"], cost["cmvgrid0"]) == (104, 136, 0)
    assert round(float((cells["cmvgrid0"] - cells["cmvgrid"]).max()), 3) == 0.029


# --------------------------------------------------------------------------- S6
def test_s6_lists_of_guesses():
    d = read("s6_guesses.csv")
    lists = d[d["kind"] == "list"]
    mean_gap = gap(lists["cost"], lists["opt"]).groupby([lists["family"], lists["list"]]).mean()
    lps = lists.groupby(["family", "list"])["lps"].mean()
    assert round(float(mean_gap["thesis", "x2"]), 1) == 13.5 and round(float(mean_gap["thesis", "x1.05"]), 1) == 1.5
    assert round(float(lps["thesis", "x2"])) == 56 and round(float(lps["thesis", "x1.05"])) == 694
    # the optimum as the only guess
    assert abs(float(mean_gap["thesis", "opt"]) - 9.63) < 0.01 and abs(float(mean_gap["algorithm7", "opt"]) - 7.55) < 0.01
    # the lowest guess of the fine grid that attains its best value lies below the optimum on more than half of the instances
    curve = d[(d["kind"] == "curve") & d["fs_cost"].notna()]
    below = {"thesis": 0, "algorithm7": 0}
    for (family, *_), part in curve.groupby(["family", "n", "scenarios", "rep"]):
        attained = part[part["fs_cost"] <= part["fs_cost"].min() * (1 + TOL)]
        below[family] += bool(attained["theta"].min() < part["opt"].iloc[0] * (1 - TOL))
    assert below == {"thesis": 122, "algorithm7": 140}


# --------------------------------------------------------------------------- S7
def test_s7_slack_of_the_bound():
    d = read("s7_in_situ.csv")
    assert (len(d), int(d["rounds"].sum()), int(d["lps"].sum())) == (1660, 5320, 39826)
    assert d["max_ratio"].max() <= 2.0 + 1e-9  # no round pays more than 2 Theta / u for a blue element
    zero = d[d["budget"].astype(str).isin(["0", "0.0"])]
    slack = (zero["bound"] / zero["cost"]).groupby(zero["family"]).median().round(0).to_dict()
    assert slack == {"algorithm7": 213.0, "planted": 1117.0, "thesis": 275.0}


# --------------------------------------------------------------------------- S8
def test_s8_scenario_probabilities():
    d = read("s8_penalties.csv")
    d["gap"] = gap(d["cost"], d["opt"])
    table = d.pivot_table(index=["family", "power"], columns="algorithm", values="gap", aggfunc="mean").round(1)
    assert list(table.loc["thesis", "cmvgrid"]) == [1.0, 2.5, 3.2] and list(table.loc["algorithm7", "cmvgrid"]) == [1.4, 1.8, 1.9]
    assert list(table.loc["thesis", "greedy"]) == [2.4, 3.6, 3.3] and list(table.loc["algorithm7", "greedy"]) == [1.6, 3.0, 3.3]
    assert list(table.loc["thesis", "lp"]) == [6.0, 7.1, 6.3] and list(table.loc["algorithm7", "lp"]) == [1.5, 1.7, 1.0]
    # equal probabilities, penalties from half to four times the chapter's: the order on Family T does not change
    equal = d[(d["power"] == 0.0) & (d["family"] == "thesis") & (d["multiplier"] >= 1.0)]
    by_penalty = equal.pivot_table(index="multiplier", columns="algorithm", values="gap", aggfunc="mean")
    assert len(by_penalty) == 4
    for _, row in by_penalty.iterrows():
        assert row["cmvgrid"] < row["greedy"] < row["lp"] < min(row["threshold"], row["cmv0"])


# --------------------------------------------------------------------------- S9
@pytest.mark.parametrize("family, shares, gaps", [
    ("thesis", (40, 76, 99), (3.0, 2.3, 2.0)),
    ("algorithm7", (39, 73, 99), (3.6, 3.0, 2.5)),
])
def test_s9_budget_by_budget(family, shares, gaps):
    d = read("s9_anytime.csv")
    d = d[d["family"] == family]
    time_share, mean_gap, improved_by_theorem = {b: [] for b in ("b0", "b025", "b1")}, {b: [] for b in ("b0", "b025", "b1")}, 0
    instances = 0
    for _, runs in d.groupby(["n", "scenarios", "rep"]):
        instances += 1
        best, seconds = np.inf, 0.0
        for budget in ("b0", "b025", "b1"):
            part = runs[runs["budget"] == budget]
            seconds += part["seconds"].sum()
            best = min(best, part["fs_cost"].min())
            time_share[budget].append(100.0 * seconds / runs["seconds"].sum())
            mean_gap[budget].append(gap(best, runs["opt"].iloc[0]))
        improved_by_theorem += bool(runs.loc[runs["budget"] == "bth", "fs_cost"].min() < best * (1 - TOL))
    assert instances == 120 and improved_by_theorem == 0  # the runs with the budget of the theorem add nothing
    assert tuple(round(float(np.mean(time_share[b]))) for b in ("b0", "b025", "b1")) == shares
    assert tuple(round(float(np.mean(mean_gap[b])), 1) for b in ("b0", "b025", "b1")) == gaps
