"""Tables of the follow-up studies S1 to S9 (Section 8 of the write-up).

    python experiments/make_followup_report.py --tex-dir "../../phd-thesis/3. rbsc_appx_cmv/tables"

reads the result files ``results/s*.csv`` and ``results/full_*.csv`` and writes
``results/summary_followup.md`` (or the file given with ``--summary``) and, when ``--tex-dir``
is given, one ``.tex`` file per table.  Every number of Section 8 comes from these tables or
from the lines ``facts`` printed under them.  A study whose result file is missing is skipped.
Numbers are rounded half up.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from make_report import FAMILY_NAME, fmt, latex_table, markdown_table

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TOL = 1e-9
FIX_ORDER = ["lp", "greedy", "threshold", "cmv_th", "cmv0", "cmvgrid"]
FIX_HEADER = ["LP-RBSC", "GREEDY", "threshold", "$A^\\star$", "$A = 0$", "grid"]
BUDGETS = [("b0", "$0$"), ("b025", "$\\tfrac14$"), ("b1", "$1$"), ("bth", "$A^\\star$")]


def read(name: str):
    """The result file ``name``, or ``None`` when the study has not been run."""
    path = RESULTS / name
    return pd.read_csv(path, float_precision="round_trip") if path.exists() else None


def med_mean(x: pd.Series, digits: int = 1) -> str:
    return f"{fmt(x.median(), digits)} ({fmt(x.mean(), digits)})"


def mean_max(x: pd.Series, digits: int = 2) -> str:
    return f"{fmt(x.mean(), digits)} ({fmt(x.max(), digits)})"


def wide(d: pd.DataFrame, index: list[str], value: str = "cost") -> pd.DataFrame:
    """One row per instance, one column per algorithm."""
    return d.pivot_table(index=index, columns="algorithm", values=value, aggfunc="first")


def versus(x: pd.Series, y: pd.Series) -> tuple[int, int, int]:
    """Number of instances on which ``x`` is strictly smaller than, equal to, strictly larger than ``y``."""
    tol = TOL * np.maximum(1.0, np.abs(y))
    return int((x < y - tol).sum()), int((np.abs(x - y) <= tol).sum()), int((x > y + tol).sum())


def budget_fill(g: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """Per-budget columns of the grid rows; where no set is shared the budget of the analysis is 0."""
    out = pd.DataFrame({b: g[f"{b}_{suffix}"] for b, _ in BUDGETS if f"{b}_{suffix}" in g})
    if "bth" not in out:
        out["bth"] = np.nan
    out["bth"] = out["bth"].where(np.isfinite(out["bth"]), out["b0"])
    return out


def theorem_runs_in_grid(grid: pd.DataFrame, label: str) -> str:
    """Where the cover of the grid configuration comes from.

    The grid has the budget of the theorem in its list, and that is why the guarantee of the theorem holds for it.
    This compares its runs with a positive budget of the theorem with its runs with the budgets 0, 1/4 and 1, by the
    cost of the cheapest cover in the reduced instance, which is how the configuration ranks its covers.
    """
    have = grid[np.isfinite(grid["bth_cost"])]
    others = have[["b0_cost", "b025_cost", "b1_cost"]].min(axis=1)
    cheaper, equal, dearer = versus(have["bth_cost"], others)
    ratio = have["bth_cost"] / others
    return (f"{label}: the grid has a run with a positive budget of the theorem on {len(have)} of {len(grid)} instances; the "
            f"cheapest cover of these runs (cost in the reduced instance) is cheaper than / as cheap as / dearer than the "
            f"cheapest cover of the budgets 0, 1/4 and 1 on {cheaper} / {equal} / {dearer} of them; ratio of the two costs: "
            f"smallest {fmt(ratio.min(), 2)}, median {fmt(ratio.median(), 2)}, largest {fmt(ratio.max(), 2)}")


# --------------------------------------------------------------------------- S3: the full grid of the chapter
S3_METHODS = [("lp_cost", "LP-RBSC"), ("greedy_cost", "GREEDY-RBSC"), ("threshold_cost", "threshold"),
              ("best3_cost", "best of the three"), ("cmv0_cost", "CMV, coarse"), ("cmvgrid_cost", "CMV, grid")]


def load_full() -> dict[str, pd.DataFrame]:
    out = {}
    for family in ("thesis", "algorithm7"):
        d = read(f"full_{family}.csv")
        if d is not None:
            d["best3_cost"] = d[["lp_cost", "greedy_cost", "threshold_cost"]].min(axis=1)
            out[family] = d
    return out


def s3_gap_table(full):
    header = ["family", "instances"] + [h for _, h in S3_METHODS]
    rows, facts = [], []
    for family, d in full.items():
        gap = pd.DataFrame({c: 100.0 * (d[c] / d["opt"] - 1.0) for c, _ in S3_METHODS})
        parts = [(f"$n = {n}$", d["n"] == n) for n in sorted(d["n"].unique())]
        parts += [("all", d["n"] > 0), ("pilot", d["rep"] < 10), ("held out", d["rep"] >= 10)]
        for label, mask in parts:
            rows.append([FAMILY_NAME[family], f"{label} ({int(mask.sum())})"] + [med_mean(gap.loc[mask, c]) for c, _ in S3_METHODS])
        rows.append([])
        by_s = gap.groupby(d["scenarios"]).mean()
        facts.append(f"Family {FAMILY_NAME[family]}, mean gap by number of scenarios: " + "; ".join(
            f"{int(s)}: " + ", ".join(f"{h} {fmt(by_s.loc[s, c], 2)}" for c, h in S3_METHODS) for s in by_s.index))
        facts.append(f"Family {FAMILY_NAME[family]}: seconds of the grid, median by n: " + ", ".join(
            f"{int(n)}: {fmt(t, 2)}" for n, t in d.groupby("n")["time_cmvgrid"].median().items())
            + f"; largest {fmt(d['time_cmvgrid'].max(), 1)}; total {fmt(d['time_cmvgrid'].sum() / 60, 1)} minutes.")
        positive = d[["cmvgrid_b025_cost", "cmvgrid_b1_cost"]].min(axis=1)
        counts = {int(n): versus(positive[d["n"] == n], d.loc[d["n"] == n, "cmvgrid_b0_cost"]) for n in sorted(d["n"].unique())}
        facts.append(f"Family {FAMILY_NAME[family]}: better of the budgets 1/4 and 1 cheaper/equal/dearer than budget 0 "
                     f"(best objective value over the guesses): all {versus(positive, d['cmvgrid_b0_cost'])}; by n: "
                     + "; ".join(f"{n}: {v}" for n, v in counts.items())
                     + f"; covers of the grid: median {fmt(d['cmvgrid_runs'].median(), 0)}, range {int(d['cmvgrid_runs'].min())} to "
                     f"{int(d['cmvgrid_runs'].max())}; linear programs at n = 20: median {fmt(d.loc[d['n'] == 20, 'cmvgrid_lps'].median(), 0)}")
    return header, rows[:-1], facts


def s3_summary_table(full):
    header = ["family", "instances", "method", "optimal (\\%)", "max gap (\\%)", "grid better", "tie", "grid worse"]
    rows = []
    for family, d in full.items():
        for label, mask in (("held out", d["rep"] >= 10), ("all", d["rep"] >= 0)):
            part = d[mask]
            for c, name in S3_METHODS:
                if c == "cmv0_cost":
                    continue
                gap = 100.0 * (part[c] / part["opt"] - 1.0)
                row = [FAMILY_NAME[family], f"{label} ({len(part)})", name, fmt(100 * (gap <= 1e-6).mean(), 0), fmt(gap.max())]
                row += ["", "", ""] if c == "cmvgrid_cost" else [str(v) for v in versus(part["cmvgrid_cost"], part[c])]
                rows.append(row)
            rows.append([])
    return header, rows[:-1]


def s9_portfolio_table(full):
    """Best of several algorithms per instance, and what each one adds."""
    methods = [("lp_cost", "LP-RBSC"), ("greedy_cost", "GREEDY-RBSC"), ("threshold_cost", "threshold"),
               ("cmvgrid_cost", "CMV, grid")]
    header = ["family", "method", "mean gap", "attains the best", "alone", "portfolio without it", "increase"]
    rows, facts = [], []
    for family, d in full.items():
        cols = [c for c, _ in methods]
        best = d[cols].min(axis=1)
        gap = lambda x: 100.0 * (x / d["opt"] - 1.0)  # noqa: E731
        tol = TOL * np.maximum(1.0, best)
        attains = {c: d[c] <= best + tol for c in cols}
        for c, name in methods:
            others = d[[x for x in cols if x != c]].min(axis=1)
            alone = attains[c] & ~np.any([attains[x] for x in cols if x != c], axis=0)
            rows.append([FAMILY_NAME[family], name, fmt(gap(d[c]).mean(), 2), str(int(attains[c].sum())), str(int(alone.sum())),
                         fmt(gap(others).mean(), 2), fmt(gap(others).mean() - gap(best).mean(), 2)])
        rows.append([FAMILY_NAME[family], "all four", fmt(gap(best).mean(), 2), "", "", "", ""])
        rows.append([])
        three = d[["lp_cost", "greedy_cost", "threshold_cost"]].min(axis=1)
        facts.append(
            f"Family {FAMILY_NAME[family]} ({len(d)} instances): optimal on {int((gap(best) <= 1e-6).sum())} with all four, "
            f"{int((gap(three) <= 1e-6).sum())} with the three existing; largest gap {fmt(gap(best).max())} / {fmt(gap(three).max())}; "
            f"median seconds: LP-RBSC and GREEDY-RBSC together {fmt((d['time_lp'] + d['time_greedy']).median(), 3)}, "
            f"grid {fmt(d['time_cmvgrid'].median(), 3)}; sum of seconds: LP-RBSC and GREEDY-RBSC "
            f"{fmt((d['time_lp'] + d['time_greedy']).sum(), 0)}, grid {fmt(d['time_cmvgrid'].sum(), 0)}.")
    return header, rows[:-1], facts


# --------------------------------------------------------------------------- S4: the robust problem
def s4_table():
    d = read("s4_robust.csv")
    if d is None:
        return None
    d["gap"] = 100.0 * (d["cost"] / d["opt"] - 1.0)
    header = ["family", "probabilities", "$n$"] + FIX_HEADER
    rows, facts = [], []
    for (family, probabilities), part in d.groupby(["family", "probabilities"], sort=False):
        w = wide(part, ["n", "scenarios", "rep"], "gap")
        for n, sub in w.groupby(level="n"):
            rows.append([FAMILY_NAME[family], probabilities, str(n)] + [med_mean(sub[a]) for a in FIX_ORDER])
        rows.append([FAMILY_NAME[family], probabilities, "all"] + [med_mean(w[a]) for a in FIX_ORDER])
        rows.append([])
        cost = wide(part, ["n", "scenarios", "rep"])
        counts = "; ".join(f"{name} {versus(cost['cmvgrid'], cost[a])}" for a, name in zip(FIX_ORDER[:3], FIX_HEADER[:3]))
        best3 = cost[["lp", "greedy", "threshold"]].min(axis=1)
        grid = part[part["algorithm"] == "cmvgrid"]
        fs = budget_fill(grid, "fs_cost")
        positive = fs[["b025", "b1"]].min(axis=1)
        facts.append(
            f"Family {FAMILY_NAME[family]}, {probabilities} ({len(w)} instances): grid better/equal/worse than {counts}; "
            f"than the best of the three {versus(cost['cmvgrid'], best3)}; optimal (%): "
            + ", ".join(f"{name} {fmt(100 * (w[a] <= 1e-6).mean(), 0)}" for a, name in zip(FIX_ORDER, FIX_HEADER))
            + "; largest gap: " + ", ".join(f"{name} {fmt(w[a].max())}" for a, name in zip(FIX_ORDER, FIX_HEADER))
            + f"; A* equal to the threshold rule on {versus(cost['cmv_th'], cost['threshold'])[1]}"
            + f"; better of budgets 1/4 and 1 cheaper/equal/dearer than budget 0: {versus(positive, fs['b0'])}"
            + f"; covers of the grid: median {fmt(grid['covers'].median(), 0)}; seconds of the grid: median "
            f"{fmt(grid['seconds'].median(), 2)}, largest {fmt(grid['seconds'].max(), 1)}; mean number of sets in the optimum "
            f"{fmt(part[part['algorithm'] == 'greedy']['opt_n_sets'].mean(), 2)}.")
    facts.append(theorem_runs_in_grid(d[d["algorithm"] == "cmvgrid"], "All 800 instances"))
    return header, rows[:-1], facts + theory_budget_facts("s4")


INSPECTED_FAMILY = {"thesis": "Family T", "algorithm7": "Family A", "sparse": "Family S", "planted": "the planted instances"}


def theory_budget_facts(study: str) -> list[str]:
    """Facts about the runs of the configuration A* from ``inspect_theory_budget.py`` (S1, S2, S4 and S8)."""
    d = read("theory_budget_inspection.csv")
    if d is None:
        return []
    d = d[d["study"] == study]
    facts = []
    for (family, variant), part in d.groupby(["family", "variant"], sort=False):
        label = f"penalty {variant}" if study == "s8" else variant
        text = (f"A* on {INSPECTED_FAMILY[family]}, {label} ({len(part)} instances): {int(part['lps'].sum())} linear programs; "
                f"{int(part['positive'].sum())} runs with a positive budget, of which {int(part['positive_all_kept'].sum())} make no "
                f"round and return every set that the guess keeps; {int(part['zero'].sum())} runs with budget 0, of which "
                f"{int(part['zero_single'].sum())} have bundles of one set only; the returned cover comes from a run with budget 0 "
                f"on {int((part['best_budget'] == 0).sum())} instances and from the smallest guess on "
                f"{int(part['best_smallest_guess'].sum())}; it has the first-stage sets of the threshold rule on "
                f"{int(part['same_as_threshold'].sum())}")
        if study == "s8":
            counts = part["first_sets"].value_counts().sort_index()
            text += ("; first-stage sets in it: " + ", ".join(f"{k}: {v}" for k, v in counts.items())
                     + f"; mean cost / cost of selecting no set {fmt((part['cost'] / part['do_nothing']).mean(), 2)}")
        a_star = part.loc[part["budget_max"] > 0, "budget_max"]  # the largest A* over the guesses of an instance
        text += (f"; the excluded weight is at most {fmt(100 * part['budget_used'].max(), 0)}% of a positive budget A* Theta; "
                 f"A* of the {len(a_star)} instances with a positive budget: median {fmt(a_star.median(), 0)}, range "
                 f"{fmt(a_star.min(), 0)} to {fmt(a_star.max(), 0)}")
        if study in ("s1", "s2"):
            rounds = part["positive"] - part["positive_no_round"]
            by = part.assign(rounds=rounds).groupby("n").agg(lps=("lps", "sum"), rounds=("rounds", "sum"), positive=("positive", "sum"))
            text += ("; by size (linear programs / runs with a positive budget that make a round / runs with a positive budget): "
                     + ", ".join(f"{n}: {int(r.lps)} / {int(r.rounds)} / {int(r.positive)}" for n, r in by.iterrows()))
        facts.append(text)
    return facts


# --------------------------------------------------------------------------- S8: penalties and probabilities
def s8_tables():
    d = read("s8_penalties.csv")
    if d is None:
        return None
    d["gap"] = 100.0 * (d["cost"] / d["opt"] - 1.0)
    index = ["n", "scenarios", "rep"]
    header = ["family", "penalty", "none", "sets"] + FIX_HEADER + ["$+$", "$-$"]
    rows, facts = [], []
    for family, fam in d.groupby("family", sort=False):
        for multiplier, part in fam[fam["power"] == 0].groupby("multiplier"):
            w = wide(part, index, "gap")
            one = part[part["algorithm"] == "greedy"]
            nothing = (one["opt"] >= one["do_nothing"] * (1 - 1e-9)).mean()
            fs = budget_fill(part[part["algorithm"] == "cmvgrid"], "fs_cost")
            better, _, worse = versus(fs[["b025", "b1"]].min(axis=1), fs["b0"])
            rows.append([FAMILY_NAME[family], fmt(multiplier, 1), fmt(100 * nothing, 0), fmt(one["opt_n_sets"].mean(), 1)]
                        + [fmt(w[a].mean(), 1) for a in FIX_ORDER] + [str(better), str(worse)])
        rows.append([])
    header2 = ["family", "probabilities", "penalty"] + FIX_HEADER
    rows2 = []
    names = {0.0: "equal", 1.0: "$u$", 3.0: "$u^3$"}
    for family, fam in d.groupby("family", sort=False):
        for power, part in fam.groupby("power"):
            for label, sub in (("$2$", part[part["multiplier"] == 2.0]), ("all", part)):
                w = wide(sub, index + ["multiplier"], "gap")
                rows2.append([FAMILY_NAME[family], names[power], label] + [fmt(w[a].mean(), 1) for a in FIX_ORDER])
        rows2.append([])
        w = wide(fam, index + ["multiplier", "power"], "gap")
        facts.append(f"Family {FAMILY_NAME[family]}: {len(w)} runs on {len(wide(fam[(fam['power'] == 0) & (fam['multiplier'] == 2)], index))} "
                     "instances; largest gap: " + ", ".join(f"{name} {fmt(w[a].max())}" for a, name in zip(FIX_ORDER, FIX_HEADER)))
        cost = wide(fam, index + ["multiplier", "power"])
        by = cost.groupby(level="multiplier").apply(lambda x: versus(x["cmvgrid"], x["greedy"]))
        facts.append(f"Family {FAMILY_NAME[family]}: grid better/equal/worse than GREEDY by penalty: "
                     + "; ".join(f"{fmt(m, 1)}: {v}" for m, v in by.items()))
        by = cost.groupby(level="multiplier").apply(lambda x: versus(x["cmvgrid"], x["lp"]))
        facts.append(f"Family {FAMILY_NAME[family]}: grid better/equal/worse than LP-RBSC by penalty: "
                     + "; ".join(f"{fmt(m, 1)}: {v}" for m, v in by.items()))
        # the configuration of the theorem: how often its cover is that of selecting no set
        star = fam[(fam["algorithm"] == "cmv_th") & (fam["power"] == 0)]
        parts = []
        for multiplier, part in star.groupby("multiplier"):
            nothing = int((part["cost"] >= part["do_nothing"] * (1 - 1e-9)).sum())
            parts.append(f"{fmt(multiplier, 1)}: {nothing} of {len(part)}, cost / cost of selecting no set "
                         f"{fmt((part['cost'] / part['do_nothing']).mean(), 2)}, mean gap of its best cover "
                         f"{fmt(100 * (part['fs_cost'] / part['opt'] - 1).mean(), 1)}")
        facts.append(f"Family {FAMILY_NAME[family]}, equal probabilities, A*: instances on which it returns the cost of "
                     "selecting no set, by penalty: " + "; ".join(parts))
        grid = fam[(fam["algorithm"] == "cmvgrid") & (fam["power"] == 0)]
        facts.append(f"Family {FAMILY_NAME[family]}, equal probabilities: covers of the grid, median by penalty: "
                     + ", ".join(f"{fmt(m, 1)}: {fmt(x, 0)}" for m, x in grid.groupby("multiplier")["covers"].median().items())
                     + "; seconds of the grid, median by penalty: "
                     + ", ".join(f"{fmt(m, 1)}: {fmt(x, 2)}" for m, x in grid.groupby("multiplier")["seconds"].median().items())
                     + f"; largest {fmt(fam[fam['algorithm'] == 'cmvgrid']['seconds'].max(), 1)}")
        # by probabilities: head-to-head counts at the chapter's penalty and over all penalties
        for label, sub in (("penalty 2", cost[cost.index.get_level_values("multiplier") == 2.0]), ("all penalties", cost)):
            by = sub.groupby(level="power").apply(lambda x: (versus(x["cmvgrid"], x["greedy"]), versus(x["cmvgrid"], x["lp"])))
            facts.append(f"Family {FAMILY_NAME[family]}, {label}: grid better/equal/worse than (GREEDY, LP-RBSC) by probabilities: "
                         + "; ".join(f"{names[m]}: {v[0]}, {v[1]}" for m, v in by.items()))
    for family, fam in d.groupby("family", sort=False):
        facts.append(theorem_runs_in_grid(fam[fam["algorithm"] == "cmvgrid"], f"Family {FAMILY_NAME[family]}, all runs"))
    return (header, rows[:-1]), (header2, rows2[:-1]), facts + theory_budget_facts("s8")


# --------------------------------------------------------------------------- S1: many first-stage sets
S1_FAMILY = {"thesis": "T", "sparse": "S"}
S1_PROBLEM = {"fix": "\\fix{}", "rr": "\\rr{}"}


def s1_tables():
    d = read("s1_many_sets.csv")
    if d is None:
        return None
    d["ratio"] = d["cost"] / d["best"]
    index = ["rep"]
    header = ["family", "problem", "$|\\Xi|$", "$n$", "instances", "optimum", "bound"] + FIX_HEADER
    rows, facts = [], []
    d["family"] = pd.Categorical(d["family"], ["thesis", "sparse"])
    d["problem"] = pd.Categorical(d["problem"], ["fix", "rr"])
    for (family, problem, scenarios, n), part in d.groupby(["family", "problem", "scenarios", "n"], sort=True, observed=True):
        w = wide(part, index, "ratio")
        one = part[part["algorithm"] == "greedy"]
        rows.append([S1_FAMILY[family], S1_PROBLEM[problem], str(scenarios), str(n), str(len(w)),
                     str(int((one["opt_source"].fillna("") != "").sum())), fmt((one["best"] / one["lower"]).mean(), 2)]
                    + [fmt(w[a].mean(), 3) for a in FIX_ORDER])
    # insert a rule between blocks of (family, problem, scenarios)
    ruled = []
    for i, row in enumerate(rows):
        if i and row[:3] != rows[i - 1][:3]:
            ruled.append([])
        ruled.append(row)
    # the linear programs of the grid configuration, and the budgets
    header2 = ["family", "problem", "$|\\Xi|$", "$n$", "covers", "LPs", "rounds", "sets of a bundle", "largest",
               "seconds", "LP-RBSC", "GREEDY"]
    header3 = ["family", "problem", "$|\\Xi|$", "$n$"] + [h for _, h in BUDGETS] + ["$+$", "$=$", "$-$"]
    rows2, rows3 = [], []
    for (family, problem, scenarios, n), part in d.groupby(["family", "problem", "scenarios", "n"], sort=True, observed=True):
        grid = part[part["algorithm"] == "cmvgrid"]
        seconds = part.pivot_table(index="rep", columns="algorithm", values="seconds", aggfunc="first")
        rows2.append([S1_FAMILY[family], S1_PROBLEM[problem], str(scenarios), str(n), fmt(grid["covers"].mean(), 0),
                      fmt(grid["lps"].mean(), 0), fmt(grid["rounds"].mean(), 0), fmt(grid["mean_bundle"].mean(), 1),
                      fmt(grid["max_bundle"].max(), 0), fmt(seconds["cmvgrid"].median(), 1),
                      fmt(seconds["lp"].median(), 1), fmt(seconds["greedy"].median(), 2)])
        fs = budget_fill(grid, "fs_cost")
        best = grid["best"].to_numpy()
        positive = fs[["b025", "b1"]].min(axis=1)
        rows3.append([S1_FAMILY[family], S1_PROBLEM[problem], str(scenarios), str(n)]
                     + [fmt((fs[b].to_numpy() / best).mean(), 3) for b, _ in BUDGETS]
                     + [str(v) for v in versus(positive, fs["b0"])])

    def rule(table):
        out = []
        for i, row in enumerate(table):
            if i and row[:3] != table[i - 1][:3]:
                out.append([])
            out.append(row)
        return out

    for (family, problem), part in d.groupby(["family", "problem"], sort=True, observed=True):
        cost = wide(part, ["scenarios", "n", "rep"])
        for other in ("greedy", "lp"):
            by = cost.groupby(level=["scenarios", "n"]).apply(lambda x: versus(x["cmvgrid"], x[other]))
            facts.append(f"{S1_FAMILY[family]} {problem}: grid better/equal/worse than {other}: all {versus(cost['cmvgrid'], cost[other])}; "
                         f"by (scenarios, n): " + "; ".join(f"{k}: {v}" for k, v in by.items()))
        one = part[part["algorithm"] == "greedy"]
        facts.append(f"{S1_FAMILY[family]} {problem}: source of the optimum: {one['opt_source'].fillna('').replace('', 'none').value_counts().to_dict()}; "
                     f"reduced instance, mean sets / red / blue elements by n at 20 scenarios: "
                     + "; ".join(f"{n}: {fmt(x['rbsc_sets'].mean(), 0)} / {fmt(x['rbsc_reds'].mean(), 0)} / {fmt(x['rbsc_blues'].mean(), 0)}"
                                 for n, x in one[one["scenarios"] == 20].groupby("n")))
        lp = part[part["algorithm"] == "lp"]
        facts.append(f"{S1_FAMILY[family]} {problem}: LP-RBSC attains its own lower bound (cost <= value) on "
                     f"{int((lp['cost'] <= lp['lp_value'] * (1 + 1e-7)).sum())} of {len(lp)}; rows of its linear program by n at 20 scenarios: "
                     + "; ".join(f"{n}: {fmt(x['lp_rows'].mean(), 0)}" for n, x in lp[lp["scenarios"] == 20].groupby("n")))
        # the positive budgets of the grid against budget 0, over all cells and for small and large n
        grid_all = part[part["algorithm"] == "cmvgrid"]
        fs_all = budget_fill(grid_all, "fs_cost")
        fs_all["n"] = grid_all["n"].to_numpy()
        counts = lambda x: versus(x[["b025", "b1"]].min(axis=1), x["b0"])  # noqa: E731
        facts.append(f"{S1_FAMILY[family]} {problem}: the better of the budgets 1/4 and 1 cheaper/equal/dearer than budget 0: all "
                     f"{counts(fs_all)}; n <= 40: {counts(fs_all[fs_all['n'] <= 40])}; n >= 160: {counts(fs_all[fs_all['n'] >= 160])}; "
                     f"the grid cheaper than its budget 0 alone on {int((grid_all['fs_cost'].to_numpy() < fs_all['b0'].to_numpy() * (1 - TOL)).sum())} "
                     f"of {len(grid_all)}")
        # the configuration of the theorem: is its budget still large enough to exclude every shared red element?
        th = part[part["algorithm"] == "cmv_th"]
        facts.append(f"{S1_FAMILY[family]} {problem}: A* solves no linear program on {int((th['lps'] == 0).sum())} of {len(th)} instances "
                     f"(mean {fmt(th['lps'].mean(), 1)}, largest {fmt(th['lps'].max(), 0)}), makes no round on "
                     f"{int((th['rounds'] == 0).sum())}, and returns the cover of a run with budget 0 on "
                     f"{int((th['best_budget'] == 0).sum())}")
        # the rounds and the time of the grid configuration
        grid = part[part["algorithm"] == "cmvgrid"]
        seconds = part.pivot_table(index=["scenarios", "n", "rep"], columns="algorithm", values="seconds", aggfunc="first")
        at20 = seconds[seconds.index.get_level_values("scenarios") == 20]
        facts.append(
            f"{S1_FAMILY[family]} {problem}, grid at 20 scenarios by n: share of the rounds that select two sets or more: "
            + "; ".join(f"{n}: {fmt(100 * x['multi_set_rounds'].sum() / max(x['rounds'].sum(), 1), 1)}%"
                        for n, x in grid[grid["scenarios"] == 20].groupby("n"))
            + "; median of seconds of the grid / seconds of LP-RBSC: "
            + "; ".join(f"{n}: {fmt((x['cmvgrid'] / x['lp']).median(), 1)}" for n, x in at20.groupby(level="n"))
            + "; of the grid / GREEDY-RBSC: "
            + "; ".join(f"{n}: {fmt((x['cmvgrid'] / x['greedy']).median(), 0)}" for n, x in at20.groupby(level="n"))
            + f"; largest seconds of the grid {fmt(seconds['cmvgrid'].max(), 0)}, of LP-RBSC {fmt(seconds['lp'].max(), 0)}, "
              f"of GREEDY-RBSC {fmt(seconds['greedy'].max(), 1)}")
    for (family, problem), part in d.groupby(["family", "problem"], sort=True, observed=True):
        facts.append(theorem_runs_in_grid(part[part["algorithm"] == "cmvgrid"], f"{S1_FAMILY[family]} {problem}"))
    facts.append(theorem_runs_in_grid(d[d["algorithm"] == "cmvgrid"], "All instances of S1"))
    # the red weight that sets share, against the best known cost and against the budget of the theorem
    inspected = read("theory_budget_inspection.csv")
    if inspected is not None and "shared_weight" in inspected:
        keys = ["family", "problem", "n", "scenarios", "rep"]
        best = d.loc[d["algorithm"] == "greedy", keys + ["best"]].astype({"family": str, "problem": str})
        joined = inspected[inspected["study"] == "s1"].rename(columns={"variant": "problem"}).merge(best, on=keys, how="inner")
        joined["shared"] = joined["shared_weight"] / joined["best"]
        for (family, problem), part in joined.groupby(["family", "problem"], sort=False):
            by = part.groupby("n").agg(shared=("shared", "median"), a_star=("budget_max", "median"))
            facts.append(
                f"{S1_FAMILY[family]} {problem} ({len(part)} instances): (weight of the red elements that lie in two sets or more) / "
                f"(best known cost): median {fmt(part['shared'].median(), 2)}, largest {fmt(part['shared'].max(), 2)}; by n, with the "
                f"median of A*: " + "; ".join(f"{n}: {fmt(r['shared'], 2)} and {fmt(r['a_star'], 0)}" for n, r in by.iterrows()))
    return (header, ruled), (header2, rule(rows2)), (header3, rule(rows3)), facts + theory_budget_facts("s1")


# --------------------------------------------------------------------------- S2: planted instances
def s2_tables():
    d = read("s2_planted.csv")
    if d is None:
        return None
    d["ratio"] = d["cost"] / d["best"]
    d["version"] = pd.Categorical(d["version"], ["unweighted", "penalties", "stochastic", "stochastic+penalties"])
    d = d.sort_values(["version", "vertices", "seed"], kind="stable")
    header = ["version", "vertices", "sets", "optimum", "best / planted"] + FIX_HEADER[:3] + FIX_HEADER[4:] + ["$+$", "$-$"]
    header2 = ["version", "vertices"] + [h for _, h in BUDGETS] + ["$+$", "$=$", "$-$"]
    order = [a for a in FIX_ORDER if a != "cmv_th"]
    rows, rows2, facts = [], [], []
    for version, ver in d.groupby("version", sort=True, observed=True):
        for vertices, part in ver.groupby("vertices"):
            w = wide(part, ["seed"], "ratio")
            cost = wide(part, ["seed"])
            one = part[part["algorithm"] == "greedy"]
            better, _, worse = versus(cost["cmvgrid"], cost["greedy"])
            rows.append([version, str(vertices), fmt(one["sets"].mean(), 0), f"{int(one['opt_proved'].sum())} of {len(one)}",
                         fmt((one["best"] / one["planted_cost"]).mean(), 2)] + [mean_max(w[a]) for a in order]
                        + [str(better), str(worse)])
            grid = part[part["algorithm"] == "cmvgrid"]
            fs = budget_fill(grid, "fs_cost")
            best = grid["best"].to_numpy()
            rows2.append([version, str(vertices)] + [fmt((fs[b].to_numpy() / best).mean(), 2) for b, _ in BUDGETS]
                         + [str(v) for v in versus(fs[["b025", "b1"]].min(axis=1), fs["b0"])])
        rows.append([])
        rows2.append([])
        one = ver[ver["algorithm"] == "greedy"]
        grid = ver[ver["algorithm"] == "cmvgrid"]
        cost = wide(ver, ["vertices", "seed"])
        planted = one.set_index(["vertices", "seed"])["planted_cost"]
        facts.append(
            f"{version}: planted solution is the best known on {int((one['best'] >= one['planted_cost'] * (1 - 1e-9)).sum())} of {len(one)}; "
            f"cost below the planted cost: " + ", ".join(
                f"{a} {int((cost[a] < planted.reindex(cost.index) * (1 - 1e-9)).sum())}" for a in order)
            + f"; mean lower bound / best known by vertices: "
            + ", ".join(f"{v}: {fmt((x['lower'] / x['best']).mean(), 2)}" for v, x in one.groupby("vertices"))
            + "; cmv_th / best by vertices: " + ", ".join(
                f"{v}: {fmt(x['ratio'].mean(), 2)}" for v, x in ver[ver['algorithm'] == 'cmv_th'].groupby('vertices'))
            + "; seconds of the grid, median by vertices: " + ", ".join(
                f"{v}: {fmt(x['seconds'].median(), 1)}" for v, x in grid.groupby("vertices"))
            + "; scenarios " + str(sorted(one["scenarios"].unique().tolist()))
            + "; cost equal to the cost of the planted solution: " + ", ".join(
                f"{a} {int(np.isclose(cost[a], planted.reindex(cost.index), rtol=1e-9).sum())}" for a in FIX_ORDER)
            + "; equal to twice that cost: " + ", ".join(
                f"{a} {int(np.isclose(cost[a], 2 * planted.reindex(cost.index), rtol=1e-9).sum())}" for a in FIX_ORDER)
            + f"; reduced instance at {int(one['vertices'].max())} vertices: {fmt(one.loc[one['vertices'] == one['vertices'].max(), 'rbsc_sets'].mean(), 0)} "
              f"sets, {fmt(one.loc[one['vertices'] == one['vertices'].max(), 'rbsc_reds'].mean(), 0)} red and "
              f"{fmt(one.loc[one['vertices'] == one['vertices'].max(), 'rbsc_blues'].mean(), 0)} blue elements")
    for version, ver in d.groupby("version", sort=True, observed=True):
        facts.append(theorem_runs_in_grid(ver[ver["algorithm"] == "cmvgrid"], str(version)))
    # against the optimum where it is proved; who attains the best known cost; head-to-head totals; rounds; time
    totals = {"greedy": np.zeros(3, dtype=int), "lp": np.zeros(3, dtype=int), "budget": np.zeros(3, dtype=int)}
    for version, ver in d.groupby("version", sort=True, observed=True):
        index = ["vertices", "seed"]
        cost = wide(ver, index)
        one = ver[ver["algorithm"] == "greedy"].set_index(index)
        grid = ver[ver["algorithm"] == "cmvgrid"]
        proved = one.index[one["opt_proved"].astype(bool)]
        attains = {a: int((cost[a] <= one["best"].reindex(cost.index) * (1 + TOL)).sum()) for a in order}
        attained = (cost[order].min(axis=1) <= one["best"].reindex(cost.index) * (1 + TOL))
        versus_greedy, versus_lp = versus(cost["cmvgrid"], cost["greedy"]), versus(cost["cmvgrid"], cost["lp"])
        fs = budget_fill(grid, "fs_cost")
        budgets = versus(fs[["b025", "b1"]].min(axis=1), fs["b0"])
        totals["greedy"] += versus_greedy
        totals["lp"] += versus_lp
        totals["budget"] += budgets
        ratio = wide(ver, index, "ratio")
        seconds = wide(ver, index, "seconds")
        facts.append(
            f"{version}: optimum proved on {len(proved)} of {len(one)}; mean cost / optimum on these: "
            + ", ".join(f"{a} {fmt((cost.loc[proved, a] / one.loc[proved, 'opt']).mean(), 2)}" for a in order)
            + "; instances on which an algorithm attains the best known cost: " + ", ".join(f"{a} {attains[a]}" for a in order)
            + f"; on which only the incumbent of the mixed-integer program does: {int((~attained).sum())}"
            + f"; grid better/equal/worse than greedy {versus_greedy}, than lp {versus_lp}"
            + f"; the better of the budgets 1/4 and 1 cheaper/equal/dearer than budget 0: {budgets}")
        facts.append(
            f"{version}, by vertices: smallest and largest ratio of the grid: "
            + ", ".join(f"{v}: {fmt(x['cmvgrid'].min(), 2)} and {fmt(x['cmvgrid'].max(), 2)}" for v, x in ratio.groupby(level="vertices"))
            + "; of greedy: "
            + ", ".join(f"{v}: {fmt(x['greedy'].min(), 2)} and {fmt(x['greedy'].max(), 2)}" for v, x in ratio.groupby(level="vertices"))
            + "; median seconds of greedy / of lp: "
            + ", ".join(f"{v}: {fmt(x['greedy'].median(), 2)} / {fmt(x['lp'].median(), 1)}" for v, x in seconds.groupby(level="vertices"))
            + "; the grid: mean number of linear programs, share of the rounds that select two sets or more, mean number of sets "
              "of a bundle, largest bundle: "
            + ", ".join(f"{v}: {fmt(x['lps'].mean(), 0)}, {fmt(100 * x['multi_set_rounds'].sum() / max(x['rounds'].sum(), 1), 0)}%, "
                        f"{fmt(x['mean_bundle'].mean(), 1)}, {fmt(x['max_bundle'].max(), 0)}" for v, x in grid.groupby("vertices")))
    facts.append(f"all four versions ({d.groupby(['version', 'vertices', 'seed'], observed=True).ngroups} instances): grid "
                 f"better/equal/worse than greedy {tuple(int(v) for v in totals['greedy'])}, than lp "
                 f"{tuple(int(v) for v in totals['lp'])}; the better of the budgets 1/4 and 1 cheaper/equal/dearer than budget 0: "
                 f"{tuple(int(v) for v in totals['budget'])}; optimum proved on "
                 f"{int(d[d['algorithm'] == 'greedy']['opt_proved'].astype(bool).sum())}")
    pilot = read("structured_planted.csv")  # the unweighted instances of the three small sizes are those of the pilot
    if pilot is not None:
        index = ["vertices", "seed"]
        new = d[d["version"] == "unweighted"].pivot_table(index=index, columns="algorithm", values="cost", aggfunc="first")
        old = pilot.pivot_table(index=index, columns="algorithm", values="cost", aggfunc="first")
        shared = new.index.intersection(old.index)
        names = [a for a in ("greedy", "lp", "threshold", "cmv0", "cmvgrid") if a in new and a in old]
        opt_new = d[d["version"] == "unweighted"].groupby(index)["opt"].first().reindex(shared)
        opt_old = pilot.groupby(index)["opt"].first().reindex(shared)
        facts.append(
            f"unweighted, the {len(shared)} instances that the pilot has on record: number on which the cost is that of the record: "
            + ", ".join(f"{a} {int(((new.loc[shared, a] - old.loc[shared, a]).abs() <= TOL).sum())}" for a in names)
            + f"; the optimum {int(((opt_new - opt_old).abs() <= TOL).sum())}")
    return (header, rows[:-1]), (header2, rows2[:-1]), facts + theory_budget_facts("s2")


def s2_cover_table():
    """The covers on three planted instances (``inspect_planted_cover.py``)."""
    d = read("planted_cover_inspection.csv")
    if d is None:
        return None
    header = ["version", "vertices", "algorithm", "guess", "budget", "excluded", "of the clique", "edges", "in the clique",
              "outside", "penalty sets", "cost / planted", "rounds", "stars", "centre in the clique", "into excluded",
              "first rounds"]
    rows, facts = [], []
    for (version, vertices, seed), part in d.groupby(["version", "vertices", "seed"], sort=False):
        for _, r in part.iterrows():
            greedy = r["method"] == "greedy"
            row = [version, str(vertices), "GREEDY-RBSC" if greedy else "Algorithm 1",
                   "" if greedy else fmt(r["guess"], 1), "" if greedy else fmt(r["budget"], 2),
                   "" if greedy else str(int(r["excluded_vertices"])),
                   "" if greedy else str(int(r["excluded_clique_vertices"])), str(int(r["edges"])), str(int(r["clique_edges"])),
                   str(int(r["outside_vertices"])), str(int(r["penalty_sets"])), fmt(r["objective_over_planted"], 2)]
            if greedy:
                row += [""] * 5
            else:
                first = zip(str(r["first_rounds"]).split(), str(r["first_rounds_in_clique"]).split(), strict=True)
                row += [str(int(r["rounds"])), str(int(r["multi_set_rounds"])), str(int(r["centres_in_clique"])),
                        str(int(r["rounds_into_excluded"])), ", ".join(f"{size} ({inside})" for size, inside in first)]
            rows.append(row)
        rows.append([])
        one = part.iloc[0]
        facts.append(f"{version}, {vertices} vertices, seed {seed}: {int(one['sets'])} edges; cost of the planted solution "
                     f"{fmt(one['planted_cost'], 1)}; degree cap of GREEDY-RBSC {fmt(one['degree_cap'], 1)}; smallest degree of a vertex "
                     f"of the clique {int(one['clique_degree_min'])}; largest degree of another vertex {int(one['other_degree_max'])}; "
                     f"other vertices above the cap {int(one['other_above_cap'])}")
    return header, rows[:-1], facts


# --------------------------------------------------------------------------- S5: general two-stage instances
S5_ORDER = ["greedy", "lp", "threshold", "cmv_th", "cmv0", "cmvgrid", "two", "two0"]
S5_HEADER = ["GREEDY", "LP-RBSC", "threshold", "$A^\\star$", "$A = 0$", "grid", "two-level", "two-level, $+0$"]


def s5_table():
    d = read("s5_two_stage.csv")
    if d is None:
        return None
    d["ratio"] = d["cost"] / d["best"]
    index = ["n", "n_xi", "red_share", "sigma", "seed"]
    header = ["$n$", "$n_\\xi$", "share", "sets", "$k$", "proved"] + S5_HEADER
    rows, facts = [], []
    for (n, n_xi, share), part in d.groupby(["n", "n_xi", "red_share"]):
        w = wide(part, index, "ratio")
        one = part[part["algorithm"] == "greedy"]
        rows.append([str(n), str(n_xi), fmt(share, 1), fmt(one["sets"].mean(), 0), fmt(one["blues"].mean(), 0),
                     f"{int(one['opt_proved'].sum())}/{len(one)}"] + [fmt(w[a].mean(), 3) for a in S5_ORDER])
    rows.append([])
    for sigma, part in d.groupby("sigma"):
        w = wide(part, index, "ratio")
        rows.append(["all", "all", "", "", "", f"$\\sigma = {fmt(sigma, 0)}$"] + [fmt(w[a].mean(), 3) for a in S5_ORDER])
    cost = wide(d, index)
    w = wide(d, index, "ratio")
    pairs = [("two0", "cmvgrid"), ("two0", "greedy"), ("two0", "cmv0"), ("two", "cmv_th"), ("cmvgrid", "greedy"),
             ("cmvgrid", "lp"), ("two0", "threshold"), ("cmvgrid", "threshold"), ("greedy", "threshold"), ("lp", "threshold")]
    if "cmvgrid0" in cost:  # the grid against its guesses with budget 0 alone: what the positive budgets add
        pairs.append(("cmvgrid", "cmvgrid0"))
    for a, b in pairs:
        by = cost.groupby(level="n_xi").apply(lambda x: versus(x[a], x[b]))
        facts.append(f"{a} better/equal/worse than {b}: all {versus(cost[a], cost[b])}; by n_xi: " + "; ".join(f"{k}: {v}" for k, v in by.items()))
    if "cmvgrid0" in cost:
        by = w.groupby(level=["n_xi", "red_share"])[["cmvgrid0", "cmvgrid"]].mean()
        facts.append("mean ratio of the grid with budget 0 alone / of the grid, by (n_xi, share): " + "; ".join(
            f"{k}: {fmt(r['cmvgrid0'], 3)} / {fmt(r['cmvgrid'], 3)}" for k, r in by.iterrows()))
        cells = w.groupby(level=["n", "n_xi", "red_share"])[["cmvgrid0", "cmvgrid"]].mean()
        gain = cells["cmvgrid0"] - cells["cmvgrid"]
        at = gain.idxmax()
        facts.append(f"the same difference in the {len(cells)} cells (n, n_xi, share) of the table: largest {fmt(gain.max(), 3)} at "
                     f"({int(at[0])}, {int(at[1])}, {fmt(at[2], 1)}) ({fmt(cells.loc[at, 'cmvgrid0'], 3)} / {fmt(cells.loc[at, 'cmvgrid'], 3)}), "
                     f"smallest {fmt(gain.min(), 3)}; over the pairs (n_xi, share): largest {fmt((by['cmvgrid0'] - by['cmvgrid']).max(), 3)}")
    by = w.groupby(level="n")[S5_ORDER].mean()
    facts.append("mean ratio by n: " + "; ".join(f"{k}: " + ", ".join(f"{a} {fmt(r[a], 3)}" for a in S5_ORDER) for k, r in by.iterrows()))
    seconds = wide(d, index, "seconds")
    facts.append("mean seconds by n_xi: " + "; ".join(
        f"{k}: " + ", ".join(f"{a} {fmt(x[a].mean(), 2)}" for a in S5_ORDER) for k, x in seconds.groupby(level="n_xi")))
    facts.append("largest ratio to the best known: " + ", ".join(f"{a} {fmt(w[a].max(), 2)}" for a in S5_ORDER))
    one = d[d["algorithm"] == "greedy"]
    facts.append(f"{len(one)} instances; optimum proved on {int(one['opt_proved'].sum())}; mean lower bound / best known where not proved: "
                 f"{fmt((one.loc[~one['opt_proved'], 'lower'] / one.loc[~one['opt_proved'], 'best']).mean(), 3)}")
    attains = (w[S5_ORDER] <= 1 + TOL).groupby(level="n_xi").sum()
    facts.append("runs (of 60 per n_xi) on which the cost is the best known, by n_xi: " + "; ".join(
        f"{k}: " + ", ".join(f"{a} {int(r[a])}" for a in S5_ORDER) for k, r in attains.iterrows()))
    by = w.groupby(level=["n_xi", "red_share"])[S5_ORDER].mean()
    facts.append("mean ratio by (n_xi, share) over both n: " + "; ".join(
        f"{k}: " + ", ".join(f"{a} {fmt(r[a], 3)}" for a in ("greedy", "lp", "threshold", "cmvgrid", "two0")) for k, r in by.iterrows()))
    best_of = w[S5_ORDER].idxmin(axis=1).value_counts().to_dict()
    facts.append(f"first algorithm attaining the smallest cost (order {S5_ORDER}): {best_of}")
    return header, rows, facts


# --------------------------------------------------------------------------- S6: the guess as a parameter
S6_LISTS = [("x2", "factor $2$"), ("x1.5", "factor $1.5$"), ("x1.25", "factor $1.25$"), ("x1.1", "factor $1.1$"),
            ("x1.05", "factor $1.05$"), ("weights", "set weights"), ("lp", "LP value"), ("costs", "costs of the three"),
            ("lp+costs", "LP value and costs"), ("opt", "the optimum")]


def s6_tables():
    d = read("s6_guesses.csv")
    if d is None:
        return None
    index = ["family", "n", "scenarios", "rep"]
    lists = d[d["kind"] == "list"].copy()
    lists["gap"] = 100.0 * (lists["cost"] / lists["opt"] - 1.0)
    lists["fs_gap"] = 100.0 * (lists["fs_cost"] / lists["opt"] - 1.0)
    ok = lists[lists["guesses"] > 0]
    same = bool(((ok["cost"] - ok["fs_cost"]).abs() <= TOL * ok["opt"]).all())  # the two rankings of the covers agree
    fine = lists[lists["list"] == "x1.05"].set_index(index)["fs_cost"]
    header = ["family", "guesses", "number", "no cover", "gap (\\%)"] + ([] if same else ["best gap (\\%)"]) + [
        "as good as the fine grid", "LPs", "seconds"]
    rows, facts = [], []
    for family, fam in lists.groupby("family", sort=False):
        for key, name in S6_LISTS:
            part = fam[fam["list"] == key]
            good = part[part["guesses"] > 0]
            reference = fine.reindex(pd.MultiIndex.from_frame(good[index])).to_numpy()
            level = int((good["fs_cost"].to_numpy() <= reference * (1 + TOL)).sum())
            rows.append([FAMILY_NAME[family], name, fmt(part["guesses"].mean(), 1), str(int((part["guesses"] == 0).sum())),
                         med_mean(good["gap"])] + ([] if same else [med_mean(good["fs_gap"])])
                        + [f"{level} of {len(part)}", fmt(good["lps"].mean(), 0), fmt(good["seconds"].mean(), 3)])
        rows.append([])
    if same:
        facts.append("With budget 0 the cover that is cheapest in the reduced instance has the smallest objective value "
                     "on every instance and list: the two ways of ranking the covers coincide.")
    curve = d[d["kind"] == "curve"].copy()
    curve["x"] = curve["theta"] / curve["opt"]
    header2 = ["family", "$n$", "instances", "lowest / OPT", "highest / OPT", "best (\\%)", "within 1\\% (\\%)",
               "all below", "all above"]
    rows2, stats = [], []
    for key, part in curve.groupby(index, sort=False):
        best = part["fs_cost"].min()
        good = part[part["fs_cost"] <= best * (1 + TOL)]
        near = part[part["fs_cost"] <= best * 1.01]
        stats.append(dict(zip(index, key), low=good["x"].min(), high=good["x"].max(), share=100 * len(good) / len(part),
                          near=100 * len(near) / len(part), guesses=len(part), span=part["x"].max() / part["x"].min()))
    stats = pd.DataFrame(stats)
    quart = lambda x: f"{fmt(x.median(), 2)} ({fmt(x.quantile(0.25), 2)}--{fmt(x.quantile(0.75), 2)})"  # noqa: E731
    at_opt = lists[lists["list"] == "opt"].set_index(index)["fs_cost"]
    for family, fam in stats.groupby("family", sort=False):
        groups = [(str(n), part) for n, part in fam.groupby("n")] + [("all", fam)]
        for label, part in groups:
            # all best guesses below the optimum / all above it (more than one step of the grid)
            rows2.append([FAMILY_NAME[family], label, str(len(part)), quart(part["low"]), quart(part["high"]),
                          fmt(part["share"].mean(), 0), fmt(part["near"].mean(), 0),
                          str(int((part["high"] * 1.05 < 1 - TOL).sum())), str(int((part["low"] > 1.05).sum()))])
        rows2.append([])
        keys = pd.MultiIndex.from_frame(fam[index])
        best_fine, with_opt = fine.reindex(keys).to_numpy(), at_opt.reindex(keys).to_numpy()
        facts.append(
            f"Family {FAMILY_NAME[family]} ({len(fam)} instances): the single guess OPT attains the best value of the fine grid on "
            f"{int((with_opt <= best_fine * (1 + TOL)).sum())} and is cheaper on {int((with_opt < best_fine * (1 - TOL)).sum())}; "
            f"a best guess lies below OPT on {int((fam['low'] < 1 - TOL).sum())}; guesses of the fine grid: median "
            f"{fmt(fam['guesses'].median(), 0)}, median ratio of the largest to the smallest {fmt(fam['span'].median(), 1)}; "
            f"median of lb / OPT {fmt((d[d['kind'] == 'list'].groupby(index)['lb'].first() / d[d['kind'] == 'list'].groupby(index)['opt'].first()).loc[family].median(), 2)}, "
            f"of ub / OPT {fmt((d[d['kind'] == 'list'].groupby(index)['ub'].first() / d[d['kind'] == 'list'].groupby(index)['opt'].first()).loc[family].median(), 2)}, "
            f"of LP value / OPT {fmt((d[d['kind'] == 'list'].groupby(index)['lp_value'].first() / d[d['kind'] == 'list'].groupby(index)['opt'].first()).loc[family].median(), 2)}")
    # the objective value as a function of the guess: bands of guess / OPT
    curve["gap"] = 100.0 * (curve["fs_cost"] / curve["opt"] - 1.0)
    edges = [0.0, 0.35, 0.5, 0.7, 0.9, 1.1, 1.4, 2.0, np.inf]
    labels = ["below $0.35$", "$0.35$--$0.5$", "$0.5$--$0.7$", "$0.7$--$0.9$", "$0.9$--$1.1$", "$1.1$--$1.4$", "$1.4$--$2$",
              "above $2$"]
    curve["band"] = pd.cut(curve["x"], edges, labels=labels)
    header3 = ["guess / OPT"]
    columns = []
    for family, fam in curve.groupby("family", sort=False):
        per = fam.groupby(index + ["band"], observed=True)["gap"].agg(["mean", "min"]).reset_index()
        by = per.groupby("band", observed=False).agg(instances=("mean", "size"), typical=("mean", "mean"), best=("min", "mean"))
        header3 += [f"{FAMILY_NAME[family]}: instances", "a guess", "best guess"]
        columns.append([[str(int(by.loc[b, "instances"])), fmt(by.loc[b, "typical"], 1), fmt(by.loc[b, "best"], 1)] for b in labels])

        def shape(p):
            v = p.sort_values("theta")["fs_cost"].to_numpy()
            dv, tol = np.diff(v), 1e-9 * max(v.max(), 1.0)
            return pd.Series(dict(distinct=len(np.unique(np.round(v / v.min(), 9))), up=int((dv > tol).sum()),
                                  down=int((dv < -tol).sum()), spread=v.max() / v.min()))

        shapes = fam.groupby(index).apply(shape)
        near = fam[(fam["x"] >= 0.9) & (fam["x"] <= 1.1)].groupby(index)["gap"].agg(["min", "max", "size"])
        facts.append(
            f"Family {FAMILY_NAME[family]}, fine grid: distinct objective values along the grid: median {fmt(shapes['distinct'].median(), 1)}; "
            f"the value rises {fmt(shapes['up'].median(), 0)} times and falls {fmt(shapes['down'].median(), 0)} times as the guess "
            f"grows (medians); largest / smallest value along the grid: median {fmt(shapes['spread'].median(), 2)}; guesses within "
            f"10% of OPT ({fmt(near['size'].mean(), 1)} per instance, {len(near)} instances): mean gap of the best {fmt(near['min'].mean(), 1)}, "
            f"of the worst {fmt(near['max'].mean(), 1)}; mean gap of the best guess of the grid {fmt(fam.groupby(index)['gap'].min().mean(), 2)}")
        # what the lower part of the range contributes
        parts = []
        for cut in (0.5, 0.7):
            lost, share, loss = 0, [], []
            for _, p in fam.groupby(index):
                best, upper = p["fs_cost"].min(), p[p["x"] >= cut]["fs_cost"].min()
                lost += int(not upper <= best * (1 + TOL))
                share.append((p["x"] < cut).mean())
                loss.append(100.0 * (upper / best - 1.0))
            parts.append(f"guesses below {cut} OPT are {fmt(100 * np.mean(share), 0)}% of the grid; without them the best value is "
                         f"lost on {lost} instances (mean loss {fmt(np.mean(loss), 2)}%)")
        facts.append(f"Family {FAMILY_NAME[family]}, fine grid: " + "; ".join(parts))
    rows3 = [[label] + [cell for column in columns for cell in column[i]] for i, label in enumerate(labels)]
    return (header, rows[:-1]), (header2, rows2[:-1]), facts, (header3, rows3)


# --------------------------------------------------------------------------- S7: the analysis in situ
def s7_table():
    d = read("s7_in_situ.csv")
    if d is None:
        return None
    d["ratio"] = d["cost"] / d["opt"]
    d["bound_ratio"] = d["bound"] / d["opt"]
    names = {"thesis": "T", "algorithm7": "A", "planted": "planted"}
    labels = {"0.0": "$0$", "0.25": "$\\tfrac14$", "1.0": "$1$", "theory": "$A^\\star$"}
    d["f_lp_scale"] = d["f_lp"] / d["scales"]  # Lemma 3.2 without the factor L of its pigeonhole argument
    header = ["family", "budget", "rounds", "cost", "bound", "$\\tilde{A}$", "progress", "$\\sum b/u$", "$H(k)$",
              "LP", "LP$/L$", "degree", "red", "coverage", "rounding"]
    rows, facts = [], []
    for family, fam in d.groupby("family", sort=False):
        for budget, part in fam.groupby("budget", sort=False):
            med = part.median(numeric_only=True)
            row = [names[family], labels[str(budget)], fmt(med["rounds"], 0), fmt(med["ratio"], 2), fmt(med["bound_ratio"], 0)]
            if (part["rounds_with_factors"] > 0).mean() >= 0.5:
                row += [fmt(med["a_tilde"], 1), fmt(med["max_ratio"], 2), fmt(med["harmonic_used"], 2), fmt(med["harmonic"], 2)]
                row += [fmt(med[c], 2) for c in ("f_lp", "f_lp_scale", "f_degree", "f_red", "f_cover", "f_derand")]
            else:  # most runs have no round with red weight: the quotients are not defined
                row += ["--", "--", fmt(med["harmonic_used"], 2), fmt(med["harmonic"], 2)] + ["--"] * 6
            rows.append(row)
        rows.append([])
        zero = fam[fam["budget"].astype(str) == "0.0"]
        facts.append(
            f"{names[family]} ({len(zero)} instances), budget 0: largest progress ratio over all runs {fmt(zero['max_ratio'].max(), 2)}; "
            f"smallest A~ {fmt(zero['a_tilde'].min(), 1)}; runs with a progress ratio above 1: {int((zero['max_ratio'] > 1 + 1e-9).sum())}; "
            f"largest cost/OPT {fmt(zero['ratio'].max(), 2)}; share of the cost in rounds / light sets (means): "
            f"{fmt((zero['round_weight'] / zero['certified']).mean(), 2)} / {fmt((zero['light'] / zero['certified']).mean(), 2)}; "
            f"median L {fmt(zero['scales'].median(), 0)}; rounds with two or more sets (share of rounds) "
            f"{fmt(100 * zero['multi_set_rounds'].sum() / max(zero['rounds'].sum(), 1), 0)}%; "
            f"smallest factors over runs: LP {fmt(zero['f_lp'].min(), 2)}, LP/L {fmt(zero['f_lp_scale'].min(), 2)}, "
            f"degree {fmt(zero['f_degree'].min(), 2)}; median over runs of the product of the five factors "
            f"{fmt(zero[['f_lp', 'f_degree', 'f_red', 'f_cover', 'f_derand']].prod(axis=1, skipna=False).median(), 0)}; "
            f"median over runs of A~ / largest progress ratio {fmt((zero['a_tilde'] / zero['max_ratio']).median(), 0)}")
        factors = ["f_lp", "f_degree", "f_red", "f_cover", "f_derand"]
        logs = np.log(zero[factors].dropna())
        share = logs.div(logs.sum(axis=1), axis=0).mean()
        scale_share = (np.log(zero.loc[logs.index, "scales"]) / logs.sum(axis=1)).mean()
        facts.append(
            f"{names[family]}, budget 0: mean share of each factor in the logarithm of the slack: LP {fmt(100 * share['f_lp'], 0)}% "
            f"(of which the factor L {fmt(100 * scale_share, 0)}%), degree {fmt(100 * share['f_degree'], 0)}%, red "
            f"{fmt(100 * share['f_red'], 0)}%, coverage {fmt(100 * share['f_cover'], 0)}%, rounding {fmt(100 * share['f_derand'], 0)}%; "
            f"mean cost/OPT by budget: " + ", ".join(
                f"{b}: {fmt(x, 2)}" for b, x in fam.groupby("budget", sort=False)["ratio"].mean().items())
            + "; median excluded weight / OPT by budget: " + ", ".join(
                f"{b}: {fmt(x, 2)}" for b, x in fam.groupby("budget", sort=False).apply(
                    lambda x: (x["excluded"] / x["opt"]).median()).items()))
        with_rounds = zero[zero["rounds_with_factors"] > 0]
        exact = int(((with_rounds["f_cover"] - 1.0 / (1.0 - 1.0 / np.e)).abs() < 1e-6).sum())
        facts.append(
            f"{names[family]}, budget 0: runs in which the coverage factor is 1 / (1 - 1/e) in every round: "
            f"{exact} of {len(with_rounds)}; median of (sum of b/u) / H(k): {fmt((zero['harmonic_used'] / zero['harmonic']).median(), 2)}, "
            f"largest {fmt((zero['harmonic_used'] / zero['harmonic']).max(), 2)}; median of bound / cost: "
            f"{fmt((zero['bound'] / zero['cost']).median(), 0)}")
        theory = fam[fam["budget"].astype(str) == "theory"]
        facts.append(f"{names[family]}, budget A*: median of bound / cost {fmt((theory['bound'] / theory['cost']).median(), 1)}; "
                     f"excluded weight / (A* Theta): median {fmt((theory['excluded'] / (theory['budget_value'] * theory['opt'])).median(), 3)}, "
                     f"largest {fmt((theory['excluded'] / (theory['budget_value'] * theory['opt'])).max(), 3)}")
        facts.append(f"{names[family]}, budget A*: runs without a round {int((theory['rounds'] == 0).sum())} of {len(theory)}; "
                     f"linear programs {int(theory['lps'].sum())}; median excluded weight / OPT "
                     f"{fmt((theory['excluded'] / theory['opt']).median(), 2)}; median A* {fmt(theory['budget_value'].median(), 1)}; "
                     f"largest cost/OPT {fmt(theory['ratio'].max(), 2)}")
    facts.append(f"All families: {len(d)} runs, {int(d['rounds'].sum())} rounds, of which {int(d['rounds_with_factors'].sum())} with "
                 f"red weight; {int(d['lps'].sum())} linear programs; largest progress ratio {fmt(d['max_ratio'].max(), 2)}; "
                 f"smallest A~ of a run with a round {fmt(d[d['rounds'] > 0]['a_tilde'].min(), 1)}; smallest A~ / largest progress "
                 f"ratio of a run {fmt((d[d['rounds_with_factors'] > 0]['a_tilde'] / d[d['rounds_with_factors'] > 0]['max_ratio']).min(), 1)}")
    return header, rows[:-1], facts


# --------------------------------------------------------------------------- S9: anytime behaviour
BUDGET_LABEL = {"b0": "0", "b025": "1/4", "b1": "1", "bth": "A*"}


def s9_anytime_table():
    d = read("s9_anytime.csv")
    if d is None:
        return None
    index = ["family", "n", "scenarios", "rep"]
    rank = {"b0": 0, "b025": 1, "b1": 2, "bth": 3}
    orders = {  # "as run": guesses increasing, the four budgets at every guess
        "as run": lambda p: p.sort_values("run"),
        "guesses decreasing": lambda p: p.sort_values(["theta", "run"], ascending=[False, True]),
        "budget by budget": lambda p: p.assign(r=p["budget"].map(rank)).sort_values(["r", "theta"]),
        "budget by budget, decreasing": lambda p: p.assign(r=p["budget"].map(rank)).sort_values(["r", "theta"], ascending=[True, False]),
        "$A^\\star$ first, then decreasing": lambda p: p.assign(r=(p["budget"].map(rank) + 1) % 4).sort_values(
            ["r", "theta"], ascending=[True, False]),
    }
    shares = (0.1, 0.25, 0.5, 1.0)
    header = ["family", "order"] + [f"{int(100 * s)}\\,\\%" for s in shares] + ["time to final (\\%)", "within 1\\,\\% (\\%)"]
    records = []
    for key, part in d.groupby(index, sort=False):
        total, final = part["seconds"].sum(), part["fs_cost"].min()
        opt = part["opt"].iloc[0]
        for name, order in orders.items():
            p = order(part)
            t = p["seconds"].cumsum().to_numpy() / total
            best = np.minimum.accumulate(p["fs_cost"].to_numpy())
            rec = dict(zip(index, key), order=name)
            for s in shares:
                done = best[t <= s + 1e-12]
                rec[f"gap{s}"] = 100.0 * (done[-1] / opt - 1.0) if len(done) else np.nan
            rec["to_final"] = 100.0 * t[np.argmax(best <= final * (1 + 1e-12))]
            rec["to_1"] = 100.0 * t[np.argmax(best <= final * 1.01)]
            records.append(rec)
    r = pd.DataFrame(records)
    rows, facts = [], []
    for family, fam in r.groupby("family", sort=False):
        for name in orders:
            part = fam[fam["order"] == name]
            cells = []
            for s in shares:
                col = part[f"gap{s}"]
                cells.append(fmt(col.mean(), 1) + ("" if col.notna().all() else f" [{int(col.notna().sum())}]"))
            rows.append([FAMILY_NAME[family], name] + cells + [fmt(part["to_final"].mean(), 0), fmt(part["to_1"].mean(), 0)])
        rows.append([])
        one = d[d["family"] == family].groupby(index).first()
        facts.append(f"Family {FAMILY_NAME[family]} ({len(one)} instances): mean gap of GREEDY {fmt(100 * (one['greedy_cost'] / one['opt'] - 1).mean(), 1)}, "
                     f"LP-RBSC {fmt(100 * (one['lp_cost'] / one['opt'] - 1).mean(), 1)}, threshold {fmt(100 * (one['threshold_cost'] / one['opt'] - 1).mean(), 1)}; "
                     f"runs per instance: mean {fmt(d[d['family'] == family].groupby(index).size().mean(), 0)}; seconds per instance: median "
                     f"{fmt(d[d['family'] == family].groupby(index)['seconds'].sum().median(), 2)}; share of the time spent in runs of budget A*: "
                     f"{fmt(100 * d[(d['family'] == family) & (d['budget'] == 'bth')]['seconds'].sum() / d[d['family'] == family]['seconds'].sum(), 1)}%")
        part = d[d["family"] == family]
        groups = part.groupby(index)
        opt, seconds = groups["opt"].first(), groups["seconds"].sum()
        steps = []
        for budgets in (["b0"], ["b0", "b025"], ["b0", "b025", "b1"], ["b0", "b025", "b1", "bth"]):
            sub = part[part["budget"].isin(budgets)]
            gap = 100 * (sub.groupby(index)["fs_cost"].min() / opt - 1).mean()
            share = 100 * (sub.groupby(index)["seconds"].sum() / seconds).mean()
            steps.append(f"{' + '.join(BUDGET_LABEL[b] for b in budgets)}: gap {fmt(gap, 2)} after {fmt(share, 0)}% of the time")

        def upper_half(p):
            thetas = np.sort(p["theta"].unique())
            return p[p["theta"] >= thetas[len(thetas) // 2]]["seconds"].sum() / p["seconds"].sum()

        facts.append(f"Family {FAMILY_NAME[family]}, budgets in turn (mean gap of the best objective value, mean share of the time): "
                     + "; ".join(steps) + f"; mean share of the time spent on the upper half of the guesses: "
                     f"{fmt(100 * np.mean([upper_half(p) for _, p in groups]), 0)}%; seconds per instance: mean "
                     f"{fmt(seconds.mean(), 2)}, largest {fmt(seconds.max(), 1)}")
        star = part[part["budget"] == "bth"]
        others = part[part["budget"] != "bth"].groupby(index)["fs_cost"].min()
        improved = int((groups["fs_cost"].min() < others * (1 - 1e-12)).sum())
        facts.append(f"Family {FAMILY_NAME[family]}: the {len(star)} runs with budget A* solve {int(star['lps'].sum())} linear programs "
                     f"and improve the best objective value on {improved} of the {len(others)} instances")
    return header, rows[:-1], facts


# --------------------------------------------------------------------------- output
# --------------------------------------------------------------------------- totals over the studies
def overall_facts() -> list[str]:
    """Totals over the studies, for the concluding subsection of the write-up."""
    facts = []
    d = read("theory_budget_inspection.csv")
    if d is not None:
        parts = [(f"S{study[1:]}", part) for study, part in d.groupby("study", sort=True)] + [("all", d)]
        facts.append(
            "the configuration A* (inspect_theory_budget.py), by study: instances / linear programs / runs with a positive budget / "
            "of these, runs that make no round and return every set that the guess keeps / largest share of a positive budget "
            "A* Theta that a run excludes: "
            + "; ".join(f"{name}: {len(part)} / {int(part['lps'].sum())} / {int(part['positive'].sum())} / "
                        f"{int(part['positive_all_kept'].sum())} / {fmt(100 * part['budget_used'].max(), 0)}%" for name, part in parts))
    grids = []
    for name, file in (("S1", "s1_many_sets.csv"), ("S2", "s2_planted.csv"), ("S4", "s4_robust.csv"), ("S8", "s8_penalties.csv")):
        g = read(file)
        if g is not None:
            grids.append((name, g[g["algorithm"] == "cmvgrid"]))
    if grids:
        counts = []
        for name, g in grids + [("all", pd.concat([g for _, g in grids]))]:
            have = g[np.isfinite(g["bth_cost"])]
            others = have[["b0_cost", "b025_cost", "b1_cost"]].min(axis=1)
            cheaper, equal, dearer = versus(have["bth_cost"], others)
            counts.append(f"{name}: {len(g)} / {len(have)} / {cheaper} / {equal} / {dearer}")
        facts.append(
            "the grid configuration, by study: instances / instances with a run with a positive budget of the theorem / of these, "
            "instances on which the cheapest cover of such runs is cheaper than / as cheap as / dearer than the cheapest cover of "
            "the budgets 0, 1/4 and 1 (cost in the reduced instance): " + "; ".join(counts))
    return facts


def main() -> None:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tex-dir", type=Path, default=None)
    parser.add_argument("--results", type=Path, default=RESULTS, help="directory of the result files")
    parser.add_argument("--summary", type=Path, default=None, help="default: summary_followup.md in the results directory")
    args = parser.parse_args()
    RESULTS = args.results
    if args.summary is None:
        args.summary = RESULTS / "summary_followup.md"
    tables: dict[str, tuple] = {}   # name -> (header, rows)
    notes: dict[str, str] = {}
    facts: dict[str, list[str]] = {}
    left: dict[str, int] = {}       # number of left-aligned columns

    tex_rows: dict[str, list] = {}  # rows of the LaTeX table where they differ from those of the summary

    tex_header: dict[str, tuple] = {}  # (header, number of left-aligned columns) of the LaTeX table where they differ

    def add(name, table, note, n_left=1, table_facts=None, rows_for_tex=None, header_for_tex=None):
        tables[name], notes[name], left[name] = table, note, n_left
        if table_facts:
            facts[name] = table_facts
        if rows_for_tex is not None:
            tex_rows[name] = rows_for_tex
        if header_for_tex is not None:
            tex_header[name] = header_for_tex

    def twenty_scenarios(rows):
        """The rows with 20 scenarios, without that column's variation: a rule between (family, problem) blocks."""
        kept = [r for r in rows if r and r[2] == "20"]
        out = []
        for i, r in enumerate(kept):
            if i and r[:2] != kept[i - 1][:2]:
                out.append([])
            out.append(r)
        return out

    s1 = s1_tables()
    if s1 is not None:
        add("s1_ratios", s1[0], "S1, many first-stage sets: mean cost divided by the best known cost.  optimum: instances whose optimum "
            "is known; bound: mean of best known cost / lower bound.  Family T is the chapter's, S the sparse one.", 2, s1[3])
        add("s1_lps", s1[1], "S1, the grid configuration of Algorithm 1: means of the number of covers, of linear programs solved, of "
            "rounds and of the number of sets of the bundle of a round; the largest bundle; median seconds of the grid, of LP-RBSC "
            "and of GREEDY-RBSC.  (The LaTeX table has the rows with 20 scenarios only.)", 2, rows_for_tex=twenty_scenarios(s1[1][1]))
        add("s1_budgets", s1[2], "S1, the grid by exclusion budget: mean of (smallest objective value of the budget over the guesses) / "
            "(best known cost), and the number of instances on which the better of the budgets 1/4 and 1 is cheaper than, equal to, "
            "dearer than budget 0.  (The LaTeX table has the rows with 20 scenarios only.)", 2, rows_for_tex=twenty_scenarios(s1[2][1]))
    s2 = s2_tables()
    if s2 is not None:
        short = {"stochastic+penalties": "stoch.\\ + pen."}  # the LaTeX table is narrower: short labels, "5/5" for "5 of 5"
        narrow = [[short.get(r[0], r[0]), r[1], r[2], r[3].replace(" of ", "/")] + r[4:] if r else r for r in s2[0][1]]
        add("s2_planted", s2[0], "S2, planted instances: mean (largest) cost divided by the best known cost.  optimum: instances solved "
            "to optimality by the extensive form within the time limit; best / planted: mean of best known cost / cost of the planted "
            "solution; + / -: instances on which the grid is cheaper / dearer than GREEDY-RBSC.", 1, s2[2], rows_for_tex=narrow)
        add("s2_budgets", s2[1], "S2, the grid by exclusion budget: mean of (smallest objective value of the budget) / (best known cost), "
            "and the number of instances on which the better of the budgets 1/4 and 1 is cheaper than, equal to, dearer than budget 0.")
    covers = s2_cover_table()
    if covers is not None:
        add("s2_covers", covers[:2], "S2, the covers on three planted instances: GREEDY-RBSC, and single runs of Algorithm 1 with the "
            "guess given as a multiple of the cost of the planted solution.  excluded: vertices that the run excludes; of the "
            "clique: those of them that are vertices of the clique; edges: first-stage sets of the cover; in the clique: those that are edges of the planted clique; outside: "
            "vertices outside the clique that the edges contain; penalty sets: penalty sets of the cover; cost / planted: objective "
            "value of the decision divided by the cost of the planted solution; rounds: rounds of the run; stars: rounds that "
            "select two sets or more, which are edges through one vertex; centre in the clique: stars whose common vertex is a "
            "vertex of the clique; into excluded: stars all of whose edges join the common vertex to an excluded vertex; first "
            "rounds: number of sets selected by each of the first five rounds and, in brackets, how many of them are edges of "
            "the clique.", 3, covers[2],
            # the LaTeX table: one column for the instance, short headers, without the columns on the rounds
            rows_for_tex=[[f"{r[0]}, {r[1]}"] + r[2:12] if r else r for r in covers[1]],
            header_for_tex=(["instance", "algorithm", "guess", "budget", "excluded", "(clique)", "edges", "(clique)", "outside",
                             "penalty sets", "cost"], 2))
    full = load_full()
    if full:
        t = s3_gap_table(full)
        add("s3_gaps", t[:2], "S3, all 600 instances of each family: median (mean) optimality gap in percent.  pilot: the 200 instances "
            "of the pilot; held out: the other 400.", 2, t[2])
        add("s3_summary", s3_summary_table(full), "S3: share of instances solved to optimality, largest gap, and head-to-head counts "
            "against the grid.", 3)
    s4 = s4_table()
    if s4 is not None:
        add("s4_robust", s4[:2], "S4, the robust problem: median (mean) optimality gap in percent, 40 instances per row (200 in the rows "
            "'all').", 2, s4[2])
    s5 = s5_table()
    if s5 is not None:
        add("s5_two_stage", s5[:2], "S5, random two-stage instances with ten scenarios: mean cost divided by the best known cost over 15 "
            "instances per row (five seeds, three values of sigma); proved: instances whose optimum the mixed-integer program "
            "proved; last rows: all cells, by sigma.", 1, s5[2])
    s6 = s6_tables()
    if s6 is not None:
        add("s6_lists", s6[0], "S6, lists of guesses with budget 0: mean number of guesses that give a cover, number of instances on "
            "which none does, median (mean) gap of the cover that is cheapest in the reduced instance, number of instances on "
            "which the list attains the best objective value of the finest grid, mean number of linear programs and mean seconds.",
            2, s6[2])
        add("s6_curve", s6[1], "S6, fine grid of guesses (factor 1.05, budget 0): median (quartiles) of the lowest and of the highest "
            "guess that gives the best objective value of the grid, divided by the optimum; share of the guesses that give the best "
            "value, and a value within 1% of it; number of instances on which every best guess is more than one step of the grid "
            "below the optimum, and above it.", 2)
        add("s6_profile", s6[3], "S6, fine grid of guesses (factor 1.05, budget 0): the gap by band of guess / OPT.  instances: "
            "instances with a guess in the band that gives a cover; a guess: mean over these instances of the mean gap (%) of the "
            "guesses in the band; best guess: mean of the smallest gap in the band.")
    s7 = s7_table()
    if s7 is not None:
        add("s7_in_situ", s7[:2], "S7, Algorithm 1 with the guess equal to the optimum: medians over the instances.  cost and bound are "
            "divided by the optimum; progress: largest w u / (Theta b) of a round; the last columns are the geometric means over "
            "the rounds of the factors by which the inequalities of the analysis are slack (LP/L: the factor of the linear "
            "program divided by the number of scales).  A dash: fewer than half of the runs have a round with red weight.", 2, s7[2])
    s8 = s8_tables()
    if s8 is not None:
        add("s8_penalties", s8[0], "S8, equal scenario probabilities, 60 instances per row: penalty as a multiple of the average number of "
            "red elements of a set (the chapter uses 2); none: share (%) of instances whose optimum selects no set; sets: mean number of "
            "sets in the optimum; mean optimality gap in percent; + / -: instances on which the better of the budgets 1/4 and 1 is "
            "cheaper / dearer than budget 0.", 2, s8[2])
        add("s8_probabilities", s8[1], "S8, by scenario probabilities (equal, proportional to u, to u^3): mean optimality gap in percent "
            "for the chapter's penalty (60 instances) and over the five penalties (300).", 3)
    if full:
        t = s9_portfolio_table(full)
        add("s9_portfolio", t[:2], "S9, portfolio on the 600 instances of each family: mean gap (%) of each algorithm; number of instances "
            "on which it attains the smallest cost of the four, and on which no other does; mean gap of the best of the other three, "
            "and how much that exceeds the mean gap of the best of the four.", 2, t[2])
    s9 = s9_anytime_table()
    if s9 is not None:
        add("s9_anytime", s9[:2], "S9, the grid as an anytime method: mean gap (%) of the best objective value found after a share of the "
            "total time, for five orders of the runs [number of instances with a cover by then, if not all; the mean is over "
            "those]; mean share of the time after which the final value, and a value within 1% of it, is reached.  'as run': "
            "guesses increasing, the four budgets at every guess; 'budget by budget': budgets 0, 1/4, 1, A*, guesses "
            "increasing within a budget.", 2, s9[2])

    summary = ["# Results of the follow-up studies S1 to S9", ""]
    clean = lambda c: (c.replace("\\_", "_").replace("\\,", "").replace("\\%", "%").replace("\\fix{}", "SRBSC-FIX")  # noqa: E731
                       .replace("\\rr{}", "RRBSC").replace("\\tfrac14", "1/4").replace("^\\star", "*").replace("\\tilde{A}", "A~")
                       .replace("\\sum", "sum").replace("\\xi", "xi").replace("\\Xi", "Xi").replace("\\sigma", "sigma")
                       .replace("$", "").replace("{", "").replace("}", ""))
    for name, (header, rows) in tables.items():
        summary += [f"## {name}", "", notes[name], "", markdown_table([clean(h) for h in header], [[clean(c) for c in r] for r in rows])]
        if name in facts:
            summary += ["Facts:", ""] + [f"* {clean(line)}" for line in facts[name]] + [""]
        if args.tex_dir is not None:
            args.tex_dir.mkdir(parents=True, exist_ok=True)
            head, n_left = tex_header.get(name, (header, left[name]))
            align = "@{}" + "l" * n_left + "r" * (len(head) - n_left) + "@{}"
            (args.tex_dir / f"{name}.tex").write_text(latex_table(head, tex_rows.get(name, rows), align))
    overall = overall_facts()
    if overall:
        summary += ["## across the studies", "", "Facts:", ""] + [f"* {line}" for line in overall] + [""]
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text("\n".join(summary))
    print("\n".join(summary))


if __name__ == "__main__":
    main()
