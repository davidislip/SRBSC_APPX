"""Turn the result files of the pilot into a summary (Markdown) and LaTeX tables.

    python experiments/make_report.py --tex-dir "../../phd-thesis/3. rbsc_appx_cmv/tables"

writes ``results/summary.md`` (or the file given with ``--summary``) and, when ``--tex-dir``
is given, one ``.tex`` file per table.  Every number in the write-up of the study comes from
these tables.  Numbers are rounded half up.
"""
from __future__ import annotations

import argparse
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TOL = 1e-9
MARKDOWN_ONLY = {"pilot_covers", "lazy_eager"}  # tables of the summary whose content the write-up gives in its text
FAMILY_NAME = {"thesis": "T", "algorithm7": "A"}
METHODS = [  # (column in the pilot files, heading)
    ("lp_cost", "LP-RBSC"),
    ("greedy_cost", "GREEDY-RBSC"),
    ("threshold_cost", "threshold"),
    ("best3_cost", "best of the three"),
    ("cmv0_cost", "CMV, coarse"),
    ("cmvgrid_cost", "CMV, grid"),
]


def load_pilot(family: str) -> pd.DataFrame:
    d = pd.read_csv(RESULTS / f"pilot_{family}.csv", float_precision="round_trip")
    d["best3_cost"] = d[["lp_cost", "greedy_cost", "threshold_cost"]].min(axis=1)
    # when no set shares a red element the budget of the analysis is 0 and its runs are those of budget 0
    theory = d["cmvgrid_bth_cost"]
    d["cmvgrid_bth_cost"] = theory.where(np.isfinite(theory), d["cmvgrid_b0_cost"])
    return d


def gaps(d: pd.DataFrame, columns) -> pd.DataFrame:
    return pd.DataFrame({c: 100.0 * (d[c] / d["opt"] - 1.0) for c in columns})


def fmt(x: float, digits: int = 1) -> str:
    """``x`` with ``digits`` decimals, halves rounded up (``round`` and ``format`` round them to even)."""
    x = float(x)
    if not np.isfinite(x):
        return str(x)
    text = str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def latex_table(header: list[str], rows: list[list[str]], align: str) -> str:
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" if r else "\\midrule" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows if r]
    return "\n".join(out) + "\n"


def pilot_gap_table(families: dict[str, pd.DataFrame]):
    header = ["family", "$n$"] + [h for _, h in METHODS]
    rows: list[list[str]] = []
    for family, d in families.items():
        g = gaps(d, [c for c, _ in METHODS])
        for n, part in g.groupby(d["n"]):
            rows.append([FAMILY_NAME[family], str(n)] + [f"{fmt(part[c].median())} ({fmt(part[c].mean())})" for c, _ in METHODS])
        rows.append([FAMILY_NAME[family], "all"] + [f"{fmt(g[c].median())} ({fmt(g[c].mean())})" for c, _ in METHODS])
        rows.append([])
    return header, rows[:-1]


def pilot_summary_table(families: dict[str, pd.DataFrame]):
    header = ["family", "method", "optimal (\\%)", "max gap (\\%)", "CMV grid better", "tie", "CMV grid worse"]
    rows: list[list[str]] = []
    for family, d in families.items():
        g = gaps(d, [c for c, _ in METHODS])
        for c, name in METHODS:
            row = [FAMILY_NAME[family], name, fmt(100 * (g[c] <= 1e-6).mean(), 0), fmt(g[c].max())]
            if c == "cmvgrid_cost":
                row += ["", "", ""]
            else:
                x, y = d["cmvgrid_cost"], d[c]
                row += [str(int((x < y - TOL).sum())), str(int((abs(x - y) <= TOL).sum())), str(int((x > y + TOL).sum()))]
            rows.append(row)
        rows.append([])
    return header, rows[:-1]


def pilot_time_table(families: dict[str, pd.DataFrame]):
    header = ["family", "$n$", "LP-RBSC", "GREEDY-RBSC", "CMV, coarse", "CMV, grid", "LPs (coarse)", "LPs (grid)"]
    rows: list[list[str]] = []
    for family, d in families.items():
        for n, part in d.groupby("n"):
            rows.append([FAMILY_NAME[family], str(n), fmt(part["time_lp"].median(), 3), fmt(part["time_greedy"].median(), 3),
                         fmt(part["time_cmv0"].median(), 3), fmt(part["time_cmvgrid"].median(), 3),
                         fmt(part["cmv0_lps"].median(), 0), fmt(part["cmvgrid_lps"].median(), 0)])
        rows.append([])
    return header, rows[:-1]


def budget_table(families: dict[str, pd.DataFrame]):
    header = ["family", "$A = 0$", "$A = 1/4$", "$A = 1$", "$A = A^\\star$", "attain the minimum", "positive better / worse"]
    rows = []
    for family, d in families.items():
        cols = ["cmvgrid_b0_cost", "cmvgrid_b025_cost", "cmvgrid_b1_cost", "cmvgrid_bth_cost"]
        g = gaps(d, cols)
        smallest = d[cols].min(axis=1)
        counts = [int((d[c] <= smallest + TOL).sum()) for c in cols]  # ties count for every budget that attains the minimum
        positive = d[cols[1:]].min(axis=1)
        versus = [int((positive < d[cols[0]] - TOL).sum()), int((positive > d[cols[0]] + TOL).sum())]
        rows.append([FAMILY_NAME[family]] + [f"{fmt(g[c].median())} ({fmt(g[c].mean())})" for c in cols]
                    + [" / ".join(map(str, counts)), " / ".join(map(str, versus))])
    return header, rows


def covers_table(families: dict[str, pd.DataFrame]):
    """How many covers each method chooses from (smallest, median, largest number over the instances)."""
    header = ["family", "LP-RBSC", "threshold rule", "GREEDY-RBSC", "CMV, coarse", "CMV, grid"]
    rows = []
    for family, d in families.items():
        if "greedy_n_covers" not in d:
            continue
        spread = lambda c: f"{int(d[c].min())} / {fmt(d[c].median(), 0)} / {int(d[c].max())}"  # noqa: E731
        rows.append([FAMILY_NAME[family], "1", "1", spread("greedy_n_covers"), spread("cmv0_runs"), spread("cmvgrid_runs")])
    return header, rows


def families_table():
    d = pd.read_csv(RESULTS / "structured_families.csv")
    order = ["greedy", "lp", "threshold", "cmv0", "cmvgrid"]
    header = ["family", "$n$", "$N$", "GREEDY-RBSC", "LP-RBSC", "threshold", "CMV, coarse", "CMV, grid"]
    rows = []
    for (family, scale, n, big_n), part in d.groupby(["family", "scale", "n", "N"], dropna=False, sort=False):
        label = "threshold-tight" if family == "threshold-tight" else ("greedy-tight" if scale == 1 else "halved penalties")
        ratio = part.set_index("algorithm")["ratio"]
        rows.append([label, str(n), str(big_n)] + [fmt(ratio[a], 2) for a in order])
    return header, rows


def planted_table():
    d = pd.read_csv(RESULTS / "structured_planted.csv")
    order = ["greedy", "lp", "threshold", "cmv0", "cmvgrid"]
    header = ["vertices", "sets", "blue", "optimum", "GREEDY-RBSC", "LP-RBSC", "threshold", "CMV, coarse", "CMV, grid"]
    rows = []
    for (v, planted, blues), part in d.groupby(["vertices", "planted", "blues"]):
        one = part[part["algorithm"] == "greedy"]
        mean = part.groupby("algorithm")["ratio"].mean()
        worst = part.groupby("algorithm")["ratio"].max()
        rows.append([str(v), fmt(one["sets"].mean(), 0), str(blues), fmt(one["opt"].mean(), 1)]
                    + [f"{fmt(mean[a], 2)} ({fmt(worst[a], 2)})" for a in order])
    proved = bool(d["opt_proved"].all())
    return header, rows, proved


def planted_budget_table():
    """The grid configuration on the planted instances, budget by budget (guesses spaced by 1.25)."""
    d = pd.read_csv(RESULTS / "structured_planted.csv")
    order = ["cmvgrid_b0", "cmvgrid_b025", "cmvgrid_b1", "cmvgrid_bth"]
    if not set(order) <= set(d["algorithm"]):
        return None
    header = ["vertices", "$A = 0$", "$A = 1/4$", "$A = 1$", "$A = A^\\star$", "positive better / worse", "grid better / worse"]
    rows = []
    keys = ["vertices", "planted", "blues", "seed"]
    wide = d.pivot_table(index=keys, columns="algorithm", values="cost").reset_index()
    ratio = d.pivot_table(index=keys, columns="algorithm", values="ratio").reset_index()
    for v, part in wide.groupby("vertices"):
        r = ratio[ratio["vertices"] == v]
        positive = part[["cmvgrid_b025", "cmvgrid_b1"]].min(axis=1)
        rows.append([str(v)] + [f"{fmt(r[a].mean(), 2)} ({fmt(r[a].max(), 2)})" for a in order]
                    + [f"{int((positive < part['cmvgrid_b0'] - TOL).sum())} / {int((positive > part['cmvgrid_b0'] + TOL).sum())}",
                       f"{int((part['cmvgrid'] < part['greedy'] - TOL).sum())} / {int((part['cmvgrid'] > part['greedy'] + TOL).sum())}"])
    return header, rows


def lazy_table():
    path = RESULTS / "lazy_eager.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path)
    header = ["family", "runs", "rounds", "LPs, lazy", "LPs, eager", "same rounds"]
    rows = [[FAMILY_NAME[f], str(len(part)), str(int(part["rounds"].sum())), str(int(part["lazy_lps"].sum())),
             str(int(part["eager_lps"].sum())), "yes" if part["same_rounds"].all() else "no"] for f, part in d.groupby("family", sort=False)]
    return header, rows


def search_table():
    d = pd.read_csv(RESULTS / "worst_case_search.csv")
    order = ["greedy", "lp", "threshold", "cmv0", "cmvgrid"]
    header = ["problem", "instances", "GREEDY-RBSC", "LP-RBSC", "threshold", "CMV, coarse", "CMV, grid"]
    rows = []
    for problem, part in d.groupby("problem", sort=False):
        agg = part.groupby("algorithm")["ratio"].agg(["mean", "max"])
        rows.append([problem, str(part["instance"].nunique())] + [f"{fmt(agg.loc[a, 'mean'], 3)} ({fmt(agg.loc[a, 'max'], 2)})" for a in order])
    return header, rows


def ablation_table():
    path = RESULTS / "ablation_thesis.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path)
    header = ["configuration", "median gap (\\%)", "mean gap (\\%)", "max gap (\\%)", "optimal (\\%)", "seconds", "LPs"]
    rows = []
    order = list(dict.fromkeys(d.sort_values("config", key=lambda s: s != "reference")["config"]))
    for config in order:
        part = d[d["config"] == config]
        rows.append([config.replace("_", "\\_"), fmt(part["gap"].median()), fmt(part["gap"].mean()), fmt(part["gap"].max()),
                     fmt(100 * (part["gap"] <= 1e-6).mean(), 0), fmt(part["seconds"].mean(), 2), fmt(part["lps"].mean(), 0)])
    for name, col in (("GREEDY-RBSC", "greedy_cost"), ("LP-RBSC", "lp_cost"), ("threshold rule", "threshold_cost")):
        part = d[d["config"] == "reference"]
        gap = 100 * (part[col] / part["opt"] - 1)
        rows.append([name, fmt(gap.median()), fmt(gap.mean()), fmt(gap.max()), fmt(100 * (gap <= 1e-6).mean(), 0), "", ""])
    return header, rows, d[d["config"] == "reference"].shape[0]


def guarantees_table():
    """Proved ratios for SRBSC-FIX as functions of n (first-stage sets) and N (blue pairs)."""
    import math
    import sys

    sys.path[:0] = [str(ROOT), str(ROOT.parent / "corrected")]
    from cmv_rbsc import _harmonic, exclusion_guarantee, theorem_guarantee

    def sci(x: float) -> str:
        if x < 1e5:
            return f"{x:,.0f}".replace(",", "\\,")
        mantissa, exponent = f"{x:.1e}".split("e")
        return f"${mantissa} \\cdot 10^{{{int(exponent)}}}$"

    header = ["$N$", "$n$", "threshold rule", "GREEDY-RBSC", "LP-RBSC", "CMV, weighted", "smallest"]
    rows: list[list[str]] = []
    for big_n in (10**2, 10**4, 10**6, 10**9):
        h = _harmonic(big_n)
        for n in (10, 10**3, 10**5):
            values = {
                "threshold rule": float(n),
                "GREEDY-RBSC": min(2 * math.sqrt((n + big_n) * h), 2 * n * h),
                "LP-RBSC": 2 * math.sqrt(big_n * (1 + 0.1 * n)),  # epsilon = 0.1
                "CMV": min(theorem_guarantee(n + big_n, n, big_n), exclusion_guarantee(n + big_n, n, big_n)),
            }
            best = min(values, key=values.get)
            rows.append([sci(big_n), sci(n)] + [sci(v) for v in values.values()] + [best])
        rows.append([])
    return header, rows[:-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tex-dir", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=RESULTS / "summary.md", help="where the Markdown summary is written")
    args = parser.parse_args()
    families = {f: load_pilot(f) for f in ("thesis", "algorithm7") if (RESULTS / f"pilot_{f}.csv").exists()}
    tables: dict[str, tuple] = {}
    notes: dict[str, str] = {}
    tables["pilot_gaps"] = pilot_gap_table(families)
    notes["pilot_gaps"] = "Median (mean) optimality gap in percent of the first-stage cost, by number n of first-stage sets."
    tables["pilot_summary"] = pilot_summary_table(families)
    notes["pilot_summary"] = "Share of instances solved to optimality, largest gap, and head-to-head counts against CMV with the grid."
    tables["pilot_time"] = pilot_time_table(families)
    workers = sorted({int(w) for d in families.values() if "workers" in d for w in d["workers"].unique()})
    notes["pilot_time"] = ("Median running time in seconds and median number of linear programs solved by CMV"
                           + (f" (CMV measured in a pool of {', '.join(map(str, workers))} worker processes)." if workers else "."))
    tables["pilot_budget"] = budget_table(families)
    notes["pilot_budget"] = ("CMV with guesses spaced by 1.25: median (mean) gap of the smallest first-stage cost of each exclusion budget; "
                             "the number of instances on which each budget attains the smallest of the four costs (ties count for every "
                             "budget that attains it; where no set is shared the budget of the analysis is 0); and the number of instances "
                             "on which the better of the budgets 1/4 and 1 is strictly cheaper / strictly more expensive than budget 0.")
    covers = covers_table(families)
    if covers[1]:
        tables["pilot_covers"] = covers
        notes["pilot_covers"] = "Number of covers each method builds and chooses from: smallest / median / largest over the instances."
    tables["families"] = families_table()
    notes["families"] = "Cost divided by the optimum on the structured SRBSC-FIX families."
    h, r, proved = planted_table()
    tables["planted"] = (h, r)
    notes["planted"] = ("Planted Min k-Union instances: mean (largest) cost divided by the optimum over the seeds."
                        + ("" if proved else "  Some optima are best known values (time limit)."))
    planted_budget = planted_budget_table()
    if planted_budget is not None:
        tables["planted_budget"] = planted_budget
        notes["planted_budget"] = ("Planted instances, CMV with guesses spaced by 1.25, by exclusion budget: mean (largest) cost divided by the "
                                   "optimum; the number of instances on which the better of the budgets 1/4 and 1 is "
                                   "strictly cheaper / more expensive than budget 0, and on which the grid is strictly cheaper / more expensive "
                                   "than GREEDY-RBSC.")
    lazy = lazy_table()
    if lazy is not None:
        tables["lazy_eager"] = lazy
        notes["lazy_eager"] = ("Lazy against eager evaluation of the linear programs: first three instances of the cell with 20 first-stage "
                               "sets and 40 scenarios, budget 0, guesses OPT and 2 OPT.")
    tables["search"] = search_table()
    notes["search"] = "Random tiny instances with exact optima: mean (largest) cost divided by the optimum."
    tables["guarantees"] = guarantees_table()
    notes["guarantees"] = ("Proved ratios for SRBSC-FIX with n first-stage sets and N blue pairs: threshold rule n; GREEDY-RBSC "
                           "min{2 sqrt((n+N) H(N)), 2 n H(N)}; LP-RBSC 2 sqrt(N (1 + eps n)) with eps = 0.1; CMV with weights: the smaller of the ratios of Theorem 3.5 and Proposition 4.3 "
                           "with slack 1 and a guess equal to the optimum.")
    abl = ablation_table()
    if abl is not None:
        tables["ablation"] = abl[:2]
        notes["ablation"] = f"Ablation on {abl[2]} instances of Family T (reference: guesses spaced by 1.25, budget 0, selection by LP value); seconds and LPs are means over the instances."

    summary = ["# Pilot results of the CMV study", "",
               f"Instances: {', '.join(f'Family {FAMILY_NAME[f]}: {len(d)}' for f, d in families.items())}.", ""]
    for name, (header, rows) in tables.items():
        plain = [h.replace("\\%", "%").replace("$", "").replace("\\ge", ">=").replace("^\\star", "*") for h in header]
        clean = lambda c: c.replace("\\_", "_").replace("\\,", ",").replace("\\cdot", "x").replace("$", "").replace("{", "").replace("}", "")  # noqa: E731
        summary += [f"## {name}", "", notes[name], "", markdown_table(plain, [[clean(c) for c in r] for r in rows])]
        if args.tex_dir is not None and name not in MARKDOWN_ONLY:
            args.tex_dir.mkdir(parents=True, exist_ok=True)
            align = "@{}l" + "r" * (len(header) - 1) + "@{}"
            if name in ("pilot_summary", "families", "ablation", "search"):
                align = "@{}l" + ("l" if name == "pilot_summary" else "r") + "r" * (len(header) - 2) + "@{}"
            (args.tex_dir / f"{name}.tex").write_text(latex_table(header, rows, align))
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text("\n".join(summary))
    print("\n".join(summary))


if __name__ == "__main__":
    np.seterr(all="raise")
    main()
