"""Build the LaTeX tables, the figures and a plain-text summary from the result files.

Run from the ``corrected`` folder after ``run_experiments.py`` and ``compare_published.py``::

    python experiments/make_tables.py --results results --out results

Outputs: ``<out>/tables/*.tex`` (tabular environments, to be wrapped in a table by the
chapter), ``<out>/figures/*.pdf`` and ``<out>/summary.md`` (every number quoted in the
chapter).  With ``--copy-to`` the tables and figures are also copied into the thesis
folder.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from srbsc import harmonic  # noqa: E402
from srbsc.bounds import srbsc_fix_greedy_few_sets_ratio  # noqa: E402

TOL = 1e-7
SCENARIOS = [5, 10, 20, 40]
METHODS = [("lp", "LP-RBSC"), ("greedy", "GREEDY-RBSC"), ("threshold", "Threshold")]
FAMILY_NAMES = {"thesis": "T", "algorithm7": "A"}


# ---------------------------------------------------------------------- helpers
def gap(frame: pd.DataFrame, column: str) -> pd.Series:
    """Optimality gap in percent relative to the exact optimum.

    0 when both are zero and infinite when the optimum is zero but the cost is not (no
    committed instance has a zero optimum).
    """
    opt, cost = frame["opt"], frame[column]
    relative = 100.0 * (cost - opt) / opt.where(opt > TOL, 1.0)
    return pd.Series(np.where(opt > TOL, relative, np.where(cost > TOL, np.inf, 0.0)), index=frame.index)


def few_sets_summary(frame: pd.DataFrame) -> str:
    """Where the tighter GREEDY-RBSC ratio n H(N) applies (n^2 H(N) <= n + N) and how it compares."""
    ratio = pd.Series(
        [srbsc_fix_greedy_few_sets_ratio(int(n), int(big_n)) for n, big_n in zip(frame["n_sets"], frame["blue_pairs"])],
        index=frame.index, dtype=float,
    )
    part = frame[ratio.notna()]
    r = ratio[ratio.notna()]
    if part.empty:
        return "- GREEDY-RBSC ratio n H(N) for few sets (n^2 H(N) <= n + N): applies to no instance"
    return (
        f"- GREEDY-RBSC ratio n H(N) for few sets (n^2 H(N) <= n + N): applies to {len(part)} of {len(frame)} instances, "
        f"by n {part.groupby('n').size().to_dict()}, by scenarios {part.groupby('scenarios').size().to_dict()}; "
        f"values {r.min():.1f} to {r.max():.1f}; below 2sqrt(I-hat) on {int((r < part['bound_lp_incidence']).sum())}, "
        f"at most half the general GREEDY-RBSC bound on {int((r <= part['bound_greedy'] / 2 + 1e-12).sum())}, "
        f"not below the threshold bound n on {int((r >= part['bound_threshold']).sum())}; "
        f"head to head on them: LP-RBSC better {int((part['lp_cost'] < part['greedy_cost'] - TOL).sum())}, "
        f"tie {int(((part['lp_cost'] - part['greedy_cost']).abs() <= TOL).sum())}, "
        f"GREEDY-RBSC better {int((part['greedy_cost'] < part['lp_cost'] - TOL).sum())}"
    )


def fmt_pct(value: float) -> str:
    return f"{max(value, 0.0):.1f}"


def fmt_time(value: float) -> str:
    if value < 0.0005:
        return "$<$0.001"
    return f"{value:.3f}" if value < 0.1 else (f"{value:.2f}" if value < 10 else f"{value:.1f}")


def bold(text: str, flag: bool) -> str:
    return f"\\textbf{{{text}}}" if flag else text


def by_cell(frame: pd.DataFrame, values: pd.Series, stat: str) -> pd.DataFrame:
    grouped = values.groupby([frame["n"], frame["scenarios"]])
    out = grouped.median() if stat == "median" else grouped.quantile(0.9)
    return out.unstack("scenarios")


# ---------------------------------------------------------------------- tables
def gap_table(frame: pd.DataFrame) -> str:
    """Median and 90th-percentile optimality gaps by number of sets, method and number of scenarios."""
    stats = {}
    for key, _ in METHODS:
        g = gap(frame, f"{key}_cost")
        stats[key] = (by_cell(frame, g, "median"), by_cell(frame, g, "q90"))
    lines = [
        "\\begin{tabular}{clrrrrcrrrr}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{Median gap (\\%)} & & \\multicolumn{4}{c}{90th-percentile gap (\\%)} \\\\",
        "\\cmidrule{3-6} \\cmidrule{8-11}",
        "$n$ & Method $\\backslash$ $|\\Xi|$ & " + " & ".join(str(s) for s in SCENARIOS) + " & & "
        + " & ".join(str(s) for s in SCENARIOS) + " \\\\",
        "\\midrule",
    ]
    sizes = sorted(frame["n"].unique())
    for i, n in enumerate(sizes):
        for j, (key, name) in enumerate(METHODS):
            cells = []
            for which in (0, 1):
                for s in SCENARIOS:
                    value = stats[key][which].loc[n, s]
                    best = min(stats[k][which].loc[n, s] for k, _ in METHODS)
                    cells.append(bold(fmt_pct(value), value <= best + 0.05))
                if which == 0:
                    cells.append("")
            label = f"\\multirow{{3}}{{*}}{{{n}}}" if j == 0 else ""
            lines.append(f"{label} & {name} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule" if i < len(sizes) - 1 else "\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def runtime_table(frame: pd.DataFrame) -> str:
    """Median and 90th-percentile running times (seconds)."""
    rows = [
        ("time_lp", "LP-RBSC"),
        ("time_greedy", "GREEDY-RBSC"),
        ("time_threshold", "Threshold"),
        ("time_milp", "Exact (MILP)"),
        ("time_enumeration", "Exact (enumeration)"),
    ]
    rows = [(c, name) for c, name in rows if c in frame.columns]
    lines = [
        "\\begin{tabular}{clrrrrcrrrr}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{Median runtime (s)} & & \\multicolumn{4}{c}{90th-percentile runtime (s)} \\\\",
        "\\cmidrule{3-6} \\cmidrule{8-11}",
        "$n$ & Method $\\backslash$ $|\\Xi|$ & " + " & ".join(str(s) for s in SCENARIOS) + " & & "
        + " & ".join(str(s) for s in SCENARIOS) + " \\\\",
        "\\midrule",
    ]
    sizes = sorted(frame["n"].unique())
    for i, n in enumerate(sizes):
        for j, (column, name) in enumerate(rows):
            cells = []
            for stat in ("median", "q90"):
                table = by_cell(frame, frame[column], stat)
                cells += [fmt_time(table.loc[n, s]) for s in SCENARIOS]
                if stat == "median":
                    cells.append("")
            label = f"\\multirow{{{len(rows)}}}{{*}}{{{n}}}" if j == 0 else ""
            lines.append(f"{label} & {name} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule" if i < len(sizes) - 1 else "\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def summary_table(frame: pd.DataFrame) -> str:
    """Per number of sets: how often each method is optimal, head-to-head counts, LP tightness."""
    lines = [
        "\\begin{tabular}{rrrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Optimal (\\% of instances)} & \\multicolumn{3}{c}{LP-RBSC vs.\\ GREEDY-RBSC (instances)} & "
        "\\multicolumn{2}{c}{Strengthened LP} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-9}",
        "$n$ & LP & GREEDY & Threshold & LP better & tie & GREEDY better & tight (\\%) & median LP/OPT \\\\",
        "\\midrule",
    ]
    for n, part in frame.groupby("n"):
        optimal = [100 * np.mean(np.abs(part[f"{k}_cost"] - part["opt"]) <= TOL) for k, _ in METHODS]
        lp_better = int(np.sum(part["lp_cost"] < part["greedy_cost"] - TOL))
        greedy_better = int(np.sum(part["greedy_cost"] < part["lp_cost"] - TOL))
        ties = len(part) - lp_better - greedy_better
        tight = 100 * np.mean(np.abs(part["lp_value"] - part["opt"]) <= 1e-6 * np.maximum(1.0, part["opt"]))
        ratio = np.median(np.where(part["opt"] > TOL, part["lp_value"] / part["opt"].where(part["opt"] > TOL, 1.0), 1.0))
        lines.append(
            f"{n} & {optimal[0]:.0f} & {optimal[1]:.0f} & {optimal[2]:.0f} & {lp_better} & {ties} & {greedy_better} "
            f"& {tight:.0f} & {ratio:.3f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def guarantee_table(frame: pd.DataFrame) -> str:
    """Proved ratios (medians over instances) next to the largest realized ratio, by number of sets."""
    lines = [
        "\\begin{tabular}{rrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{4}{c}{Proved ratio (median)} & \\multicolumn{3}{c}{Largest realized ratio} \\\\",
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-8}",
        "$n$ & LP ($2\\sqrt{N+kn}$) & LP ($2\\sqrt{\\hat{I}}$) & GREEDY & Threshold & LP & GREEDY & Threshold \\\\",
        "\\midrule",
    ]
    for n, part in frame.groupby("n"):
        positive = part[part["opt"] > TOL]
        realized = [float((positive[f"{k}_cost"] / positive["opt"]).max()) for k, _ in METHODS]
        lines.append(
            f"{n} & {part['bound_lp'].median():.1f} & {part['bound_lp_incidence'].median():.1f} & "
            f"{part['bound_greedy'].median():.1f} & {part['bound_threshold'].median():.0f} & "
            f"{realized[0]:.2f} & {realized[1]:.2f} & {realized[2]:.2f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def variants_table(frame: pd.DataFrame) -> str:
    """Median gap of three ways of costing each algorithm's output, by number of sets (all scenarios pooled)."""
    columns = [
        ("lp_cover_cost", "cover"), ("lp_cost", "first stage"), ("lp_pruned_cost", "pruned"),
        ("greedy_cover_cost", "cover"), ("greedy_cost", "first stage"), ("greedy_pruned_cost", "pruned"),
    ]
    lines = [
        "\\begin{tabular}{rrrrrrr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{LP-RBSC} & \\multicolumn{3}{c}{GREEDY-RBSC} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
        "$n$ & " + " & ".join(name for _, name in columns) + " \\\\",
        "\\midrule",
    ]
    for n, part in frame.groupby("n"):
        cells = []
        for column, _ in columns:
            g = gap(part, column)
            cells.append(f"{fmt_pct(g.median())} / {fmt_pct(g.quantile(0.9))}")
        lines.append(f"{n} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def instance_table(frames: dict[str, pd.DataFrame]) -> str:
    """Characteristics of the generated instances, by family and nominal number of sets."""
    lines = [
        "\\begin{tabular}{clrrrrrrr}",
        "\\toprule",
        "Family & $n$ & sets & $\\beta'$ & $\\epsilon$ & $\\mu$ & sets in opt. & opt.\\ covers all (\\%) & opt.\\ = do nothing (\\%) \\\\",
        "\\midrule",
    ]
    for family, frame in frames.items():
        for n, part in frame.groupby("n"):
            lines.append(
                f"{FAMILY_NAMES[family]} & {n} & {part['n_sets'].mean():.2f} & "
                f"{(part['blue_pairs'] / part['scenarios']).mean():.2f} & {part['epsilon'].mean():.2f} & "
                f"{part['mu'].mean():.1f} & {part['opt_n_sets'].mean():.2f} & {100 * part['opt_covers_all'].mean():.0f} & "
                f"{100 * part['opt_is_do_nothing'].mean():.0f} \\\\"
            )
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def published_table(frame: pd.DataFrame) -> str:
    """Median gaps of the original code paths and of the corrected ones on the same instances."""
    frame = frame.copy()
    columns = [
        ("published_greedy_cost", "orig."), ("corrected_greedy_cost", "corr."),
        ("published_lp_cost", "orig."), ("corrected_lp_cost", "corr."),
    ]
    sizes = sorted(frame["n"].unique())
    medians = {c: by_cell(frame, gap(frame, c), "median") for c, _ in columns}
    lines = [
        "\\begin{tabular}{l" + "rr" * len(sizes) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$n={n}$}}" for n in sizes) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(sizes))),
        "$|\\Xi|$ & " + " & ".join("orig. & corr." for _ in sizes) + " \\\\",
        "\\midrule",
    ]
    for title, pair in (("GREEDY-RBSC", columns[:2]), ("LP-RBSC", columns[2:])):
        lines.append(f"\\multicolumn{{{1 + 2 * len(sizes)}}}{{l}}{{\\textit{{{title}: median gap (\\%)}}}} \\\\")
        for s in SCENARIOS:
            cells = []
            for n in sizes:
                cells += [fmt_pct(medians[pair[0][0]].loc[n, s]), fmt_pct(medians[pair[1][0]].loc[n, s])]
            lines.append(f"{s} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def scaling_table(frame: pd.DataFrame) -> str:
    """Larger numbers of sets: exact MILP under a time limit against the three algorithms."""
    lines = [
        "\\begin{tabular}{rrrrrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{Extensive form (MILP)} & \\multicolumn{3}{c}{Median runtime (s)} & "
        "\\multicolumn{3}{c}{Median gap (\\%)} \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}",
        "$n$ & $|\\Xi|$ & solved & median time (s) & LP-RBSC & GREEDY & Threshold & LP-RBSC & GREEDY & Threshold \\\\",
        "\\midrule",
    ]
    for (n, s), part in frame.groupby(["n", "scenarios"]):
        best = part["best_known"]
        gaps = [float((100 * (part[c] - best) / best).median()) for c in ("lp_cost", "greedy_cost", "threshold_cost")]
        lines.append(
            f"{n} & {s} & {int(part['milp_optimal'].sum())}/{len(part)} & {fmt_time(part['time_milp'].median())} & "
            f"{fmt_time(part['time_lp'].median())} & {fmt_time(part['time_greedy'].median())} & "
            f"{fmt_time(part['time_threshold'].median())} & {fmt_pct(gaps[0])} & {fmt_pct(gaps[1])} & {fmt_pct(gaps[2])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- figures
def regime_figure(path: Path) -> None:
    """Which of the three guarantees for SRBSC-FIX is smallest, as a function of N and n, for three values of k."""
    big_n = np.arange(2, 301)
    sets = np.arange(1, 301)
    h = np.array([harmonic(int(v)) for v in big_n])
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 14})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0), sharey=True)
    colours = ["#d9d9d9", "#6baed6", "#fd8d3c"]  # threshold, greedy, lp
    for ax, (label, k_of) in zip(axes, [
        ("$k = 1$", lambda v: np.ones_like(v)),
        ("$k = \\min\\{5, N\\}$", lambda v: np.minimum(5.0, v)),
        ("$k = N$", lambda v: v),
    ]):
        k = k_of(big_n.astype(float))
        nn, kk = np.meshgrid(sets, k, indexing="ij")
        _, bb = np.meshgrid(sets, big_n, indexing="ij")
        _, hh = np.meshgrid(sets, h, indexing="ij")
        lp = 2 * np.sqrt(bb + kk * nn)
        greedy = 2 * np.sqrt((nn + bb) * hh)
        stack = np.stack([nn.astype(float), greedy, lp])
        best = np.argmin(stack, axis=0)
        ax.pcolormesh(big_n, sets, best, cmap=matplotlib.colors.ListedColormap(colours), vmin=0, vmax=2,
                      shading="nearest", rasterized=True)
        ax.set_title(label)
        ax.set_xlabel("blue element\u2013scenario pairs $N$")
        ax.set_xlim(2, 300)
        ax.set_ylim(1, 300)
    axes[0].set_ylabel("first-stage sets $n$")
    handles = [matplotlib.patches.Patch(color=c, label=l) for c, l in zip(
        colours, ["threshold rule: $n$", "GREEDY-RBSC: $2\\sqrt{(n+N)H(N)}$", "LP-RBSC: $2\\sqrt{N+kn}$"])]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def gap_figure(frames: dict[str, pd.DataFrame], path: Path) -> None:
    """Median optimality gap against the number of sets, one panel per family, scenarios pooled."""
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 10})
    fig, axes = plt.subplots(1, len(frames), figsize=(4.6 * len(frames), 3.6), sharey=True, squeeze=False)
    styles = {"lp": ("#d95f02", "o", "-"), "greedy": ("#1f78b4", "s", "--"), "threshold": ("#4d4d4d", "^", ":")}
    for ax, (family, frame) in zip(axes[0], frames.items()):
        for key, name in METHODS:
            g = gap(frame, f"{key}_cost")
            med = g.groupby(frame["n"]).median()
            q90 = g.groupby(frame["n"]).quantile(0.9)
            colour, marker, line = styles[key]
            ax.plot(med.index, med.values, color=colour, marker=marker, linestyle=line, label=f"{name} (median)")
            ax.plot(q90.index, q90.values, color=colour, marker=marker, linestyle=line, alpha=0.35, markerfacecolor="none")
        ax.set_title(f"Family {FAMILY_NAMES[family]}")
        ax.set_xlabel("nominal number of first-stage sets $n$")
        ax.set_xticks(sorted(frame["n"].unique()))
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("optimality gap (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------- plain-text summary
def summarise(frames: dict[str, pd.DataFrame], published: pd.DataFrame | None) -> str:
    out = ["# Summary of the corrected experiments", "",
           "Generated by `experiments/make_tables.py`; every number quoted in the chapter appears here.", ""]
    for family, frame in frames.items():
        out += [f"## Family {FAMILY_NAMES[family]} (`{family}`)", "",
                f"- instances: {len(frame)} ({frame.groupby(['n', 'scenarios']).size().min()} to "
                f"{frame.groupby(['n', 'scenarios']).size().max()} per cell)",
                f"- instances with more first-stage sets than the nominal n: {int((frame['n_sets'] > frame['n']).sum())} "
                f"(by nominal n: {(frame['n_sets'] > frame['n']).groupby(frame['n']).sum().to_dict()})",
                f"- mean epsilon: {frame['epsilon'].mean():.3f}; mean blue elements per scenario: "
                f"{(frame['blue_pairs'] / frame['scenarios']).mean():.2f}; mean penalty mu: {frame['mu'].mean():.2f}",
                f"- optimum equals 'do nothing' in {100 * frame['opt_is_do_nothing'].mean():.1f}% of instances; "
                f"optimum covers every blue in {100 * frame['opt_covers_all'].mean():.1f}%",
                f"- enumeration and MILP optima agree on all instances: "
                f"{bool(np.all(np.abs(frame['opt'] - frame['milp_opt']) <= 1e-6 * np.maximum(1, frame['opt'])))}"
                if "milp_opt" in frame else "- MILP not run", ""]
        for key, name in METHODS:
            g = gap(frame, f"{key}_cost")
            med = by_cell(frame, g, "median")
            q90 = by_cell(frame, g, "q90")
            out += [f"### {name}", "",
                    f"- overall: median gap {g.median():.1f}%, 90th percentile {g.quantile(0.9):.1f}%, "
                    f"max {g.max():.1f}%, optimal in {100 * np.mean(g <= 1e-5):.1f}% of instances",
                    f"- median gap by n (scenarios pooled): "
                    f"{ {int(k): round(float(v), 1) for k, v in g.groupby(frame['n']).median().items()} }",
                    f"- 90th-percentile gap by n (scenarios pooled): "
                    f"{ {int(k): round(float(v), 1) for k, v in g.groupby(frame['n']).quantile(0.9).items()} }",
                    f"- range of cell medians: {fmt_pct(med.values.min())}% to {fmt_pct(med.values.max())}%; "
                    f"range of cell 90th percentiles: {fmt_pct(q90.values.min())}% to {fmt_pct(q90.values.max())}%", "",
                    "median gap by cell (rows n, columns scenarios):", "", "```", med.clip(lower=0).round(1).to_string(), "```", "",
                    "90th-percentile gap by cell:", "", "```", q90.clip(lower=0).round(1).to_string(), "```", ""]
        lp_better = (frame["lp_cost"] < frame["greedy_cost"] - TOL).groupby(frame["n"]).sum()
        greedy_better = (frame["greedy_cost"] < frame["lp_cost"] - TOL).groupby(frame["n"]).sum()
        out += ["### Head to head and other diagnostics", "",
                f"- LP-RBSC strictly better than GREEDY-RBSC by n: {lp_better.to_dict()}",
                f"- GREEDY-RBSC strictly better than LP-RBSC by n: {greedy_better.to_dict()}",
                f"- threshold rule strictly better than both: "
                f"{int(((frame['threshold_cost'] < frame['lp_cost'] - TOL) & (frame['threshold_cost'] < frame['greedy_cost'] - TOL)).sum())} instances",
                f"- LP-RBSC repair step used in {int((frame['lp_repaired'] > 0).sum())} instances; "
                f"instances with a blue of degree above sqrt(I-hat): {int((frame['lp_high_degree_blues'] > 0).sum())}",
                f"- strengthened LP value equals the optimum in "
                f"{100 * np.mean(np.abs(frame['lp_value'] - frame['opt']) <= 1e-6 * np.maximum(1, frame['opt'])):.1f}% of instances "
                f"(by n: { {int(k): round(100 * float(v), 0) for k, v in (np.abs(frame['lp_value'] - frame['opt']) <= 1e-6 * np.maximum(1, frame['opt'])).groupby(frame['n']).mean().items()} })",
                f"- LP-RBSC with the interior-point LP solution: median gap {gap(frame, 'lp_ipm_cost').median():.1f}%, "
                f"same cost as with the simplex solution in {100 * np.mean(np.abs(frame['lp_ipm_cost'] - frame['lp_cost']) <= TOL):.1f}% of instances",
                f"- cover cost exceeds first-stage cost (redundant penalty sets) in "
                f"{int((frame['lp_cover_cost'] > frame['lp_cost'] + TOL).sum())} LP-RBSC and "
                f"{int((frame['greedy_cover_cost'] > frame['greedy_cost'] + TOL).sum())} GREEDY-RBSC outputs",
                f"- median gap of the raw covers: LP-RBSC {gap(frame, 'lp_cover_cost').median():.1f}%, "
                f"GREEDY-RBSC {gap(frame, 'greedy_cover_cost').median():.1f}%; after pruning: "
                f"LP-RBSC {gap(frame, 'lp_pruned_cost').median():.1f}%, GREEDY-RBSC {gap(frame, 'greedy_pruned_cost').median():.1f}%",
                f"- proved ratios, median by n: LP 2sqrt(N+kn) {frame.groupby('n')['bound_lp'].median().round(1).to_dict()}, "
                f"GREEDY {frame.groupby('n')['bound_greedy'].median().round(1).to_dict()}",
                f"- share of instances where the LP-RBSC bound 2sqrt(N+kn) is below the GREEDY-RBSC bound, by n: "
                f"{(frame['bound_lp'] < frame['bound_greedy']).groupby(frame['n']).mean().round(2).to_dict()}",
                f"- share of instances where the incidence bound 2sqrt(I) of LP-RBSC is below the GREEDY-RBSC bound, by n: "
                f"{(frame['bound_lp_incidence'] < frame['bound_greedy']).groupby(frame['n']).mean().round(3).to_dict()}",
                f"- share of instances where the threshold bound n is below both other bounds, by n: "
                f"{((frame['bound_threshold'] < frame['bound_lp']) & (frame['bound_threshold'] < frame['bound_greedy'])).groupby(frame['n']).mean().round(2).to_dict()}",
                f"- largest realized ratio cost/OPT: LP {float((frame['lp_cost'] / frame['opt']).max()):.2f}, "
                f"GREEDY {float((frame['greedy_cost'] / frame['opt']).max()):.2f}, threshold {float((frame['threshold_cost'] / frame['opt']).max()):.2f}",
                few_sets_summary(frame),
                ""]
        times = ["time_lp", "time_lp_ipm", "time_greedy", "time_threshold", "time_milp", "time_enumeration"]
        out += ["### Running times (seconds; median by cell)", ""]
        for column in times:
            if column in frame:
                out += [f"`{column}`", "", "```", by_cell(frame, frame[column], "median").round(4).to_string(), "```", ""]
        out += [f"- LP size in the largest cell: median {int(frame[(frame['n'] == frame['n'].max()) & (frame['scenarios'] == frame['scenarios'].max())]['lp_rows'].median())} rows; "
                f"share of LP-RBSC time spent building the model (median over instances): "
                f"{100 * (frame['time_lp_build'] / frame['time_lp']).median():.1f}%", ""]
    if published is not None:
        p = published
        out += ["## Original code paths versus corrected code (thesis family, identical instances)", "",
                f"- instances: {len(p)}",
                f"- original GREEDY-RBSC returns exactly the 'do nothing' solution: by n "
                f"{(100 * p['published_greedy_is_do_nothing'].groupby(p['n']).mean()).round(0).to_dict()} (% of instances)",
                f"- original LP-RBSC rounding leaves a blue uncovered in {int((p['published_lp_uncovered'] > 0).sum())} instances",
                f"- instances with a blue in more than sqrt(n_aug) augmented sets: {int((p['high_degree_blues'] > 0).sum())}; "
                f"with the last blue among them: {int(p['last_blue_is_high_degree'].sum())}",
                f"- original LP cost minus corrected LP cover cost equals exactly one penalty mu/|Xi| in "
                f"{int(np.isclose(p['published_lp_cost'] - p['corrected_lp_cover_cost'], p['mu'] / p['scenarios']).sum())} instances, "
                f"is zero in {int(np.isclose(p['published_lp_cost'], p['corrected_lp_cover_cost']).sum())}", ""]
        for column, name in [("published_greedy_cost", "original GREEDY-RBSC"), ("corrected_greedy_cost", "corrected GREEDY-RBSC"),
                             ("published_lp_cost", "original LP-RBSC"), ("corrected_lp_cost", "corrected LP-RBSC"),
                             ("corrected_lp_cover_cost", "corrected LP-RBSC (raw cover cost)")]:
            g = gap(p, column)
            out += [f"median gap, {name} (rows n, columns scenarios):", "", "```",
                    by_cell(p, g, "median").round(1).to_string(), "```", ""]
    return "\n".join(out) + "\n"


def summarise_scaling(frame: pd.DataFrame) -> str:
    out = ["## Scaling experiment (thesis family, MILP under a time limit)", "",
           f"- instances: {len(frame)}; MILP proved optimality on {int(frame['milp_optimal'].sum())}",
           f"- the best known solution is the MILP incumbent on {int(np.isclose(frame['milp_cost'], frame['best_known']).sum())} instances",
           f"- LP bound exceeds the MILP bound on {int((frame['lp_value'] > frame['milp_bound'] + 1e-9).sum())} instances "
           f"(all of them hit the time limit: {bool(frame.loc[frame['lp_value'] > frame['milp_bound'] + 1e-9, 'milp_optimal'].sum() == 0)})", ""]
    rows = []
    for (n, s), part in frame.groupby(["n", "scenarios"]):
        best = part["best_known"]
        rows.append({
            "n": n, "scenarios": s, "solved": int(part["milp_optimal"].sum()), "of": len(part),
            "milp_time_median": round(float(part["time_milp"].median()), 1), "milp_time_max": round(float(part["time_milp"].max()), 1),
            "lp_time_median": round(float(part["time_lp"].median()), 2), "greedy_time_median": round(float(part["time_greedy"].median()), 4),
            "lp_gap_median": round(float((100 * (part["lp_cost"] - best) / best).median()), 1),
            "greedy_gap_median": round(float((100 * (part["greedy_cost"] - best) / best).median()), 1),
            "greedy_gap_max": round(float((100 * (part["greedy_cost"] - best) / best).max()), 1),
            "threshold_gap_median": round(float((100 * (part["threshold_cost"] - best) / best).median()), 1),
            "lp_bound_over_best_median": round(float((part["lp_value"] / best).median()), 3),
        })
    out += ["```", pd.DataFrame(rows).to_string(index=False), "```", ""]
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="results")
    parser.add_argument("--copy-to", default=None, help="thesis folder that receives tables/ and figures/")
    args = parser.parse_args()
    results, out = Path(args.results), Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    frames = {}
    for family in ("thesis", "algorithm7"):
        path = results / f"{family}_family.csv"
        if path.exists():
            frames[family] = pd.read_csv(path)
    published = pd.read_csv(results / "published_vs_corrected.csv") if (results / "published_vs_corrected.csv").exists() else None

    for family, frame in frames.items():
        tag = FAMILY_NAMES[family]
        (out / "tables" / f"gaps_family_{tag}.tex").write_text(gap_table(frame))
        (out / "tables" / f"runtime_family_{tag}.tex").write_text(runtime_table(frame))
        (out / "tables" / f"summary_family_{tag}.tex").write_text(summary_table(frame))
        (out / "tables" / f"guarantees_family_{tag}.tex").write_text(guarantee_table(frame))
        (out / "tables" / f"variants_family_{tag}.tex").write_text(variants_table(frame))
    if frames:
        (out / "tables" / "instances.tex").write_text(instance_table(frames))
        gap_figure(frames, out / "figures" / "gaps_by_sets.pdf")
    if published is not None:
        (out / "tables" / "published_vs_corrected.tex").write_text(published_table(published))
    regime_figure(out / "figures" / "guarantee_regimes.pdf")
    summary = summarise(frames, published)
    if (results / "scaling.csv").exists():
        scaling = pd.read_csv(results / "scaling.csv")
        (out / "tables" / "scaling.tex").write_text(scaling_table(scaling))
        summary += summarise_scaling(scaling)
    (out / "summary.md").write_text(summary)

    if args.copy_to:
        target = Path(args.copy_to)
        for sub in ("tables", "figures"):
            (target / sub).mkdir(parents=True, exist_ok=True)
            for file in (out / sub).iterdir():
                shutil.copy2(file, target / sub / file.name)
    print(f"tables, figures and summary written to {out}")


if __name__ == "__main__":
    main()
