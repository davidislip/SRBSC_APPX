"""Lazy against eager evaluation of the linear programs of CMV-RBSC.

For the first ``--reps`` instances of the largest cell of the pilot (20 first-stage sets,
40 scenarios) of both families, ``cmv_cover`` is run without exclusion (budget 0) for the
guesses ``OPT`` and ``2 OPT``, once with lazy and once with eager evaluation.  The script
records the number of linear programs each mode solves and whether the two modes select
the same sets in every round.  Run from the ``cmv_study`` folder::

    python experiments/lazy_check.py --out results/lazy_eager.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORRECTED = ROOT.parent / "corrected"
sys.path[:0] = [str(ROOT), str(CORRECTED), str(CORRECTED / "experiments"), str(HERE)]

from run_pilot import CHAPTER_RESULTS, make_instance  # noqa: E402

from cmv_rbsc import cmv_cover  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--sets", type=int, default=20)
    parser.add_argument("--scenarios", type=int, default=40)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "lazy_eager.csv")
    args = parser.parse_args()
    rows = []
    for family, name in CHAPTER_RESULTS.items():
        chapter = pd.read_csv(CORRECTED / "results" / name, float_precision="round_trip")
        cell = chapter[(chapter["n"] == args.sets) & (chapter["scenarios"] == args.scenarios) & (chapter["rep"] < args.reps)]
        for task in cell.to_dict("records"):
            rbsc = make_instance(family, task["n"], task["scenarios"], task["rep"]).to_rbsc()
            for factor in (1.0, 2.0):
                lazy = cmv_cover(rbsc, factor * task["opt"], 0.0, lazy=True)
                eager = cmv_cover(rbsc, factor * task["opt"], 0.0, lazy=False)
                rows.append(dict(
                    family=family, n=task["n"], scenarios=task["scenarios"], rep=task["rep"], theta_over_opt=factor,
                    rounds=len(lazy.steps), lazy_lps=lazy.lps_solved, eager_lps=eager.lps_solved,
                    same_rounds=[s.sets for s in lazy.steps] == [s.sets for s in eager.steps],
                ))
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.groupby("family")[["lazy_lps", "eager_lps"]].sum().to_string())
    print(f"same rounds in every run: {bool(out['same_rounds'].all())}; wrote {args.out}")


if __name__ == "__main__":
    main()
