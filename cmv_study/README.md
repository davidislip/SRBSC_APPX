# CMV study: the m^(1/3) algorithm for red-blue set cover on the stochastic problems

A separate study, next to `../corrected/` (the corrected code of thesis Chapter 4).  It
implements the approximation algorithm for red-blue set cover (RBSC) of

> E. Chlamtáč, Y. Makarychev, A. Vakilian, *Approximating Red-Blue Set Cover and Minimum
> Monotone Satisfying Assignment*, APPROX/RANDOM 2023, arXiv:2302.00213 ("CMV" below),

extended to red elements with weights, applies it to the three stochastic problems of the
chapter through their reductions to weighted RBSC, and compares it with the algorithms the
chapter uses (LP-RBSC, GREEDY-RBSC, the threshold rule).  The mathematics (what the paper
proves, the weighted extension with proofs, what it gives for SRBSC-FIX, RRBSC and general
2S-SRBSC, and the plan of experiments) is written up in the thesis repository, folder
`3. rbsc_appx_cmv/` (`cmv_study.pdf`).

Everything is open source: Python, NumPy, SciPy (HiGHS), pandas.  The package `srbsc` of
`../corrected/` provides instances, reductions, exact solvers and the three existing algorithms.

## Layout

| Path | Content |
|---|---|
| `cmv_rbsc.py` | the algorithm for weighted RBSC: `cmv_cover` (one guess of the optimum, one exclusion budget) and `cmv_rbsc` (grid of guesses and budgets); the two budgets that carry a proved ratio and the ratios themselves (`theory_budget` with `theorem_guarantee`, `shared_budget` with `exclusion_guarantee`) |
| `cmv_stochastic.py` | `cmv_srbsc_fix` (SRBSC-FIX and RRBSC) and `cmv_two_stage` (general 2S-SRBSC) |
| `families.py` | structured instance families: the family that is tight for GREEDY-RBSC, the threshold-rule instance, planted Min k-Union instances |
| `tests/` | tests of every inequality of the analysis on instances with a brute-force optimum |
| `experiments/` | `run_pilot.py`, `run_structured.py`, `run_ablation.py`, `lazy_check.py`, `make_report.py` |
| `results/` | result files of the pilot and `summary.md` |

## The algorithm in one paragraph

For a guess `theta` of the optimal cost: discard the sets heavier than `theta`; sort the rest
into bins by red weight (each bin spans a factor two), after putting aside, bin by bin, the
red elements that lie in the most sets, within a weight budget `budget * theta`; then cover
the blue elements in rounds.  A round looks at every *bundle* (the sets of one bin that
contain a given red element), solves a small linear program that selects sets of the bundle
fractionally so as to cover as many uncovered blue elements as possible with red weight at
most `theta`, takes the bundle with the largest value per unit of bin weight, and rounds it
(derandomised).  `cmv_rbsc` repeats this for a geometric grid of guesses and a list of
budgets and returns the cheapest cover.  A bundle with a single set is a greedy step; the
gain over GREEDY-RBSC is that a bundle of several sets pays for the red elements they share
once.

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r ../corrected/requirements.txt
python -m pytest                                    # the test suite, a few seconds
python experiments/run_pilot.py --family thesis --reps 10 --workers 3 --out results/pilot_thesis.csv
python experiments/run_pilot.py --family algorithm7 --reps 10 --workers 3 --out results/pilot_algorithm7.csv
python experiments/run_structured.py                # families, planted instances, random search
python experiments/run_ablation.py --family thesis --reps 4 --out results/ablation_thesis.csv
python experiments/lazy_check.py                    # lazy against eager evaluation of the linear programs
python experiments/make_report.py --tex-dir "<thesis repo>/3. rbsc_appx_cmv/tables"
```

The costs in the result files are deterministic and are reproduced exactly by these commands; the
running times are not.  `make_report.py` writes `results/summary.md`; give `--summary <file>` to
write the summary elsewhere, for instance to compare it with the one in the repository.

The pilot regenerates the SRBSC-FIX instances of the chapter from the same seeds and reads
the exact optimum and the costs of the three existing algorithms from
`../corrected/results/`; only CMV is run.  All of the above takes about twenty minutes on
four cores.

## What the pilot shows

`results/summary.md` has every table.  In short (see the write-up for the caveats):

* With the exclusion budget of the worst-case analysis the algorithm is degenerate on
  instances of this size: the budget covers every red element that lies in two sets.  The
  guarantee is asymptotic; in practice the budget has to be small or zero.
* With guesses a factor 2 apart and no exclusion (4 to 8 covers per instance) the
  algorithm is worse than GREEDY-RBSC on average.  The best cover over a finer grid of
  guesses and small budgets (several dozen covers) has median optimality gap 0 for every
  number of first-stage sets on both instance families, except 0.1% for 20 sets on Family
  A, and is better than each of LP-RBSC and GREEDY-RBSC more often than worse on Family T.
  It does not beat the best of the three existing algorithms per instance, and it takes
  tenths of a second to about ten seconds where GREEDY-RBSC takes milliseconds.
* Apart from large budgets, the spacing of the guesses is the parameter that matters most.
* On the family that is tight for GREEDY-RBSC the grid version is optimal for every number
  of first-stage sets tested; with a single set and halved penalties it pays every
  penalty, a loss of about `H(N) / 2`, which matches a lower bound proved in the write-up.
* On instances built from planted Min k-Union instances it has the lowest mean ratio of
  the four algorithms (GREEDY-RBSC is cheaper on 5 of the 15 instances), and a positive
  exclusion budget helps.
