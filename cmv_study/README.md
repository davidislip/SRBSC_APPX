# CMV study: the m^(1/3) algorithm for red-blue set cover on the stochastic problems

A separate study, next to `../corrected/` (the corrected code of thesis Chapter 4).  It
implements the approximation algorithm for red-blue set cover (RBSC) of

> E. Chlamtáč, Y. Makarychev, A. Vakilian, *Approximating Red-Blue Set Cover and Minimum
> Monotone Satisfying Assignment*, APPROX/RANDOM 2023, arXiv:2302.00213 ("CMV" below),

extended to red elements with weights, applies it to the three stochastic problems of the
chapter through their reductions to weighted RBSC, and compares it with the algorithms the
chapter uses (LP-RBSC, GREEDY-RBSC, the threshold rule).  It also implements a second
algorithm for general 2S-SRBSC, which runs the first inside one block of the reduced instance
at a time.  The mathematics (what the paper proves, the weighted extension with proofs, what
it gives for SRBSC-FIX, RRBSC and general 2S-SRBSC, the two-level algorithm, the instance
families on which the algorithms lose, and the experiments) is written up in the thesis
repository, folder `3. rbsc_appx_cmv/` (`cmv_study.pdf`); section and statement numbers below
are those of that write-up.

Everything is open source: Python, NumPy, SciPy (HiGHS), pandas.  The package `srbsc` of
`../corrected/` provides instances, reductions, exact solvers and the three existing algorithms.

## Layout

| Path | Content |
|---|---|
| `cmv_rbsc.py` | the algorithm for weighted RBSC: `cmv_cover` (one guess of the optimum, one exclusion budget) and `cmv_rbsc` (grid of guesses and budgets); the two budgets that carry a proved ratio and the ratios themselves (`theory_budget` with `theorem_guarantee`, `shared_budget` with `exclusion_guarantee`) |
| `cmv_stochastic.py` | `cmv_srbsc_fix` (SRBSC-FIX and RRBSC) and `cmv_two_stage` (general 2S-SRBSC) |
| `cmv_two_level.py` | the two-level algorithm of Section 5: `density_oracle` (Algorithm 2: Algorithm 1 inside one block, for a guess of that block's cost, keeping an initial part of the run), `two_level` (Algorithm 3: greedy over blocks and guesses), `two_level_two_stage`, `two_level_srbsc_fix`, and the proved ratio (`two_level_guarantee`) |
| `families.py` | structured instance families: the family that is tight for GREEDY-RBSC, the threshold-rule instance, planted Min k-Union instances; the SRBSC-FIX families of Section 4.5 (`decoy_srbsc_fix`, `rows_and_columns`, `aggregation_exclusion`); the two-stage families of Section 5.5 (`decoy_two_stage`, `hub_two_stage`, `combined_two_stage`); the random families of the follow-up studies (`sparse_srbsc_fix`, `planted_srbsc_fix`, `random_two_stage_family`) |
| `tests/` | tests of every inequality of the analysis on instances with a brute-force optimum; replays of the proofs of the lower bounds on small members of the families; tests of the generators and helpers of the follow-up studies; `test_followup_numbers.py` recomputes the numbers behind the conclusions of Section 8 from the result files, without the report script |
| `experiments/` | Section 7: `run_pilot.py`, `run_structured.py`, `run_ablation.py`, `lazy_check.py`, `run_two_stage.py`, `make_report.py`.  Section 8 (follow-up studies): `run_s1_many_sets.py`, `run_s2_planted.py`, `run_s4_robust.py`, `run_s5_two_stage.py`, `run_s6_guesses.py`, `run_s7_in_situ.py`, `run_s8_penalties.py`, `run_s9_anytime.py`, the inspection scripts `inspect_theory_budget.py` and `inspect_planted_cover.py`, their shared helpers `followup_common.py`, and `make_followup_report.py` |
| `results/` | result files, the records of the two inspection scripts, `summary.md` (Section 7) and `summary_followup.md` (Section 8) |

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

The two-level algorithm treats the reduced instance as a union of blocks (for 2S-SRBSC the
first-stage sets and the second-stage sets of each scenario; for SRBSC-FIX the first-stage
sets and one block per penalty set).  A step runs Algorithm 1 inside every block for a grid of
guesses of what that block should cost, keeps for each run the initial part with the smallest
cost per newly covered blue element, and adds the best of these to the cover.  Its ratio is
of order `max{n, n_max}^(1/3)` up to two logarithmic factors; the number of scenarios enters
only through the logarithm of the number of blue element-scenario pairs (Theorem 5.3,
Corollary 5.5).

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r ../corrected/requirements.txt
python -m pytest                                    # the test suite, about a minute
python experiments/run_pilot.py --family thesis --reps 10 --workers 3 --out results/pilot_thesis.csv
python experiments/run_pilot.py --family algorithm7 --reps 10 --workers 3 --out results/pilot_algorithm7.csv
python experiments/run_structured.py                # families, planted instances, random search
python experiments/run_ablation.py --family thesis --reps 4 --out results/ablation_thesis.csv
python experiments/lazy_check.py                    # lazy against eager evaluation of the linear programs
python experiments/run_two_stage.py --study families scenarios fix   # Section 7.3 of the write-up
python experiments/make_report.py --tex-dir "<thesis repo>/3. rbsc_appx_cmv/tables"
```

The costs in the result files are deterministic and are reproduced exactly by these commands; the
running times are not.  `make_report.py` writes `results/summary.md`; give `--summary <file>` to
write the summary elsewhere, for instance to compare it with the one in the repository.

The results on record were produced with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 (HiGHS) and
pandas 3.0.5.  The costs depend on which optimal solution HiGHS returns for a linear program, so
another SciPy version can give other costs, and the tests that compare a fresh run with a record
can then fail without anything being wrong.  The test suite and the report scripts were also run
with NumPy 2.5.5 and pandas 3.1.2 (same SciPy): all tests pass and every table and summary comes
out identical.

The follow-up studies of Section 8 (S3 is the pilot's script on all 30 instances of every cell):

```bash
python experiments/run_pilot.py --family thesis --reps 30 --workers 3 --out results/full_thesis.csv          # S3
python experiments/run_pilot.py --family algorithm7 --reps 30 --workers 3 --out results/full_algorithm7.csv  # S3
python experiments/run_s4_robust.py       # S4: the robust problem
python experiments/run_s6_guesses.py      # S6: the guess as a parameter
python experiments/run_s7_in_situ.py      # S7: slack of the analysis at the right guess
python experiments/run_s8_penalties.py    # S8: penalties and scenario probabilities
python experiments/run_s9_anytime.py      # S9: cost against time (the portfolio part is computed from S3)
python experiments/inspect_theory_budget.py   # what the budget of the theorem does on the instances of S1, S2, S4, S8
python experiments/run_s5_two_stage.py    # S5: general two-stage instances
python experiments/run_s2_planted.py      # S2: planted instances
python experiments/inspect_planted_cover.py   # S2: what the covers look like on three planted instances
python experiments/run_s1_many_sets.py    # S1: many first-stage sets
python experiments/make_followup_report.py --tex-dir "<thesis repo>/3. rbsc_appx_cmv/tables"
```

Each `run_s*.py` writes `results/<name>.csv` by default, takes `--workers`, and appends the
finished instances to `<out>.part.jsonl` while it runs, so that an interrupted run continues
where it stopped.  `make_followup_report.py` writes `results/summary_followup.md` and the tables
of Section 8; it skips a study whose result file is missing.

On the machine that was used (four cores, shared with other jobs) the computing time recorded
for the algorithms is about half an hour for the two runs of S3 (three workers), 16 minutes for
S4, 40 minutes for S6, 75 minutes for S8 and 7 minutes for S9 (one worker each); S7 takes a few
minutes.  S5 took about an hour on one core, 22 minutes of it in the algorithms and most of the
rest in the mixed-integer programs that supply the reference costs.  S1 took three to four hours
with three workers (eleven hours of recorded computing time) and S2 about 50 minutes with four.
`inspect_theory_budget.py` takes about three minutes and `inspect_planted_cover.py` a few
seconds.  S1 stops at 640 first-stage sets with 20 scenarios, and at 160 sets (the chapter's
family) and 320 sets (the sparse family) with 40 scenarios: a trial with 640 sets and 80
scenarios was stopped when LP-RBSC alone had run for more than ten minutes.

The pseudo-code of the write-up leaves ties open (which bundle a round takes, which family a
step of the two-level algorithm takes), and the cost of a cover depends on how they are broken.
The implementation's rule is fixed: the bundle of smallest index; the shortest initial part of
a run; the first candidate in the order of the blocks, then of the guesses, then of the budgets
(Section 6 of the write-up).  Another admissible rule can return another cost.

In `results/fix_families.csv` the column `opt_source` says where the optimum of an instance
comes from: `milp` (then `opt_proved` says whether the solver proved it) or `closed form` (the
value derived in Section 4.5, used where the mixed-integer program is not run).  In
`two_stage_families.csv` the optimum is always the closed form, and `opt_verified` says whether
the mixed-integer program confirmed it.

The pilot regenerates the SRBSC-FIX instances of the chapter from the same seeds and reads
the exact optimum and the costs of the three existing algorithms from
`../corrected/results/`; only CMV is run.  The pilot, the structured studies and the ablation
take about twenty minutes on four cores; `run_two_stage.py` takes about another twenty, most
of it on the largest instances of the gadget family.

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

## What the block-structure experiments show

`run_two_stage.py` writes `results/two_stage_families.csv`, `two_stage_scenarios.csv` and
`fix_families.csv`; the tables are in `results/summary.md`.  In short:

* The lower bounds of the write-up occur at small sizes and are as large as proved.  With the
  budget of the analysis, Algorithm 1 returns 15 to 51 times the optimum on the two-stage
  family `decoy_two_stage` (one first-stage set, four second-stage sets per scenario, 25 to
  400 scenarios) and 26 to 73 times the optimum on `decoy_srbsc_fix`; every other
  configuration is optimal there.  With budget 0 it loses a factor that grows with the size
  of a block on `hub_two_stage`.  On `aggregation_exclusion` (Proposition 4.6) the cheapest
  cover over the grids of guesses and budgets tried has first-stage cost exactly the proved
  lower bound, 1.08 to 2.09 times the optimum for 29 to 761 first-stage sets.
* The two-level algorithm, with budget 0 offered next to its own, is optimal on every
  instance of these families on which it was run, except on `rows_and_columns`, the classical
  bad instance for greedy set cover, where every algorithm except LP-RBSC loses `p/2` or
  more.  With its own budget alone it can return a whole block (Section 5.6).
* GREEDY-RBSC and LP-RBSC are optimal on almost all of these instances: they are hard for
  Algorithm 1 as specified, not hard instances.
* On random two-stage instances with 4 first-stage sets, 5 second-stage sets per scenario and
  2 to 80 scenarios, the two-level algorithm with budget 0 offered is no better than
  Algorithm 1 with a grid of budgets (mean ratios 1.03 to 1.07 against 1.01 to 1.06) and
  slower (3 seconds against 0.4 at 80 scenarios); LP-RBSC is optimal on 56 of the 60
  instances.  With its own budget alone the two-level algorithm solves no linear program on
  these instances (the budget leaves every set of a block light) and has mean ratios 1.07 to
  1.13.

## What the follow-up studies show

`results/summary_followup.md` has every table and the facts behind every number of Section 8.
In short (Section 8.10 of the write-up has the caveats):

* The regime of the guarantee is not reached.  On the 1682 instances of S1, S2, S4 and S8, with
  up to 640 first-stage sets, the configuration with the budget of the theorem makes no round
  and returns every set that its guess keeps in 4595 of its 4788 runs with a positive budget,
  and no run excludes more than half of its budget.  The budget grows with the instance; the
  red weight that sets share, which is all it can exclude, does not.
* The grid configuration (guesses spaced by 1.25; budgets 0, 1/4, 1 and that of the theorem)
  keeps its standing on the 800 instances of the chapter that played no part in its choice
  (mean gap 1.9% and 1.1%, median 0), on the robust problem (mean gaps 1.4% to 2.1%) and for
  penalties from half to four times the chapter's.  Its covers never come from the runs with
  the budget of the theorem.
* With 30 to 640 first-stage sets it stays within 4% of the best known cost on the chapter's
  dense family, level with GREEDY-RBSC; on a sparse family GREEDY-RBSC is the better one at the
  largest sizes.  At 640 sets and 20 scenarios it takes four to eleven minutes, GREEDY-RBSC at
  most a few seconds.
* On planted instances with up to 300 vertices, and on their versions with eight scenarios and
  with penalties, it no longer has the lowest ratio: it is level with GREEDY-RBSC without
  weights and behind it with eight scenarios and, on the larger graphs, with penalties.  Small
  positive budgets matter most here (cheaper than budget 0 on 62 of the 96 instances).  No
  algorithm is close to the optimum: where it is proved, the best mean ratio is 1.16 to 1.44.
* The two-level algorithm, with budget 0 offered next to its own, is the best of the algorithms
  on random two-stage instances with twenty second-stage sets per scenario (mean ratio 1.07 to
  1.10; better than the grid configuration on 48 of 60 runs).  With five or fewer second-stage
  sets it is behind.
* The guess is a parameter that selects among covers and not a quantity to be known
  accurately: with the optimum as the only guess the mean gap is 9.6% and 7.5%, and refining
  the grid from a factor 2 to 1.05 lowers it from 13.5% to 1.5% on Family T at twelve times the
  number of linear programs.
* With the right guess and budget 0, the bound of the analysis is a median of 213 to 1117 times
  what the run pays, and no single step of the proof is responsible.
* As a fourth member of the portfolio the grid configuration lowers the mean gap from 1.11% to
  0.59% on Family T and from 0.37% to 0.17% on Family A.

## How this was checked

The record of the reviews of the write-up and of this code, with what each found, is in the
thesis repository, `3. rbsc_appx_cmv/README.md`.  In short: the code and the write-up were
written by an AI assistant; automated referees re-derived the proofs, wrote their own
implementations of the algorithms from the pseudo-code and compared them with this one; no
person has read the proofs.  Section 8 (the follow-up studies) was written after those reviews:
its numbers are generated by `make_followup_report.py`, one test regenerates the summary on
record and another recomputes the numbers behind its conclusions without that script, and an
independent check of it was cut off before it reported; the record says what was and was not
checked.
