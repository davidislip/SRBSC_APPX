# Handoff note for branch `claude/peaceful-brown-0czpi1`

State on 17 December 2026.  The same file is at the root of both repositories, `SRBSC_APPX`
(code) and `phd-thesis` (write-ups).  It describes a branch that has not been merged; delete
it when the branch is merged or dropped.

## What the branch holds

Two pieces of work on thesis Chapter 4, *Stochastic Red-Blue Set Covering: Approximation
Algorithms*.  Both live in new folders.  No file that was in either repository before is
changed: the thesis is kept as submitted, and the original code (`rbsc.py`, the notebook, the
result files) is as it was.

| | Code, in `SRBSC_APPX` | Write-up, in `phd-thesis` | When (2026) |
|---|---|---|---|
| **1. Corrected chapter.**  A corrected rewrite of the chapter and its appendix, and an open-source re-implementation of its experiments. | `corrected/` | `3. rbsc_appx_corrected/`: `chapter4_corrected.pdf` (52 pages), `CHANGES.md` | 29 Nov to 1 Dec |
| **2. Study of a third algorithm.**  The algorithm of Chlamtáč, Makarychev and Vakilian (arXiv:2302.00213, "CMV") with red weights, what it gives for the chapter's three problems, a second algorithm for the two-stage problem, lower bounds, experiments. | `cmv_study/` | `3. rbsc_appx_cmv/`: `cmv_study.pdf` (76 pages) | 3 to 16 Dec |

Where to start reading:

1. `phd-thesis/3. rbsc_appx_corrected/CHANGES.md`: every difference from the thesis chapter,
   with reasons, and what was not verified.
2. `phd-thesis/3. rbsc_appx_cmv/cmv_study.pdf`, Section 1 (seven findings) and Section 9 (open
   questions, how the statements were checked).
3. The four READMEs (`corrected/`, `cmv_study/`, and the two folders in `phd-thesis`): layout,
   commands to reproduce, main results, record of the reviews.

In both repositories the branch is ahead of `main`, and `main` has not moved since the branch
was cut (`dea5667` in `SRBSC_APPX`, `1b18d2d` in `phd-thesis`), so each can be merged by
fast-forward.  No pull request has been opened.

## What was verified on 17 December

A cold start was rehearsed from the pushed branches (`0e12d93` in `SRBSC_APPX`, `af45da7` in
`phd-thesis`; the only later commits are the housekeeping listed under rule 2 below and this
note): fresh clones, and a fresh Python environment built only from
`corrected/requirements.txt`.

| Check | Result |
|---|---|
| `python -m pytest` in `corrected/` | 69 passed, in a few seconds |
| `python -m pytest` in `cmv_study/` | 146 passed, in under a minute |
| `make_tables.py`, `make_report.py`, `make_followup_report.py`, run as their READMEs say | every table and summary comes out byte for byte as committed; the two generated figures render identically |
| `latexmk -pdf cmv_study.tex` | 76 pages, no undefined reference, same text as the committed PDF |
| the thesis with the corrected chapter, then the chapter cut out | 249 pages, no undefined reference; the 52 pages have the same text as the committed PDF |

Versions.  The results on record were produced with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1
(HiGHS), pandas 3.0.5, NetworkX 3.7, Matplotlib 3.11.2.  The rehearsal used NumPy 2.5.5 and
pandas 3.1.2 with the same SciPy.  LaTeX: TeX Live 2023 as packaged by Ubuntu 24.04, latexmk
4.83, biber 2.19.  The experiments themselves were not rerun in the rehearsal (they take
hours; the READMEs give the times).

## Setting up

```bash
# Python, from SRBSC_APPX/corrected (its .gitignore covers .venv/)
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest && (cd ../cmv_study && python -m pytest)

# LaTeX, on Ubuntu 24.04 (this is the set that was installed; about 850 MB)
apt-get install -y --no-install-recommends latexmk biber lmodern ghostscript poppler-utils \
    texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended \
    texlive-science texlive-pictures texlive-bibtex-extra texlive-plain-generic texlive-font-utils
```

No commercial solver is needed.  Run the Python commands from inside `corrected/` or
`cmv_study/`: each has a `pytest.ini` that sets the import path, and `cmv_study` imports the
package `srbsc` from `../corrected`.

## Working on it

* **Numbers come from scripts.**  The tables, the two generated figures and the numbers that the
  write-ups quote from the experiments are produced from the result files:
  `corrected/experiments/make_tables.py` (with `--copy-to` the thesis folder),
  `cmv_study/experiments/make_report.py` and `make_followup_report.py` (with `--tex-dir`).  After a result file changes: regenerate, rebuild the PDF, and commit the two
  repositories together.  A test fails if `cmv_study/results/summary_followup.md` no longer
  matches its result files; the other summaries and tables have no such test, so regenerate
  them and look at `git diff`.
* **Rebuilding the note:** `latexmk -pdf cmv_study.tex` inside `3. rbsc_appx_cmv/` (standalone;
  the auxiliary files are ignored by git).
* **Rebuilding the corrected chapter:** `bash "3. rbsc_appx_corrected/make_chapter_pdf.sh"` from
  the root of `phd-thesis`.  It builds in a temporary copy and replaces `chapter4_corrected.pdf`.
  The plain `latexmk` command of that folder's README works too but leaves thirteen
  `main_corrected.*` files in the thesis root, which must not be committed.
* **Do not build `main.tex` in place.**  The thesis repository tracks the auxiliary files of the
  submitted thesis (`main.aux`, `main.bbl`, `main.log`, ...); building `main.tex` would rewrite
  them.  The driver `main_corrected.tex` has its own job name and leaves them alone.
* **A rebuilt PDF always differs in its bytes** (the build stamps the time).  Commit a PDF only
  when its sources changed.
* **Long runs.**  The scripts `cmv_study/experiments/run_s*.py` checkpoint to
  `<out>.part.jsonl` and continue where they stopped.  The largest study took three to four
  hours with three worker processes on a shared four-core machine; `cmv_study/README.md` has
  the times of the others.
* The folder names in `phd-thesis` begin with a digit and contain a space: quote them.

## Rules the work followed

Keep them unless the owner of the thesis says otherwise.

1. The thesis is kept as submitted.  Nothing outside the two new folders of each repository is
   edited, and no edit to the thesis is proposed in the write-ups.  The corrected chapter is a
   derivative of the chapter and not a replacement.  `CHANGES.md`, Section 4, lists where the
   introduction and conclusion of the thesis describe the chapter differently; they stay as
   they are.
2. The corrected chapter and its code were finished on 1 December and were not changed by the
   study of the third algorithm.  The only later changes there are the housekeeping of
   17 December: a script and a README paragraph for rebuilding the PDF, an upper bound on pandas
   in `requirements.txt`, and `.venv/` in `.gitignore`.
3. The paper of Chlamtáč, Makarychev and Vakilian is not copied into the repositories.
4. Work goes to this branch only, and a pull request is opened only when the owner asks.

## Open

For the owner to decide:

1. **Merging.**  Nothing is merged and no pull request exists.
2. **No person has read the proofs.**  Both write-ups say so.  The new statements were checked
   by automated referees and by tests on small instances with brute-force optima; the READMEs
   record what each check covered and what it did not.  The statements that carry the results
   are Lemma C and Proposition B of the corrected chapter, and Theorem 3.5, Corollary 4.1,
   Propositions 4.2, 4.3 and 4.6, Lemmas 5.1 and 5.2 and Theorem 5.3 of the note; the proofs
   in the note are at most a page or two each.
3. **Section 8 of the note (the nine follow-up studies) has had no independent review.**  An
   automated check was cut off before it reported.  Its numbers are generated by a script and
   pinned by two tests, and the writer rechecked them; `3. rbsc_appx_cmv/README.md`, "Third
   version", says exactly what was and was not checked.
4. **The corrected chapter has not been brought in line with the note.**  Its Section 4.3.5 and
   its conclusion say that whether the third algorithm extends to weighted red elements is
   open; the note extends it (Section 3) and applies it to the three problems (Section 4).
   They also call its ratio for RRBSC polylogarithmic in the number of scenarios, where the
   precise statement is polylogarithmic in the numbers of red and blue element-scenario pairs.
   `CHANGES.md`, Section 5, says that the paper could not be opened when the chapter was
   revised; it has since been read in full for the note (Section 2).
5. **Papers not read at the source** (`CHANGES.md`, Section 5): those of Carr et al., of Peleg,
   and of Dinur and Safra.  What the chapter attributes to them was checked against excerpts
   and secondary sources only.

Technical:

6. **pandas 4.**  The scripts read result files with `read_csv(float_precision="round_trip")`
   in eight places (seven in `cmv_study/experiments/`, one in `corrected/experiments/`).  pandas
   3.1 deprecates the argument, so `requirements.txt` now asks for pandas below 4.  With pandas
   3.0.5 the default parser does not return every float as written (369 columns of the result
   files differ), so the argument is needed there; with 3.1.2 the default returns the same
   values on all 26 result files.  The lasting fix is to pass the argument only for pandas
   below 3.1.
7. **Other SciPy versions are untested.**  The costs depend on which optimal solution HiGHS
   returns for a linear program.  With another SciPy the tests that compare a fresh run with a
   record can fail without anything being wrong.
8. **Limits of the experiments.**  Section 8.10 of the note lists what the studies do not show:
   none tests the guarantee; the instances are random draws from five generators; cells are
   small and no test of significance was made; running times were measured on a shared machine.
9. **Research questions:** Section 9 of the note.

## Not in the repositories

* The reports of the automated referees and the scripts they wrote (their own implementations
  of the algorithms, their test runs).  They existed only in the working space of the session
  that produced this branch.  The READMEs and `CHANGES.md` summarise what each found.
* The paper itself (rule 3) and the logs of the long runs.  The result files are committed.

## Suggested next steps

1. The owner reads Section 1 of the note and `CHANGES.md`, and decides whether and how to merge.
2. A person reads the short proofs listed under "Open", item 2.
3. An independent review of Section 8 of the note: recompute the numbers of each subsection
   from `cmv_study/results/` without `make_followup_report.py`, rerun a sample of instances of
   each study and compare the costs with the records, and read the text against
   `results/summary_followup.md`.
4. If wanted, change the two passages of the corrected chapter named under "Open", item 4, and
   record the change in `CHANGES.md`.
5. Before moving to pandas 4, make the change described under "Open", item 6.
