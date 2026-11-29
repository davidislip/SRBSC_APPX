# Corrected, open-source implementation

This folder contains a from-scratch, open-source re-implementation of the experiments in
the thesis chapter *Stochastic Red-Blue Set Covering: Approximation Algorithms*.  It
needs no commercial solver: linear and mixed-binary programs are solved with HiGHS
through SciPy.

The original code (`../rbsc.py`, `../Results - Apx.ipynb`) is left untouched.

## Layout

| Path | Contents |
|---|---|
| `srbsc/` | the library: problem definitions, reductions, algorithms, exact solvers, generators |
| `tests/` | the test-suite (`pytest`) |
| `experiments/` | scripts that run the experiments and build the tables and figures |
| `results/` | raw results, tables and figures produced by those scripts |

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest            # run from this folder
```
