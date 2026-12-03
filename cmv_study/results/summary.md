# Pilot results of the CMV study

Instances: Family T: 200, Family A: 200.

## pilot_gaps

Median (mean) optimality gap in percent of the first-stage cost, by number n of first-stage sets.

| family | n | LP-RBSC | GREEDY-RBSC | threshold | best of the three | CMV, coarse | CMV, grid |
|---|---|---|---|---|---|---|---|
| T | 3 | 0.0 (0.0) | 2.8 (6.4) | 2.5 (5.9) | 0.0 (0.0) | 0.0 (5.3) | 0.0 (0.5) |
| T | 5 | 0.0 (0.3) | 0.5 (3.6) | 3.8 (6.9) | 0.0 (0.1) | 2.0 (7.8) | 0.0 (0.9) |
| T | 10 | 0.0 (5.9) | 0.0 (2.1) | 7.8 (11.3) | 0.0 (1.1) | 6.2 (10.6) | 0.0 (1.0) |
| T | 15 | 8.2 (8.9) | 0.6 (2.7) | 10.9 (15.0) | 0.0 (2.0) | 15.6 (21.9) | 0.0 (2.5) |
| T | 20 | 15.7 (18.3) | 1.7 (3.1) | 17.0 (20.5) | 1.2 (2.7) | 13.1 (21.9) | 0.0 (2.5) |
| T | all | 0.0 (6.7) | 1.4 (3.6) | 8.8 (11.9) | 0.0 (1.2) | 6.3 (13.5) | 0.0 (1.5) |
| A | 3 | 0.0 (0.0) | 0.0 (2.7) | 0.0 (4.2) | 0.0 (0.0) | 0.0 (6.3) | 0.0 (0.6) |
| A | 5 | 0.0 (0.6) | 0.0 (1.6) | 0.0 (4.8) | 0.0 (0.2) | 1.5 (9.4) | 0.0 (0.3) |
| A | 10 | 0.0 (1.1) | 0.0 (1.9) | 8.4 (13.8) | 0.0 (0.1) | 7.8 (15.8) | 0.0 (1.5) |
| A | 15 | 0.0 (4.5) | 0.0 (2.8) | 11.8 (16.9) | 0.0 (0.3) | 6.2 (8.6) | 0.0 (2.3) |
| A | 20 | 0.0 (4.8) | 0.0 (3.5) | 15.7 (18.1) | 0.0 (0.7) | 8.7 (12.6) | 0.1 (3.8) |
| A | all | 0.0 (2.2) | 0.0 (2.5) | 7.3 (11.6) | 0.0 (0.3) | 5.0 (10.6) | 0.0 (1.7) |

## pilot_summary

Share of instances solved to optimality, largest gap, and head-to-head counts against CMV with the grid.

| family | method | optimal (%) | max gap (%) | CMV grid better | tie | CMV grid worse |
|---|---|---|---|---|---|---|
| T | LP-RBSC | 62 | 55.4 | 75 | 98 | 27 |
| T | GREEDY-RBSC | 45 | 40.8 | 74 | 92 | 34 |
| T | threshold | 16 | 70.8 | 156 | 42 | 2 |
| T | best of the three | 74 | 14.8 | 26 | 124 | 50 |
| T | CMV, coarse | 31 | 94.5 | 120 | 74 | 6 |
| T | CMV, grid | 64 | 13.8 |  |  |  |
| A | LP-RBSC | 87 | 40.7 | 27 | 135 | 38 |
| A | GREEDY-RBSC | 67 | 33.7 | 44 | 127 | 29 |
| A | threshold | 38 | 73.3 | 119 | 79 | 2 |
| A | best of the three | 92 | 8.8 | 9 | 143 | 48 |
| A | CMV, coarse | 40 | 65.9 | 104 | 91 | 5 |
| A | CMV, grid | 73 | 22.2 |  |  |  |

## pilot_time

Median running time in seconds and median number of linear programs solved by CMV (CMV measured in a pool of 3 worker processes).

| family | n | LP-RBSC | GREEDY-RBSC | CMV, coarse | CMV, grid | LPs (coarse) | LPs (grid) |
|---|---|---|---|---|---|---|---|
| T | 3 | 0.023 | 0.001 | 0.008 | 0.054 | 0 | 9 |
| T | 5 | 0.026 | 0.001 | 0.011 | 0.102 | 3 | 25 |
| T | 10 | 0.050 | 0.002 | 0.076 | 0.496 | 35 | 227 |
| T | 15 | 0.083 | 0.003 | 0.193 | 0.937 | 74 | 434 |
| T | 20 | 0.196 | 0.005 | 0.362 | 2.123 | 106 | 919 |
| A | 3 | 0.009 | 0.000 | 0.003 | 0.033 | 0 | 3 |
| A | 5 | 0.010 | 0.001 | 0.005 | 0.044 | 1 | 9 |
| A | 10 | 0.017 | 0.001 | 0.011 | 0.182 | 2 | 87 |
| A | 15 | 0.019 | 0.002 | 0.033 | 0.382 | 14 | 206 |
| A | 20 | 0.022 | 0.003 | 0.050 | 0.556 | 17 | 281 |

## pilot_budget

CMV with guesses spaced by 1.25: median (mean) gap of the smallest first-stage cost of each exclusion budget; the number of instances on which each budget attains the smallest of the four costs (ties count for every budget that attains it; where no set is shared the budget of the analysis is 0); and the number of instances on which the better of the budgets 1/4 and 1 is strictly cheaper / strictly more expensive than budget 0.

| family | A = 0 | A = 1/4 | A = 1 | A = A* | attain the minimum | positive better / worse |
|---|---|---|---|---|---|---|
| T | 0.0 (2.4) | 0.0 (2.2) | 0.0 (3.0) | 11.7 (19.7) | 157 / 166 / 150 / 21 | 43 / 11 |
| A | 0.0 (2.5) | 0.0 (2.3) | 0.0 (2.8) | 15.5 (20.7) | 169 / 169 / 166 / 42 | 31 / 10 |

## pilot_covers

Number of covers each method builds and chooses from: smallest / median / largest over the instances.

| family | LP-RBSC | threshold rule | GREEDY-RBSC | CMV, coarse | CMV, grid |
|---|---|---|---|---|---|
| T | 1 | 1 | 4 / 11 / 21 | 4 / 6 / 8 | 36 / 64 / 92 |
| A | 1 | 1 | 3 / 10 / 20 | 1 / 5 / 8 | 4 / 52 / 84 |

## families

Cost divided by the optimum on the structured SRBSC-FIX families.

| family | n | N | GREEDY-RBSC | LP-RBSC | threshold | CMV, coarse | CMV, grid |
|---|---|---|---|---|---|---|---|
| greedy-tight | 1 | 50 | 4.49 | 1.00 | 1.00 | 4.49 | 1.00 |
| greedy-tight | 1 | 400 | 6.56 | 1.00 | 1.00 | 6.56 | 1.00 |
| greedy-tight | 2 | 50 | 7.03 | 1.00 | 1.00 | 1.00 | 1.00 |
| greedy-tight | 2 | 400 | 11.13 | 1.00 | 1.00 | 1.00 | 1.00 |
| greedy-tight | 3 | 50 | 9.11 | 1.00 | 1.00 | 1.00 | 1.00 |
| greedy-tight | 3 | 400 | 15.21 | 1.00 | 1.00 | 1.00 | 1.00 |
| greedy-tight | 5 | 50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| greedy-tight | 5 | 400 | 22.46 | 1.00 | 1.00 | 1.00 | 1.00 |
| greedy-tight | 8 | 50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| greedy-tight | 8 | 400 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| halved penalties | 1 | 50 | 2.25 | 1.00 | 1.00 | 2.25 | 2.25 |
| halved penalties | 1 | 400 | 3.28 | 1.00 | 1.00 | 3.28 | 3.28 |
| halved penalties | 2 | 50 | 3.52 | 1.00 | 1.00 | 3.52 | 1.00 |
| halved penalties | 2 | 400 | 5.57 | 1.00 | 1.00 | 5.57 | 1.00 |
| halved penalties | 3 | 50 | 4.55 | 1.00 | 1.00 | 1.00 | 1.00 |
| halved penalties | 3 | 400 | 7.60 | 1.00 | 1.00 | 1.00 | 1.00 |
| halved penalties | 5 | 50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| halved penalties | 5 | 400 | 11.23 | 1.00 | 1.00 | 1.00 | 1.00 |
| halved penalties | 8 | 50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| halved penalties | 8 | 400 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| threshold-tight | 5 | 1 | 1.00 | 1.00 | 5.00 | 1.00 | 1.00 |
| threshold-tight | 20 | 1 | 1.00 | 1.00 | 20.00 | 1.00 | 1.00 |
| threshold-tight | 40 | 1 | 1.00 | 1.00 | 40.00 | 1.00 | 1.00 |

## planted

Planted Min k-Union instances: mean (largest) cost divided by the optimum over the seeds.

| vertices | sets | blue | optimum | GREEDY-RBSC | LP-RBSC | threshold | CMV, coarse | CMV, grid |
|---|---|---|---|---|---|---|---|---|
| 40 | 106 | 40 | 7.0 | 1.60 (1.71) | 3.09 (3.29) | 5.63 (5.71) | 1.57 (1.86) | 1.43 (1.57) |
| 60 | 199 | 80 | 9.2 | 1.55 (1.78) | 3.06 (3.67) | 6.47 (6.67) | 1.74 (1.89) | 1.37 (1.89) |
| 80 | 279 | 120 | 12.0 | 1.43 (1.58) | 3.38 (3.75) | 6.52 (6.67) | 1.78 (2.00) | 1.38 (1.58) |

## planted_budget

Planted instances, CMV with guesses spaced by 1.25, by exclusion budget: mean (largest) cost divided by the optimum; the number of instances on which the better of the budgets 1/4 and 1 is strictly cheaper / more expensive than budget 0, and on which the grid is strictly cheaper / more expensive than GREEDY-RBSC.

| vertices | A = 0 | A = 1/4 | A = 1 | A = A* | positive better / worse | grid better / worse |
|---|---|---|---|---|---|---|
| 40 | 1.49 (1.57) | 1.49 (1.57) | 1.43 (1.57) | 5.63 (5.71) | 1 / 0 | 3 / 0 |
| 60 | 1.74 (1.89) | 1.63 (1.89) | 1.37 (1.89) | 6.47 (6.67) | 3 / 0 | 3 / 2 |
| 80 | 1.65 (1.83) | 1.65 (1.83) | 1.38 (1.58) | 6.52 (6.67) | 3 / 0 | 2 / 3 |

## lazy_eager

Lazy against eager evaluation of the linear programs: first three instances of the cell with 20 first-stage sets and 40 scenarios, budget 0, guesses OPT and 2 OPT.

| family | runs | rounds | LPs, lazy | LPs, eager | same rounds |
|---|---|---|---|---|---|
| T | 6 | 63 | 801 | 6406 | yes |
| A | 6 | 58 | 189 | 1866 | yes |

## search

Random tiny instances with exact optima: mean (largest) cost divided by the optimum.

| problem | instances | GREEDY-RBSC | LP-RBSC | threshold | CMV, coarse | CMV, grid |
|---|---|---|---|---|---|---|
| SRBSC-FIX | 1500 | 1.004 (1.50) | 1.003 (1.50) | 1.082 (3.00) | 1.011 (1.76) | 1.003 (1.33) |
| RRBSC | 1500 | 1.007 (1.64) | 1.003 (1.78) | 1.207 (3.56) | 1.007 (1.50) | 1.004 (1.50) |
| 2S-SRBSC | 1500 | 1.017 (2.00) | 1.001 (1.57) | 1.092 (3.00) | 1.011 (1.50) | 1.008 (1.50) |

## guarantees

Proved ratios for SRBSC-FIX with n first-stage sets and N blue pairs: threshold rule n; GREEDY-RBSC min{2 sqrt((n+N) H(N)), 2 n H(N)}; LP-RBSC 2 sqrt(N (1 + eps n)) with eps = 0.1; CMV with weights: the smaller of the ratios of Theorem 3.5 and Proposition 4.3 with slack 1 and a guess equal to the optimum.

| N | n | threshold rule | GREEDY-RBSC | LP-RBSC | CMV, weighted | smallest |
|---|---|---|---|---|---|---|
| 100 | 10 | 10 | 48 | 28 | 151 | threshold rule |
| 100 | 1,000 | 1,000 | 151 | 201 | 2,132 | GREEDY-RBSC |
| 100 | 1.0 x 10^5 | 1.0 x 10^5 | 1,441 | 2,000 | 15,289 | GREEDY-RBSC |
| 10,000 | 10 | 10 | 196 | 283 | 505 | threshold rule |
| 10,000 | 1,000 | 1,000 | 656 | 2,010 | 4,143 | GREEDY-RBSC |
| 10,000 | 1.0 x 10^5 | 1.0 x 10^5 | 2,075 | 20,001 | 23,345 | GREEDY-RBSC |
| 1.0 x 10^6 | 10 | 10 | 288 | 2,828 | 1,012 | threshold rule |
| 1.0 x 10^6 | 1,000 | 1,000 | 7,591 | 20,100 | 7,652 | threshold rule |
| 1.0 x 10^6 | 1.0 x 10^5 | 1.0 x 10^5 | 7,958 | 2.0 x 10^5 | 37,291 | GREEDY-RBSC |
| 1.0 x 10^9 | 10 | 10 | 426 | 89,443 | 2,173 | threshold rule |
| 1.0 x 10^9 | 1,000 | 1,000 | 42,601 | 6.4 x 10^5 | 14,906 | threshold rule |
| 1.0 x 10^9 | 1.0 x 10^5 | 1.0 x 10^5 | 2.9 x 10^5 | 6.3 x 10^6 | 69,182 | CMV |

## ablation

Ablation on 80 instances of Family T (reference: guesses spaced by 1.25, budget 0, selection by LP value); seconds and LPs are means over the instances.

| configuration | median gap (%) | mean gap (%) | max gap (%) | optimal (%) | seconds | LPs |
|---|---|---|---|---|---|---|
| reference | 0.0 | 2.7 | 18.5 | 54 | 0.53 | 158 |
| budget=theory | 80.7 | 84.0 | 406.6 | 9 | 0.01 | 0 |
| eta=1.0 | 4.3 | 13.3 | 92.6 | 34 | 0.22 | 56 |
| greedy-candidates | 6.3 | 9.7 | 46.5 | 28 | 0.69 | 226 |
| no-step-pruning | 1.2 | 3.5 | 21.3 | 45 | 0.51 | 158 |
| all-budgets | 0.0 | 1.5 | 11.8 | 63 | 1.31 | 427 |
| all-budgets,select=ratio | 0.0 | 1.7 | 19.4 | 61 | 1.65 | 465 |
| select=ratio,eta=1 | 4.3 | 11.0 | 74.4 | 34 | 0.26 | 58 |
| select=ratio | 0.0 | 2.7 | 33.1 | 55 | 0.67 | 171 |
| budget=0.25 | 0.0 | 2.1 | 14.0 | 56 | 0.47 | 149 |
| budget=1.0 | 0.0 | 2.3 | 19.0 | 57 | 0.29 | 120 |
| budget=4.0 | 3.6 | 8.5 | 62.5 | 30 | 0.05 | 16 |
| eta=0.1 | 0.0 | 2.0 | 14.8 | 59 | 1.16 | 364 |
| eta=0.5 | 0.8 | 3.4 | 21.3 | 49 | 0.29 | 83 |
| GREEDY-RBSC | 1.0 | 3.2 | 29.6 | 46 |  |  |
| LP-RBSC | 0.0 | 6.9 | 55.4 | 61 |  |  |
| threshold rule | 7.6 | 11.4 | 70.8 | 18 |  |  |
