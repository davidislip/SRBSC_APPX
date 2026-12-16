# Results of the follow-up studies S1 to S9

## s3_gaps

S3, all 600 instances of each family: median (mean) optimality gap in percent.  pilot: the 200 instances of the pilot; held out: the other 400.

| family | instances | LP-RBSC | GREEDY-RBSC | threshold | best of the three | CMV, coarse | CMV, grid |
|---|---|---|---|---|---|---|---|
| T | n = 3 (120) | 0.0 (0.1) | 2.7 (7.0) | 1.9 (5.1) | 0.0 (0.0) | 0.0 (5.8) | 0.0 (0.7) |
| T | n = 5 (120) | 0.0 (0.9) | 1.2 (4.7) | 4.0 (6.5) | 0.0 (0.3) | 1.4 (6.8) | 0.0 (1.2) |
| T | n = 10 (120) | 0.0 (6.2) | 0.0 (1.9) | 8.0 (11.1) | 0.0 (0.8) | 6.3 (14.5) | 0.0 (1.5) |
| T | n = 15 (120) | 7.7 (10.0) | 0.7 (3.0) | 12.5 (16.7) | 0.0 (1.7) | 21.1 (24.8) | 0.0 (2.3) |
| T | n = 20 (120) | 14.1 (16.6) | 1.5 (3.0) | 17.4 (21.6) | 0.3 (2.7) | 13.8 (21.3) | 0.3 (3.0) |
| T | all (600) | 0.0 (6.7) | 0.9 (3.9) | 8.3 (12.2) | 0.0 (1.1) | 5.4 (14.7) | 0.0 (1.7) |
| T | pilot (200) | 0.0 (6.7) | 1.4 (3.6) | 8.8 (11.9) | 0.0 (1.2) | 6.3 (13.5) | 0.0 (1.5) |
| T | held out (400) | 0.0 (6.8) | 0.7 (4.1) | 8.2 (12.4) | 0.0 (1.1) | 5.1 (15.2) | 0.0 (1.9) |
| A | n = 3 (120) | 0.0 (0.0) | 0.0 (2.4) | 0.0 (4.1) | 0.0 (0.0) | 0.0 (4.6) | 0.0 (0.4) |
| A | n = 5 (120) | 0.0 (0.4) | 0.0 (1.6) | 1.3 (5.3) | 0.0 (0.1) | 1.9 (10.4) | 0.0 (0.5) |
| A | n = 10 (120) | 0.0 (1.9) | 0.0 (1.9) | 7.8 (11.8) | 0.0 (0.3) | 7.5 (15.3) | 0.0 (1.3) |
| A | n = 15 (120) | 0.0 (4.8) | 0.0 (2.3) | 12.7 (16.4) | 0.0 (0.5) | 6.8 (12.4) | 0.0 (1.9) |
| A | n = 20 (120) | 0.0 (6.6) | 0.0 (3.2) | 13.7 (16.4) | 0.0 (1.0) | 6.8 (10.6) | 0.0 (2.5) |
| A | all (600) | 0.0 (2.8) | 0.0 (2.3) | 6.9 (10.8) | 0.0 (0.4) | 3.9 (10.6) | 0.0 (1.3) |
| A | pilot (200) | 0.0 (2.2) | 0.0 (2.5) | 7.3 (11.6) | 0.0 (0.3) | 5.0 (10.6) | 0.0 (1.7) |
| A | held out (400) | 0.0 (3.0) | 0.0 (2.2) | 6.7 (10.4) | 0.0 (0.4) | 3.0 (10.7) | 0.0 (1.1) |

Facts:

* Family T, mean gap by number of scenarios: 5: LP-RBSC 8.04, GREEDY-RBSC 2.47, threshold 18.73, best of the three 0.56, CMV, coarse 14.03, CMV, grid 1.16; 10: LP-RBSC 7.86, GREEDY-RBSC 3.08, threshold 13.54, best of the three 0.90, CMV, coarse 13.27, CMV, grid 1.37; 20: LP-RBSC 6.20, GREEDY-RBSC 4.83, threshold 10.20, best of the three 1.73, CMV, coarse 16.51, CMV, grid 2.23; 40: LP-RBSC 4.86, GREEDY-RBSC 5.30, threshold 6.40, best of the three 1.26, CMV, coarse 14.79, CMV, grid 2.20
* Family T: seconds of the grid, median by n: 3: 0.06, 5: 0.11, 10: 0.45, 15: 1.19, 20: 2.33; largest 24.2; total 13.5 minutes.
* Family T: better of the budgets 1/4 and 1 cheaper/equal/dearer than budget 0 (best objective value over the guesses): all (123, 441, 36); by n: 3: (6, 113, 1); 5: (21, 95, 4); 10: (23, 91, 6); 15: (32, 75, 13); 20: (41, 67, 12); covers of the grid: median 64, range 4 to 92; linear programs at n = 20: median 848
* Family A, mean gap by number of scenarios: 5: LP-RBSC 2.22, GREEDY-RBSC 1.93, threshold 15.61, best of the three 0.27, CMV, coarse 9.38, CMV, grid 1.07; 10: LP-RBSC 3.46, GREEDY-RBSC 2.26, threshold 11.29, best of the three 0.43, CMV, coarse 12.09, CMV, grid 1.21; 20: LP-RBSC 3.29, GREEDY-RBSC 1.85, threshold 8.24, best of the three 0.50, CMV, coarse 8.78, CMV, grid 1.00; 40: LP-RBSC 2.04, GREEDY-RBSC 3.08, threshold 8.00, best of the three 0.27, CMV, coarse 12.33, CMV, grid 2.01
* Family A: seconds of the grid, median by n: 3: 0.03, 5: 0.05, 10: 0.20, 15: 0.43, 20: 0.59; largest 2.6; total 3.2 minutes.
* Family A: better of the budgets 1/4 and 1 cheaper/equal/dearer than budget 0 (best objective value over the guesses): all (84, 491, 25); by n: 3: (5, 115, 0); 5: (11, 107, 2); 10: (23, 90, 7); 15: (21, 92, 7); 20: (24, 87, 9); covers of the grid: median 52, range 4 to 88; linear programs at n = 20: median 313

## s3_summary

S3: share of instances solved to optimality, largest gap, and head-to-head counts against the grid.

| family | instances | method | optimal (%) | max gap (%) | grid better | tie | grid worse |
|---|---|---|---|---|---|---|---|
| T | held out (400) | LP-RBSC | 58 | 83.3 | 167 | 172 | 61 |
| T | held out (400) | GREEDY-RBSC | 47 | 46.1 | 143 | 179 | 78 |
| T | held out (400) | threshold | 18 | 95.0 | 305 | 90 | 5 |
| T | held out (400) | best of the three | 74 | 13.0 | 56 | 225 | 119 |
| T | held out (400) | CMV, grid | 60 | 39.6 |  |  |  |
| T | all (600) | LP-RBSC | 59 | 83.3 | 242 | 270 | 88 |
| T | all (600) | GREEDY-RBSC | 46 | 46.1 | 217 | 271 | 112 |
| T | all (600) | threshold | 17 | 95.0 | 461 | 132 | 7 |
| T | all (600) | best of the three | 74 | 14.8 | 82 | 349 | 169 |
| T | all (600) | CMV, grid | 61 | 39.6 |  |  |  |
| A | held out (400) | LP-RBSC | 85 | 59.6 | 59 | 270 | 71 |
| A | held out (400) | GREEDY-RBSC | 64 | 35.0 | 97 | 259 | 44 |
| A | held out (400) | threshold | 32 | 73.9 | 251 | 144 | 5 |
| A | held out (400) | best of the three | 90 | 17.4 | 23 | 294 | 83 |
| A | held out (400) | CMV, grid | 73 | 15.0 |  |  |  |
| A | all (600) | LP-RBSC | 86 | 59.6 | 86 | 405 | 109 |
| A | all (600) | GREEDY-RBSC | 65 | 35.0 | 141 | 386 | 73 |
| A | all (600) | threshold | 34 | 73.9 | 370 | 223 | 7 |
| A | all (600) | best of the three | 91 | 17.4 | 32 | 437 | 131 |
| A | all (600) | CMV, grid | 73 | 22.2 |  |  |  |

## s4_robust

S4, the robust problem: median (mean) optimality gap in percent, 40 instances per row (200 in the rows 'all').

| family | probabilities | n | LP-RBSC | GREEDY | threshold | A* | A = 0 | grid |
|---|---|---|---|---|---|---|---|---|
| T | equal | 3 | 0.0 (0.1) | 0.0 (1.1) | 2.1 (5.9) | 2.1 (5.9) | 0.0 (1.3) | 0.0 (0.3) |
| T | equal | 5 | 0.0 (0.4) | 0.0 (1.2) | 3.8 (6.4) | 3.8 (6.4) | 0.0 (2.3) | 0.0 (0.8) |
| T | equal | 10 | 3.4 (7.4) | 0.0 (2.1) | 11.5 (12.9) | 11.5 (12.9) | 2.7 (4.6) | 0.0 (2.2) |
| T | equal | 15 | 7.4 (9.5) | 0.5 (2.7) | 12.1 (16.0) | 12.1 (15.8) | 1.2 (5.1) | 0.0 (1.8) |
| T | equal | 20 | 13.6 (18.2) | 0.0 (2.3) | 15.1 (22.4) | 15.1 (22.4) | 6.2 (7.3) | 0.7 (2.2) |
| T | equal | all | 0.0 (7.1) | 0.0 (1.9) | 9.1 (12.7) | 8.8 (12.7) | 1.1 (4.1) | 0.0 (1.5) |
| T | skewed | 3 | 0.0 (0.1) | 0.0 (0.8) | 1.3 (5.6) | 1.3 (5.6) | 0.0 (1.5) | 0.0 (0.6) |
| T | skewed | 5 | 0.0 (0.4) | 0.0 (1.4) | 4.7 (8.1) | 4.7 (8.1) | 0.6 (3.5) | 0.0 (1.9) |
| T | skewed | 10 | 3.0 (7.0) | 0.2 (2.4) | 12.2 (15.8) | 12.2 (15.8) | 2.1 (5.3) | 0.4 (2.6) |
| T | skewed | 15 | 9.3 (10.6) | 0.4 (1.9) | 11.5 (16.2) | 11.5 (16.1) | 3.1 (5.3) | 0.3 (2.6) |
| T | skewed | 20 | 16.7 (18.2) | 1.5 (2.8) | 17.9 (25.5) | 17.9 (25.5) | 7.7 (10.4) | 1.6 (2.8) |
| T | skewed | all | 0.0 (7.3) | 0.0 (1.9) | 10.4 (14.2) | 10.4 (14.2) | 1.5 (5.2) | 0.0 (2.1) |
| A | equal | 3 | 0.0 (0.0) | 0.0 (0.2) | 0.0 (4.3) | 0.0 (4.3) | 0.0 (0.4) | 0.0 (0.1) |
| A | equal | 5 | 0.0 (0.0) | 0.0 (2.7) | 0.0 (8.0) | 0.0 (8.0) | 0.0 (1.7) | 0.0 (0.3) |
| A | equal | 10 | 0.0 (2.2) | 0.0 (1.7) | 13.5 (17.6) | 13.5 (17.6) | 0.0 (5.8) | 0.0 (2.7) |
| A | equal | 15 | 0.0 (4.3) | 0.0 (2.2) | 17.4 (21.7) | 17.4 (21.7) | 3.3 (5.0) | 0.0 (2.2) |
| A | equal | 20 | 0.0 (7.2) | 0.0 (2.1) | 21.2 (24.2) | 21.2 (24.2) | 8.2 (7.6) | 0.5 (2.4) |
| A | equal | all | 0.0 (2.7) | 0.0 (1.8) | 10.7 (15.1) | 10.7 (15.1) | 0.0 (4.1) | 0.0 (1.5) |
| A | skewed | 3 | 0.0 (0.0) | 0.0 (0.2) | 0.0 (4.5) | 0.0 (4.5) | 0.0 (0.4) | 0.0 (0.1) |
| A | skewed | 5 | 0.0 (0.0) | 0.0 (2.5) | 0.0 (7.5) | 0.0 (7.5) | 0.0 (1.8) | 0.0 (0.4) |
| A | skewed | 10 | 0.0 (0.3) | 0.0 (2.5) | 14.9 (17.0) | 14.9 (17.0) | 0.8 (6.6) | 0.0 (1.5) |
| A | skewed | 15 | 0.0 (5.8) | 0.1 (3.0) | 17.6 (19.7) | 17.6 (19.7) | 5.4 (6.7) | 0.6 (2.6) |
| A | skewed | 20 | 0.0 (5.7) | 0.0 (2.6) | 19.7 (22.5) | 19.7 (22.5) | 6.0 (8.3) | 0.0 (2.2) |
| A | skewed | all | 0.0 (2.4) | 0.0 (2.1) | 10.7 (14.2) | 10.7 (14.2) | 0.0 (4.8) | 0.0 (1.4) |

Facts:

* Family T, equal (200 instances): grid better/equal/worse than LP-RBSC (87, 87, 26); GREEDY (52, 110, 38); threshold (164, 36, 0); than the best of the three (27, 123, 50); optimal (%): LP-RBSC 56, GREEDY 59, threshold 12, A* 13, A = 0 46, grid 65; largest gap: LP-RBSC 55.4, GREEDY 20.0, threshold 110.0, A* 110.0, A = 0 37.5, grid 14.8; A* equal to the threshold rule on 199; better of budgets 1/4 and 1 cheaper/equal/dearer than budget 0: (30, 156, 14); covers of the grid: median 12; seconds of the grid: median 0.23, largest 21.6; mean number of sets in the optimum 2.33.
* Family T, skewed (200 instances): grid better/equal/worse than LP-RBSC (85, 83, 32); GREEDY (49, 97, 54); threshold (164, 36, 0); than the best of the three (25, 105, 70); optimal (%): LP-RBSC 57, GREEDY 53, threshold 13, A* 13, A = 0 39, grid 54; largest gap: LP-RBSC 65.8, GREEDY 16.7, threshold 102.2, A* 102.2, A = 0 52.2, grid 15.4; A* equal to the threshold rule on 199; better of budgets 1/4 and 1 cheaper/equal/dearer than budget 0: (31, 160, 9); covers of the grid: median 12; seconds of the grid: median 0.23, largest 20.3; mean number of sets in the optimum 2.35.
* Family A, equal (200 instances): grid better/equal/worse than LP-RBSC (26, 136, 38); GREEDY (46, 122, 32); threshold (124, 76, 0); than the best of the three (9, 142, 49); optimal (%): LP-RBSC 87, GREEDY 70, threshold 34, A* 34, A = 0 61, grid 73; largest gap: LP-RBSC 45.8, GREEDY 25.4, threshold 90.9, A* 90.9, A = 0 44.4, grid 25.8; A* equal to the threshold rule on 200; better of budgets 1/4 and 1 cheaper/equal/dearer than budget 0: (34, 157, 9); covers of the grid: median 12; seconds of the grid: median 0.06, largest 2.3; mean number of sets in the optimum 1.85.
* Family A, skewed (200 instances): grid better/equal/worse than LP-RBSC (21, 133, 46); GREEDY (43, 121, 36); threshold (122, 78, 0); than the best of the three (8, 137, 55); optimal (%): LP-RBSC 89, GREEDY 68, threshold 36, A* 36, A = 0 59, grid 69; largest gap: LP-RBSC 62.7, GREEDY 39.4, threshold 82.2, A* 82.2, A = 0 46.1, grid 15.6; A* equal to the threshold rule on 200; better of budgets 1/4 and 1 cheaper/equal/dearer than budget 0: (26, 162, 12); covers of the grid: median 12; seconds of the grid: median 0.05, largest 1.7; mean number of sets in the optimum 1.86.

## s9_portfolio

S9, portfolio on the 600 instances of each family: mean gap (%) of each algorithm; number of instances on which it attains the smallest cost of the four, and on which no other does; mean gap of the best of the other three, and how much that exceeds the mean gap of the best of the four.

| family | method | mean gap | attains the best | alone | portfolio without it | increase |
|---|---|---|---|---|---|---|
| T | LP-RBSC | 6.74 | 356 | 65 | 1.02 | 0.43 |
| T | GREEDY-RBSC | 3.92 | 352 | 80 | 0.96 | 0.37 |
| T | threshold | 12.22 | 109 | 1 | 0.59 | 0.00 |
| T | CMV, grid | 1.74 | 431 | 82 | 1.11 | 0.52 |
| T | all four | 0.59 |  |  |  |  |
| A | LP-RBSC | 2.75 | 514 | 73 | 0.79 | 0.62 |
| A | GREEDY-RBSC | 2.28 | 413 | 22 | 0.30 | 0.12 |
| A | threshold | 10.79 | 206 | 0 | 0.17 | 0.00 |
| A | CMV, grid | 1.33 | 469 | 32 | 0.37 | 0.19 |
| A | all four | 0.17 |  |  |  |  |

Facts:

* Family T (600 instances): optimal on 489 with all four, 442 with the three existing; largest gap 11.8 / 14.8; median seconds: LP-RBSC and GREEDY-RBSC together 0.042, grid 0.345; sum of seconds: LP-RBSC and GREEDY-RBSC 484, grid 809.
* Family A (600 instances): optimal on 561 with all four, 544 with the three existing; largest gap 9.1 / 17.4; median seconds: LP-RBSC and GREEDY-RBSC together 0.016, grid 0.132; sum of seconds: LP-RBSC and GREEDY-RBSC 60, grid 191.
