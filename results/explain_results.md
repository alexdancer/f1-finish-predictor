# Analyses for the final write-up (exploratory)

Added after the instructor's comments on Checkpoint 2; none is in PREREGISTRATION.md and none changes a model. F1DB v2026.22.0 unless stated, 2006-2011 constants, 2020-2026 test seasons. Intervals: 95%, 5,000 resamples of whole races; none for fewer than 10 races. Negative difference = the first is better.

## 1. What gradient boosting adds (Model A against Model B)

Mean absolute SHAP value of each input (Model A's scorer; share of the total):

| input                 | label                                 |   mean_abs_shap |   share |
|:----------------------|:--------------------------------------|----------------:|--------:|
| grid                  | Grid slot                             |           0.418 |   0.212 |
| quali_pos             | Qualifying position                   |           0.341 |   0.173 |
| team_standing         | Team's championship position          |           0.266 |   0.135 |
| bestfp_log            | Best practice gap to fastest          |           0.262 |   0.133 |
| quali_gap_log         | Qualifying gap to pole                |           0.226 |   0.114 |
| pts_prev3_log         | Points, last 3 races                  |           0.17  |   0.086 |
| fp1_gap_log           | Practice 1 gap to fastest             |           0.097 |   0.049 |
| driver_form5          | Driver's average place, last 5        |           0.096 |   0.049 |
| team_form3            | Team's average place, last 3          |           0.044 |   0.022 |
| team_dnf10            | Team's retirement share, last 10      |           0.024 |   0.012 |
| grid_x_rho            | Grid slot x overtaking difficulty     |           0.017 |   0.009 |
| grid_penalty          | Grid penalty (grid minus qualifying)  |           0.006 |   0.003 |
| circ_rho              | How hard overtaking is at the circuit |           0.005 |   0.002 |
| fp1_missing           | No practice 1 time                    |           0.002 |   0.001 |
| team_standing_missing | Team has no standing yet              |           0     |   0     |
| quali_missing         | No qualifying time                    |           0     |   0     |

The grid slot's SHAP value by slot (positive = pushes the car forward):

|   grid |   rows |   shap_grid_all |   shap_grid_top3 |   rows_top3 |   shap_grid_others |   rows_others |
|-------:|-------:|----------------:|-----------------:|------------:|-------------------:|--------------:|
|      1 |    152 |           1.112 |            1.113 |         134 |              1.104 |            18 |
|      2 |    152 |           0.781 |            0.783 |         129 |              0.769 |            23 |
|      3 |    153 |           0.603 |            0.603 |         116 |              0.604 |            37 |
|      4 |    153 |           0.405 |            0.381 |          97 |              0.446 |            56 |
|      5 |    151 |           0.275 |            0.249 |          85 |              0.309 |            66 |
|      6 |    152 |           0.284 |            0.245 |          76 |              0.323 |            76 |
|      7 |    149 |           0.235 |            0.18  |          53 |              0.265 |            96 |
|      8 |    152 |           0.107 |            0.048 |          39 |              0.127 |           113 |
|      9 |    152 |           0.051 |           -0.026 |          32 |              0.071 |           120 |
|     10 |    151 |          -0.017 |           -0.069 |          23 |             -0.007 |           128 |
|     11 |    150 |          -0.232 |           -0.272 |          26 |             -0.224 |           124 |
|     12 |    152 |          -0.253 |           -0.307 |          16 |             -0.247 |           136 |
|     13 |    150 |          -0.381 |           -0.401 |          17 |             -0.378 |           133 |
|     14 |    149 |          -0.474 |           -0.494 |           8 |             -0.473 |           141 |
|     15 |    152 |          -0.487 |           -0.484 |          13 |             -0.488 |           139 |
|     16 |    150 |          -0.503 |           -0.46  |           8 |             -0.506 |           142 |
|     17 |    150 |          -0.513 |           -0.492 |           3 |             -0.513 |           147 |
|     18 |    149 |          -0.523 |           -0.482 |           6 |             -0.525 |           143 |
|     19 |    142 |          -0.524 |           -0.49  |          12 |             -0.528 |           130 |
|     20 |    169 |          -0.52  |           -0.471 |          18 |             -0.525 |           151 |
|     21 |     21 |          -0.523 |           -0.438 |           1 |             -0.527 |            20 |
|     22 |     25 |          -0.53  |          nan     |           0 |             -0.53  |            25 |

A minus B by grid slot and by outcome:

| comparison             | period    |   races | MAE                       | logloss                   | RPS                       |   driver_rows |
|:-----------------------|:----------|--------:|:--------------------------|:--------------------------|:--------------------------|--------------:|
| A minus B, grid 1-3    | 2020-2026 |     153 | -0.046 (-0.127 to +0.035) | -0.056 (-0.093 to -0.017) | -0.002 (-0.004 to -0.000) |           457 |
| A minus B, grid 4-10   | 2020-2026 |     153 | +0.023 (-0.041 to +0.082) | -0.022 (-0.040 to -0.004) | -0.001 (-0.002 to +0.000) |          1060 |
| A minus B, grid 11-15  | 2020-2026 |     153 | +0.044 (-0.040 to +0.125) | -0.006 (-0.022 to +0.010) | -0.000 (-0.001 to +0.001) |           753 |
| A minus B, grid 16-22  | 2020-2026 |     153 | -0.104 (-0.183 to -0.026) | -0.011 (-0.029 to +0.008) | -0.001 (-0.002 to +0.001) |           806 |
| A minus B, finishers   | 2020-2026 |     153 | -0.016 (-0.051 to +0.021) | -0.021 (-0.033 to -0.009) | -0.001 (-0.001 to -0.000) |          2693 |
| A minus B, retirements | 2020-2026 |     138 | -0.016 (-0.119 to +0.097) | -0.013 (-0.026 to -0.001) | -0.002 (-0.004 to +0.001) |           383 |

Cars starting 16th or lower:

| group       | model                 |   driver_rows |   races |   real_place |   predicted_place |   real_gain |   predicted_gain |   MAE |   logloss |
|:------------|:----------------------|--------------:|--------:|-------------:|------------------:|------------:|-----------------:|------:|----------:|
| top-3 team  | Grid order (baseline) |            48 |      41 |         9.79 |             18.67 |        8.88 |             0    |  9.17 |      3.53 |
| top-3 team  | Qualifying order      |            48 |      41 |         9.79 |             14.1  |        8.88 |             4.56 |  6.27 |      3.24 |
| top-3 team  | Model B               |            48 |      41 |         9.79 |             10.19 |        8.88 |             8.48 |  4.02 |      2.92 |
| top-3 team  | Model A               |            48 |      41 |         9.79 |              8.73 |        8.88 |             9.94 |  3.94 |      2.9  |
| top-3 team  | Model C               |            48 |      41 |         9.79 |              9.15 |        8.88 |             9.52 |  3.85 |      2.81 |
| other teams | Grid order (baseline) |           758 |     153 |        15.21 |             18.21 |        3    |             0    |  3.71 |      2.71 |
| other teams | Qualifying order      |           758 |     153 |        15.21 |             17.73 |        3    |             0.48 |  3.44 |      2.68 |
| other teams | Model B               |           758 |     153 |        15.21 |             17.52 |        3    |             0.69 |  3.32 |      2.5  |
| other teams | Model A               |           758 |     153 |        15.21 |             17.28 |        3    |             0.94 |  3.21 |      2.49 |
| other teams | Model C               |           758 |     153 |        15.21 |             17.35 |        3    |             0.86 |  3.21 |      2.48 |

| comparison                                    | period    |   races | MAE                       | logloss                   | RPS                       |
|:----------------------------------------------|:----------|--------:|:--------------------------|:--------------------------|:--------------------------|
| A minus B, top-3 team starting 16th or lower  | 2020-2026 |      41 | -0.083 (-0.630 to +0.532) | -0.017 (-0.136 to +0.114) | +0.001 (-0.011 to +0.013) |
| A minus B, other teams starting 16th or lower | 2020-2026 |     153 | -0.106 (-0.177 to -0.033) | -0.011 (-0.028 to +0.007) | -0.001 (-0.002 to +0.001) |

## 2. Reading RPS

A driver finishes 5th of 20:

| prediction                |   RPS |   RPS_x_19 |   logloss |
|:--------------------------|------:|-----------:|----------:|
| All on 6th (near miss)    | 0.053 |      1     |     9.212 |
| All on 15th (far miss)    | 0.526 |     10     |     9.212 |
| 25% 4th, 50% 5th, 25% 6th | 0.007 |      0.125 |     0.695 |

RPS on a places scale, 2020-2026:

| model                 |   RPS |   RPS_places |   MAE |
|:----------------------|------:|-------------:|------:|
| Grid order (baseline) | 0.124 |        2.371 | 3.471 |
| Qualifying order      | 0.121 |        2.322 | 3.347 |
| Model B               | 0.113 |        2.15  | 3.222 |
| Model A               | 0.112 |        2.133 | 3.206 |
| Model C               | 0.111 |        2.118 | 3.17  |

| comparison                          |   races | RPS                       | RPS_places             |   RPS_relative |
|:------------------------------------|--------:|:--------------------------|:-----------------------|---------------:|
| Model C minus Grid order (baseline) |     153 | -0.013 (-0.016 to -0.010) | -0.25 (-0.31 to -0.20) |         -0.105 |
| Model C minus Qualifying order      |     153 | -0.011 (-0.013 to -0.008) | -0.20 (-0.25 to -0.16) |         -0.087 |
| Model A minus Model B               |     153 | -0.001 (-0.002 to -0.000) | -0.02 (-0.03 to -0.00) |         -0.008 |

## 3. Round 23 (Abu Dhabi), predicted live: F1DB v2026.22.0 plus its weekend file (from v2026.23.0)

Rounds 1-22 of the rerun against the cached Step 5 run (season-level models of E2):

| model                 | same_rows   |   max_abs_difference |
|:----------------------|:------------|---------------------:|
| Grid order (baseline) | True        |                    0 |
| Qualifying order      | True        |                    0 |
| Model A               | True        |                    0 |
| Model C               | True        |                    0 |
| Model C tree half     | True        |                    0 |

The four fresh races, one by one:

| model                 |   round |   MAE |   logloss |   RPS |   winner_prob | predicted_winner_correct   |
|:----------------------|--------:|------:|----------:|------:|--------------:|:---------------------------|
| Grid order (baseline) |      20 | 5.476 |     3.091 | 0.158 |         0.489 | True                       |
| Grid order (baseline) |      21 | 4.857 |     2.864 | 0.147 |         0.494 | True                       |
| Grid order (baseline) |      22 | 2.182 |     2.475 | 0.095 |         0.218 | False                      |
| Grid order (baseline) |      23 | 2.636 |     2.629 | 0.106 |         0.041 | False                      |
| Qualifying order      |      20 | 4.19  |     3.018 | 0.13  |         0.502 | True                       |
| Qualifying order      |      21 | 4.19  |     3.023 | 0.138 |         0.188 | False                      |
| Qualifying order      |      22 | 2.273 |     2.491 | 0.094 |         0.187 | False                      |
| Qualifying order      |      23 | 2.636 |     2.562 | 0.102 |         0.046 | False                      |
| Model A               |      20 | 2.286 |     2.436 | 0.083 |         0.408 | True                       |
| Model A               |      21 | 4     |     2.877 | 0.129 |         0.397 | True                       |
| Model A               |      22 | 1.818 |     2.165 | 0.069 |         0.252 | False                      |
| Model A               |      23 | 2.636 |     2.384 | 0.083 |         0.155 | False                      |
| Model C               |      20 | 2.19  |     2.444 | 0.081 |         0.32  | False                      |
| Model C               |      21 | 3.905 |     2.805 | 0.127 |         0.398 | True                       |
| Model C               |      22 | 2.091 |     2.155 | 0.068 |         0.347 | False                      |
| Model C               |      23 | 2.545 |     2.277 | 0.079 |         0.337 | True                       |
| Model C tree half     |      20 | 1.905 |     2.455 | 0.082 |         0.38  | True                       |
| Model C tree half     |      21 | 3.81  |     2.782 | 0.125 |         0.475 | True                       |
| Model C tree half     |      22 | 2     |     2.185 | 0.069 |         0.296 | False                      |
| Model C tree half     |      23 | 2.636 |     2.317 | 0.08  |         0.274 | False                      |

| comparison               | period                    |   races | MAE                  | logloss              | RPS                  |   logloss_round_20 |   logloss_round_21 |   logloss_round_22 |   logloss_round_23 |
|:-------------------------|:--------------------------|--------:|:---------------------|:---------------------|:---------------------|-------------------:|-------------------:|-------------------:|-------------------:|
| C tree half minus C      | 2026 fresh (rounds 20-23) |       4 | -0.093 (no interval) | +0.015 (no interval) | +0.000 (no interval) |              0.012 |             -0.023 |              0.03  |              0.04  |
| C minus A                | 2026 fresh (rounds 20-23) |       4 | +0.000 (no interval) | -0.046 (no interval) | -0.002 (no interval) |              0.008 |             -0.072 |             -0.01  |             -0.107 |
| C minus grid             | 2026 fresh (rounds 20-23) |       4 | -1.081 (no interval) | -0.345 (no interval) | -0.038 (no interval) |             -0.647 |             -0.059 |             -0.321 |             -0.352 |
| C minus qualifying order | 2026 fresh (rounds 20-23) |       4 | -0.628 (no interval) | -0.353 (no interval) | -0.027 (no interval) |             -0.575 |             -0.218 |             -0.337 |             -0.285 |
| C tree half minus grid   | 2026 fresh (rounds 20-23) |       4 | -1.174 (no interval) | -0.329 (no interval) | -0.037 (no interval) |             -0.635 |             -0.082 |             -0.29  |             -0.312 |

## 4. Default values in 2026 (deployment)

| case                              | where the fill values apply                                            |   races in 2026 |
|:----------------------------------|:-----------------------------------------------------------------------|----------------:|
| new team: audi                    | round 1, 2 cars (retirement share, recent form, championship position) |              22 |
| new team: cadillac                | round 1, 2 cars (retirement share, recent form, championship position) |              22 |
| first visit to a circuit: madring | round 14, 22 cars (overtaking difficulty)                              |               1 |

| rows                             | model                 |   driver_rows |   races |   MAE |   logloss |   real_place |   predicted_place |
|:---------------------------------|:----------------------|--------------:|--------:|------:|----------:|-------------:|------------------:|
| new teams' cars, all of 2026     | Grid order (baseline) |            85 |      22 | 3.047 |     2.7   |       15.224 |            16.012 |
| other cars, all of 2026          | Grid order (baseline) |           390 |      22 | 3.572 |     2.706 |       10.464 |            10.574 |
| races at a circuit's first visit | Grid order (baseline) |            22 |       1 | 2.182 |     2.467 |      nan     |           nan     |
| other 2026 races                 | Grid order (baseline) |           453 |      21 | 3.541 |     2.716 |      nan     |           nan     |
| new teams' cars, all of 2026     | Qualifying order      |            85 |      22 | 2.953 |     2.626 |       15.224 |            16.247 |
| other cars, all of 2026          | Qualifying order      |           390 |      22 | 3.238 |     2.695 |       10.464 |            10.241 |
| races at a circuit's first visit | Qualifying order      |            22 |       1 | 2.273 |     2.467 |      nan     |           nan     |
| other 2026 races                 | Qualifying order      |           453 |      21 | 3.232 |     2.693 |      nan     |           nan     |
| new teams' cars, all of 2026     | Model A               |            85 |      22 | 2.918 |     2.417 |       15.224 |            16.471 |
| other cars, all of 2026          | Model A               |           390 |      22 | 3.113 |     2.498 |       10.464 |            10.192 |
| races at a circuit's first visit | Model A               |            22 |       1 | 2.364 |     2.21  |      nan     |           nan     |
| other 2026 races                 | Model A               |           453 |      21 | 3.113 |     2.497 |      nan     |           nan     |
| new teams' cars, all of 2026     | Model C               |            85 |      22 | 2.953 |     2.358 |       15.224 |            16.694 |
| other cars, all of 2026          | Model C               |           390 |      22 | 3.095 |     2.507 |       10.464 |            10.144 |
| races at a circuit's first visit | Model C               |            22 |       1 | 2.091 |     2.267 |      nan     |           nan     |
| other 2026 races                 | Model C               |           453 |      21 | 3.117 |     2.491 |      nan     |           nan     |
