# Step 5: Implementation and evaluation (draft)

GRAD 50400, Group 14. Draft for team review, 6 December 2026; corrected on 7 December 2026
after an independent review of the code and results (see Section 2); extended on 8 December
2026 with answers to the instructor's comments on Checkpoint 2 (Sections 10 and 12), the
deployment section (Section 11) and a fourth fresh race (Section 6 of this draft).

This draft covers the Step 5 sub-task "Confirm Model C's tree pipeline; fix the three
default values flagged by the audit; deployment sketch" (Checkpoint 2 Table 15; lead:
Alexander, support: Maria). It also gives the results analysis (lead: Tathagato, support:
Alexander) its numbers: the final evaluation against Proposals A and B, the interval for
the value of the weekend, and inputs for deployment risks and lessons learned.

Every number comes from a file in the code repository (linked below), mostly
`results/step5_results.md` and the CSV files next to it. Section numbers such as "3.3"
refer to the Checkpoint 2 write-up.

**Code:** <https://github.com/alexdancer/f1-finish-predictor> (public, MIT licence).

## Summary

We implemented the two top models from Checkpoint 2 as one tested Python package, did
the Step 5 tasks listed in Section 6, and ran every check from Proposals A and B.
Data: F1DB v2026.22.0, 153 test races from 2020 to 2026.

- **Model C stays the main model.** Its log loss is 0.022 lower than Model A's (95%
  interval 0.010 to 0.034 lower), which passes the decision rule (B1). It is lower in all
  7 test seasons, but clearly so only in 2021 and 2023. In 2026 the two tie.
- **On the finishing order, Model C is not clearly better than Model A**: -0.036 places
  per driver (-0.074 to +0.003). Model C's gain is in the probabilities, as Checkpoint 2
  found.
- **Models A, B and C meet every Proposal A criterion.** Against grid order, Model C is
  0.30 places closer per driver and its log loss is 0.21 lower. Against ranked qualifying
  order, it is 0.18 places closer.
- **Every model passes calibration (B2),** and **the noise floor is 0.004 in log loss
  (B3),** the same as in Checkpoint 2.
- **The value of the weekend now has its interval (B5).** Run as in Checkpoint 2, practice
  and qualifying remove 0.51 places of error per driver on 2020-2025 (0.38 to 0.63), which
  matches Checkpoint 2's 0.51, and 0.48 (0.38 to 0.59) on 2020-2026.
- **On 4 races no model had seen** (2026 rounds 20-23, the last one predicted as a live
  system would), Model C had a lower error and log loss than grid order in each race. Four
  races are too few for intervals, or to compare Model C with Model A.
- **The three audit constants are fixed** at the source, as Section 6 promised, and every
  number above uses the fixed values.
- **Gradient boosting earns its place on the probabilities.** Model A (boosted trees) beats
  Model B (a linear model with the same inputs) on log loss by 0.020 (0.010 to 0.031),
  mostly at the front of the grid, because the value of a grid slot is a curve that a
  linear model cannot follow. On the order alone the two tie (Section 10).
- **The model can be used before a race.** `f1pred predict --weekend` predicts a race from
  F1DB plus the weekend's grid, qualifying and practice times, in 16 seconds. Abu Dhabi
  2026 was predicted this way. It is a probability tool, not a winner picker or a betting
  tool (Section 11).

## 1. What we built

The Checkpoint 2 code was spread over about a dozen research scripts from the model
search. For Step 5 we rebuilt Models A, B and C, the race simulator and the evaluation as
one package, `f1pred`. Every model has the same interface:
`model.predict(history, races)`. It takes every completed race the model may learn from,
plus the rows of the races to predict with their results removed.

| Module | What it does |
|---|---|
| `data.py` | Reads F1DB and builds the 16 inputs (and the championship position) for every driver and race since 2006 |
| `ratings.py` | The Kalman driver and team ratings used by Model C |
| `layers.py` | Turns car strengths into a driver x place probability table: the race simulator (Models A, B), exact tables and the chaos simulator (Model C) |
| `models.py` | Models A, B, C, Model C's tree half, tuned Model A, and the frequency-table baselines |
| `metrics.py` | MAE, Spearman, log loss, RPS, calibration error, Brier score, race-level bootstrap intervals |
| `evaluate.py` | The season-by-season test (Section 3.2), and a race-by-race ("live") test |
| `live.py` | Adds a race weekend to F1DB from a weekend file (starters, grid, qualifying and practice times), so a race can be predicted before F1DB has it |
| `cli.py` | The deployment command: `f1pred predict --year 2026 --round 23 --weekend abu-dhabi.csv` before a race, or without `--weekend` to replay a past one |

**The models are those of Section 4, with no change in method.** The package reproduces
Checkpoint 2's test predictions to within 1e-15 per driver, with the same predicted place
for every driver. This holds for five runs: Models A and C, Model A with other seeds, and
Models A and C with the 2006-2011 constants (`results/e0_reproduce.txt`). So the changes in
Models A and C since Checkpoint 2 come from Section 2, not from the rewrite. Model B, the
baselines and the before-the-weekend runs were not checked against Checkpoint 2 this way.
This check needs Checkpoint 2's saved predictions, which are not in the public repository,
so only the team can rerun it.

**Tests** (`tests/`, 18 tests, all passing):

- **Probability tables:** every row and column sums to 1; the exact table matches 200,000
  simulated races; the numerical order likelihood matches the reverse Plackett-Luce
  closed form.
- **Leakage audit (B4), now part of the test suite:** delete every race after 2024 round
  10, scramble that race's result, delete its other post-race rows (championship
  standings, fastest laps, pit stops, driver of the day), and rebuild all inputs and
  ratings. No input of that race or of any earlier race may change. The test runs with
  both choices of constants.
- **A control for the leakage test:** scrambling the race before (2024 round 9) must change
  the inputs of round 10. This shows the rebuild can see a leak. We also checked that
  the test fails if a race's inputs use the standings from after that race.
- **Row order:** Model C's tree half gives the same table whatever the order of a race's
  rows. Models A and C simulate races, so the row order changes which random draw each car
  gets; their tables agree up to simulation noise (at most 0.02 in probability).
- **Predicting before the race:** for 2024 round 10 (a pit-lane start and a reserve driver in
  practice) and 2026 round 1 (two cars that qualified but did not start, and two new
  teams), F1DB cut off before the race plus the race's weekend file gives exactly the
  inputs the replay gives (to 1e-9). A misspelt driver or team is flagged.
- **The explanations:** Model A's SHAP values add up to its score for every car, and the
  RPS worked example of Section 3.3 holds for every place.

**Deployment command (Section 6, item 4), delivered.** Checkpoint 2 promised one command
after the official grid is published. `f1pred predict --weekend` is that command
(Section 11). It trains on every race before the chosen one and prints, for each driver:

- the predicted place and expected place;
- the chances of a win, a podium, points and retirement;
- in a replay of a past race (the same command without `--weekend`), the actual result
  next to the prediction.

`--csv` saves the full driver x place table. The race's result is never used. One race
from scratch, including starting Python, reading F1DB and building every input and rating,
takes 16 s and 340 MB for Model C, and 2 s and 300 MB for Model A. Example, 2026 Qatar (round 22): Model C
put Russell first (win chance 43%) and Antonelli second (35%). Antonelli won, with Russell
second.

## 2. What changed since Checkpoint 2

1. **The three audit constants are fixed at the source** (Section 5, "Audit findings";
   Section 6, item 2). These are:
   - the retirement rate given to a new team;
   - the overtaking difficulty given to a circuit's first visit;
   - the centre of the "grid slot times overtaking difficulty" input.

   They are now their 2006-2011 values, which are known before every test season, as
   Appendix A promised. Before, they were averaged over 2006-2026.
2. **New data.** F1DB v2026.22.0 adds 2026 rounds 20-22 (Sao Paulo, Las Vegas, Qatar),
   which no model or decision had seen. 2026 now has 22 races, and the full test has 153.
3. **Test rows are shuffled.** Before, the season being predicted arrived sorted by the
   real finishing place. This was the audit's second point; no model used the order.
4. **The championship-order baseline** for the before-the-weekend cut-off now breaks ties
   (drivers with no points yet) by team standing and driver name. Checkpoint 2's code
   broke them by row order, which followed the finishing place, a small leak in that
   baseline only.

Not rerun: Checkpoint 2's comparison of alternative models (Table 12) and its simulator
ablation (Section 4.1) still use the old constants.

We wrote a Step 5 evaluation plan before running anything (`PREREGISTRATION.md`). It
specified point-in-time constants: each race's constants taken from earlier races only.
When we checked it against the Checkpoint 2 write-up, we found that the write-up had
promised the 2006-2011 values, so we amended the plan to follow the write-up. The amendment
is dated and recorded in the plan.

We kept the point-in-time version as a sensitivity check. It matters for Model A: its log
loss is 0.011 worse (0.001 to 0.021). The reason is that a centre taken from earlier races
drifts from season to season, so the same grid slot at the same circuit gives a different
input value in different years, and the trees learn a relation that then shifts. Model C's
log loss is unchanged (+0.000), but its MAE is 0.010 lower (0.002 to 0.019). The main
decision (C over A on log loss) holds on both versions, but three conclusions depend on
the choice (`results/first_run/`):

- **A against B:** with point-in-time constants, A's lower log loss is not clear (-0.007,
  -0.020 to +0.006).
- **C against A on the order:** with point-in-time constants, C's lower MAE is clear
  (-0.044, -0.083 to -0.003).
- **The overtaking inputs:** with point-in-time constants, removing them from Model C
  makes its MAE slightly worse (+0.010, +0.002 to +0.018).

**An independent review** (7 December) checked the code and every number before
publication. It found no look-ahead and confirmed the main result. It did find problems,
all fixed and rerun:

- a leakage test that could not see a one-race-late standings leak;
- speed figures distorted by fits shared between runs;
- intervals on 3 races;
- a before-the-weekend run trained differently from Checkpoint 2;
- several overstated sentences in this draft.

The second amendment in `PREREGISTRATION.md` lists them. Only the before-the-weekend
numbers changed; every other prediction is identical.

2020-2026 rounds 1-19 were used once in Checkpoint 2 to choose Model C, so the main
comparison is a re-check on a corrected table, not fresh evidence. Only rounds 20-22 are
fresh.

## 3. Main results

Rolling test, 2020-2026, 153 races. Lower is better, except Spearman. Each metric is
averaged over driver rows, as in Checkpoint 2's code (Checkpoint 2's text said per race).
Grid order predicts each driver's grid slot as given, so pit-lane starters share a slot;
qualifying order is ranked 1 to N.

| Model | MAE | MAE, finishers | Spearman | Log loss | RPS | Podium ECE | Points ECE |
|---|---|---|---|---|---|---|---|
| Grid order (Checkpoint 1 baseline) | 3.471 | 2.986 | 0.634 | 2.690 | 0.124 | 0.018 | 0.045 |
| Qualifying order, ranked | 3.347 | 2.858 | 0.658 | 2.682 | 0.121 | 0.019 | 0.045 |
| Model B | 3.222 | 2.681 | 0.679 | 2.523 | 0.113 | 0.016 | 0.015 |
| Model A | 3.206 | 2.665 | 0.682 | 2.503 | 0.112 | 0.010 | 0.018 |
| **Model C** | **3.170** | **2.632** | **0.688** | **2.481** | **0.111** | **0.008** | 0.022 |

**Paired differences, 2020-2026** (negative = the first model is better):

| Comparison | MAE | Log loss |
|---|---|---|
| **C minus A** | -0.036 (-0.074 to +0.003) | **-0.022 (-0.034 to -0.010)** |
| A minus B | -0.016 (-0.052 to +0.021) | -0.020 (-0.031 to -0.010) |
| C minus grid order | -0.301 (-0.418 to -0.187) | -0.209 (-0.242 to -0.174) |
| A minus grid order | -0.265 (-0.374 to -0.157) | -0.187 (-0.220 to -0.151) |
| C minus qualifying order | -0.177 (-0.268 to -0.088) | -0.201 (-0.231 to -0.170) |
| A minus qualifying order | -0.141 (-0.225 to -0.057) | -0.179 (-0.211 to -0.147) |

Figures: `figures/c_minus_a_by_season.png`, `figures/vs_grid.png`.

**Model choice (B1), unchanged.**
- Model A beats Model B on log loss, so A remains ahead of B.
- Model C beats Model A, so C remains the main model.

**Compared with Checkpoint 2:**
- The C minus A gap in log loss is 0.022, against 0.026 in Checkpoint 2. It is close to
  Checkpoint 2's own robustness run with the same constants: 0.021 (0.009 to 0.034).
- On the order, C's gain over A (-0.036) is no longer clear; Checkpoint 2 reported -0.046
  (-0.087 to -0.006).
- By season, C has the lower log loss in all 7 seasons:

  | Season | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
  |---|---|---|---|---|---|---|---|
  | C minus A | -0.017 | -0.030 | -0.022 | -0.058 | -0.022 | -0.004 | -0.004 |

  Only 2021 and 2023 are clear of chance on their own.

## 4. Proposal A: accuracy against the baselines (Section 3.3)

| Criterion | Model A | Model B | Model C |
|---|---|---|---|
| (1) Lower MAE, log loss and RPS than grid order, intervals below zero | Met | Met | Met |
| (2) Lower MAE than ranked qualifying order | Met: -0.14 (-0.23 to -0.06) | Met: -0.13 (-0.21 to -0.05) | Met: -0.18 (-0.27 to -0.09) |
| (3) 2025 below Checkpoint 1's numbers (MAE 3.36, log loss 2.59, RPS 0.120) | Met: 3.18 / 2.50 / 0.112; gain over grid clear on log loss and RPS | Met: 3.34 / 2.54 / 0.116; no gain clear | Met: 3.23 / 2.50 / 0.113; gain clear on log loss |
| (4) 2026, against grid order (MAE) | -0.40 (-0.73 to -0.14) | -0.38 (-0.67 to -0.13) | -0.41 (-0.75 to -0.12) |
| (4) 2026, against qualifying order (MAE) | -0.11 (-0.32 to +0.07) | -0.08 (-0.26 to +0.06) | -0.12 (-0.35 to +0.08) |
| (5) Lower MAE than grid order in at least 6 of 7 seasons | 6 of 7 (not 2024) | 7 of 7 | 7 of 7 |
| (6) (1) still holds on finishers only | Met | Met | Met |
| (6) (1) still holds without the 2021 Belgian and 2022 Japanese GPs | Met | Met | Met |

**MAE by test season:**

| | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|
| Grid order | 3.76 | 3.25 | 3.97 | 3.74 | 2.86 | 3.36 | 3.48 |
| Qualifying order | 3.70 | 3.29 | 3.68 | 3.62 | 2.78 | 3.32 | 3.19 |
| Model A | 3.59 | 3.01 | 3.53 | 3.28 | 2.90 | 3.18 | 3.08 |
| Model B | 3.59 | 3.06 | 3.59 | 3.21 | 2.78 | 3.34 | 3.10 |
| Model C | 3.53 | 2.98 | 3.51 | 3.18 | 2.81 | 3.23 | 3.07 |

**Secondary hit rates, 2020-2026:**

| | Within 3 places | Predicted winner won | Podium found | Top 10 found |
|---|---|---|---|---|
| Grid order | 64% | 57% | 67% | 77% |
| Qualifying order | 65% | 58% | 66% | 78% |
| Model A | 67% | 56% | 69% | 79% |
| Model C | 68% | 54% | 66% | 80% |

The models place more drivers within 3 places and find more of the top 10, but none picks
the winner more often than qualifying order.

**2026, new rules (criterion 4):**
- Every model still beats grid order on MAE and log loss.
- None beats ranked qualifying order on the order.
- Model C ties Model A: log loss -0.004 (-0.027 to +0.020).

A likely reason: the ratings and form inputs carry each team's 2025 car into a season of
new cars.

## 5. Proposal B: trustworthy probabilities (Section 3.4)

**B1. Decision rule.** Met, as Section 3 shows. Model C also beats the tuned Model A of
Section 6: -0.028 (-0.040 to -0.015).

**B2. Calibration.** Success means podium and points ECE no worse than the grid table's.
Every model meets it, in 2020-2025 and in 2020-2026.

| 2020-2026 | Podium ECE | Points ECE | Podium Brier | Points Brier |
|---|---|---|---|---|
| Grid order | 0.018 | 0.045 | 0.0708 | 0.1669 |
| Model A | 0.010 | 0.018 | 0.0668 | 0.1451 |
| Model B | 0.016 | 0.015 | 0.0693 | 0.1458 |
| Model C | 0.008 | 0.022 | 0.0669 | 0.1447 |
| C minus A (95% interval) | -0.002 (-0.011 to +0.008) | +0.004 (-0.012 to +0.017) | +0.0002 (-0.0017 to +0.0022) | -0.0004 (-0.0021 to +0.0012) |

- **A correction to Checkpoint 2:** "podium chances twice as well calibrated as Model A's"
  holds on 2020-2025 (ECE 0.007 against 0.014), but not over 2020-2026 with the fixed
  constants (0.008 against 0.010). The difference is not clear of chance in either period.
- **Favourites' win chances** (each race's most likely winner):
  - Model C's favourites were given a 52% chance on average and won 57% of races.
  - Model A's were given 52% and won 58%.
  - Favourites given 50-70% won about 70% of the time, so both models are slightly
    under-confident about the favourite.
- **ECE intervals:** we report ECE without intervals. A bootstrap interval for one model's
  ECE turned out to be biased upward: the resampled ECE sits above the estimate. The
  C minus A difference and the Brier score, a proper score, get paired intervals.
- Figures: `figures/reliability_podium.png`, `figures/reliability_points.png`. They group
  drivers into 9 bins of predicted probability (bins with fewer than 20 drivers are not
  drawn); the ECE uses 10 equal-width bins.

**B3. Noise floor.** We reran Model A with three other seed pairs (LightGBM and simulator
seeds 1, 2 and 3). Over 2020-2026, its log loss moved by +0.001, -0.001 and +0.004, and its
MAE by at most 0.005 places. The floor is therefore about 0.004 in log loss, as in
Checkpoint 2, and Model C's gain of 0.022 is about five times larger.

**B4. Leakage audit.** Passed, now as an automatic test with a control (Section 1).

**B5. Before the race weekend.** Models A and B were run on the seven inputs known on the
Monday before the race:
- championship position;
- recent points;
- team standing and its missing flag;
- driver form and team form;
- team reliability.

As in Checkpoint 2, these models are trained (and tuned) on 2018 onward. (Our first run
trained them from 2006, which the independent review caught.)

| 2020-2026 | MAE | Log loss |
|---|---|---|
| Championship order (baseline) | 3.756 | 2.789 |
| Model A, before the weekend | 3.741 | 2.682 |
| Model B, before the weekend | 3.751 | 2.665 |
| A before the weekend minus championship order | -0.015 (-0.075 to +0.045) | -0.108 (-0.129 to -0.087) |
| B before the weekend minus championship order | -0.005 (-0.050 to +0.043) | -0.124 (-0.148 to -0.101) |

As in Checkpoint 2, the probabilities beat the championship-order table, but the order
does not beat championship order (except Model A in 2026: -0.152, -0.270 to -0.035). On
2020-2025, Model B's log loss gain is 0.131 (0.106 to 0.155), close to the 0.126 that
Checkpoint 2 reported for its simple before-the-weekend model.

**The value of the weekend.** This is the same model before the weekend minus after
qualifying, both trained from 2018, paired by race. It was the interval Checkpoint 2 left
for Step 5. (A positive number is the error that practice and qualifying remove.)

| | MAE (places) | Log loss |
|---|---|---|
| Model A, 2020-2025 (Checkpoint 2's period) | +0.51 (+0.38 to +0.63) | +0.140 (+0.106 to +0.173) |
| Model A, 2020-2026 | +0.48 (+0.38 to +0.59) | +0.147 (+0.116 to +0.176) |
| Model B, 2020-2026 | +0.54 (+0.43 to +0.64) | +0.136 (+0.110 to +0.161) |
| Model A, 2026 only | +0.37 (+0.16 to +0.60) | +0.183 (+0.118 to +0.247) |

On the same period, Checkpoint 2 reported 0.51 places (3.26 after qualifying against 3.77
before) and 0.13 in log loss. Step 5 gives 0.51 (3.28 against 3.79) and 0.14, now with
intervals. Practice and qualifying supply most of what can be known about the order.

**Model B's coefficients** (refitted on 2006-2025, Table 11). They are essentially
unchanged by the fixed constants. The largest, per standard deviation:

| Input | Coefficient | z |
|---|---|---|
| Qualifying position | -0.50 | -6.2 |
| Grid slot | -0.49 | -6.7 |
| Team standing | -0.29 | -7.0 |
| Driver form | -0.26 | -5.6 |
| Best practice gap | -0.19 | -5.1 |
| Qualifying missing | +0.12 | +6.3 |
| Recent points | +0.11 | +2.7 |
| Team form | -0.11 | -2.3 |
| First-practice gap | -0.07 | -2.6 |

The overtaking inputs add nothing in the linear model (overtaking x grid: -0.02,
z = -0.8).

## 6. Fresh races (2026 rounds 20-23)

Predicted by the same season-level models (trained on 2006-2025). Round 23, Abu Dhabi on
6 December, reached F1DB (v2026.23.0) after the main runs. We predicted it the way a live
system would (Section 11): F1DB v2026.22.0, which ends before that race, plus the race's
weekend file. Its result, used only for scoring, comes from v2026.23.0. Rerunning 2026 this
way reproduces every prediction for rounds 1-22 exactly. (v2026.23.0 also corrected 12
pit-lane starts in 2006-2007 and some older retirements. Using it for the history would
move the 2006-2011 constants slightly, and every earlier number with them, so we did not.)

Four races are too few for a confidence interval (a resample of 4 races has only 35
distinct outcomes), so we give each race (`results/explain_fresh_races_20_23.csv`):

| Model | MAE, Sao Paulo / Las Vegas / Qatar / Abu Dhabi | Mean MAE | Mean log loss | Picked the winner |
|---|---|---|---|---|
| Grid order | 5.48 / 4.86 / 2.18 / 2.64 | 3.76 | 2.760 | 2 of 4 |
| Qualifying order | 4.19 / 4.19 / 2.27 / 2.64 | 3.30 | 2.768 | 1 of 4 |
| Model A | 2.29 / 4.00 / 1.82 / 2.64 | 2.67 | 2.461 | 2 of 4 |
| Model C | 2.19 / 3.90 / 2.09 / 2.55 | 2.67 | 2.415 | 2 of 4 |
| Model C's tree half | 1.90 / 3.81 / 2.00 / 2.64 | 2.58 | 2.431 | 2 of 4 |

- **Against grid order,** Model C had a lower MAE and log loss in all four races: on
  average 1.08 places and 0.35 in log loss. Model A had a lower MAE in three (a tie in Abu
  Dhabi) and a lower log loss in three (not Las Vegas).
- **Abu Dhabi:** Model C made Verstappen, fourth on the grid, the favourite (34%), and he
  won. Its log loss was 2.28, against 2.63 for grid order and 2.56 for qualifying order.
- **Model C against Model A:** log loss -0.046, MAE +0.00. Four races cannot separate
  them, as planned.
- **Retirements:** the models expected about 3.9 per race and 2.25 happened, so they
  spread too much probability toward the back.

## 7. Questions Checkpoint 2 left open

**Can Model C's tree half replace Model C?** (Section 6, item 1). The tree half ties Model
C:
- log loss +0.003 (-0.003 to +0.009);
- MAE -0.008 (-0.032 to +0.014);
- on the four fresh races, log loss +0.015 and MAE -0.09 (no interval on 4 races); its log
  loss was higher than Model C's in three of the four.

It is cheaper but not by much: one season from scratch takes 8 s against 15 s for Model C.
(Our first draft said 11 times faster; that came from the tree half reusing Model C's
fitted trees.) Its podium probabilities are less well calibrated (ECE 0.014 against
0.008).

Checkpoint 2 (Section 4.4) said the tree half "can be confirmed on the remaining 2026
races", and the instructor suggested presenting it as the final model if it holds up on
unseen races. It did not clearly hold up: on the four unseen races its log loss was higher
than Model C's in three. Four races cannot show a tie or a difference either way, so as
planned the switch waits for a full season of new races (2027). **Model C stays the final
model;** the tree half is the simpler version we would switch to if it still ties then.

**Does tuning Model A help?** For each test season, we chose LightGBM's settings together
with the noise size on the season before, from 25 candidates. Tuning did not help: log
loss +0.006 (-0.002 to +0.013), MAE -0.006 (-0.030 to +0.018). The settings it picked
changed from season to season (150 trees in 5 of 7 seasons, 500 in the other two). The
untuned Model A stays the fallback.

**Do the overtaking inputs matter?** Removing them changes neither model:
- Model A: log loss +0.001 (-0.004 to +0.005);
- Model C: log loss -0.001 (-0.004 to +0.002).

They stay, because no model is changed on the basis of a test result.

**Does refitting before every race help?** (exploratory). Refitting before each 2026 race
on every race so far did not help:
- Model A: log loss +0.005 (-0.002 to +0.012);
- Model C: log loss +0.003 (-0.000 to +0.006).

Even under new rules, 20 new races are a small share of the training rows. A refit takes
0.5 s for Model A and 9 s for Model C.

## 8. Operational requirements (Section 3.5, Table 9)

| Aspect | Requirement | Step 5 measurement |
|---|---|---|
| Speed | One season well under a minute | One season (2026) from scratch: Model A 0.7 s, B 3.1 s, C 15 s, tree half 8 s, tuned A 15 s. One race from scratch, including reading F1DB and building every input: C 16 s, A 2 s |
| Any field size | Tables for 20- and 22-car fields, rows and columns sum to 1 | Tested; all 2026 races scored. The frequency baselines have no history for slots 21 and 22 (fields since 2018 had 20 cars), so those slots share slot 20's row |
| Reproducibility | One command rebuilds every number | `step5.py run all` then `report`: 11 minutes, 730 MB peak, on a laptop CPU (Apple M5 Pro); exact package versions pinned in `requirements.txt`; reruns give identical predictions |
| Stability across seeds | Gains larger than seed-to-seed variation | Floor 0.004 log loss; C's gain 0.022 |
| Rule change | Still beats the baselines in 2026 | Yes for log loss and grid MAE; ties qualifying order on MAE |
| Data access | No login-protected data | F1DB only (CC BY 4.0); no FastF1 lap file |
| Use before the race | One command once the grid is published (Section 6, item 4) | `f1pred predict --weekend`: Abu Dhabi 2026 from F1DB v2026.22.0 plus its weekend file, 16 s for Model C and 2 s for Model A, from scratch |

## 9. What worked, what did not (inputs for the results analysis)

**What worked**
- **Model C's gain on the probabilities held up** through a rewrite, fixed constants, new
  data and shuffled rows. Its four ideas are the ratings, the lopsided noise, the
  pairwise trees and the chaos factor.
- **Proposal B's checks did their job:**
  - the noise floor shows Model C's gain is five times larger than seed-to-seed variation
    (it says nothing about other sources of variation);
  - calibration passes for every model;
  - the leakage audit is now an automatic test, run with lint and the other tests on every
    push by GitHub Actions on a clean machine that downloads F1DB from scratch.
- **Checking the rewrite against the old code** to 1e-15 meant every change in the
  numbers had a known cause.
- **Writing the evaluation plan down before running it** made us report the constants
  issue openly instead of picking the friendlier version.

**What did not**
- **Under the 2026 rules, no model beats qualifying order on the order,** and Model C only
  ties Model A.
- **No model picks the winner better than qualifying order.**
- **The retirement model over-predicts:** 3.1 retirements per race expected against 2.5
  real in 2020-2026, and 3.9 against 2.25 on the four fresh races. Retirements are 12.5% of rows
  but about a quarter of the baseline's error (Section 5 of Checkpoint 2).
- **No gain from tuning Model A,** from the overtaking inputs, or from refitting before
  each race.

**Pitfalls we hit (lessons learned)**
- **A leak-free fix can still hurt.** Point-in-time constants have no look-ahead, but the
  drifting centre made Model A worse. A constant should mean the same thing in every
  season.
- **Baselines can leak too:** the championship order broke ties by the real finishing
  place.
- **A bootstrap interval is not always valid:** for one model's ECE it was biased, and on
  3 races it is just the range of the race values.
- **A test can pass without testing anything.** Our leakage test scrambled a race's result
  but kept its championship standings, so it could not see a standings leak. A control,
  a test that must fail on a known leak, is what showed the gap.
- **Caches change timings.** Sharing fitted models between runs made the tree half look
  11 times faster than Model C; from scratch it is about twice as fast.
- **An independent review is worth it.** A second reader with only the code and the
  numbers found every issue above that we had missed.
- **Parallel jobs downloading the same data** into one folder crashed a run on a
  half-written file. We discarded those results, made the download atomic, and reran
  everything.
- **A data release can rewrite the past.** F1DB v2026.23.0 corrected 12 pit-lane starts
  from 2006-2007, which would have moved every prediction slightly. Pinning the release
  (checked against its published checksum) kept every number reproducible; new races are
  added on top of it.
- **An example is not evidence for a mechanism.** Checkpoint 2 cited a top team starting
  at the back as something trees learn and a linear model cannot. The linear model
  predicts it just as well (Section 10).

## 10. What gradient boosting adds (instructor's comment)

The instructor asked us to show what gradient boosting does and why we need it. The
plain-language explanation goes in Section 4.2 (text in
`docs/instructor-feedback-additions.md`); this section gives the evidence. All of it is
exploratory: none of it was in the preregistration, and it changes no model
(`scripts/explain.py`, `results/explain_results.md`).

**The test: Model A against Model B.** The two share the 16 inputs, the retirement model
and the race simulator. Only the strength model differs: boosted trees (LightGBM) in
Model A, a weighted sum of the inputs (ordered logit) in Model B. So Model A minus Model B
is what boosting adds. Over 2020-2026:

- log loss -0.020 (-0.031 to -0.010): clear, and five times the noise floor of 0.004;
- MAE -0.016 (-0.052 to +0.021): no clear difference;
- RPS -0.001 (-0.002 to -0.000).

Boosting improves the probabilities. On the order alone, the two tie.

**Where the gain comes from: the front of the grid.**

| Grid slot | Cars | A minus B, log loss | A minus B, MAE |
|---|---|---|---|
| 1-3 | 457 | **-0.056 (-0.093 to -0.017)** | -0.046 (-0.127 to +0.035) |
| 4-10 | 1,060 | **-0.022 (-0.040 to -0.004)** | +0.023 (-0.041 to +0.082) |
| 11-15 | 753 | -0.006 (-0.022 to +0.010) | +0.044 (-0.040 to +0.125) |
| 16-22 | 806 | -0.011 (-0.029 to +0.008) | **-0.104 (-0.183 to -0.026)** |

**Why: the value of a grid slot is a curve** (`figures/model_a_grid_effect.png`). SHAP
values split each car's score into one part per input, and the parts add up to the score
(a test checks this). Model A's part for the grid slot is +1.11 on pole, +0.78 in second,
+0.60 in third, about 0 in tenth, and about -0.5 for every slot from 14th to 22nd. A
linear model must give every slot the same step, so it undervalues the front rows and
overvalues the gap between 15th and 22nd. The trees learn the curve from the data.

**What Model A relies on** (mean absolute SHAP value, `figures/model_a_shap_importance.png`):
the grid slot 21% of the total, qualifying position 17%, the team's championship position
13%, the best practice gap 13%, the qualifying gap 11% and points in the last three races
9%. The other 10 inputs share the remaining 15%. Checkpoint 2 listed as a risk that Model A
"explains itself only through permutation importance"; SHAP values also give the direction
and size of each input's effect, car by car.

**The top-team example does not need boosting.** Checkpoint 2 (Section 4.2) cited a top
team starting at the back as an interaction that trees learn. In 2020-2026, 48 cars of a
top-3 team (by the constructors' standing before the race) started 16th or lower, in 41
races. They finished 9.8th on average, 8.9 places up (`figures/back_of_grid.png`):

| | Grid order | Qualifying order | Model B | Model A | Model C |
|---|---|---|---|---|---|
| Average predicted place | 18.7 | 14.1 | 10.2 | 8.7 | 9.1 |
| MAE on these cars | 9.17 | 6.27 | 4.02 | 3.94 | 3.85 |

Models A and B both predict the recovery: A minus B on these cars is MAE -0.08 (-0.63 to
+0.53) and log loss -0.017 (-0.136 to +0.114). The linear model gets there by adding up
qualifying position, team standing and practice pace: the car is fast, whatever slot it
starts from. The trees did not learn a strong grid x team interaction either: at the same
slot, Model A's grid part differs by at most 0.10 between top-3 teams and the rest. We
correct Checkpoint 2's claim accordingly. Boosting helps with the shape of each input's
effect, not with this example.

**So, do we need it?** For the probabilities, yes: 0.020 in log loss is five times the
noise floor, and it is why Model C keeps a tree pipeline. For the finishing order alone, a
linear model does as well.

## 11. Deployment: could you actually use this?

**Yes, as a pre-race probability tool; no, as a way to pick the winner.**

- **What it does well.** Once qualifying is over, it gives every driver's chance of every
  place, and those chances can be trusted: calibration passes (B2), and Model C's log loss
  is 0.21 lower than grid order's and 0.20 lower than qualifying order's. That suits anyone
  who needs chances rather than one guess: fantasy-league players choosing drivers,
  broadcasters showing win and points chances, and team strategists weighing a car's
  chance of points or of retiring.
- **What it does not do.** It does not pick the winner better than the grid: Model C's
  favourite won 56.9% of races, and grid order's favourite (normally the pole-sitter)
  57.5%. Under the 2026 rules it does not beat qualifying order on the finishing order.
  Someone who only wants to know who wins gains little over the grid.

**How it runs.**

1. After qualifying on Saturday, fill in the weekend file: one row per starter, with the
   grid slot after penalties (PL for the pit lane) and the best qualifying and practice
   laps from the official timing sheets. `examples/2026-23-abu-dhabi-weekend.csv` shows the
   format, and `f1pred weekend` prints the file of any past race.
2. Run `f1pred predict --year 2026 --round 23 --weekend abu-dhabi.csv`. F1DB supplies every
   earlier race; the model trains on all of them and prints each driver's chances
   (`--csv` saves the full table).
3. Rerun after any grid change. Abu Dhabi 2026 took 16 s for Model C and 2 s for Model A,
   from scratch on a laptop CPU.

Abu Dhabi 2026 went through this path: F1DB v2026.22.0 ended before that race, and the
weekend file supplied the rest. The command, trained on every earlier race up to Qatar,
made Verstappen the favourite with a 33% chance (34% in Section 6, whose models stop at
2025), and he won. For four past races (two of them in the test suite),
F1DB cut off before the race plus the weekend file gives exactly the replay's inputs.
Retraining before every race did not help (Section 7), so one run per race is enough.

**Pitfalls to watch for.**

- **Rule changes.** The 2026 rules reset car pace, and 2026 is the models' weakest season:
  no model beats qualifying order on the order, and Model C only ties Model A. Retraining
  during the season did not fix it, because 20 new races are a small share of the training
  rows. In the first races of a new era, read the chances as less certain than they look.
- **Grid changes by the stewards.** Penalties and pit-lane starts can change until shortly
  before the start, and the grid slot is the input Model A relies on most (21% of its SHAP
  total). The weekend file must hold the final grid; a rerun takes seconds.
- **New teams and circuits fall back on default values.** A team's first race has no
  retirement record, recent form or standing, and a circuit's first visit has no
  overtaking history; the inputs then use fixed 2006-2011 averages. In 2026 this hit Audi
  and Cadillac in round 1 and the new Madrid circuit in round 14
  (`results/explain_defaults_2026.csv`). The models coped: Model C's log loss was 2.36 on
  the new teams' cars over 2026 (2.51 on the others) and 2.27 at Madrid (2.49 at the other
  races). But they placed the new teams' cars 1.5 places too far back on average (16.7
  predicted, 15.2 real). One trap is in the data: F1DB gave Audi, formerly Sauber, a new
  team id, so the model treated it as new and dropped Sauber's history. A deployed version
  needs a list of renamed teams. The command warns about any driver or team F1DB does not
  know: right for a debut, and it catches a misspelt id.
- **Misuse for betting.** Chances that are well calibrated over many races are not an edge
  over bookmakers. We never compared the model with betting odds, the odds already include
  qualifying, and a single race is mostly luck: the favourite won only 57% of the time.
  The output should say that it is not betting advice.
- **Retirements are over-predicted:** 3.1 expected per race against 2.5 real in 2020-2026,
  and 3.9 against 2.25 on the fresh races, so the tables put too much probability at the
  back.
- **The weekend file is typed by hand.** F1DB publishes a weekend only after it ends, so
  the file must come from the official timing sheets or a timing feed. The command checks
  its shape (known columns, distinct grid slots) and flags unknown ids, but not lap times;
  check each prediction's inputs against F1DB once the race is published.

**Monitoring.** After each race, score the prediction against qualifying order (log loss)
and compare predicted with real retirements. If Model C falls behind qualifying order over
several races, retrain or revisit the noise.

**Cost.** Running cost is negligible: seconds on a laptop, no GPU, free data (CC BY 4.0).
Maintenance is the real cost: two pipelines plus the ratings. If the tree half still ties
Model C after the 2027 season, it should replace it.

## 12. Response to feedback on Checkpoint 2

| Comment | What we changed | Where |
|---|---|---|
| Instructor: show what gradient boosting does and why we need it | A plain explanation, and evidence from Model A against Model B (same inputs), SHAP values and the top-team check, which corrected one of our own Checkpoint 2 claims | Section 4.2; Section 10; `figures/model_a_shap_importance.png`, `figures/model_a_grid_effect.png`, `figures/back_of_grid.png` |
| Instructor: Model C was not totally clear | A diagram, one sentence per part, and the tree-pipeline question answered on four unseen races | Section 4.4, `figures/model_c_diagram.png`; Sections 6 and 7 |
| Instructor: RPS is unfamiliar | A worked example (a near and a far miss) and how to read the numbers | Section 3.3, `figures/rps_example.png` |
| Peer review: (to be chosen by the team) | | |

## Who did what

| Step | Task | Lead | Support |
|---|---|---|---|
| 5 | Confirm Model C's tree pipeline; fix the three audit defaults; deployment sketch; public code repository | Alexander | Maria |
| 5 | Results analysis: final evaluation against Proposals A and B, interval for the value of the weekend, deployment risks, lessons learned, response to peer review | Tathagato | Alexander |

## Still to do

- **Repository link in the slides:** <https://github.com/alexdancer/f1-finish-predictor>.
- **Peer review:** the write-up and presentation must adopt at least one comment from the
  peer review of the design review (Section 6, item 5) and say what changed. The
  instructor's comments (Section 12) do not count as peer review; add the chosen peer
  comment to Section 12.
- **Steps 3 and 4:** `docs/instructor-feedback-additions.md` holds the new text for
  Sections 3.3, 4.2 and 4.4 of the write-up, ready to paste.
- **Length:** the final write-up must be 20 to 30 pages. Checkpoint 2's was 25, so Steps 1
  to 4 need shortening to make room for Step 5.
- **AI-use appendix:** Claude Code (Opus 5.5) helped write the package and this draft.
  Every number comes from a saved results file, and the code was checked against
  Checkpoint 2's outputs.
