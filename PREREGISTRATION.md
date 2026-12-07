# Step 5 evaluation plan, fixed before any Step 5 test run

GRAD 50400, Team 14. Written on 6 December 2026, before running any experiment below.
It extends the Checkpoint 2 plan (Step 3, `evaluation-plans.md`) and does not change its
metrics, test design or decision rule. Anything not listed here is exploratory and will
be labelled so in the write-up.

## What Step 5 implements

The two top proposals from Step 4, rebuilt as one clean, tested package (`src/f1pred`):

- **Model C** (main model): the equal-weight blend of (1) XGBoost pairwise trees on Model
  A's 16 inputs plus 3 Kalman ratings, with reverse Plackett-Luce noise and exact tables,
  and (2) a linear reverse Plackett-Luce model on 14 inputs (rolling form replaced by the
  ratings) with a race chaos factor on Gumbel noise. Identical in method to Checkpoint 2's
  "F2".
- **Model A** (fallback): LightGBM LambdaRank on 16 inputs inside the Monte Carlo race
  simulator (normal noise, its size tuned on the season before).

Reference rows: grid order (Checkpoint 1 baseline), qualifying order (now a formal second
baseline), and Model B (ordered logit) for continuity.

## Data

- **F1DB v2026.22.0** (published 29 Nov 2026) for every Step 5 number. It adds 2026
  rounds 20-22 (Sao Paulo, Las Vegas, Qatar), which no model or decision has seen.
- F1DB v2026.19.0 only for E0 (reproducing Checkpoint 2).

## Two fixes to the input table (from the Checkpoint 2 audit)

1. **Point-in-time constants.** The three constants that Checkpoint 2 averaged over all of
   2006-2026 (the fill value of the team's retirement share for a new team; the fill value
   of the circuit overtaking measure on a first visit; the centre of grid slot times that
   measure) are now, for each race, averages over races before that race only (since
   2006; for 2006's first race, the 2005 season). This is what a deployed system would do.
2. **Test rows are shuffled.** The season being predicted no longer arrives sorted by the
   real finishing place.

## Experiments

Common protocol (unchanged from Step 3): each season y is predicted by models trained on
seasons before y, with noise tuned on y-1 (Model C: y-3 to y-1). Paired differences by
race, 95% intervals from 5,000 resamples of whole races (seed 0). Negative = first model
better.

**E0. Reproduction (pass/fail).** With v2026.19.0 and Checkpoint 2's original constants,
the new package must reproduce Checkpoint 2's cached 2020-2026 test predictions for Models
A and C: pooled MAE and log loss equal to 3 decimals, and per-race tables close (Model A
and C's simulated parts are seeded). If it fails, no other experiment is reported until
the difference is explained.

**E1. Main comparison (decides the main model).** Model C minus Model A on 2020-2026
(2026 = rounds 1-22, 153 races), v2026.22.0, both fixes applied.
- Rule (same as Checkpoint 2): Model C stays the main model if its log loss is lower with
  the whole 95% interval below zero. Otherwise Model A becomes the main model.
- Honest label: 2020-2026 rounds 1-19 were already used once in Checkpoint 2, so E1 is a
  re-check on a corrected table, not fresh evidence. Expected from Checkpoint 2's
  robustness run: about -0.021.

**E2. Fresh races (reported whatever they show).** 2026 rounds 20-22 only (3 races, 66
driver rows), with the exact season-level models of E1 (trained before 2026). Report
Model C, Model A, Model C's tree half, grid and qualifying order: MAE, log loss, RPS, and
C minus A with intervals. Three races cannot confirm or overturn anything (Step 3's power
table: the interval half-width against the grid is about 0.26 places even at 24 races),
so no decision rests on E2. It is a check that nothing breaks badly on unseen data.

**E3. Tuned Model A.** For each test season y, LightGBM's settings are chosen jointly with
the noise size on season y-1 only (fit on seasons before y-1), from Model A's settings plus
24 random draws (seed 0) from: leaves {7, 15, 31}, trees {150, 250, 500}, learning rate
{0.02, 0.03, 0.05}, rows per leaf {20, 40, 80}, input share {0.6, 0.8, 1.0}, L2 {0, 1, 5}.
- Tuned A minus A: if the log loss interval is wholly below zero, tuned A replaces A as
  the fallback.
- Model C minus the better of A and tuned A: if this interval is not wholly below zero,
  we report that Model C's gain over a tuned fallback is not established.

**E4. Overtaking inputs.** Remove the two circuit overtaking inputs from Models A and C;
report the change with intervals. Descriptive: Step 5 does not change the models on the
basis of a test-period result. A removal would be confirmed on 2027 first.

**E5. Model C or its tree half?** Report the tree half minus Model C on 2020-2026 and on
E2's fresh races. Checkpoint 2 said to keep the simpler one if they tie on new races. Three
races cannot show a tie or a difference, so the switch is deferred until at least one full
season of new races (2027) is scored; Model C stays the main model in Step 5.

**E6. Calibration with intervals.** Podium and points ECE for Models A and C and the grid,
with 95% race-bootstrap intervals, and C minus A.

**E7. Deployment mode on 2026 (exploratory).** Before each 2026 race k, refit both models
on every completed race (including 2026 rounds 1 to k-1), with the same tuning seasons.
Compare with the season-level models of E1 over 2026 rounds 2-22. Also record the time to
refit and predict one race. This informs the deployment recommendation only.

**Speed and scaling.** Seconds per season for each model on a laptop CPU, and memory.

## What would change our recommendation

- E1 fails: Model A becomes the main model and Model C is reported as not robust to the
  constants fix.
- E3 finds tuned A beats A: tuned A becomes the fallback; if C does not beat it, Model C is
  recommended only for its calibration and the write-up says so.
- Anything else is reported, not acted on, until 2027 races exist.

## Amendment, 6 December 2026 (after E0-E7 were first run)

When we checked this plan against the Checkpoint 2 write-up (30 November), we found four
differences. In each case the write-up, which was submitted earlier, takes precedence.
Every number is rerun under the amended plan, and the first run's results stay on record
as a sensitivity check.

1. **The constants fix.** The write-up said Step 5 would recompute the three constants
   "from 2006-2011 only" (Appendix A, Table 17). The plan above used point-in-time
   constants instead. The primary table now uses the 2006-2011 values, the same ones as
   Checkpoint 2's robustness run. They are known before every test season and the same in
   every season. Point-in-time constants become a sensitivity check (Models A, C and the
   tree half). This was decided after we saw that point-in-time constants made Model A
   worse (the centre drifts from season to season), so we report both versions and draw
   no conclusion that depends on the choice.
2. **Proposal A's criteria (1)-(6)** (write-up Section 3.3) are reported in full for
   Models A, B and C:
   - grid order on MAE, log loss and RPS;
   - qualifying order on MAE;
   - 2025 against Checkpoint 1's published numbers;
   - 2026 on its own;
   - at least 6 of 7 seasons;
   - finishers only, and without the 2021 Belgian and 2022 Japanese GPs.

   The secondary hit rates (within 3 places, winner, podium, top 10) are reported as well.
3. **Proposal B's checks** (Section 3.4):
   - B2: calibration against the grid table, plus favourites' win chances against their
     win rate.
   - B3: a noise floor, from Model A rerun with three other seed pairs (LightGBM and
     simulation seeds 1, 2, 3).
   - B5: the before-the-weekend cut-off. Models A and B are run on the seven inputs known on
     the Monday (championship position, recent points, team standing, its missing flag,
     driver and team form, team reliability) and compared with the championship-order
     baseline. The value of the weekend, the planned Step 5 interval, is the same model
     before the weekend minus after qualifying, paired by race.
4. **Model B's coefficients** (Table 11) are refitted on 2006-2025 with the corrected
   constants, for the "Model B explains" role.

E6 as planned above gave single-model ECE intervals that were biased upward. ECE is
therefore reported without intervals; C minus A gets a paired interval, and the Brier
score is added.

## Second amendment, 7 December 2026 (after an independent review of the results)

An independent review of the code and results found the following. Every number is rerun
with these changes; none changes the decision rule or which model is the main model.

1. **B5 is now run as in Checkpoint 2.** Checkpoint 2 trained its before-the-weekend
   models from 2018. Step 5 had trained them from 2006. Models A and B before the weekend
   are now trained (and tuned) from 2018, and the value of the weekend compares each with
   the same model after qualifying, also trained from 2018 (two new runs). It is reported
   for 2020-2025, the period Checkpoint 2 used, and for 2020-2026.
2. **No intervals on fewer than 10 races.** A race bootstrap of the 3 fresh races (E2) has
   only 10 distinct resamples, so its "interval" is just the range of the race values.
   E2 now reports differences and per-race values only.
3. **Speed.** Fitted models were cached across jobs, so a job could reuse another job's
   fits (the tree half reused Model C's). Each job now starts with an empty cache. The
   per-race seconds within a backtest are still amortised (the fit that predicts season
   y-1 is reused to tune season y), so one season is also timed from scratch.
4. **The leakage test** also deletes the cut-off race's other post-race rows (standings,
   fastest laps, pit stops, driver of the day), not only scrambling its result; a control
   test shows the rebuild does detect a leak. The row-order test now covers Models A and
   C, which are invariant only up to simulation noise.
5. **Criterion (3)** is read as written: 2025 below Checkpoint 1's published numbers.
   Which of the gains over grid order are clear of chance is listed separately.
6. **Corrections.** E2 has 64 driver rows (21 + 21 + 22), not 66. The C minus A
   calibration interval uses 5,000 resamples, like every other interval (it used 2,000).
