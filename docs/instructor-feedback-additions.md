# Additions to Steps 3 and 4 for the instructor's comments

GRAD 50400, Group 14. Draft for team review, 8 December 2026.

The instructor's three comments on Checkpoint 2 ask for changes in Steps 3 and 4 of the
write-up, not only in Step 5. This file has the new text for Sections 3.3, 4.2 and 4.4,
ready to paste into the final write-up, with the figure for each. Section numbers such as
"3.3" are those of the Checkpoint 2 write-up; "Step 5, Section 10" is
`docs/step5-implementation-evaluation.md`.

Every number comes from `results/explain_results.md` and the CSV files next to it
(`scripts/explain.py`). These analyses were added after Checkpoint 2 and are exploratory:
none is in the preregistration, and none changes a model.

| Comment | Section | Change | Figure |
|---|---|---|---|
| Explain what gradient boosting does and why we need it | 4.2 | Plain explanation; evidence from Model A against Model B and from SHAP values; one Checkpoint 2 claim corrected | `model_a_grid_effect.png` (and `model_a_shap_importance.png`, `back_of_grid.png` in Step 5) |
| Model C was not totally clear | 4.4 | Diagram, one sentence per part, the tree-pipeline decision, corrected run times | `model_c_diagram.png` |
| RPS is unfamiliar; how to read 0.111 against 0.124 | 3.3 | Worked example and a places scale | `rps_example.png` |

## 1. Section 3.3: RPS, a worked example

Insert after the "Metrics" paragraph (the one that defines MAE, RPS and log loss).

> **Reading RPS.** For each driver, RPS compares two staircases over the places
> k = 1, ..., N: the predicted chance of finishing in place k or better, and the real one,
> which jumps from 0 to 1 at the actual place. It adds up the squared gaps and divides by
> N - 1, so 0 is a perfect prediction. Take a driver who finishes 5th of 20 (Figure X). A
> prediction with all its probability on 6th scores 1/19 = 0.053; one with all of it on
> 15th scores 10/19 = 0.526, ten times as much. Log loss cannot tell these two apart: both
> give the real place no probability, and both score 9.21. A prediction that hedges (25%
> 4th, 50% 5th, 25% 6th) scores 0.007.
>
> **What 0.111 against 0.124 means.** Multiplied by N - 1, RPS becomes a number of places:
> for a prediction that puts all its probability on one place, it is exactly the number of
> places missed. A table that spreads probability scores less than its average miss,
> because probability near the real place earns credit. On this scale, a table that knows
> nothing (every place equally likely) scores 0.175 for a 20-car race, or 3.3 places.
> Table Y gives the 2020-2026 test results. Model C's RPS is 0.013 lower than grid order's
> (95% interval 0.010 to 0.016 lower): 0.25 places per driver (0.20 to 0.31), or 10.5%. It
> is 0.011 lower than ranked qualifying order's (0.008 to 0.013), or 8.7%. A gap of 0.013
> looks small, but it is a quarter of a place for every driver in every race, and the
> whole interval is below zero.

**Table Y.** RPS on the 2020-2026 test (153 races), and on the places scale (RPS x (N - 1)).

| Model | RPS | Places scale | MAE |
|---|---|---|---|
| Grid order (baseline) | 0.124 | 2.37 | 3.47 |
| Ranked qualifying order | 0.121 | 2.32 | 3.35 |
| Model B | 0.113 | 2.15 | 3.22 |
| Model A | 0.112 | 2.13 | 3.21 |
| Model C | 0.111 | 2.12 | 3.17 |

**Figure X** (`figures/rps_example.png`). RPS for a driver who finished 5th of 20. Left: all
probability on 6th; right: all on 15th. RPS adds up the shaded gaps between the predicted
(dashed) and real (solid) staircases, so the far miss costs ten times as much.

## 2. Section 4.2: what gradient boosting does

Replace the "Why it is appropriate" paragraph (its first sentence cites "interactions ...
such as the team-strength effect in Figure 3b", which our evidence does not support) with
the three paragraphs below. The "Technique", hyperparameter and "Tools" text stay.

> **How it works, in plain words.** Gradient boosting builds a car's score from many small
> decision trees, added one after another. Each tree asks a few yes-or-no questions about
> the inputs ("did the car start in the top three?", "was its practice gap under 0.5%?")
> and gives a small score at each of its 7 ends. The first tree makes a rough guess. Each
> next tree is fitted to what the trees so far still get wrong, and its correction is
> shrunk (learning rate 0.03) so that no single tree dominates. With LambdaRank, "wrong"
> means pairs of drivers in the wrong order within a race, with more weight at the front.
> After 250 trees, a car's score is the sum of 250 small corrections. Because each question
> is a threshold, the score can follow any shape: the gain from starting first instead of
> second can differ from the gain from starting 15th instead of 16th. A weighted sum of the
> inputs, as in Model B, must give every grid slot the same step.
>
> **Why it is appropriate, and what it adds.** Model B uses the same 16 inputs, retirement
> model and race simulator, so Model A minus Model B measures what boosting adds. On the
> 2020-2026 test, Model A's log loss is 0.020 lower (95% interval 0.010 to 0.031), five
> times the noise floor of 0.004. Its MAE is not clearly different (-0.016 places, -0.052
> to +0.021). The gain is largest for the first three grid slots (log loss -0.056, -0.093
> to -0.017). SHAP values, which split each car's score into one part per input, show why
> (Figure Z): the grid slot adds +1.11 to the score on pole, +0.78 in second and +0.60 in
> third, about 0 in tenth, and about -0.5 for every slot from 14th back. A linear model
> flattens this curve into a straight line, which undervalues the front row and overvalues
> the gaps at the back. Trees also handle skewed and correlated inputs (grid and qualifying
> position, 0.95) without transforms, and a ranking loss scores each race as a whole.
>
> **A correction to Checkpoint 2.** Checkpoint 2 cited the team-strength effect of Figure
> 3b as an interaction that trees learn and a linear model cannot. Checked against Model B,
> this is wrong. In 2020-2026, 48 cars of a top-3 team started 16th or lower and finished
> 9.8th on average. Model A predicted 8.7th and Model B 10.2th (MAE 3.94 against 4.02; the
> difference, -0.08 places, has an interval of -0.63 to +0.53). The linear model gets there
> by adding up qualifying position, team standing and practice pace, and the trees did not
> learn a strong grid x team interaction either. Boosting helps with the shape of each
> input's effect, not with this example (Step 5, Section 10).

**Figure Z** (`figures/model_a_grid_effect.png`). Model A's SHAP value for the grid slot,
averaged by slot over the 2020-2026 test (positive pushes the car forward), against the best
straight line through it.

Step 5, Section 10 also has `figures/model_a_shap_importance.png` (how much Model A relies on
each input: grid slot 21%, qualifying position 17%, team standing 13%, best practice gap
13%) and `figures/back_of_grid.png` (the top-team check). Either can move here if Step 5
needs the space.

## 3. Section 4.4: Model C, part by part

Replace the "What Model C is" paragraph and its two bullets with the text and Figure W
below. The "How it was found" paragraph stays. In "Why it is appropriate, and its cost",
replace the last two sentences, from "The cost is complexity", with the last paragraph
below.

> **What Model C is.** Two pipelines turn the same inputs into a table of finishing
> chances, and Model C averages the two tables (Figure W). Each part does one job:
>
> - **Inputs:** the 16 inputs of Model A, known once qualifying ends, plus three ratings
>   from a Kalman filter, which split each car's pace into a driver part and a team part,
>   update after every qualifying session and race, and become less certain over each
>   winter, when cars change.
> - **Retirement model:** each pipeline has its own logistic regression, which gives every
>   car its chance of not finishing.
> - **Tree pipeline, strength:** 10 XGBoost rankers on all 19 inputs, differing only in
>   their random seed and averaged; their pairwise loss counts every pair of finishers the
>   same, where Model A's LambdaRank puts more weight on the front.
> - **Tree pipeline, race-day luck:** reverse Plackett-Luce noise, which picks the last
>   finisher first, so a car can lose many places (a slow pit stop, damage) but rarely gains
>   many, as in real races; its size is fitted on the three seasons before the test season.
> - **Tree pipeline, place table:** computed exactly from the strengths and the noise, with
>   no simulation.
> - **Linear pipeline, strength:** a weighted sum of 14 inputs, with the ratings in place of
>   the rolling-form inputs, fitted by the same reverse Plackett-Luce model.
> - **Linear pipeline, race-day luck:** the same lopsided noise, plus a chaos factor that
>   makes some simulated races more random than others; both are tuned on the three seasons
>   before the test season.
> - **Linear pipeline, place table:** 5,000 simulated races.
> - **Average:** the two tables, 50/50. The predicted order sorts the drivers by expected
>   place.
>
> **Cost, and the tree pipeline on its own.** The cost is complexity: two pipelines to
> maintain and explain, and 15 seconds for one test season from scratch, against 0.7 for
> Model A. Model C's tree pipeline alone did about as well on the test (log loss +0.003,
> -0.003 to +0.009) in 8 seconds. (Checkpoint 2 gave 0.9 seconds; timed from scratch, as
> every model now is, it takes 8.) It was not a finalist, so choosing it then would have
> meant choosing on the test, and Checkpoint 2 left it to the remaining 2026 races. On those four races
> (rounds 20-23, unseen by every model) it did not clearly hold up: its log loss was higher
> than Model C's in three of them (+0.015 on average), while its MAE was 0.09 lower. Four
> races cannot show a difference either way, so Model C stays the final model, and the tree
> pipeline is the simpler model we would switch to if it still ties after the 2027 season
> (Step 5, Section 7).

**Figure W** (`figures/model_c_diagram.png`). Model C: the tree pipeline (top, which extends
Model A) and the linear pipeline (bottom, which extends Model B) each turn the inputs into a
table of finishing chances, and Model C averages the two.
