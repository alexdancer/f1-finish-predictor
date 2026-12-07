# f1-finish-predictor

Predict where each Formula 1 driver will finish a Grand Prix, and the probability of each
driver finishing in each place, using only what is known once qualifying ends.

GRAD 50400 (Purdue), Team 14, final project (Step 5). This repository holds the two models
we implemented and compared, the evaluation code, and the results.
[`docs/step5-implementation-evaluation.md`](docs/step5-implementation-evaluation.md) is the
Step 5 write-up draft that explains them.

- **Model C** (main model): an equal-weight blend of XGBoost pairwise ranking trees and a
  linear reverse Plackett-Luce model, both using driver and team ratings from a Kalman
  filter, with lopsided race noise and a per-race "chaos" factor.
- **Model A** (fallback): LightGBM LambdaRank inside a Monte Carlo race simulator.

Data: [F1DB](https://github.com/f1db/f1db) (CC BY 4.0), release v2026.22.0, downloaded and
checksum-verified on first use. No paid data, no GPU.

## Set up

Python 3.12. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install -r requirements.txt -e . --python .venv/bin/python
```

(or `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt -e .`).
`requirements.txt` pins the exact versions behind every number in `results/` (Python
3.12.13); `pyproject.toml` only gives the minimum versions.

## Use

Replay one past race with a model trained on every earlier race:

```bash
.venv/bin/f1pred predict --year 2026 --round 22
```

`--model A` uses the fallback; `--csv table.csv` saves the full driver x place table.
This is a replay, not yet a live tool: the input table takes each race's entrants and
grid from F1DB's race results, which F1DB publishes after the weekend, so the race must
already be in the release. The result itself is never used (the model sees earlier
races only, and the race's outcome columns are removed), and it is printed next to the
prediction. "Deployment" in the write-up describes what a live, before-the-race version
needs.

## Reproduce the Step 5 results

```bash
.venv/bin/python scripts/step5.py run all
```

```bash
.venv/bin/python scripts/step5.py report
```

About 11 minutes on a laptop CPU (10.8 minutes and 730 MB peak measured on an Apple M5 Pro; jobs
can also run in parallel: `run A C`, `run A_tuned`, ...). Each job starts from an empty fit
cache; the `timing` job times one season of each model from scratch. Then `.venv/bin/python scripts/figures.py` draws the
figures into `figures/`.
Outputs go to `results/`: `step5_results.md` (every table), and the CSVs behind it.
`PREREGISTRATION.md` is the evaluation plan, written before the first run, with two dated
amendments: one that aligns it with the Checkpoint 2 write-up, and one after an independent
review. (The repository's history starts after the runs, so git cannot show the order.)
`results/first_run/` keeps the report of the first run, made under the plan as it stood
before the first amendment.

The input table fills two missing values and centres one input with constants taken from
2006-2011 (`build_table(..., constants="2006_2011")`, the default), which are known before
every test season. `"point_in_time"` takes them from earlier races only and is run as a
sensitivity check; `"global"` is Checkpoint 2's original, look-ahead version, kept only to
reproduce Checkpoint 2.

Checks:

```bash
.venv/bin/python -m pytest -q
```

The tests cover:

- the probability tables (exact tables against simulation, the order likelihood against
  its closed form);
- a leakage test: delete every race after a cut-off race, scramble that race's result and
  delete its other post-race rows (standings, fastest laps, pit stops, driver of the day).
  No input of that race or an earlier one may change, with either look-ahead-free choice
  of constants. A control test scrambles the race before instead, which must change the
  inputs, so the leakage test is known to see a leak;
- row order: the exact-table model gives identical tables whatever the order of a race's
  rows; the simulated models (A and C) agree up to simulation noise.

The same checks run on GitHub Actions on every push (`.github/workflows/tests.yml`).

`scripts/e0_reproduce.py` shows that this package reproduces five sets of Checkpoint 2 test
predictions to within 1e-15 per driver: Models A and C, Model A with other seeds, and Models A
and C with the 2006-2011 constants. It needs Checkpoint 2's cached predictions, which are
not in this repository, so only the team can rerun it; its output is in
`results/e0_reproduce.txt`.

Two results files come from `scripts/diagnostics/`, not from `step5.py`:
`step5_model_a_attribution.csv` (`model_a_table_versions.py`) and
`step5_constant_attribution.csv` (`which_constant.py`). `results/first_run/` was written by
an earlier version of `step5.py` and is kept as a record, not regenerated.

## Layout

| Path | What it is |
|---|---|
| `src/f1pred/data.py` | F1DB loading and the 16-input driver-race table |
| `src/f1pred/ratings.py` | Kalman driver and team ratings (Model C) |
| `src/f1pred/layers.py` | From strengths to probability tables: simulator, exact tables, noise fitting |
| `src/f1pred/models.py` | Models A, B, C, tuned A, the baselines |
| `src/f1pred/metrics.py` | MAE, log loss, RPS, calibration, race-level bootstrap intervals |
| `src/f1pred/evaluate.py` | Season-level and live (race-by-race) backtests |
| `src/f1pred/cli.py` | `f1pred predict` |
| `scripts/step5.py` | Every Step 5 experiment and the report |
| `scripts/figures.py` | The Step 5 figures |
| `scripts/diagnostics/` | Why Model A changed between Checkpoint 2 and Step 5 |
| `results/` | Step 5 tables (CSV and Markdown); `first_run/`: the report before the plan's amendment |
| `figures/` | Step 5 figures (PNG) |
| `docs/` | The Step 5 write-up draft (implementation and evaluation) |
| `tests/` | The checks above |
| `requirements.txt` | Exact package versions |

## Team

Alexander (models and code; lead), Maria (support), Tathagato (results analysis).

## License

Code: MIT (`LICENSE`). Data: F1DB, CC BY 4.0, by the F1DB project; not included here,
downloaded on first use.
