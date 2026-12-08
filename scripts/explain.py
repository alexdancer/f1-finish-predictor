"""Analyses added for the final write-up, answering the instructor's comments on Checkpoint 2
and feeding the deployment section. All of them are exploratory: none is in
PREREGISTRATION.md, and none changes a model or a number in results/step5_results.md.

    python scripts/explain.py run      # needs the step5.py caches (run all) and F1DB v2026.23.0
    python scripts/explain.py report   # write results/explain_*.csv and results/explain_results.md

1. What gradient boosting adds (Model A against Model B). The two share the 16 inputs, the
   retirement model and the simulator; only the scorer differs. Adds SHAP values of Model
   A's LightGBM scorer (LightGBM's own TreeSHAP), each test season explained by the fit that
   predicted it, A minus B by grid slot, and the back-of-grid check: cars of a top-3 team
   (constructors' standing before the race) starting 16th or lower.
2. How to read RPS: a worked example, and RPS on a places scale (RPS x (cars - 1)).
3. Round 23 of 2026 (Abu Dhabi), published in F1DB v2026.23.0 after the Step 5 runs: a
   fourth race no model had seen, predicted the way a live system would (v2026.22.0 plus
   the race's weekend file). The 2026 season is rerun with it, and rounds 1-22 must
   reproduce the cached Step 5 predictions exactly.
4. Deployment: the 2026 rows that relied on a default value (a new team's first race, a
   circuit's first visit), and how the models did on them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import step5 as S

from f1pred import data as D
from f1pred import live as Lv
from f1pred import metrics as M
from f1pred import models as Mo
from f1pred import ratings as R
from f1pred.evaluate import backtest, cached

CACHE, OUT = S.CACHE, S.OUT
YEARS = S.YEARS
TAG_23 = "v2026.23.0"
FRESH_23 = (20, 21, 22, 23)
KEY = ["raceId", "driverId"]
TOP_TEAMS = 3  # constructors' standing before the race
BACK = 16  # "starting at the back": grid slot 16 or lower
GRID_BANDS = ((1, 3), (4, 10), (11, 15), (16, 22))

LABELS = {
    "grid": "Grid slot", "quali_pos": "Qualifying position", "quali_gap_log": "Qualifying gap to pole",
    "quali_missing": "No qualifying time", "fp1_gap_log": "Practice 1 gap to fastest",
    "fp1_missing": "No practice 1 time", "grid_penalty": "Grid penalty (grid minus qualifying)",
    "pts_prev3_log": "Points, last 3 races", "team_standing": "Team's championship position",
    "team_standing_missing": "Team has no standing yet", "driver_form5": "Driver's average place, last 5",
    "team_form3": "Team's average place, last 3", "team_dnf10": "Team's retirement share, last 10",
    "circ_rho": "How hard overtaking is at the circuit", "grid_x_rho": "Grid slot x overtaking difficulty",
    "bestfp_log": "Best practice gap to fastest",
}


# ------------------------------------------------------------------ 1. gradient boosting
def shap_values(t: pd.DataFrame) -> pd.DataFrame:
    """SHAP values of Model A's scorer for every test row, 2020-2026: season y is explained
    by the LightGBM fit on the seasons before y, the fit that predicted it. Positive =
    pushes the car forward."""
    parts = []
    for y in YEARS:
        scorer = Mo.fitted("lgbm", t[t.year < y], Mo.FEATURES).scorer
        te = t[t.year == y]
        c = scorer.contributions(te)
        if not np.allclose(c.sum(axis=1), scorer.score(te), atol=1e-9):
            raise AssertionError("SHAP values do not add up to the score")
        parts.append(pd.concat([te[KEY + ["year", "grid", "team_standing"]], c.add_prefix("shap_")], axis=1))
    return pd.concat(parts, ignore_index=True)


def shap_importance(sh: pd.DataFrame) -> pd.DataFrame:
    imp = sh[[f"shap_{f}" for f in Mo.FEATURES]].abs().mean().sort_values(ascending=False)
    inputs = [c.removeprefix("shap_") for c in imp.index]
    return pd.DataFrame({"input": inputs, "label": [LABELS[f] for f in inputs],
                         "mean_abs_shap": imp.to_numpy(), "share": (imp / imp.sum()).to_numpy()})


def grid_curve(sh: pd.DataFrame) -> pd.DataFrame:
    """The grid slot's SHAP value by slot, for all cars, top-3 teams and the rest. A linear
    model gives every slot the same step; a strong grid x team interaction would make the
    top-3 and other columns differ at the same slot."""
    top = sh.team_standing <= TOP_TEAMS
    out = pd.DataFrame({"rows": sh.groupby("grid").size(), "shap_grid_all": sh.groupby("grid").shap_grid.mean()})
    for sel, name in ((top, "top3"), (~top, "others")):
        out[f"shap_grid_{name}"] = sh[sel].groupby("grid").shap_grid.mean()
        out[f"rows_{name}"] = sel.groupby(sh.grid).sum()
    return out.reset_index()


def a_minus_b_by_grid(res) -> pd.DataFrame:
    rows = []
    for lo, hi in GRID_BANDS:
        a, b = (res[k][res[k].grid.between(lo, hi)] for k in ("A", "B"))
        rows.append(S.diff_row(f"A minus B, grid {lo}-{hi}", "2020-2026", a, b) | {"driver_rows": len(a)})
    for lab, flag in (("finishers", 0), ("retirements", 1)):
        a, b = (res[k][res[k].dnf == flag] for k in ("A", "B"))
        rows.append(S.diff_row(f"A minus B, {lab}", "2020-2026", a, b) | {"driver_rows": len(a)})
    return pd.DataFrame(rows)


def back_of_grid(res, t) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cars starting 16th or lower, 2020-2026: top-3 teams against the rest. Checkpoint 1
    (Figure 3b) found that a top-3 team starting 16th to 20th gains about 8.8 places."""
    info = t[KEY + ["team_standing"]]
    rows, diffs = [], []
    groups = (("top-3 team", lambda d: d[(d.grid >= BACK) & (d.team_standing <= TOP_TEAMS)]),
              ("other teams", lambda d: d[(d.grid >= BACK) & (d.team_standing > TOP_TEAMS)]))
    for gname, sel in groups:
        for k in ("grid", "quali", "B", "A", "C"):
            d = sel(res[k].merge(info, on=KEY))
            rows.append({"group": gname, "model": S.NAMES[k], "driver_rows": len(d), "races": d.raceId.nunique(),
                         "real_place": d.place.mean(), "predicted_place": d.pred.mean(),
                         "real_gain": (d.grid - d.place).mean(), "predicted_gain": (d.grid - d.pred).mean(),
                         "MAE": d.abs_err.mean(), "logloss": d.logloss.mean()})
        a, b = (sel(res[k].merge(info, on=KEY)) for k in ("A", "B"))
        diffs.append(S.diff_row(f"A minus B, {gname} starting {BACK}th or lower", "2020-2026", a, b))
    return pd.DataFrame(rows), pd.DataFrame(diffs)


# ------------------------------------------------------------------ 2. RPS
def rps_example() -> pd.DataFrame:
    """One driver in a 20-car race finishes 5th. Three predictions: all on 6th (near miss),
    all on 15th (far miss), and a spread one. Scored by the package's own metrics."""
    n, place = 20, 5
    near, far = np.zeros(n), np.zeros(n)
    near[5], far[14] = 1.0, 1.0
    spread = np.zeros(n)
    spread[[3, 4, 5]] = [0.25, 0.5, 0.25]  # 4th, 5th or 6th
    rows = []
    for name, p in (("All on 6th (near miss)", near), ("All on 15th (far miss)", far),
                    ("25% 4th, 50% 5th, 25% 6th", spread)):
        P = _fill_table(p)
        ll, rps = M.prob_rows([P], [np.r_[place, _others(place, n)]])
        rows.append({"prediction": name, "RPS": rps[0], "RPS_x_19": rps[0] * (n - 1), "logloss": ll[0]})
    return pd.DataFrame(rows)


def _others(place: int, n: int) -> np.ndarray:
    return np.array([k for k in range(1, n + 1) if k != place])


def _fill_table(p: np.ndarray) -> np.ndarray:
    """A full race table whose first row is p (the rest only make the table valid; only the
    first row is read)."""
    n = len(p)
    P = np.full((n, n), (1 - p) / (n - 1))
    P[0] = p
    return P


def rps_places(res) -> tuple[pd.DataFrame, pd.DataFrame]:
    """RPS x (cars - 1): for a prediction that puts everything on one place this is exactly the
    number of places it missed by; spreading probability around the real place earns
    partial credit."""
    rows, diffs = [], []
    scaled = {}
    for k in ("grid", "quali", "B", "A", "C"):
        d = res[k]
        d = d.assign(RPS_places=d.RPS * (d.groupby("raceId").raceId.transform("size") - 1))
        scaled[k] = d
        rows.append({"model": S.NAMES[k], "RPS": d.RPS.mean(), "RPS_places": d.RPS_places.mean(),
                     "MAE": d.abs_err.mean()})
    for a, b in (("C", "grid"), ("C", "quali"), ("A", "B")):
        o = M.paired_diff(scaled[a], scaled[b], metrics=("RPS", "RPS_places"))
        diffs.append({"comparison": f"{S.NAMES[a]} minus {S.NAMES[b]}", "races": o["races"],
                      "RPS": M.fmt(o["RPS_diff"], o["RPS_lo"], o["RPS_hi"]),
                      "RPS_places": M.fmt(o["RPS_places_diff"], o["RPS_places_lo"], o["RPS_places_hi"], 2),
                      "RPS_relative": o["RPS_diff"] / scaled[b].RPS.mean()})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


# ------------------------------------------------------------------ 3. round 23
ROUND23_JOBS = ("grid", "quali", "A", "C", "C_tree")


def load_table_23() -> pd.DataFrame:
    """Every race before round 23 from v2026.22.0, as in all Step 5 runs, plus round 23 built
    the way a live prediction is: from its weekend file (starters, grid, qualifying and
    practice times, taken from v2026.23.0). Its result, used only for scoring, comes from
    v2026.23.0. (v2026.23.0 also corrected 12 pit-lane starts of 2006-2007 and some older
    retirements; using it for the history would move the 2006-2011 constants slightly and
    with them every earlier prediction.)"""
    new = D.F1DB(D.f1db_dir(TAG_23))
    db = Lv.WeekendF1DB(D.f1db_dir(S.TAG), 2026, 23, Lv.weekend_from_f1db(new, 2026, 23))
    t = R.add_ratings(D.build_table(db, 2006), R.rating_features(db))
    real = D.build_table(new, 2026)
    real = real[real["round"] == 23].set_index("driverId")
    m = (t.year == 2026) & (t["round"] == 23)
    if set(t.loc[m, "driverId"]) != set(real.index):
        raise AssertionError("round 23: the weekend file's starters differ from the release's")
    for col in ("place", "dnf", "pts"):
        t.loc[m, col] = t.loc[m, "driverId"].map(real[col]).to_numpy()
    return D.add_reference_orders(t)


def run_round23() -> dict:
    """The 2026 season with round 23 added, for the season-level models of E2."""
    t = load_table_23()
    out = {}
    for k in ROUND23_JOBS:
        Mo.clear_cache()
        out[k] = cached(CACHE / f"explain_{k}_2026_round23.pkl", lambda k=k: backtest(S.JOBS[k](), t, [2026]))
    return out


def check_round23_matches(res, r23) -> pd.DataFrame:
    """Rounds 1-22 of the rerun against the cached Step 5 run: identical predictions?"""
    rows = []
    for k in ROUND23_JOBS:
        old = res[k][res[k].year == 2026].set_index(KEY).sort_index()
        new = r23[k][r23[k]["round"] <= 22].set_index(KEY).sort_index()
        same_rows = old.index.equals(new.index)
        cols = ["pred", "logloss", "RPS", "p_win"]
        diff = float(np.abs(old[cols].to_numpy(float) - new.loc[old.index, cols].to_numpy(float)).max()) \
            if same_rows else np.nan
        rows.append({"model": S.NAMES[k], "same_rows": same_rows, "max_abs_difference": diff})
    return pd.DataFrame(rows)


def round23_tables(r23) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_race = []
    for k in ROUND23_JOBS:
        d = r23[k][r23[k]["round"].isin(FRESH_23)]
        for rnd, g in d.groupby("round"):
            per_race.append({"model": S.NAMES[k], "round": rnd, "MAE": g.abs_err.mean(), "logloss": g.logloss.mean(),
                             "RPS": g.RPS.mean(), "winner_prob": g.loc[g.place == 1, "p_win"].iloc[0],
                             "predicted_winner_correct": bool((g.loc[g.pred == 1, "place"] == 1).any())})
    comps = []
    fresh = {k: r23[k][r23[k]["round"].isin(FRESH_23)] for k in ROUND23_JOBS}
    for label, a, b in (("C tree half minus C", "C_tree", "C"), ("C minus A", "C", "A"),
                        ("C minus grid", "C", "grid"), ("C minus qualifying order", "C", "quali"),
                        ("C tree half minus grid", "C_tree", "grid")):
        comps.append(S.diff_row(label, "2026 fresh (rounds 20-23)", fresh[a], fresh[b]))
        for rnd in FRESH_23:
            fa, fb = fresh[a][fresh[a]["round"] == rnd], fresh[b][fresh[b]["round"] == rnd]
            comps[-1][f"logloss_round_{rnd}"] = fa.logloss.mean() - fb.logloss.mean()
    return pd.DataFrame(per_race), pd.DataFrame(comps)


# ------------------------------------------------------------------ 4. defaults in 2026
def defaults_2026(res) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2026 rows that used a fill value: a team's first race (retirement share, recent form and,
    in round 1, the standing) and a circuit's first visit since 2006 (overtaking difficulty)."""
    db = D.F1DB(D.f1db_dir(S.TAG))
    races = db.read("races").rename(columns={"id": "raceId"})
    rr = db.read("races-race-results").merge(races[["raceId", "date", "circuitId"]], on="raceId")
    first_team = rr.groupby("constructorId").date.min()
    since = races[races.year >= 2006].sort_values("date")
    first_circ = since.groupby("circuitId").date.min()
    r26 = races[races.year == 2026][["raceId", "round", "date", "grandPrixId", "circuitId"]]
    flags = rr[rr.year == 2026][["raceId", "driverId", "constructorId"]].merge(r26, on="raceId")
    flags["team_first_race"] = flags.date.to_numpy() == flags.constructorId.map(first_team).to_numpy()
    flags["team_first_season"] = flags.constructorId.map(first_team).str[:4].astype(int).to_numpy() == 2026
    flags["circuit_first_visit"] = flags.date.to_numpy() == flags.circuitId.map(first_circ).to_numpy()
    cases = []
    for team, g in flags[flags.team_first_season].groupby("constructorId"):
        first = g[g.team_first_race]
        cases.append({"case": f"new team: {team}", "where the fill values apply": f"round {first['round'].iloc[0]}, "
                      f"{len(first)} cars (retirement share, recent form, championship position)",
                      "races in 2026": g.raceId.nunique()})
    for (circ, rnd), g in flags[flags.circuit_first_visit].groupby(["circuitId", "round"]):
        cases.append({"case": f"first visit to a circuit: {circ}", "where the fill values apply":
                      f"round {rnd}, {len(g)} cars (overtaking difficulty)", "races in 2026": 1})
    rows = []
    for k in ("grid", "quali", "A", "C"):
        d = res[k][res[k].year == 2026].merge(flags[KEY + ["team_first_season", "circuit_first_visit"]], on=KEY)
        for lab, sel, cars in (("new teams' cars, all of 2026", d.team_first_season, True),
                               ("other cars, all of 2026", ~d.team_first_season, True),
                               ("races at a circuit's first visit", d.circuit_first_visit, False),
                               ("other 2026 races", ~d.circuit_first_visit, False)):
            g = d[sel]
            rows.append({"rows": lab, "model": S.NAMES[k], "driver_rows": len(g), "races": g.raceId.nunique(),
                         "MAE": g.abs_err.mean(), "logloss": g.logloss.mean(),
                         # over whole races both averages are the middle place, so only for groups of cars
                         "real_place": g.place.mean() if cars else np.nan,
                         "predicted_place": g.pred.mean() if cars else np.nan})
    return pd.DataFrame(cases), pd.DataFrame(rows)


# ------------------------------------------------------------------ report
def report() -> None:
    keys = ("grid", "quali", "A", "B", "C", "C_tree")
    res = {k: S.load(k) for k in keys}
    t = S.load_table()
    md = ["# Analyses for the final write-up (exploratory)", "",
          ("Added after the instructor's comments on Checkpoint 2; none is in PREREGISTRATION.md and none changes "
           f"a model. F1DB {S.TAG} unless stated, 2006-2011 constants, 2020-2026 test seasons. Intervals: 95%, "
           "5,000 resamples of whole races; none for fewer than 10 races. Negative difference = the first is "
           "better."), ""]

    sh = cached(CACHE / "explain_shap.pkl", lambda: shap_values(t))
    imp = shap_importance(sh)
    imp.round(4).to_csv(OUT / "explain_shap_importance.csv", index=False)
    curve = grid_curve(sh)
    curve.round(4).to_csv(OUT / "explain_grid_effect.csv", index=False)
    amb = a_minus_b_by_grid(res)
    amb.to_csv(OUT / "explain_a_minus_b_by_grid.csv", index=False)
    bog, bog_d = back_of_grid(res, t)
    bog.round(4).to_csv(OUT / "explain_back_of_grid.csv", index=False)
    bog_d.to_csv(OUT / "explain_back_of_grid_a_minus_b.csv", index=False)
    show = ["comparison", "period", "races", "MAE", "logloss", "RPS"]
    md += ["## 1. What gradient boosting adds (Model A against Model B)", "",
           "Mean absolute SHAP value of each input (Model A's scorer; share of the total):", "",
           imp.round(3).to_markdown(index=False), "",
           "The grid slot's SHAP value by slot (positive = pushes the car forward):", "",
           curve.round(3).to_markdown(index=False), "",
           "A minus B by grid slot and by outcome:", "", amb[show + ["driver_rows"]].to_markdown(index=False), "",
           f"Cars starting {BACK}th or lower:", "", bog.round(2).to_markdown(index=False), "",
           bog_d[show].to_markdown(index=False), ""]

    ex = rps_example()
    ex.round(4).to_csv(OUT / "explain_rps_example.csv", index=False)
    rp, rp_d = rps_places(res)
    rp.round(4).to_csv(OUT / "explain_rps_places.csv", index=False)
    rp_d.to_csv(OUT / "explain_rps_places_differences.csv", index=False)
    md += ["## 2. Reading RPS", "", "A driver finishes 5th of 20:", "", ex.round(3).to_markdown(index=False), "",
           "RPS on a places scale, 2020-2026:", "", rp.round(3).to_markdown(index=False), "",
           rp_d.round(3).to_markdown(index=False), ""]

    if all((CACHE / f"explain_{k}_2026_round23.pkl").exists() for k in ROUND23_JOBS):
        r23 = {k: pd.read_pickle(CACHE / f"explain_{k}_2026_round23.pkl") for k in ROUND23_JOBS}
        chk = check_round23_matches(res, r23)
        chk.to_csv(OUT / "explain_round23_reproduces.csv", index=False)
        pr, cm = round23_tables(r23)
        pr.round(4).to_csv(OUT / "explain_fresh_races_20_23.csv", index=False)
        cm.to_csv(OUT / "explain_fresh_races_20_23_differences.csv", index=False)
        md += [f"## 3. Round 23 (Abu Dhabi), predicted live: F1DB {S.TAG} plus its weekend file (from {TAG_23})", "",
               "Rounds 1-22 of the rerun against the cached Step 5 run (season-level models of E2):", "",
               chk.to_markdown(index=False), "", "The four fresh races, one by one:", "",
               pr.round(3).to_markdown(index=False), "",
               cm[show + [f"logloss_round_{r}" for r in FRESH_23]].round(3).to_markdown(index=False), ""]

    cases, dft = defaults_2026(res)
    cases.to_csv(OUT / "explain_defaults_2026_cases.csv", index=False)
    dft.round(4).to_csv(OUT / "explain_defaults_2026.csv", index=False)
    md += ["## 4. Default values in 2026 (deployment)", "", cases.to_markdown(index=False), "",
           dft.round(3).to_markdown(index=False), ""]

    (OUT / "explain_results.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["run"]:
        run_round23()
    elif args == ["report"]:
        report()
    else:
        print(__doc__)
