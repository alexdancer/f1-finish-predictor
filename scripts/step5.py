"""Step 5 experiments (see PREREGISTRATION.md): E1-E7 plus the Checkpoint 2 checks.

    python scripts/step5.py run JOB [JOB ...]   # run backtests (cached in results/cache/)
    python scripts/step5.py run all
    python scripts/step5.py report              # write results/*.csv and results/step5_results.md

Every job uses F1DB v2026.22.0 and shuffled test rows. The primary table uses the 2006-2011
constants promised in the Checkpoint 2 write-up; the POINT_IN_TIME jobs rerun the main
models with point-in-time constants as a sensitivity check.

Each job starts with an empty fit cache, so no job reuses another job's fits. Within a job,
the fit that predicts season y-1 is reused to tune season y, so the per-race seconds in
the tables are amortised over a season-by-season backtest; the "timing" job measures one
season from scratch.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from f1pred import data as D
from f1pred import metrics as M
from f1pred import models as Mo
from f1pred import ratings as R
from f1pred.evaluate import backtest, backtest_live, cached

TAG = "v2026.22.0"
YEARS = range(2020, 2027)
CACHE = ROOT / "results" / "cache"
OUT = ROOT / "results"
FRESH_ROUNDS = (20, 21, 22)  # 2026 rounds published after Checkpoint 2 (F1DB v2026.20.0-v2026.22.0)
SHORTENED = (("2021", "belgium"), ("2022", "japan"))  # barely-run races (Checkpoint 2, Section 2.3)
TARGET_2025 = {"MAE": 3.36, "logloss": 2.59, "RPS": 0.120}  # Checkpoint 1's published grid-order numbers
SEEDS = (1, 2, 3)


def seeded_a(k: int):
    return lambda: Mo.SimulatorModel("lgbm", Mo.FEATURES, f"Model A, seeds {k}", seed=k, sim_seed=k)


JOBS = {
    "grid": lambda: Mo.FrequencyBaseline("grid", "Grid order"),
    "quali": lambda: Mo.FrequencyBaseline("quali_order", "Qualifying order"),
    "champ": lambda: Mo.FrequencyBaseline("champ_pos", "Championship order"),
    "A": Mo.model_a,
    "B": Mo.model_b,
    "C": Mo.model_c,
    "C_tree": Mo.TreePipeline,
    "A_tuned": Mo.TunedModelA,
    "A_no_overtaking": lambda: Mo.SimulatorModel("lgbm", [f for f in Mo.FEATURES if f not in Mo.OVERTAKING],
                                                 "Model A without overtaking inputs"),
    "C_no_overtaking": lambda: Mo.Blend(Mo.model_c(drop=tuple(Mo.OVERTAKING)).members,
                                        "Model C without overtaking inputs"),
    **{f"A_seed{k}": seeded_a(k) for k in SEEDS},
    # Before the weekend (Checkpoint 2, B5): as in Checkpoint 2, the models are trained from
    # 2018, and the value of the weekend compares each with the same model after qualifying,
    # also trained from 2018.
    "A_before": lambda: Mo.FromYear(Mo.SimulatorModel("lgbm", D.BEFORE_WEEKEND), 2018, "Model A, before the weekend"),
    "B_before": lambda: Mo.FromYear(Mo.SimulatorModel("ologit", D.BEFORE_WEEKEND), 2018, "Model B, before the weekend"),
    "A_2018": lambda: Mo.FromYear(Mo.model_a(), 2018, "Model A, trained from 2018"),
    "B_2018": lambda: Mo.FromYear(Mo.model_b(), 2018, "Model B, trained from 2018"),
}
TIMED = {"A": Mo.model_a, "B": Mo.model_b, "C": Mo.model_c, "C_tree": Mo.TreePipeline, "A_tuned": Mo.TunedModelA}
MIN_RACES_FOR_INTERVAL = 10  # below this a race bootstrap has too few distinct resamples
LIVE = {"live_A": Mo.model_a, "live_C": Mo.model_c}
# Sensitivity check: the main models with the pre-registered point-in-time constants.
POINT_IN_TIME = {"A_pit": Mo.model_a, "C_pit": Mo.model_c, "C_tree_pit": Mo.TreePipeline}

NAMES = {"grid": "Grid order (baseline)", "quali": "Qualifying order", "champ": "Championship order (before the weekend)",
         "A": "Model A", "B": "Model B", "C": "Model C", "C_tree": "Model C tree half", "A_tuned": "Model A, tuned",
         "A_no_overtaking": "Model A without overtaking inputs", "C_no_overtaking": "Model C without overtaking inputs",
         **{f"A_seed{k}": f"Model A, seeds {k}" for k in SEEDS},
         "A_before": "Model A, before the weekend (trained from 2018)",
         "B_before": "Model B, before the weekend (trained from 2018)",
         "A_2018": "Model A, trained from 2018", "B_2018": "Model B, trained from 2018",
         "A_pit": "Model A, point-in-time constants", "C_pit": "Model C, point-in-time constants",
         "C_tree_pit": "Model C tree half, point-in-time constants"}


def load_table(constants: str = "2006_2011") -> pd.DataFrame:
    db = D.F1DB(D.f1db_dir(TAG))
    t = R.add_ratings(D.build_table(db, 2006, constants=constants), R.rating_features(db))
    return D.add_reference_orders(t)


def timing(t: pd.DataFrame) -> pd.DataFrame:
    """Seconds to train, tune and predict one season (2026) from an empty fit cache."""
    rows = []
    for k, make in TIMED.items():
        Mo.clear_cache()
        start = time.perf_counter()
        d = backtest(make(), t, [2026], quiet=True)
        secs = time.perf_counter() - start
        rows.append({"model": NAMES[k], "seconds_one_season_from_scratch": secs,
                     "seconds_per_race_from_scratch": secs / d.raceId.nunique()})
    return pd.DataFrame(rows)


def run(job: str, t: pd.DataFrame | None = None) -> pd.DataFrame:
    Mo.clear_cache()  # no job reuses another job's fits
    if job == "timing":
        return cached(CACHE / "timing.pkl", lambda: timing(load_table() if t is None else t))
    if job in POINT_IN_TIME:
        tp = load_table("point_in_time")
        return cached(CACHE / f"{job}.pkl", lambda: backtest(POINT_IN_TIME[job](), tp, YEARS))
    t = load_table() if t is None else t
    if job in LIVE:
        return cached(CACHE / f"{job}.pkl", lambda: backtest_live(LIVE[job](), t, 2026))
    return cached(CACHE / f"{job}.pkl", lambda: backtest(JOBS[job](), t, YEARS))


def load(job: str) -> pd.DataFrame:
    return pd.read_pickle(CACHE / f"{job}.pkl")


# ------------------------------------------------------------------ helpers
def hits(d: pd.DataFrame) -> dict:
    """Secondary hit rates (Checkpoint 2, Proposal A): share of drivers within 3 places,
    races whose predicted winner won, and the share of the real podium and top 10 that
    were predicted there."""
    by = d.groupby("raceId")
    return {"within3": float((d.abs_err <= 3).mean()),
            "winner_hit": float(by.apply(lambda g: ((g.pred == 1) & (g.place == 1)).any()).mean()),
            "podium_hit": float(by.apply(lambda g: ((g.pred <= 3) & (g.place <= 3)).sum() / 3).mean()),
            "top10_hit": float(by.apply(lambda g: ((g.pred <= 10) & (g.place <= 10)).sum() / 10).mean())}


def summary_row(name, d):
    s = M.summarize(d)
    return {"model": name, **{k: s[k] for k in ("races", "MAE", "MAE_finishers", "Spearman", "logloss", "RPS",
                                                 "ECE_podium", "ECE_points", "retire_pred_per_race",
                                                 "retire_real_per_race")},
            **hits(d), "seconds_per_race_amortised": d.seconds.mean() if "seconds" in d else np.nan}


def diff_row(label, period, a, b):
    """Paired difference with a 95% interval. With fewer than MIN_RACES_FOR_INTERVAL races the
    bootstrap has too few distinct resamples to mean anything (3 races: 10), so only the
    difference is given."""
    out = M.paired_diff(a, b)
    metrics = ("MAE", "logloss", "RPS")
    if out["races"] < MIN_RACES_FOR_INTERVAL:
        for m in metrics:
            out[f"{m}_lo"] = out[f"{m}_hi"] = np.nan
        text = {m: f"{out[f'{m}_diff']:+.3f} (no interval)" for m in metrics}
    else:
        text = {m: M.fmt(out[f"{m}_diff"], out[f"{m}_lo"], out[f"{m}_hi"]) for m in metrics}
    return {"comparison": label, "period": period, "races": out["races"], **text,
            **{f"{m}_{s}": out[f"{m}_{s}"] for m in metrics for s in ("diff", "lo", "hi")}}


def periods(d):
    fresh = (d.year == 2026) & d["round"].isin(FRESH_ROUNDS)
    return {"2020-2025": d[d.year < 2026], "2026 (rounds 1-22)": d[d.year == 2026],
            "2020-2026": d, "2026 fresh (rounds 20-22)": d[fresh]}


def shortened_race_ids() -> list:
    races = D.F1DB(D.f1db_dir(TAG)).read("races")
    keep = pd.Series(False, index=races.index)
    for year, gp in SHORTENED:
        keep |= (races.year == int(year)) & (races.grandPrixId == gp)
    ids = races.loc[keep, "id"].tolist()
    assert len(ids) == len(SHORTENED), ids
    return ids


def brier(d, ev, k):
    return float(((d[f"p_{ev}"] - (d.place <= k)) ** 2).mean())


def clear(out, metrics=("MAE", "logloss", "RPS")) -> bool:
    return all(out[f"{m}_hi"] < 0 for m in metrics)


# ------------------------------------------------------------------ Checkpoint 2 checks
def proposal_a(res, short) -> pd.DataFrame:
    """Checkpoint 2, Section 3.3, criteria (1)-(6), for Models A, B and C."""
    g, q = res["grid"], res["quali"]
    rows = []
    for k in ("A", "B", "C"):
        d, row = res[k], {"model": NAMES[k]}
        c1 = M.paired_diff(d, g)
        row["(1) beats grid order on MAE, log loss and RPS, 2020-2026"] = (
            f"{'yes' if clear(c1) else 'no'}: " + "; ".join(M.fmt(c1[f'{m}_diff'], c1[f'{m}_lo'], c1[f'{m}_hi'])
                                                         for m in ("MAE", "logloss", "RPS")))
        c2 = M.paired_diff(d, q, metrics=("abs_err",))
        row["(2) beats qualifying order on MAE, 2020-2026"] = (
            f"{'yes' if c2['MAE_hi'] < 0 else 'no'}: {M.fmt(c2['MAE_diff'], c2['MAE_lo'], c2['MAE_hi'])}")
        d25, g25 = d[d.year == 2025], g[g.year == 2025]
        s25, c3 = M.summarize(d25), M.paired_diff(d25, g25)
        below = all(s25[m] < TARGET_2025[m] for m in TARGET_2025)
        clear3 = [m for m in TARGET_2025 if c3[f"{m}_hi"] < 0]
        row["(3) 2025 below Checkpoint 1's 3.36 / 2.59 / 0.120? (gain over grid clear on)"] = (
            f"{'yes' if below else 'no'}: " + " / ".join(f"{s25[m]:.3f}" for m in TARGET_2025)
            + f" (clear on: {', '.join(clear3) if clear3 else 'none'})")
        d26, g26, q26 = d[d.year == 2026], g[g.year == 2026], q[q.year == 2026]
        c4g, c4q = M.paired_diff(d26, g26), M.paired_diff(d26, q26)
        row["(4) 2026: vs grid (MAE; log loss), vs qualifying order (MAE)"] = (
            f"{M.fmt(c4g['MAE_diff'], c4g['MAE_lo'], c4g['MAE_hi'])}; "
            f"{M.fmt(c4g['logloss_diff'], c4g['logloss_lo'], c4g['logloss_hi'])}; "
            f"{M.fmt(c4q['MAE_diff'], c4q['MAE_lo'], c4q['MAE_hi'])}")
        wins = sum(d[d.year == y].abs_err.mean() < g[g.year == y].abs_err.mean() for y in YEARS)
        row["(5) seasons with lower MAE than grid order (need 6 of 7)"] = f"{wins} of 7"
        fin = M.paired_diff(d[d.dnf == 0], g[g.dnf == 0])
        ns = M.paired_diff(d[~d.raceId.isin(short)], g[~g.raceId.isin(short)])
        row["(6) (1) on finishers only; without the two barely-run races"] = (
            f"{'yes' if clear(fin) else 'no'} ({M.fmt(fin['MAE_diff'], fin['MAE_lo'], fin['MAE_hi'])} MAE); "
            f"{'yes' if clear(ns) else 'no'} ({M.fmt(ns['MAE_diff'], ns['MAE_lo'], ns['MAE_hi'])} MAE)")
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").T


def by_season(res) -> pd.DataFrame:
    keys = [k for k in ("grid", "quali", "A", "B", "C") if k in res]
    return pd.DataFrame({NAMES[k]: {y: res[k][res[k].year == y].abs_err.mean() for y in YEARS} for k in keys}).T


def calibration(res) -> pd.DataFrame:
    """Proposal B2: ECE and Brier score for podium and points, against the grid table."""
    rows = []
    for pname, sel in (("2020-2025", lambda d: d[d.year < 2026]), ("2020-2026", lambda d: d)):
        gref = {ev: M.ece(sel(res["grid"])[f"p_{ev}"].to_numpy(), (sel(res["grid"]).place <= kk).to_numpy(int))
                for ev, kk in (("podium", 3), ("points", 10))}
        for k in ("grid", "A", "B", "C"):
            d = sel(res[k])
            row = {"period": pname, "model": NAMES[k]}
            for ev, kk in (("podium", 3), ("points", 10)):
                e = M.ece(d[f"p_{ev}"].to_numpy(), (d.place <= kk).to_numpy(int))
                row[f"ECE_{ev}"], row[f"Brier_{ev}"] = round(e, 4), round(brier(d, ev, kk), 4)
                row[f"{ev}_no_worse_than_grid"] = bool(e <= gref[ev] + 1e-12)
            rows.append(row)
    return pd.DataFrame(rows)


def calibration_c_minus_a(res) -> pd.DataFrame:
    """Paired C minus A: ECE with a race-level interval and the Brier score. Bootstrap
    intervals for one model's absolute ECE are biased upward (resampling adds binning noise),
    so only differences get intervals."""
    rows = []
    for ev, kk in (("podium", 3), ("points", 10)):
        p, lo, hi = M.ece_diff_interval(res["C"], res["A"], ev)
        bc, ba = (res[m].assign(brier=(res[m][f"p_{ev}"] - (res[m].place <= kk)) ** 2) for m in ("C", "A"))
        b = M.paired_diff(bc, ba, metrics=("brier",))
        rows.append({"event": ev, "ECE, C minus A": M.fmt(p, lo, hi),
                     "Brier, C minus A": M.fmt(b["brier_diff"], b["brier_lo"], b["brier_hi"], 4)})
    return pd.DataFrame(rows)


def favourites(res) -> pd.DataFrame:
    """Proposal B2 for wins: each race's favourite (highest win chance), its average win
    chance against how often favourites won, overall and by size of the win chance."""
    rows = []
    for k in ("grid", "A", "B", "C"):
        d = res[k].reset_index(drop=True)
        fav = d.loc[d.groupby("raceId").p_win.idxmax()]
        fav = fav.assign(won=(fav.place == 1).astype(int),
                         band=pd.cut(fav.p_win, [0, 0.3, 0.5, 0.7, 1.0], include_lowest=True).astype(str))
        rows.append({"model": NAMES[k], "band": "all", "races": len(fav), "mean_win_chance": fav.p_win.mean(),
                     "won": fav.won.mean()})
        for band, g in fav.groupby("band", sort=True):
            rows.append({"model": NAMES[k], "band": band, "races": len(g), "mean_win_chance": g.p_win.mean(),
                         "won": g.won.mean()})
    return pd.DataFrame(rows)


def model_b_coefficients(t: pd.DataFrame) -> pd.DataFrame:
    """Model B's ordered logit fitted on 2006-2025, as in Checkpoint 2 Table 11 (all rows):
    coefficient per sd of each input; positive = a higher value goes with a better place."""
    m = Mo.OrderedLogit().fit(t[t.year < 2026], Mo.FEATURES)
    k = len(m.feats)
    params, se = np.asarray(m.res.params)[:k], np.asarray(m.res.bse)[:k]
    out = pd.DataFrame({"input": m.feats, "coef_per_sd": -params, "se": se, "z": -params / se})
    return out.reindex(out.coef_per_sd.abs().sort_values(ascending=False).index)


# ------------------------------------------------------------------ report
COMPS = [("C minus A", "C", "A"), ("A minus B", "A", "B"),
         ("C minus grid", "C", "grid"), ("A minus grid", "A", "grid"), ("B minus grid", "B", "grid"),
         ("C minus qualifying order", "C", "quali"), ("A minus qualifying order", "A", "quali"),
         ("B minus qualifying order", "B", "quali"),
         ("C tree half minus C", "C_tree", "C"), ("C tree half minus A", "C_tree", "A"),
         ("Tuned A minus A", "A_tuned", "A"), ("C minus tuned A", "C", "A_tuned"),
         ("A without overtaking minus A", "A_no_overtaking", "A"),
         ("C without overtaking minus C", "C_no_overtaking", "C"),
         *[(f"Noise floor: A with seeds {k} minus A", f"A_seed{k}", "A") for k in SEEDS],
         ("Before the weekend: A minus championship order", "A_before", "champ"),
         ("Before the weekend: B minus championship order", "B_before", "champ"),
         ("Value of the weekend: A before minus A after (both from 2018)", "A_before", "A_2018"),
         ("Value of the weekend: B before minus B after (both from 2018)", "B_before", "B_2018"),
         ("Point-in-time: A minus A on the primary table", "A_pit", "A"),
         ("Point-in-time: C minus C on the primary table", "C_pit", "C"),
         ("Point-in-time: C minus A", "C_pit", "A_pit"),
         ("Point-in-time: C tree half minus A", "C_tree_pit", "A_pit")]
SUMMARY_KEYS = ["grid", "quali", "champ", "A", "B", "C", "C_tree", "A_tuned", "A_no_overtaking", "C_no_overtaking",
                *[f"A_seed{k}" for k in SEEDS], "A_before", "B_before", "A_2018", "B_2018",
                "A_pit", "C_pit", "C_tree_pit"]


def report() -> None:
    res = {k: load(k) for k in SUMMARY_KEYS if (CACHE / f"{k}.pkl").exists()}
    short = shortened_race_ids()
    md = ["# Step 5 results", "", (f"F1DB {TAG}, 2006-2011 constants (the fix promised in the Checkpoint 2 write-up), "
          "shuffled test rows. Lower is better except Spearman and the hit rates. Intervals: 95%, 5,000 resamples "
          "of whole races; none for fewer than 10 races (the 3 fresh races). Negative difference = the first model "
          "is better. seconds_per_race_amortised: within a season-by-season backtest, which reuses the previous "
          "season's fit for tuning; see 'Speed from scratch' for one season from an empty cache."), ""]

    summ = []
    for pname in ("2020-2025", "2026 (rounds 1-22)", "2020-2026", "2026 fresh (rounds 20-22)"):
        for k, d in res.items():
            summ.append({"period": pname, **summary_row(NAMES[k], periods(d)[pname])})
    summ = pd.DataFrame(summ)
    summ.round(4).to_csv(OUT / "step5_summary.csv", index=False)
    for pname, g in summ.groupby("period", sort=False):
        md += [f"## {pname}", "", g.drop(columns="period").round(3).to_markdown(index=False), ""]

    diffs = []
    for label, a, b in COMPS:
        if a in res and b in res:
            pa, pb = periods(res[a]), periods(res[b])
            for pname in pa:
                diffs.append(diff_row(label, pname, pa[pname], pb[pname]))
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(OUT / "step5_differences.csv", index=False)
    show = ["comparison", "period", "races", "MAE", "logloss", "RPS"]
    md += ["## Paired differences", "", ("Value of the weekend: before minus after, so a positive number is the error "
           "that practice and qualifying remove."), "", diffs[show].to_markdown(index=False), ""]

    if all(k in res for k in ("grid", "quali", "A", "B", "C")):
        pa = proposal_a(res, short)
        pa.to_csv(OUT / "step5_proposal_a.csv")
        md += ["## Proposal A criteria (Checkpoint 2, Section 3.3)", "", pa.to_markdown(), ""]
        bs = by_season(res)
        bs.round(3).to_csv(OUT / "step5_mae_by_season.csv")
        md += ["## MAE by test season", "", bs.round(2).to_markdown(), ""]
        cal = calibration(res)
        cal.to_csv(OUT / "step5_calibration.csv", index=False)
        cma = calibration_c_minus_a(res)
        cma.to_csv(OUT / "step5_calibration_c_minus_a.csv", index=False)
        fav = favourites(res)
        fav.round(3).to_csv(OUT / "step5_favourites.csv", index=False)
        md += ["## Calibration (Proposal B2)", "", ("Absolute ECE without intervals (bootstrap intervals for it are "
               "biased upward); success = no worse than the grid-order table."), "", cal.to_markdown(index=False), "",
               cma.to_markdown(index=False), "", "Favourites' win chances against how often they won:", "",
               fav.round(3).to_markdown(index=False), ""]

    if "A_tuned" in res:
        cfg = res["A_tuned"].groupby("year")[[c for c in res["A_tuned"].columns if c.startswith("cfg_") or
                                              c in ("config", "sigma")]].first()
        cfg.to_csv(OUT / "step5_tuned_a_settings.csv")
        md += ["## Settings chosen for tuned Model A (E3)", "", cfg.to_markdown(), ""]

    live = {k: load(k) for k in LIVE if (CACHE / f"{k}.pkl").exists()}
    if live:
        rows = []
        for k, model in (("live_A", "A"), ("live_C", "C")):
            if k in live and model in res:
                lv = live[k][live[k]["round"] >= 2]
                sl = res[model][(res[model].year == 2026) & (res[model]["round"] >= 2)]
                rows.append(diff_row(f"{NAMES[model]}: live minus season-level", "2026 rounds 2-22", lv, sl))
                rows.append({"comparison": f"{NAMES[model]}: live, seconds to refit and predict one race",
                             "period": "2026", "races": lv.raceId.nunique(),
                             "MAE": f"{live[k].groupby('raceId').seconds.first().mean():.1f} s"})
        if "live_A" in live and "live_C" in live:
            rows.append(diff_row("Live C minus live A", "2026 rounds 2-22", live["live_C"][live["live_C"]["round"] >= 2],
                                 live["live_A"][live["live_A"]["round"] >= 2]))
        lv = pd.DataFrame(rows)
        lv.to_csv(OUT / "step5_live_2026.csv", index=False)
        md += ["## Live refitting on 2026 (E7, exploratory)", "",
               lv[[c for c in show if c in lv]].to_markdown(index=False), ""]

    if "A" in res and "C" in res:
        ps = pd.DataFrame([diff_row("C minus A", str(y), res["C"][res["C"].year == y], res["A"][res["A"].year == y])
                           for y in YEARS])
        ps.to_csv(OUT / "step5_c_minus_a_by_season.csv", index=False)
        md += ["## Model C minus Model A by season", "", ps[show].to_markdown(index=False), ""]

    fr = []
    for k in ("grid", "quali", "A", "C", "C_tree"):
        if k in res:
            d = periods(res[k])["2026 fresh (rounds 20-22)"]
            for rnd, g in d.groupby("round"):
                fr.append({"model": NAMES[k], "round": rnd, "MAE": g.abs_err.mean(), "logloss": g.logloss.mean(),
                           "winner_prob": g.loc[g.place == 1, "p_win"].iloc[0],
                           "predicted_winner_correct": bool((g.loc[g.pred == 1, "place"] == 1).any())})
    fr = pd.DataFrame(fr)
    fr.to_csv(OUT / "step5_fresh_races.csv", index=False)
    md += ["## Fresh races, one by one (E2)", "", fr.round(3).to_markdown(index=False), ""]

    if (CACHE / "timing.pkl").exists():
        tm = load("timing")
        tm.round(2).to_csv(OUT / "step5_timing.csv", index=False)
        md += ["## Speed from scratch (one season, 2026, empty fit cache)", "", tm.round(2).to_markdown(index=False), ""]

    coef = cached(CACHE / "model_b_coefficients.pkl", lambda: model_b_coefficients(load_table()))
    coef.round(4).to_csv(OUT / "step5_model_b_coefficients.csv", index=False)
    md += ["## Model B coefficients, fitted on 2006-2025 (per sd; positive = better place)", "",
           coef.round(3).to_markdown(index=False), ""]

    (OUT / "step5_results.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "run":
        jobs = list(JOBS) + list(LIVE) + list(POINT_IN_TIME) + ["timing"] if args[1:] == ["all"] else args[1:]
        t = load_table()
        for j in jobs:
            print(f"== {j}", flush=True)
            run(j, t)
    elif args == ["report"]:
        report()
    else:
        print(__doc__)
