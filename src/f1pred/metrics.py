"""Scoring: finishing order, probability tables, calibration, and paired race-level intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def prob_rows(tables, places) -> tuple[np.ndarray, np.ndarray]:
    """Log loss and ranked probability score of every driver row. Probabilities are floored
    at 1e-4 (then renormalised) for the log loss, as in Checkpoints 1 and 2."""
    ll, rps = [], []
    for P, pl in zip(tables, places):
        n = P.shape[0]
        Pc = np.clip(P, 1e-4, 1)
        Pc = Pc / Pc.sum(1, keepdims=True)
        ll.append(-np.log(Pc[np.arange(n), pl - 1]))
        cdf = np.cumsum(P, 1)
        obs = (np.arange(1, n + 1)[None, :] >= pl[:, None]).astype(float)
        rps.append(((cdf - obs) ** 2)[:, :-1].sum(1) / (n - 1))
    return np.concatenate(ll), np.concatenate(rps)


def mean_logloss(tables, places) -> float:
    return float(prob_rows(tables, places)[0].mean())


def to_rank(te: pd.DataFrame, score: np.ndarray) -> np.ndarray:
    """Scores to a predicted order 1..N within each race (higher score first, ties by grid)."""
    t = te[["raceId", "grid"]].copy()
    t["s"] = score
    t = t.sort_values(["raceId", "s", "grid"], ascending=[True, False, True])
    t["r"] = t.groupby("raceId").cumcount() + 1
    return t["r"].reindex(te.index).to_numpy()


def expected_place_order(te: pd.DataFrame, tables) -> np.ndarray:
    """Predicted order: sort each race by expected place."""
    e = pd.Series(0.0, index=te.index)
    for P, (_, r) in zip(tables, te.groupby("raceId", sort=False)):
        e.loc[r.index] = P @ np.arange(1, len(P) + 1)
    return to_rank(te, -e.to_numpy())


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over 10 equal-width bins, weighted by rows."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def score_rows(te: pd.DataFrame, tables: list, p_dnf=None, order=None) -> pd.DataFrame:
    """One row per driver: predicted place, error, log loss, RPS and event probabilities.
    te must include the outcome columns (place, dnf)."""
    races = list(te.groupby("raceId", sort=False))
    d = pd.concat([r[["raceId", "year", "round", "driverId", "place", "dnf", "grid", "quali_pos"]] for _, r in races])
    pred = expected_place_order(te, tables) if order is None else order
    d["pred"] = pd.Series(pred, index=te.index).loc[d.index]
    d["abs_err"] = (d["place"] - d["pred"]).abs()
    d["logloss"], d["RPS"] = prob_rows(tables, [r["place"].to_numpy() for _, r in races])
    d["p_win"] = np.concatenate([P[:, 0] for P in tables])
    d["p_podium"] = np.concatenate([P[:, :3].sum(1) for P in tables])
    d["p_points"] = np.concatenate([P[:, :10].sum(1) for P in tables])
    d["p_dnf"] = np.nan if p_dnf is None else pd.Series(np.asarray(p_dnf, float), index=te.index).loc[d.index]
    return d


def summarize(d: pd.DataFrame) -> dict:
    """Pooled metrics over scored rows. Spearman is computed per season and averaged with
    row weights, as in Checkpoint 2."""
    sp = [(spearmanr(g.place, g.pred).statistic, len(g)) for _, g in d.groupby("year")]
    races = d.raceId.nunique()
    return {
        "races": races, "rows": len(d),
        "MAE": d.abs_err.mean(),
        "MAE_finishers": d.loc[d.dnf == 0, "abs_err"].mean(),
        "Spearman": np.average([s for s, _ in sp], weights=[n for _, n in sp]),
        "logloss": d.logloss.mean(), "RPS": d.RPS.mean(),
        "ECE_podium": ece(d.p_podium.to_numpy(), (d.place <= 3).to_numpy(int)),
        "ECE_points": ece(d.p_points.to_numpy(), (d.place <= 10).to_numpy(int)),
        "retire_pred_per_race": d.p_dnf.sum() / races if d.p_dnf.notna().all() else np.nan,
        "retire_real_per_race": d.dnf.sum() / races,
    }


def _race_sums(d: pd.DataFrame, col: str) -> pd.DataFrame:
    return d.groupby("raceId")[col].agg(["sum", "count"])


def paired_diff(a: pd.DataFrame, b: pd.DataFrame, metrics=("abs_err", "logloss", "RPS"), B: int = 5000,
                seed: int = 0) -> dict:
    """a minus b for each metric, paired by race, with a 95% interval from resampling whole
    races (the drivers of one race are not independent). Negative = a is better."""
    names = {"abs_err": "MAE", "logloss": "logloss", "RPS": "RPS"}
    out = {}
    for m in metrics:
        x, y = _race_sums(a, m).align(_race_sums(b, m), join="inner", axis=0)
        if len(x) != a.raceId.nunique() or len(x) != b.raceId.nunique():
            raise ValueError("a and b must score the same races")
        rng = np.random.default_rng(seed)
        xs, ys, n = x["sum"].to_numpy(), y["sum"].to_numpy(), x["count"].to_numpy()
        idx = rng.integers(0, len(x), size=(B, len(x)))
        diff = (xs[idx].sum(1) - ys[idx].sum(1)) / n[idx].sum(1)
        k = names.get(m, m)
        out[f"{k}_diff"] = (xs.sum() - ys.sum()) / n.sum()
        out[f"{k}_lo"], out[f"{k}_hi"] = np.quantile(diff, [0.025, 0.975])
    out["races"] = int(a.raceId.nunique())
    return out


def ece_diff_interval(a: pd.DataFrame, b: pd.DataFrame, event: str, B: int = 5000, seed: int = 0):
    """ECE(a) minus ECE(b), paired by race, with a 95% interval."""
    k, col = {"podium": (3, "p_podium"), "points": (10, "p_points")}[event]
    ga = dict(tuple(a.groupby("raceId")))
    gb = dict(tuple(b.groupby("raceId")))
    keys = sorted(ga)
    pa = [ga[r][col].to_numpy() for r in keys]
    pb = [gb[r].set_index("driverId").loc[ga[r].driverId, col].to_numpy() for r in keys]
    y = [(ga[r].place.to_numpy() <= k).astype(int) for r in keys]

    def stat(idx):
        yy = np.concatenate([y[i] for i in idx])
        return ece(np.concatenate([pa[i] for i in idx]), yy) - ece(np.concatenate([pb[i] for i in idx]), yy)

    point = stat(range(len(keys)))
    rng = np.random.default_rng(seed)
    draws = [stat(rng.integers(0, len(keys), len(keys))) for _ in range(B)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return point, float(lo), float(hi)


def fmt(d: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{d:+.{digits}f} ({lo:+.{digits}f} to {hi:+.{digits}f})"
