"""Driver and team ratings that update after every qualifying session and race (Model C).

A linear Gaussian state-space model, run separately on qualifying and on race results.
Each car's measured performance at an event is driver skill + team skill + noise. Skills
drift a little between events (a random walk) and a lot over the winter, when cars change,
and the team part also shrinks toward the field average over the winter. New drivers and
teams start from a prior mean and sd. Team-mates share the team term, so their comparison
moves only the driver terms. The filter is exact (full covariance over every driver and
team seen since 2000).

  qualifying measurement: -log(1 + gap to pole in %), gap clipped at 7%
  race measurement:       normal score of the finishing order among finishers
                          (retired cars give no pace information and are skipped)

The 10 settings of each filter were fitted by maximum likelihood of one-step-ahead
predictions on 2003-2011 only (`fit_params`), before every evaluation season. They are
fixed below so the ratings are reproducible without refitting.

Leakage: a race's "pre" rating is read before anything from that weekend enters the
filter. The qualifying "post" rating also includes that weekend's qualifying, which is
known before the race. The race filter never sees a race's result before its rating is read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from .data import F1DB, NOT_STARTED

FIRST_YEAR, FIT_FROM, FIT_TO = 2000, 2003, 2011
RATING_FEATURES = ["kq_pre_c", "kq_post_c", "kr_pre_c"]

# Fitted on 2003-2011 (Checkpoint 2, model-search/agents/ratings/params.json).
PARAMS = {
    "quali": [-6.210126450087669, -2.929221170917637, -2.8092102466414297, -1.711076848499842,
              1.232961108151875, -2.5207556244744302, -0.6199208585337165, -0.9415837040290919,
              -0.4871091814779939, -1.3626075398922837],
    "race": [-3.6512292056000963, -2.6576617555185607, -3.4028851972458956, -1.2844650824581694,
             1.2419235411846439, -1.5767474483393178, -0.255980489624217, -0.11585165142060322,
             -0.674605194318305, -0.5307907312935792],
}
START = {  # starting values for fit_params: log sds, logit, log sds, means, log sd
    "quali": [np.log(0.02), np.log(0.02), np.log(0.05), np.log(0.15), 1.5, np.log(0.15), np.log(0.3), -0.1, -0.1,
              np.log(0.12)],
    "race": [np.log(0.05), np.log(0.05), np.log(0.1), np.log(0.3), 1.5, np.log(0.3), np.log(0.5), -0.2, -0.2,
             np.log(0.7)],
}
V_SHARED = 4.0  # variance of the race-wide offset, integrated out


def unpack(theta) -> dict:
    q_d, q_c, w_d, w_c = np.exp(2 * np.asarray(theta[:4]))  # variances from log sds
    return {"q_d": q_d, "q_c": q_c, "w_d": w_d, "w_c": w_c, "phi_c": 1 / (1 + np.exp(-theta[4])),
                "s0_d": np.exp(theta[5]), "s0_c": np.exp(theta[6]), "m0_d": theta[7], "m0_c": theta[8], "r": np.exp(theta[9])}


def load_events(db: F1DB, last_year: int = 2100) -> list[dict]:
    """One qualifying and one race measurement per Grand Prix, in date order."""
    races = db.read("races")[["id", "year", "round", "date"]].rename(columns={"id": "raceId"})
    races = races[races.year.between(FIRST_YEAR, last_year)].sort_values(["date", "round"])
    rr = db.read("races-race-results")
    rr = rr[rr.year.between(FIRST_YEAR, last_year) & ~rr["positionText"].astype(str).isin(NOT_STARTED)].copy()
    rr["place"] = rr.groupby("raceId")["positionDisplayOrder"].rank(method="first")
    rr["fin"] = rr["positionText"].astype(str).str.isnumeric()
    q = db.read("races-qualifying-results")
    q = q[q.year.between(FIRST_YEAR, last_year)].copy()
    q["best"] = q[["q1Millis", "q2Millis", "q3Millis", "timeMillis"]].min(axis=1)
    q["gap"] = 100 * (q["best"] / q.groupby("raceId")["best"].transform("min") - 1)
    q = q.dropna(subset=["gap"]).drop_duplicates(["raceId", "driverId"])
    q["y"] = -np.log1p(q["gap"].clip(0, 7))

    rr_by, q_by = dict(tuple(rr.groupby("raceId"))), dict(tuple(q.groupby("raceId")))
    empty = (np.array([]), np.array([]), np.array([]))
    events = []
    for rid, year in zip(races.raceId, races.year):
        r = rr_by.get(rid)
        if r is None:
            continue
        f = r[r.fin].sort_values("place")
        n = len(f)
        race_y = norm.ppf(1 - (np.arange(1, n + 1) - 0.5) / n) if n >= 2 else np.zeros(n)
        qq = q_by.get(rid)
        events.append({
            "raceId": rid, "year": year,
            "starters": (r.driverId.to_numpy(), r.constructorId.to_numpy()),
            "race": (f.driverId.to_numpy(), f.constructorId.to_numpy(), race_y),
            "quali": empty if qq is None or len(qq) < 2 else
                     (qq.driverId.to_numpy(), qq.constructorId.to_numpy(), qq["y"].to_numpy()),
        })
    return events


def entity_index(events) -> dict:
    ents: dict = {}
    for e in events:
        for d, c in [e["starters"], e["race"][:2], e["quali"][:2]]:
            for x in d:
                ents.setdefault(("d", x), len(ents))
            for x in c:
                ents.setdefault(("c", x), len(ents))
    return ents


def run_filter(events, kind: str, p: dict, ents: dict, record: bool = False, ll_years=(FIT_FROM, FIT_TO),
               winter_scale: float = 1.0):
    """Filter the events in order. Returns the one-step-ahead log likelihood over ll_years
    and, if record, every starter's pre-event (and post-event) rating. winter_scale
    multiplies the winter widening (1 = as fitted)."""
    n_ent = len(ents)
    is_team = np.array([k[0] == "c" for k in ents])
    x, P = np.zeros(n_ent), np.zeros((n_ent, n_ent))
    born = np.zeros(n_ent, bool)
    drift = np.where(is_team, p["q_c"], p["q_d"])
    winter = np.where(is_team, p["w_c"], p["w_d"]) * winter_scale
    shrink = np.where(is_team, p["phi_c"], 1.0)
    year, ll, rows = None, 0.0, []

    def birth(ii):
        for i in ii:
            if not born[i]:
                born[i] = True
                x[i] = p["m0_c"] if is_team[i] else p["m0_d"]
                P[i, :], P[:, i] = 0.0, 0.0
                P[i, i] = p["s0_c"] ** 2 if is_team[i] else p["s0_d"] ** 2

    def snapshot(d_idx, c_idx):
        mu = x[d_idx] + x[c_idx]
        var = P[d_idx, d_idx] + P[c_idx, c_idx] + 2 * P[d_idx, c_idx]
        return mu, np.sqrt(np.maximum(var, 1e-12))

    for e in events:
        if e["year"] != year:  # winter: team means shrink, everyone becomes less certain
            if year is not None:
                x[:] = shrink * x
                P[:] = P * np.outer(shrink, shrink)
                P[np.diag_indices(n_ent)] += np.where(born, winter, 0.0)
            year = e["year"]
        P[np.diag_indices(n_ent)] += np.where(born, drift, 0.0)
        sd_, sc_ = e["starters"]
        s_d = np.array([ents[("d", v)] for v in sd_])
        s_c = np.array([ents[("c", v)] for v in sc_])
        birth(s_d), birth(s_c)
        if record:
            pre = snapshot(s_d, s_c)
        md, mc, y = e[kind]
        if len(y) >= 2:
            d = np.array([ents[("d", v)] for v in md])
            c = np.array([ents[("c", v)] for v in mc])
            birth(d), birth(c)
            PH = P[:, d] + P[:, c]
            S = PH[d, :] + PH[c, :] + V_SHARED + p["r"] ** 2 * np.eye(len(y))
            v = y - (x[d] + x[c])
            L = np.linalg.cholesky(S)
            a = np.linalg.solve(L, v)
            if ll_years[0] <= e["year"] <= ll_years[1]:
                ll += -0.5 * (a @ a) - np.log(np.diag(L)).sum() - 0.5 * len(y) * np.log(2 * np.pi)
            K = np.linalg.solve(S, PH.T).T
            x += K @ v
            P -= K @ PH.T
            P[:] = 0.5 * (P + P.T)
        if record:
            post = snapshot(s_d, s_c)
            rows.append(pd.DataFrame({"raceId": e["raceId"], "driverId": sd_, "pre": pre[0], "post": post[0]}))
    return ll, (pd.concat(rows, ignore_index=True) if record else None)


def fit_params(db: F1DB, kind: str) -> list[float]:
    """Refit one filter's settings on 2003-2011 (about 10 minutes; the result is PARAMS)."""
    events = load_events(db, last_year=FIT_TO)
    ents = entity_index(events)

    def nll(theta):
        try:
            return -run_filter(events, kind, unpack(theta), ents)[0]
        except np.linalg.LinAlgError:
            return 1e12

    res = minimize(nll, START[kind], method="Nelder-Mead",
                   options={"maxiter": 1500, "maxfev": 1500, "xatol": 1e-3, "fatol": 1e-2, "adaptive": True})
    res = minimize(nll, res.x, method="Powell", options={"maxiter": 3, "xtol": 1e-3, "ftol": 1e-4})
    return list(map(float, res.x))


def rating_features(db: F1DB, winter_scale: float = 1.0) -> pd.DataFrame:
    """The three rating inputs for every starter of every race since 2000, centred within
    each race: kq_pre_c (qualifying rating before the weekend), kq_post_c (after this
    weekend's qualifying) and kr_pre_c (race rating from earlier races)."""
    events = load_events(db)
    ents = entity_index(events)
    _, q = run_filter(events, "quali", unpack(PARAMS["quali"]), ents, record=True, winter_scale=winter_scale)
    _, r = run_filter(events, "race", unpack(PARAMS["race"]), ents, record=True, winter_scale=winter_scale)
    out = q.rename(columns={"pre": "kq_pre", "post": "kq_post"}).merge(
        r.drop(columns="post").rename(columns={"pre": "kr_pre"}), on=["raceId", "driverId"], how="outer")
    g = out.groupby("raceId")
    for col in ("kq_pre", "kq_post", "kr_pre"):
        out[col + "_c"] = out[col] - g[col].transform("mean")
    return out[["raceId", "driverId"] + RATING_FEATURES]


def add_ratings(t: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    x = t.merge(ratings, on=["raceId", "driverId"], how="left", validate="one_to_one")
    x.index = t.index
    if x[RATING_FEATURES].isna().any().any():
        raise ValueError("table rows without ratings")
    return x
