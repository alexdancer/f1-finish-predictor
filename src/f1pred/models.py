"""Model A (fallback), Model C (main model), Model B (reference) and the two baselines.

Every model has the same interface:

    model.predict(history, races) -> Prediction

`history` holds every completed race the model may learn from (outcomes included).
`races` holds the rows of the races to predict, with the outcome columns removed. The
season being predicted is y = the earliest year in `races`. Tuning uses whole seasons of
`history` before y, each scored by a fit on the seasons before it, so no tuning season is
ever seen by the fit that scores it. The final fit uses all of `history`, which in the
season-level backtest is every season before y and in live use also includes the races of
season y already run.

Each model gives every car a strength and a retirement probability; a layer from
`layers.py` turns those into the race's driver x place table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import pandas as pd
from scipy import optimize, special
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import layers as L
from .data import BASE_FEATURES, FEATURES, FORM, OVERTAKING
from .ratings import RATING_FEATURES

RATINGS_ADDED = FEATURES + RATING_FEATURES                               # Model C, tree pipeline (19)
RATINGS_REPLACED = [f for f in FEATURES if f not in FORM] + RATING_FEATURES  # Model C, linear pipeline (14)

LGBM_DEFAULTS = {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 40, "subsample": 0.8,
                     "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0}


@dataclass
class Prediction:
    tables: list            # one n x n array per race, in races.groupby("raceId", sort=False) order
    p_dnf: np.ndarray       # each car's retirement probability, in the row order of `races`
    info: dict = field(default_factory=dict)
    order: np.ndarray | None = None  # predicted place per row; default: by expected place


def identifiable(feats: list[str]) -> list[str]:
    """grid_penalty is exactly grid - quali_pos, so linear models leave it out."""
    return [f for f in feats if f != "grid_penalty"] if {"grid", "quali_pos"} <= set(feats) else list(feats)


def finishers_only(tr: pd.DataFrame) -> pd.DataFrame:
    """Rows of cars that finished, re-ranked 1..n within each race."""
    f = tr[tr["dnf"] == 0].copy()
    f["place"] = f.groupby("raceId")["place"].rank(method="first").astype(int)
    f["starters"] = f.groupby("raceId")["raceId"].transform("size")
    return f


def _sorted_by_race(tr: pd.DataFrame) -> pd.DataFrame:
    return tr.sort_values(["raceId", "place"])


# --------------------------------------------------------------------------- strength models
class LGBMRanker:
    """Model A's scorer: LightGBM LambdaRank with a linear label gain."""

    def __init__(self, seed: int = 0, **params):
        self.seed, self.params = seed, {**LGBM_DEFAULTS, **params}

    def fit(self, fin, feats):
        import lightgbm as lgb

        self.feats = list(feats)
        fin = _sorted_by_race(fin)
        rel = (fin["starters"] - fin["place"]).to_numpy()
        groups = fin.groupby("raceId", sort=False).size().to_numpy()
        self.m = lgb.LGBMRanker(objective="lambdarank", label_gain=list(range(41)), lambdarank_truncation_level=30,
                                random_state=self.seed, verbose=-1, n_jobs=1, **self.params)
        self.m.fit(fin[self.feats], rel, group=groups)
        return self

    def score(self, d):
        return self.m.predict(d[self.feats])

    def contributions(self, d) -> pd.DataFrame:
        """SHAP values of the score, from LightGBM's own TreeSHAP: one column per input plus
        "base", the average score. Each row adds up to score(d)."""
        c = self.m.predict(d[self.feats], pred_contrib=True)
        return pd.DataFrame(c, columns=[*self.feats, "base"], index=d.index)


class XGBPairwise:
    """Model C's tree scorer: 10 XGBoost rankers with a pairwise logistic loss (every pair of
    finishers counts the same), differing only in their seed; the score is their mean. Tree
    size matched to Model A."""

    K = 10

    def fit(self, fin, feats):
        import xgboost as xgb

        self.feats = list(feats)
        fin = _sorted_by_race(fin)
        rel = (fin["starters"] - fin["place"]).to_numpy()
        qid = fin["raceId"].to_numpy()
        self.ms = []
        for k in range(self.K):
            m = xgb.XGBRanker(objective="rank:pairwise", n_estimators=250, learning_rate=0.03, max_leaves=7,
                              grow_policy="lossguide", max_depth=0, tree_method="hist", subsample=0.8,
                              colsample_bytree=0.8, reg_lambda=1.0, lambdarank_pair_method="topk",
                              lambdarank_num_pair_per_sample=30, ndcg_exp_gain=False, random_state=k, n_jobs=2,
                              verbosity=0)
            m.fit(fin[self.feats], rel, qid=qid)
            self.ms.append(m)
        return self

    def score(self, d):
        return np.mean([m.predict(d[self.feats]) for m in self.ms], axis=0)


class OrderedLogit:
    """Model B's scorer: ordered logit, places above 20 pooled into 20."""

    def fit(self, fin, feats):
        from statsmodels.miscmodels.ordinal_model import OrderedModel

        self.feats = identifiable(feats)
        self.sc = StandardScaler().fit(fin[self.feats])
        X = pd.DataFrame(self.sc.transform(fin[self.feats]), columns=self.feats)
        y = pd.Categorical(fin["place"].clip(upper=20).to_numpy(), ordered=True)
        self.res = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False, maxiter=400)
        self.beta = np.asarray(self.res.params[: X.shape[1]])
        return self

    def score(self, d):
        return -(self.sc.transform(d[self.feats]) @ self.beta)


class RetirementModel:
    """Each car's chance of retiring: logistic regression on standardised inputs."""

    def fit(self, tr, feats):
        self.feats = list(feats)
        self.sc = StandardScaler().fit(tr[self.feats])
        self.clf = LogisticRegression(C=1.0, max_iter=2000).fit(self.sc.transform(tr[self.feats]), tr["dnf"])
        return self

    def predict(self, d):
        return self.clf.predict_proba(self.sc.transform(d[self.feats]))[:, 1]


class TwoStage:
    """A scorer trained on finishers plus the retirement model; strength() is the score
    standardised over the training finishers."""

    def __init__(self, scorer):
        self.scorer = scorer

    def fit(self, tr, feats):
        self.retire = RetirementModel().fit(tr, feats)
        fin = finishers_only(tr)
        self.scorer.fit(fin, feats)
        s = self.scorer.score(fin)
        self.mu, self.sd = float(np.mean(s)), float(np.std(s))
        return self

    def strength(self, d):
        return (self.scorer.score(d) - self.mu) / self.sd

    def retire_prob(self, d):
        return self.retire.predict(d)


class LinearReversePL:
    """Model C's linear scorer: strengths linear in the inputs, fitted by the reverse
    Plackett-Luce likelihood of the finishers' order (the last finisher is picked first),
    ridge penalty 1; plus the retirement model."""

    l2 = 1.0

    def fit(self, tr, feats):
        self.cols = identifiable(feats)
        fin = tr[tr.dnf == 0]
        self.sc = StandardScaler().fit(fin[self.cols])
        trs = tr.copy()
        trs[self.cols] = self.sc.transform(tr[self.cols])
        X, mask, m = _padded_reverse(trs, self.cols)
        self.beta = _pl_fit(X, mask, m, np.full(len(self.cols), self.l2))
        u = self.u(fin)
        self.mu, self.sd = float(np.mean(u)), float(np.std(u))
        self.retire = RetirementModel().fit(tr, feats)
        return self

    def u(self, d):
        return self.sc.transform(d[self.cols]) @ self.beta

    def strength(self, d):
        return (self.u(d) - self.mu) / self.sd

    def retire_prob(self, d):
        return self.retire.predict(d)


def _padded_reverse(df, cols):
    """Finishers' inputs per race from last place to first, negated: the Plackett-Luce
    likelihood of this order is the reverse Plackett-Luce likelihood of the result."""
    f = df[df.dnf == 0].sort_values(["raceId", "place"], ascending=[True, False])
    groups = [-g[cols].to_numpy(float) for _, g in f.groupby("raceId", sort=False)]
    m = np.array([len(g) for g in groups])
    X = np.zeros((len(groups), m.max(), len(cols)))
    mask = np.zeros((len(groups), m.max()), bool)
    for r, g in enumerate(groups):
        X[r, : len(g)], mask[r, : len(g)] = g, True
    return X, mask, m


def _pl_fit(X, mask, m, l2):
    """Rank-ordered logit by maximum likelihood on full orders, with analytic gradient."""
    _, mm, p = X.shape

    def nll(b):
        u = np.where(mask, X @ b, -np.inf)
        ll, g = 0.0, np.zeros(p)
        for k in range(mm - 1):
            act = m - 1 > k
            if not act.any():
                break
            uk = u[act, k:]
            lse = special.logsumexp(uk, axis=1)
            w = np.exp(uk - lse[:, None])
            ll += (uk[:, 0] - lse).sum()
            g += X[act, k].sum(0) - np.einsum("rj,rjp->p", w, X[act, k:])
        return -ll + 0.5 * np.sum(l2 * b ** 2), -g + l2 * b

    return optimize.minimize(nll, np.zeros(p), jac=True, method="L-BFGS-B").x


# --------------------------------------------------------------------------- fit cache
_FITS: dict = {}


def _fingerprint(d: pd.DataFrame, feats) -> int:
    cols = ["raceId", "driverId", "place", "dnf"] + list(feats)
    return int(pd.util.hash_pandas_object(d[cols], index=False).sum())


def fitted(kind: str, train: pd.DataFrame, feats, **params):
    """Fit (or reuse) a strength model. Keyed on the training rows' content, so a fit on
    the seasons before k is shared by every test season that needs it."""
    key = (kind, tuple(sorted(params.items())), tuple(feats), len(train), _fingerprint(train, feats))
    if key not in _FITS:
        if kind == "lgbm":
            model = TwoStage(LGBMRanker(**params))
        elif kind == "xgbpair":
            model = TwoStage(XGBPairwise())
        elif kind == "ologit":
            model = TwoStage(OrderedLogit())
        elif kind == "lrpl":
            model = LinearReversePL()
        else:
            raise KeyError(kind)
        _FITS[key] = model.fit(train, list(feats))
    return _FITS[key]


def clear_cache():
    _FITS.clear()


def _zq(m, d):
    return np.asarray(m.strength(d), float), np.asarray(m.retire_prob(d), float)


def _season(races: pd.DataFrame) -> int:
    return int(races.year.min())


# --------------------------------------------------------------------------- the models
class SimulatorModel:
    """Model A's recipe for any scorer: normal noise whose size is tuned on season y-1 (with
    a fit on the seasons before it), then 5,000 simulated races."""

    def __init__(self, kind="lgbm", feats=FEATURES, name="Model A", M=5000, sim_seed=0, **params):
        self.kind, self.feats, self.name, self.M, self.sim_seed, self.params = kind, list(feats), name, M, sim_seed, params

    def tune(self, history, y):
        tr0, va = history[history.year < y - 1], history[history.year == y - 1]
        return L.tune_sigma(va, *_zq(fitted(self.kind, tr0, self.feats, **self.params), va))

    def predict(self, history, races) -> Prediction:
        sigma = self.tune(history, _season(races))
        z, q = _zq(fitted(self.kind, history, self.feats, **self.params), races)
        return Prediction(L.simulate_tables(races, z, q, sigma, self.M, self.sim_seed), q, {"sigma": float(sigma)})


def model_a(feats=FEATURES, **params) -> SimulatorModel:
    return SimulatorModel("lgbm", feats, "Model A", **params)


def model_b(feats=FEATURES) -> SimulatorModel:
    return SimulatorModel("ologit", feats, "Model B")


class TunedModelA(SimulatorModel):
    """Model A with LightGBM's settings chosen jointly with the noise size on season y-1
    (fit on the seasons before it), from Model A's settings plus `n_draws` random draws."""

    SPACE: ClassVar[dict] = {"num_leaves": [7, 15, 31], "n_estimators": [150, 250, 500], "learning_rate": [0.02, 0.03, 0.05],
                 "min_child_samples": [20, 40, 80], "colsample_bytree": [0.6, 0.8, 1.0], "reg_lambda": [0.0, 1.0, 5.0]}

    def __init__(self, feats=FEATURES, n_draws=24, seed=0, name="Model A, tuned"):
        super().__init__("lgbm", feats, name)
        rng = np.random.default_rng(seed)
        self.configs = [{}] + [{k: v[rng.integers(len(v))] for k, v in self.SPACE.items()} for _ in range(n_draws)]
        self.configs = [{k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()} for c in self.configs]

    def predict(self, history, races) -> Prediction:
        from .metrics import mean_logloss

        y = _season(races)
        tr0, va = history[history.year < y - 1], history[history.year == y - 1]
        places = [r["place"].to_numpy() for _, r in va.groupby("raceId", sort=False)]
        best = None
        for i, cfg in enumerate(self.configs):
            z, q = _zq(fitted("lgbm", tr0, self.feats, **cfg), va)
            sigma = L.tune_sigma(va, z, q)
            ll = mean_logloss(L.simulate_tables(va, z, q, sigma, 1500, 1), places)
            if best is None or ll < best[0]:
                best = (ll, i, cfg, sigma)
        _, i, cfg, sigma = best
        z, q = _zq(fitted("lgbm", history, self.feats, **cfg), races)
        return Prediction(L.simulate_tables(races, z, q, sigma, self.M, self.sim_seed), q,
                          {"sigma": float(sigma), "config": i, **{f"cfg_{k}": v for k, v in cfg.items()}})


class TreePipeline:
    """Model C, pipeline 1: XGBoost pairwise strengths on the 16 inputs plus 3 ratings;
    reverse Plackett-Luce noise whose sd is fitted by the full-order likelihood of the
    finishers of seasons y-3..y-1 (each scored by a fit on the seasons before it); exact
    tables."""

    name = "Model C tree pipeline"

    def __init__(self, feats=RATINGS_ADDED, K=3):
        self.feats, self.K = list(feats), K

    def predict(self, history, races) -> Prediction:
        y = _season(races)
        parts = []
        for k in range(y - self.K, y):
            season = history[history.year == k]
            z, q = _zq(fitted("xgbpair", history[history.year < k], self.feats), season)
            parts.append(season.assign(z=z, q=q))
        s = L.fit_scale(L.finisher_orders(pd.concat(parts)), lam=1.0)
        z, q = _zq(fitted("xgbpair", history, self.feats), races)
        return Prediction(L.exact_tables(races, z, q, s, lam=1.0), q, {"tree_s": s})


class LinearPipeline:
    """Model C, pipeline 2: linear reverse Plackett-Luce strengths on 14 inputs (rolling
    form replaced by the ratings); Gumbel noise with a race chaos factor, (s, c) tuned on
    seasons y-1..y-3; 5,000 simulated races."""

    name = "Model C linear pipeline"

    def __init__(self, feats=RATINGS_REPLACED, K=3, M=5000, M_tune=2000, sim_seed=0):
        self.feats, self.K, self.M, self.M_tune, self.sim_seed = list(feats), K, M, M_tune, sim_seed

    def _races(self, d, z, q, with_place):
        z, q = pd.Series(z, index=d.index), pd.Series(q, index=d.index)
        return [L.ChaosRace(z.loc[r.index], q.loc[r.index], r["constructorId"],
                            r["place"].to_numpy() if with_place else None)
                for _, r in d.groupby("raceId", sort=False)]

    def predict(self, history, races) -> Prediction:
        y = _season(races)
        tune = []
        for k in range(y - 1, y - 1 - self.K, -1):
            season = history[history.year == k]
            tune += self._races(season, *_zq(fitted("lrpl", history[history.year < k], self.feats), season), True)
        s, c = L.tune_chaos(tune, M=self.M_tune, seed=1)
        z, q = _zq(fitted("lrpl", history, self.feats), races)
        rng, aux = np.random.default_rng(self.sim_seed), np.random.default_rng(self.sim_seed + 1000)
        tables = []
        for r in self._races(races, z, q, False):
            r.draw(rng, aux, self.M)
            tables.append(r.table(s, c))
            r.clear()
        return Prediction(tables, q, {"chaos_s": s, "chaos_c": c})


class Blend:
    """Equal-weight average of several models' tables and retirement probabilities."""

    def __init__(self, members, name):
        self.members, self.name = members, name

    def predict(self, history, races) -> Prediction:
        preds = [m.predict(history, races) for m in self.members]
        tables = [sum(ts) / len(ts) for ts in zip(*(p.tables for p in preds))]
        info = {k: v for p in preds for k, v in p.info.items()}
        return Prediction(tables, np.mean([p.p_dnf for p in preds], axis=0), info)


def model_c(drop: tuple = ()) -> Blend:
    """Model C. drop removes inputs from both pipelines (for ablations)."""
    tree = TreePipeline([f for f in RATINGS_ADDED if f not in drop])
    lin = LinearPipeline([f for f in RATINGS_REPLACED if f not in drop])
    return Blend([tree, lin], "Model C")


class FromYear:
    """Any model trained (and tuned) only on history from first_year on. Checkpoint 2 ran the
    before-the-weekend comparison (B5) with models trained from 2018."""

    def __init__(self, model, first_year: int, name: str):
        self.model, self.first_year, self.name = model, first_year, name

    def predict(self, history, races) -> Prediction:
        return self.model.predict(history[history.year >= self.first_year], races)


class FrequencyBaseline:
    """Checkpoint 1's baseline: predicted place = a slot column (the grid, or qualifying
    order); probability table = how often each slot finished in each place in the training
    seasons from 2018, balanced so every row and column adds up to 1."""

    def __init__(self, col="grid", name="Grid order", first_year=2018):
        self.col, self.name, self.first_year = col, name, first_year

    def predict(self, history, races) -> Prediction:
        tr = history[history.year >= self.first_year]
        gmax = 20
        C = np.full((gmax, gmax), 0.5)
        for g, p in zip(tr[self.col].clip(1, gmax).astype(int), tr["place"].clip(1, gmax).astype(int)):
            C[g - 1, p - 1] += 1
        C = C / C.sum(1, keepdims=True)
        tables = []
        for _, r in races.groupby("raceId", sort=False):
            n = len(r)
            rows = C[r[self.col].clip(1, gmax).astype(int) - 1][:, :gmax]
            if n > gmax:
                rows = np.hstack([rows, np.full((n, n - gmax), rows[:, -1:].mean())])
            tables.append(_sinkhorn(rows[:, :n]))
        return Prediction(tables, np.full(len(races), np.nan), {}, order=races[self.col].to_numpy(float))


def _sinkhorn(P, it=200):
    P = P + 1e-9
    for _ in range(it):
        P = P / P.sum(1, keepdims=True)
        P = P / P.sum(0, keepdims=True)
    return P


__all__ = [
    "BASE_FEATURES",
    "FEATURES",
    "OVERTAKING",
    "RATINGS_ADDED",
    "RATINGS_REPLACED",
    "Blend",
    "FrequencyBaseline",
    "LinearPipeline",
    "Prediction",
    "TreePipeline",
    "TunedModelA",
    "model_a",
    "model_b",
    "model_c",
]
