"""From car strengths to a driver x place probability table.

Every model gives each car a strength z (higher = faster) and a retirement probability q.
A layer turns them into a table P, where P[i, k] is the probability that driver i finishes
in place k+1. Every row and every column of P adds up to 1. Retired cars take the places
behind every finisher, in random order.

Two layers:

* Monte Carlo (`simulate_tables`, `ChaosRace`): simulated races, performance
  -z + noise (lower = better). Model A uses normal noise of one size; Model C's linear
  pipeline uses Gumbel noise whose size varies from race to race (a "chaos factor").
* Exact (`exact_table`): for independent noise, the table is computed exactly as a 1-D
  integral over a driver's own performance of the Poisson-binomial count of cars ahead.
  Model C's tree pipeline uses this with reverse Plackett-Luce noise.

Noise families, all with mean 0 and sd 1 (Prentice's generalised log-gamma):
  lam = 0   normal (Thurstone; Model A)
  lam = -1  Gumbel (max): Plackett-Luce
  lam = +1  minus Gumbel: reverse Plackett-Luce, where a car can lose many places but
            rarely gains many, compared with its strength
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

PI6 = np.pi / np.sqrt(6)  # sd of a standard Gumbel


# --------------------------------------------------------------------------- noise families
class Noise:
    def __init__(self, lam: float):
        self.lam = float(lam)
        if abs(self.lam) < 1e-3:
            self.kind = "normal"
        else:
            self.kind = "lg"
            self.r = 1.0 / self.lam ** 2
            self.psi = special.digamma(self.r)
            self.c = np.sqrt(special.polygamma(1, self.r))
            self.lgr = special.gammaln(self.r)

    def _u(self, e):
        return self.psi + self.c * e if self.lam > 0 else self.psi - self.c * e

    def logpdf(self, e):
        if self.kind == "normal":
            return stats.norm.logpdf(e)
        u = self._u(e)
        return np.log(self.c) + self.r * u - np.exp(np.minimum(u, 700)) - self.lgr

    def sf(self, e):
        if self.kind == "normal":
            return stats.norm.sf(e)
        x = np.exp(np.minimum(self._u(e), 700))
        return special.gammaincc(self.r, x) if self.lam > 0 else special.gammainc(self.r, x)

    def cdf(self, e):
        if self.kind == "normal":
            return stats.norm.cdf(e)
        x = np.exp(np.minimum(self._u(e), 700))
        return special.gammainc(self.r, x) if self.lam > 0 else special.gammaincc(self.r, x)


def _grid(zmin, zmax, s, h_frac=1 / 20, half_width=12.0):
    h = s * h_frac
    return np.arange(zmin - half_width * s, zmax + half_width * s + h, h), h


# --------------------------------------------------------------------------- exact tables
def _poisson_binomial_loo(p: np.ndarray) -> np.ndarray:
    """p: (n, ...) success probabilities. PB[i, c, ...] = P(exactly c successes among j != i)."""
    n = p.shape[0]
    PB = np.zeros((n, n) + p.shape[1:])
    PB[:, 0] = 1.0
    eye = np.eye(n, dtype=bool)
    for j in range(n):
        pj = p[j][None, None]
        new = PB * (1 - pj)
        new[:, 1:] += PB[:, :-1] * pj
        keep = eye[:, j].reshape((n,) + (1,) * (PB.ndim - 1))
        PB = np.where(keep, PB, new)
    return PB


def exact_table(z, q, s: float, lam: float = 0.0, h_frac=1 / 20, half_width=12.0) -> np.ndarray:
    """Table of perf = z + s * eps (higher = better), independent retirements with
    probability q, retired cars behind the finishers in random order. No Monte Carlo."""
    z, q = np.asarray(z, float), np.asarray(q, float)
    n = len(z)
    fam = Noise(lam)
    t, h = _grid(z.min(), z.max(), s, h_frac, half_width)
    e = (t[None, :] - z[:, None]) / s
    f = np.exp(fam.logpdf(e)) / s
    ahead = (1 - q)[:, None] * fam.sf(e)  # car j finished and is ahead of performance t
    PB = _poisson_binomial_loo(ahead)
    p_fin = (1 - q)[:, None] * np.einsum("icg,ig->ic", PB, f) * h
    R = _poisson_binomial_loo((1 - q)[:, None])[:, :, 0]  # number of finishers among the others
    p_ret = np.zeros((n, n))
    for k in range(n):
        p_ret[:, k:] += (q * R[:, k] / (n - k))[:, None]
    P = p_fin + p_ret
    return P / P.sum(1, keepdims=True)


def exact_tables(te: pd.DataFrame, z, q, s: float, lam: float = 0.0) -> list[np.ndarray]:
    z, q = pd.Series(np.asarray(z), index=te.index), pd.Series(np.asarray(q), index=te.index)
    return [exact_table(z.loc[r.index].to_numpy(), q.loc[r.index].to_numpy(), s, lam)
            for _, r in te.groupby("raceId", sort=False)]


# --------------------------------------------------------------------------- order likelihood
def _pad(races_z: list) -> tuple[np.ndarray, np.ndarray]:
    m = np.array([len(a) for a in races_z])
    Z = np.full((len(races_z), m.max()), np.nan)
    for r, a in enumerate(races_z):
        Z[r, : len(a)] = a
    return Z, m


def _order_loglik(padded, s, lam, h_frac, half_width):
    Z, m = padded
    n_races = len(m)
    fam = Noise(lam)
    t, h = _grid(np.nanmin(Z), np.nanmax(Z), s, h_frac, half_width)
    rows = np.arange(n_races)
    Hc = fam.cdf((t[None, :] - Z[rows, m - 1][:, None]) / s)
    ll = np.zeros(n_races)
    for j in range(1, m.max()):
        idx = m - 1 - j
        act = idx >= 0
        zz = Z[rows, np.clip(idx, 0, None)]
        f = np.exp(fam.logpdf((t[None, :] - zz[:, None]) / s)) / s
        y = f * Hc
        Hn = np.concatenate([np.zeros((n_races, 1)), np.cumsum((y[:, 1:] + y[:, :-1]) * (h / 2), axis=1)], axis=1)
        c = np.maximum(Hn[:, -1], 1e-300)
        ll[act] += np.log(c[act])
        Hc = np.where(act[:, None], Hn / c[:, None], Hc)
    return ll


def order_loglik(padded, s: float, lam: float, h_frac=1 / 80, half_width=12.0) -> float:
    """log P(perf_1 > ... > perf_m) summed over races, for the finishers' strengths in
    finishing order. Two grids combined by Richardson extrapolation."""
    a = _order_loglik(padded, s, lam, h_frac, half_width)
    b = _order_loglik(padded, s, lam, h_frac / 2, half_width)
    return float(((4 * b - a) / 3).sum())


def finisher_orders(df: pd.DataFrame, col: str = "z") -> list[np.ndarray]:
    """Per race, the strengths of the finishers in finishing order (winner first)."""
    f = df[df.dnf == 0].sort_values(["raceId", "place"])
    return [g[col].to_numpy() for _, g in f.groupby("raceId", sort=False)]


def fit_scale(races_z: list, lam: float, bounds=(0.15, 3.0)) -> float:
    """Maximum-likelihood noise sd for a fixed family, on full finishing orders."""
    padded = _pad(races_z)
    r = optimize.minimize_scalar(lambda ls: -order_loglik(padded, np.exp(ls), lam),
                                 bounds=np.log(bounds), method="bounded", options={"xatol": 1e-3})
    return float(np.exp(r.x))


# --------------------------------------------------------------------------- Monte Carlo
def simulate_tables(te: pd.DataFrame, z, q, sigma: float, M: int = 5000, seed: int = 0) -> list[np.ndarray]:
    """Model A's simulator: perf = -z + sigma * N(0, 1) (lower = better); each car retires
    with probability q and goes behind every finisher in random order; M races."""
    rng = np.random.default_rng(seed)
    z, q = pd.Series(np.asarray(z), index=te.index), pd.Series(np.asarray(q), index=te.index)
    out = []
    for _, r in te.groupby("raceId", sort=False):
        n = len(r)
        D = rng.random((M, n)) < q.loc[r.index].to_numpy()[None, :]
        perf = -z.loc[r.index].to_numpy()[None, :] + sigma * rng.standard_normal((M, n))
        perf[D] = 1e6 + rng.random(D.sum())
        out.append(_count(perf))
    return out


def _count(perf: np.ndarray) -> np.ndarray:
    M, n = perf.shape
    pos = np.argsort(np.argsort(perf, axis=1), axis=1)
    return np.bincount((pos + np.arange(n)[None, :] * n).ravel(), minlength=n * n).reshape(n, n) / M


SIGMA_GRID = np.geomspace(0.1, 4.0, 17)


def tune_sigma(va: pd.DataFrame, z, q, M: int = 1500, seed: int = 1) -> float:
    """Model A's noise size: the grid value with the lowest full-table log loss on va."""
    from .metrics import mean_logloss

    places = [r["place"].to_numpy() for _, r in va.groupby("raceId", sort=False)]
    scores = {s: mean_logloss(simulate_tables(va, z, q, s, M, seed), places) for s in SIGMA_GRID}
    return min(scores, key=scores.get)


class ChaosRace:
    """One race for Model C's linear pipeline: perf = -z + exp(c E) * s * e, where e is
    standardised Gumbel noise (right-skewed in lower-is-better terms: a long tail of
    losses) and E ~ N(0, 1) is one race-level draw per simulated race. Random draws are
    fixed at draw() so that every candidate (s, c) sees the same races (common random
    numbers)."""

    def __init__(self, z, q, team, place=None):
        self.z, self.q, self.place = np.asarray(z, float), np.asarray(q, float), place
        self.team = pd.factorize(np.asarray(team))[0]
        self.n = len(self.z)

    def draw(self, rng, aux, M: int):
        n = self.n
        self.D = rng.random((M, n)) < self.q[None, :]
        U = rng.standard_normal((M, n))
        self.R = rng.random(int(self.D.sum()))
        self.E = aux.standard_normal((M, 1))
        aux.standard_normal((M, self.team.max() + 1))  # team-shared draws, unused; keeps the stream aligned
        u = np.clip(special.ndtr(U), 1e-15, 1 - 1e-15)
        self.U = (-np.log(-np.log(u)) - np.euler_gamma) / PI6
        return self

    def clear(self):
        self.D = self.U = self.R = self.E = None

    def table(self, s: float, c: float) -> np.ndarray:
        x = -self.z[None, :] + (np.exp(c * self.E) if c > 0 else 1.0) * s * self.U
        x[self.D] = 1e6 + self.R
        return _count(x)


S_GRID = np.geomspace(0.25, 1.4, 31)
LOCAL = np.geomspace(0.8, 1.25, 9)
C_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8]


def tune_chaos(races: list[ChaosRace], M: int = 2000, seed: int = 1, s0: float = 0.6) -> tuple[float, float]:
    """(s, c) minimising the races' full-table log loss: s on a fine grid with c = 0, then
    each c on its grid with s re-tuned locally."""
    rng, aux = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    for r in races:
        r.draw(rng, aux, M)

    def loss(s, c):
        tot, cnt = 0.0, 0
        for r in races:
            P = np.clip(r.table(s, c), 1e-4, 1)
            P /= P.sum(1, keepdims=True)
            tot -= np.log(P[np.arange(r.n), r.place - 1]).sum()
            cnt += r.n
        return tot / cnt

    s, c = min(S_GRID, key=lambda v: loss(v, 0.0)), 0.0
    best = loss(s, c)
    for cv in C_GRID:
        for sv in s * LOCAL:  # around the best s so far (the iterable is built once per cv)
            ll = loss(float(sv), cv)
            if ll < best:
                best, s, c = ll, float(sv), cv
    for r in races:
        r.clear()
    return float(s), float(c)
