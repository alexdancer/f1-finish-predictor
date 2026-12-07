"""Rolling backtests.

Season level (the Step 3 protocol): each season y is predicted by a model that has seen
only seasons before y. Live (deployment): each race is predicted by a model that has seen
every race before it, including earlier races of the same season.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import hide_outcomes
from .metrics import score_rows


def shuffle_within_races(te: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Rows of each race in a random (fixed) order, races kept in date order, so no model
    can see the finishing order in the row order."""
    rng = np.random.default_rng(seed)
    parts = [g.iloc[rng.permutation(len(g))] for _, g in te.groupby("raceId", sort=False)]
    return pd.concat(parts)


def backtest(model, table: pd.DataFrame, years, shuffle: bool = True, quiet: bool = False) -> pd.DataFrame:
    """Season-level backtest: one row per driver and race, with the model's scores."""
    out = []
    for y in years:
        start = time.perf_counter()
        te = table[table.year == y]
        if shuffle:
            te = shuffle_within_races(te, seed=y)
        pred = model.predict(table[table.year < y], hide_outcomes(te))
        rows = score_rows(te, pred.tables, pred.p_dnf, pred.order)
        secs = time.perf_counter() - start
        out.append(rows.assign(model=model.name, seconds=secs / te.raceId.nunique(),
                               **{k: v for k, v in pred.info.items() if np.isscalar(v)}))
        if not quiet:
            print(f"  {model.name} {y}: {secs:.1f} s", flush=True)
    return pd.concat(out)


def backtest_live(model, table: pd.DataFrame, year: int, rounds=None, quiet: bool = False) -> pd.DataFrame:
    """Live backtest for one season: before each race, refit on every earlier race."""
    out = []
    season = table[table.year == year]
    for rnd in sorted(season["round"].unique()) if rounds is None else rounds:
        start = time.perf_counter()
        te = shuffle_within_races(season[season["round"] == rnd], seed=year * 100 + rnd)
        date = te["date"].iloc[0]
        history = table[(table["date"] < date)]
        pred = model.predict(history, hide_outcomes(te))
        secs = time.perf_counter() - start
        out.append(score_rows(te, pred.tables, pred.p_dnf, pred.order).assign(
            model=model.name, seconds=secs, **{k: v for k, v in pred.info.items() if np.isscalar(v)}))
        if not quiet:
            print(f"  {model.name} {year} round {rnd}: {secs:.1f} s", flush=True)
    return pd.concat(out)


def cached(path: Path, fn):
    """Run fn once and keep its result in path (pickle)."""
    path = Path(path)
    if path.exists():
        return pickle.loads(path.read_bytes())
    res = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(res))
    return res
