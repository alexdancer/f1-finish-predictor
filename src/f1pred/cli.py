"""Command line.

    f1pred predict --year 2026 --round 22            # Model C, trained on every earlier race
    f1pred predict --year 2026 --round 22 --model A  # the fallback
    f1pred predict ... --csv out.csv                 # also save the full place table

This replays a race that has already been run: the race must be in the F1DB release,
because the input table takes each race's entrants and grid from F1DB's race results,
which F1DB publishes after the weekend. The result itself is never used: the model is
trained on earlier races only, the race's outcome columns are removed, and its rows are
put in grid order before predicting. The real result is printed next to the prediction.
A live, before-the-race version would build the race's rows from the published grid and
qualifying instead (see "Deployment" in the write-up).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from . import data as D
from . import models as Mo
from . import ratings as R


def predict_race(year: int, rnd: int, model: str = "C", tag: str = D.DEFAULT_TAG):
    db = D.F1DB(D.f1db_dir(tag))
    t = R.add_ratings(D.build_table(db, 2006), R.rating_features(db))
    race = t[(t.year == year) & (t["round"] == rnd)]
    if race.empty:
        raise SystemExit(f"{year} round {rnd} has no results in F1DB {tag}; this command replays past races only")
    race = race.sort_values(["grid", "driverId"], kind="stable")  # never in finishing order
    history = t[t["date"] < race["date"].iloc[0]]
    m = Mo.model_c() if model == "C" else Mo.model_a()
    start = time.perf_counter()
    pred = m.predict(history, D.hide_outcomes(race))
    secs = time.perf_counter() - start
    P = pred.tables[0]
    n = len(race)
    out = pd.DataFrame({
        "driver": race["driverId"].to_numpy(), "team": race["constructorId"].to_numpy(),
        "grid": race["grid"].astype(int).to_numpy(),
        "expected_place": P @ np.arange(1, n + 1),
        "p_win": P[:, 0], "p_podium": P[:, :3].sum(1), "p_points": P[:, :10].sum(1), "p_retire": pred.p_dnf,
        "actual": race["place"].to_numpy(),
    }).sort_values("expected_place").reset_index(drop=True)
    out.insert(0, "predicted", np.arange(1, n + 1))
    table = pd.DataFrame(P, index=race["driverId"].to_numpy(), columns=[f"P{k}" for k in range(1, n + 1)])
    return out, table, secs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="f1pred", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="predict one race after qualifying")
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--model", choices=["C", "A"], default="C")
    p.add_argument("--f1db", default=D.DEFAULT_TAG, help="F1DB release tag")
    p.add_argument("--csv", help="save the driver x place probability table here")
    a = ap.parse_args(argv)
    out, table, secs = predict_race(a.year, a.round, a.model, a.f1db)
    with pd.option_context("display.width", 140, "display.max_rows", 40):
        print(f"Model {a.model}, {a.year} round {a.round}, trained on every earlier race ({secs:.1f} s)")
        print(out.round(3).to_string(index=False))
    if a.csv:
        table.to_csv(a.csv)


if __name__ == "__main__":
    main()
