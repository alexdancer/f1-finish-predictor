"""Command line.

    f1pred predict --year 2026 --round 22            # replay a past race with Model C
    f1pred predict --year 2026 --round 22 --model A  # the fallback
    f1pred predict ... --csv out.csv                 # also save the full place table
    f1pred predict --year 2026 --round 23 --weekend abu-dhabi.csv   # before the race
    f1pred weekend --year 2026 --round 22 > qatar.csv                # a past race's weekend file

Without --weekend, the command replays a race already in the F1DB release: the inputs take
the race's entrants and grid from F1DB, and the real result is printed next to the
prediction. With --weekend, the race need not be in the release yet: the weekend file gives
its starters, grid, qualifying and practice times (format: f1pred/live.py), and F1DB gives
everything before it. Either way the model is trained on every earlier race and never sees
the race's result. Rerun after any grid change; it takes seconds.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from . import data as D
from . import live as Lv
from . import models as Mo
from . import ratings as R


def input_table(db: D.F1DB) -> pd.DataFrame:
    return R.add_ratings(D.build_table(db, 2006), R.rating_features(db))


def predict_from_table(t: pd.DataFrame, year: int, rnd: int, model: str = "C", known: bool = True):
    """Model C or A, trained on every race before (year, rnd), predicting it from table t.
    known=False: the race's result columns are placeholders and are not reported."""
    race = t[(t.year == year) & (t["round"] == rnd)]
    if race.empty:
        raise SystemExit(f"{year} round {rnd} is not in the input table")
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
    })
    if known:
        out["actual"] = race["place"].to_numpy()
    out = out.sort_values("expected_place").reset_index(drop=True)
    out.insert(0, "predicted", np.arange(1, n + 1))
    table = pd.DataFrame(P, index=race["driverId"].to_numpy(), columns=[f"P{k}" for k in range(1, n + 1)])
    return out, table, secs


def predict_race(year: int, rnd: int, model: str = "C", tag: str = D.DEFAULT_TAG, weekend=None):
    """Replay (weekend None) or predict before the race from a weekend file or table."""
    path = D.f1db_dir(tag)
    if weekend is None:
        t = input_table(D.F1DB(path))
        if t[(t.year == year) & (t["round"] == rnd)].empty:
            raise SystemExit(f"{year} round {rnd} has no results in F1DB {tag}; give its --weekend file to predict "
                             "it before the race")
        return predict_from_table(t, year, rnd, model, known=True)
    w = Lv.read_weekend(weekend) if not isinstance(weekend, pd.DataFrame) else weekend
    try:
        db = Lv.WeekendF1DB(path, year, rnd, w)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if db.unknown_ids:
        print(f"Warning: not in F1DB {tag}, so treated as new with no history (check the spelling unless this "
              f"is a debut): {', '.join(db.unknown_ids)}", file=sys.stderr)
    return predict_from_table(input_table(db), year, rnd, model, known=False)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="f1pred", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="predict one race once qualifying is over")
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--model", choices=["C", "A"], default="C")
    p.add_argument("--f1db", default=D.DEFAULT_TAG, help="F1DB release tag")
    p.add_argument("--weekend", help="weekend file (CSV) for a race not yet in the release")
    p.add_argument("--csv", help="save the driver x place probability table here")
    w = sub.add_parser("weekend", help="print the weekend file of a race already in the release")
    w.add_argument("--year", type=int, required=True)
    w.add_argument("--round", type=int, required=True)
    w.add_argument("--f1db", default=D.DEFAULT_TAG, help="F1DB release tag")
    a = ap.parse_args(argv)
    if a.cmd == "weekend":
        try:
            Lv.weekend_from_f1db(D.F1DB(D.f1db_dir(a.f1db)), a.year, a.round).to_csv(sys.stdout, index=False)
        except ValueError as e:
            raise SystemExit(str(e)) from e
        return
    start = time.perf_counter()
    out, table, secs = predict_race(a.year, a.round, a.model, a.f1db, a.weekend)
    total = time.perf_counter() - start
    mode = "before the race, from the weekend file" if a.weekend else "replay"
    with pd.option_context("display.width", 140, "display.max_rows", 40):
        print(f"Model {a.model}, {a.year} round {a.round} ({mode}), trained on every earlier race: "
              f"{secs:.1f} s to train and predict, {total:.1f} s in all")
        print(out.round(3).to_string(index=False))
    if a.csv:
        table.to_csv(a.csv)


if __name__ == "__main__":
    main()
