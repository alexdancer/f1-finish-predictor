"""Predicting a race before it is run: an F1DB release plus one weekend file.

F1DB publishes a race weekend after it ends, but the model needs the race's inputs on
Saturday evening. The weekend file supplies the part of the inputs that comes from the
weekend itself: who starts, from which grid slot, and the qualifying and practice times.
Everything else (recent form, standings, ratings, circuit history) comes from the earlier
races in the release, through the same code as the replay. The race itself must be on the
release's calendar (F1DB lists the whole season in advance) and have no results yet.

Weekend file: CSV, one row per car that will start, plus a row (grid left blank) for any
driver who set a qualifying or practice time but will not start, such as a reserve driver
in first practice: gaps are measured to the fastest car of each session.

    driverId, constructorId   F1DB ids, e.g. max-verstappen, red-bull
    grid                      grid slot after penalties, PL for a pit-lane start, blank: not starting
    quali_position            qualifying classification (blank: the grid slot is used)
    quali_time                best qualifying lap, as 1:22.345 or in milliseconds (blank: none)
    fp1_time, fp2_time, fp3_time   best lap of each practice session (blank: not run)

`weekend_from_f1db` writes this file for a race already in a release; `f1pred weekend`
prints it, as an example and for checking that a live prediction matches the replay.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import F1DB, NOT_STARTED

COLUMNS = ["driverId", "constructorId", "grid", "quali_position", "quali_time", "fp1_time", "fp2_time", "fp3_time"]
SESSIONS = {"fp1_time": "races-free-practice-1-results", "fp2_time": "races-free-practice-2-results",
            "fp3_time": "races-free-practice-3-results"}


def lap_ms(value) -> float:
    """'1:22.345', '82.345' or 82345 (ms) to milliseconds; blank to NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
        return np.nan
    s = str(value).strip()
    m = re.fullmatch(r"(\d+):(\d{1,2}(?:\.\d+)?)", s)
    if m:
        return 1000 * (60 * int(m.group(1)) + float(m.group(2)))
    x = float(s)
    return 1000 * x if x < 1000 else x  # seconds if small, else already milliseconds


def read_weekend(path: Path | str) -> pd.DataFrame:
    w = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in COLUMNS if c not in w.columns]
    if missing:
        raise ValueError(f"weekend file lacks columns: {', '.join(missing)}")
    return clean_weekend(w)


def clean_weekend(w: pd.DataFrame) -> pd.DataFrame:
    w = w[COLUMNS].copy()
    w["driverId"], w["constructorId"] = w.driverId.str.strip(), w.constructorId.str.strip()
    if (w.driverId == "").any() or w.driverId.duplicated().any():
        raise ValueError("every row needs a driverId, and each driver may appear once")
    grid = w.grid.astype(str).str.strip().str.upper()
    w["pit_lane"] = grid == "PL"
    w["grid"] = pd.to_numeric(grid.where(~w.pit_lane & (grid != "")), errors="raise")
    w["starts"] = w.pit_lane | w.grid.notna()
    slots = w.grid.dropna()
    # A car that qualified but does not start leaves its slot empty, so slots can run past
    # the number of starters.
    if (slots < 1).any() or (slots % 1 != 0).any() or slots.duplicated().any():
        raise ValueError("grid slots must be distinct whole numbers from 1 (or PL for the pit lane)")
    if w.starts.sum() < 2:
        raise ValueError("a race needs at least two starters")
    w["quali_position"] = pd.to_numeric(w.quali_position.replace("", np.nan), errors="raise")
    for c in ["quali_time", *SESSIONS]:
        w[c] = w[c].map(lap_ms)
    return w.reset_index(drop=True)


class WeekendF1DB(F1DB):
    """An F1DB release with one more race weekend added from a weekend file. The added rows
    hold no outcome: the race's results rows say the cars finished in grid order, a
    placeholder that hide_outcomes() removes and that no input of the race reads (the
    leakage test checks this)."""

    def __init__(self, path: Path | str, year: int, rnd: int, weekend: pd.DataFrame):
        super().__init__(path)
        races = super().read("races")
        race = races[(races.year == year) & (races["round"] == rnd)]
        if race.empty:
            raise ValueError(f"{year} round {rnd} is not on the calendar of the F1DB release in {self.path}")
        self.race = race.iloc[0]
        rid = int(self.race["id"])
        if (super().read("races-race-results").raceId == rid).any():
            raise ValueError(f"{year} round {rnd} already has results in this release; replay it instead")
        w = clean_weekend(weekend) if "pit_lane" not in weekend else weekend
        # An id F1DB does not know is treated as a newcomer with no history: right for a debut,
        # wrong for a typo, so the command line reports these.
        self.unknown_ids = (sorted(set(w.driverId) - set(super().read("drivers").id))
                            + sorted(set(w.constructorId) - set(super().read("constructors").id)))
        self.rows = self._rows(rid, year, rnd, w)

    @staticmethod
    def _rows(rid: int, year: int, rnd: int, w: pd.DataFrame) -> dict:
        base = pd.DataFrame({"raceId": rid, "year": year, "round": rnd, "driverId": w.driverId,
                             "constructorId": w.constructorId})
        s = w[w.starts]
        order = s.grid.fillna(len(s) + 1).rank(method="first").astype(int)  # placeholder finishing order
        grid_text = np.where(s.pit_lane, "PL", s.grid.astype("Int64").astype(str))
        results = base[w.starts].assign(positionDisplayOrder=order, positionNumber=order,
                                        positionText=order.astype(str), gridPositionNumber=s.grid,
                                        gridPositionText=grid_text, points=np.nan)
        grid = base[w.starts].assign(positionDisplayOrder=order, positionNumber=s.grid, positionText=grid_text)
        timed = w.quali_time.notna() | w.quali_position.notna()
        q = base[timed].assign(positionNumber=w.quali_position[timed], positionDisplayOrder=w.quali_position[timed],
                               timeMillis=w.quali_time[timed], q1Millis=np.nan, q2Millis=np.nan, q3Millis=np.nan)
        out = {"races-race-results": results, "races-starting-grid-positions": grid, "races-qualifying-results": q}
        for col, table in SESSIONS.items():
            ran = w[col].notna()
            out[table] = base[ran].assign(timeMillis=w[col][ran])
        return out

    def read(self, name: str) -> pd.DataFrame:
        df = super().read(name)
        if name in self.rows:
            df = pd.concat([df, self.rows[name]], ignore_index=True)
        return df


def weekend_from_f1db(db: F1DB, year: int, rnd: int) -> pd.DataFrame:
    """The weekend file of a race already in a release: its starters, grid, qualifying and
    practice times, nothing from the race itself."""
    races = db.read("races")
    race = races[(races.year == year) & (races["round"] == rnd)]
    if race.empty:
        raise ValueError(f"{year} round {rnd} is not in this release")
    rid = int(race.iloc[0]["id"])
    rr = db.read("races-race-results")
    rr = rr[(rr.raceId == rid) & ~rr["positionText"].astype(str).isin(NOT_STARTED)]
    if rr.empty:
        raise ValueError(f"{year} round {rnd} has no results in this release")
    g = db.read("races-starting-grid-positions")
    pl = set(g[(g.raceId == rid) & (g.positionText == "PL")].driverId)
    pit = (rr.gridPositionText == "PL") | rr.gridPositionNumber.isna() | rr.driverId.isin(pl)
    starters = pd.DataFrame({"driverId": rr.driverId.to_numpy(), "constructorId": rr.constructorId.to_numpy(),
                             "grid": np.where(pit, "PL", rr.gridPositionNumber.astype("Int64").astype(str))})
    q = db.read("races-qualifying-results")
    q = q[q.raceId == rid].drop_duplicates("driverId")
    sessions = {col: db.read(table) for col, table in SESSIONS.items()}
    sessions = {col: fp[fp.raceId == rid].drop_duplicates("driverId") for col, fp in sessions.items()}
    # Drivers with a time who do not start (reserve drivers in practice, non-starters).
    others = pd.concat([q[["driverId", "constructorId"]], *(fp[["driverId", "constructorId"]]
                                                           for fp in sessions.values())])
    others = others[~others.driverId.isin(starters.driverId)].drop_duplicates("driverId").assign(grid="")
    w = pd.concat([starters, others], ignore_index=True)
    q = q.set_index("driverId")
    w["quali_position"] = w.driverId.map(q.positionNumber)
    w["quali_time"] = w.driverId.map(q[["q1Millis", "q2Millis", "q3Millis", "timeMillis"]].min(axis=1))
    for col, fp in sessions.items():
        w[col] = w.driverId.map(fp.set_index("driverId").timeMillis)
    for c in ["quali_position", "quali_time", *SESSIONS]:
        w[c] = w[c].map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
    return w[COLUMNS]
