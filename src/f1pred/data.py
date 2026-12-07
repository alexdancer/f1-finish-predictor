"""F1DB loading and the driver-race input table.

One row = one driver who started one Grand Prix. Every input uses only what is known once
qualifying has ended: the grid after penalties, qualifying and practice times, and the
results of earlier races. The target is the finishing place 1..N, retirements placed
last in F1DB's official classification order.

F1DB (https://github.com/f1db/f1db, CC BY 4.0) is read from a folder of its CSV release.
`f1db_dir()` finds it, or downloads the release once (v2026.22.0 by default) and checks the
zip against the SHA-256 checksum F1DB publishes with the release.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import tempfile
import urllib.request
import zipfile
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_TAG = "v2026.22.0"
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

NOT_STARTED = {"DNS", "DNQ", "DNPQ", "DNP", "EX"}

# Model A's 16 inputs, in the column order the models were trained with.
BASE_FEATURES = [
    "grid", "quali_pos", "quali_gap_log", "quali_missing", "fp1_gap_log", "fp1_missing", "grid_penalty",
    "pts_prev3_log", "team_standing", "team_standing_missing", "driver_form5", "team_form3", "team_dnf10",
]
OVERTAKING = ["circ_rho", "grid_x_rho"]
FEATURES = BASE_FEATURES + OVERTAKING + ["bestfp_log"]
FORM = ["pts_prev3_log", "driver_form5", "team_form3", "team_standing", "team_standing_missing"]
# Before-the-weekend cut-off (Checkpoint 2, B5): only what is known on the Monday after the
# previous race.
BEFORE_WEEKEND = ["champ_pos", "pts_prev3_log", "team_standing", "team_standing_missing", "driver_form5",
                  "team_form3", "team_dnf10"]

CONSTANTS = ("2006_2011", "point_in_time", "global")
EARLY = (2006, 2011)  # seasons the "2006_2011" constants come from

# Columns that describe the race being predicted. They are removed before a model sees it.
OUTCOMES = [
    "positionDisplayOrder", "positionNumber", "positionText", "laps", "time", "timeMillis",
    "timePenalty", "timePenaltyMillis", "gap", "gapMillis", "gapLaps", "interval",
    "intervalMillis", "reasonRetired", "points", "positionsGained", "pitStops", "fastestLap",
    "driverOfTheDay", "grandSlam", "place", "dnf", "pts",
]


def f1db_dir(tag: str = DEFAULT_TAG) -> Path:
    """The folder holding F1DB release `tag`: $F1PRED_F1DB if set, else data/f1db-<tag>,
    downloaded on first use and checked against the release's published SHA-256."""
    env = os.environ.get("F1PRED_F1DB")
    if env:
        return Path(env)
    path = DATA / f"f1db-{tag}"
    if not (path / "f1db-races.csv").exists():
        _download(tag, path)
    return path


def _download(tag: str, path: Path) -> None:
    base = f"https://github.com/f1db/f1db/releases/download/{tag}"
    sums = urllib.request.urlopen(f"{base}/checksums_sha256.txt", timeout=60).read().decode()
    expected = next(line.split()[0] for line in sums.splitlines() if line.endswith("f1db-csv.zip"))
    blob = urllib.request.urlopen(f"{base}/f1db-csv.zip", timeout=120).read()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise RuntimeError(f"F1DB {tag}: checksum mismatch")
    # Extract to a private folder, then rename it into place in one step, so a process
    # running at the same time never reads a half-written file.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    zipfile.ZipFile(io.BytesIO(blob)).extractall(tmp)
    try:
        tmp.rename(path)
    except OSError:  # another process finished first; its copy is identical
        shutil.rmtree(tmp)


class F1DB:
    """Read-only access to one F1DB CSV release, with each table read once."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        if not (self.path / "f1db-races.csv").exists():
            raise FileNotFoundError(f"no F1DB CSV release in {self.path}")

    @cache  # noqa: B019 - one instance per release, kept for the process
    def read(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.path / f"f1db-{name}.csv", low_memory=False)


def _results(db: F1DB) -> pd.DataFrame:
    """Race results of cars that started, with place 1..N in official order."""
    rr = db.read("races-race-results")
    rr = rr[~rr["positionText"].astype(str).isin(NOT_STARTED)].copy()
    rr["place"] = rr.groupby("raceId")["positionDisplayOrder"].rank(method="first")
    return rr


def build_table(db: F1DB, first_year: int = 2006, last_year: int = 2100,
                constants: str = "2006_2011") -> pd.DataFrame:
    """The input table, sorted by date, race and place.

    Three constants fill missing values and centre one input: the retirement rate given to
    a new team, the overtaking difficulty given to a circuit's first visit, and the centre
    of grid_x_rho. Each mode is free of look-ahead except "global":
      "2006_2011" (default; the fix promised in the Checkpoint 2 write-up): all three are
          their 2006-2011 means, known before every evaluation season (2020 on) and the
          same in every season.
      "point_in_time": all three, for each race, from earlier races only. The centre then
          drifts over the years, so the same grid slot at the same circuit gives a
          different grid_x_rho in different seasons.
      "global": Checkpoint 2's constants, averaged over every season in the table, later ones
          included. Kept only to show that this package reproduces Checkpoint 2.
    """
    if constants not in CONSTANTS:
        raise ValueError(constants)
    races = db.read("races")[["id", "year", "round", "date", "grandPrixId", "circuitId"]].rename(
        columns={"id": "raceId"})
    rr = db.read("races-race-results")
    rr = rr[~rr["positionText"].astype(str).isin(NOT_STARTED)].copy()
    rr = rr.merge(races[["raceId", "date"]], on="raceId")
    rr["place"] = rr.groupby("raceId")["positionDisplayOrder"].rank(method="first").astype(int)
    rr["starters"] = rr.groupby("raceId")["raceId"].transform("size")
    rr["dnf"] = (~rr["positionText"].astype(str).str.isnumeric()).astype(int)
    rr["pts"] = rr["points"].fillna(0)

    # Recent form, over all of F1DB so that early rows can look back. shift(1): earlier races only.
    rr = rr.sort_values(["date", "raceId", "place"]).reset_index(drop=True)
    by_d = rr.groupby("driverId")
    rr["pts_prev3"] = by_d["pts"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum()).fillna(0)
    rr["driver_form5"] = by_d["place"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    team_race = (rr.groupby(["constructorId", "raceId", "date"])
                 .agg(team_place=("place", "mean"), team_dnf=("dnf", "mean")).reset_index().sort_values("date"))
    by_t = team_race.groupby("constructorId")
    team_race["team_form3"] = by_t["team_place"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    team_race["team_dnf10"] = by_t["team_dnf"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    rr = rr.merge(team_race[["constructorId", "raceId", "team_form3", "team_dnf10"]],
                  on=["constructorId", "raceId"], how="left")

    # Team championship position after the previous round; round 1 uses last season's final one.
    cs = db.read("races-constructor-standings")[["year", "round", "constructorId", "positionNumber"]]
    cs = cs.assign(round=cs["round"] + 1).rename(columns={"positionNumber": "team_standing"})
    final = db.read("seasons-constructor-standings")[["year", "constructorId", "positionNumber"]]
    final = final.assign(year=final["year"] + 1, round=1).rename(columns={"positionNumber": "team_standing_r1"})
    rr = rr.merge(cs, on=["year", "round", "constructorId"], how="left")
    rr = rr.merge(final, on=["year", "round", "constructorId"], how="left")
    rr["team_standing"] = rr["team_standing"].fillna(rr["team_standing_r1"])

    df = rr[rr["year"].between(first_year, last_year)].copy()

    # Grid after penalties; pit-lane starts take the last slot.
    g = db.read("races-starting-grid-positions")[["raceId", "driverId", "positionText"]]
    df = df.merge(g.rename(columns={"positionText": "gridTableText"}), on=["raceId", "driverId"], how="left")
    df["grid"] = df["gridPositionNumber"]
    pit = (df["gridPositionText"] == "PL") | (df["gridTableText"] == "PL") | df["grid"].isna()
    df.loc[pit, "grid"] = df.loc[pit, "starters"]

    # Qualifying and first-practice gaps to the fastest car, in %.
    q = db.read("races-qualifying-results")
    q = q.assign(best=q[["q1Millis", "q2Millis", "q3Millis", "timeMillis"]].min(axis=1))
    q["quali_gap_pct"] = 100 * (q["best"] / q.groupby("raceId")["best"].transform("min") - 1)
    q = q[["raceId", "driverId", "positionNumber", "quali_gap_pct"]].rename(columns={"positionNumber": "quali_pos"})
    q = q.drop_duplicates(["raceId", "driverId"])
    fp = db.read("races-free-practice-1-results")
    fp["fp1_gap_pct"] = 100 * (fp["timeMillis"] / fp.groupby("raceId")["timeMillis"].transform("min") - 1)
    fp = fp[["raceId", "driverId", "fp1_gap_pct"]].drop_duplicates(["raceId", "driverId"])
    df = df.merge(q, on=["raceId", "driverId"], how="left").merge(fp, on=["raceId", "driverId"], how="left")

    # Missing values (Checkpoint 1, Table 4).
    df["quali_missing"] = df["quali_gap_pct"].isna().astype(int)
    df["quali_pos"] = df["quali_pos"].fillna(df["grid"])
    race_max = df.groupby("raceId")["quali_gap_pct"].transform("max")
    df["quali_gap_log"] = np.log1p(df["quali_gap_pct"].fillna(race_max).clip(0, 30))
    df["fp1_missing"] = df["fp1_gap_pct"].isna().astype(int)
    race_med = df.groupby("raceId")["fp1_gap_pct"].transform("median")
    df["fp1_gap_log"] = np.log1p(df["fp1_gap_pct"].fillna(race_med).fillna(2.0).clip(0, 30))
    df["grid_penalty"] = df["grid"] - df["quali_pos"]
    df["pts_prev3_log"] = np.log1p(df["pts_prev3"])
    df["team_standing_missing"] = df["team_standing"].isna().astype(int)
    df["team_standing"] = df["team_standing"].fillna(6)
    df["driver_form5"] = df["driver_form5"].fillna(df["starters"] * 0.75)  # rookies: back of the field
    df["team_form3"] = df["team_form3"].fillna(df["starters"] * 0.75)
    if constants == "global":
        df["team_dnf10"] = df["team_dnf10"].fillna(df["dnf"].mean())
    elif constants == "2006_2011":
        df["team_dnf10"] = df["team_dnf10"].fillna(rr.loc[rr["year"].between(*EARLY), "dnf"].mean())
    else:
        df["team_dnf10"] = df["team_dnf10"].fillna(_prior_mean(rr, df, "dnf", first_year))

    df = df.sort_values(["date", "raceId", "place"]).reset_index(drop=True)
    df = _add_overtaking(db, df, races, constants, first_year)
    df = _add_best_practice(db, df)
    df = _add_championship(db, df)
    df = df.sort_values(["date", "raceId", "place"]).reset_index(drop=True)
    assert not df.duplicated(["raceId", "driverId"]).any()
    return df


def _prior_mean(source: pd.DataFrame, df: pd.DataFrame, col: str, first_year: int) -> pd.Series:
    """For each row of df, the mean of source[col] over races dated before the row's race,
    counting races from first_year on (the season before first_year for its first race)."""
    per_race = source.groupby(["raceId", "date", "year"])[col].agg(["sum", "count"]).reset_index().sort_values("date")
    win = per_race[per_race.year >= first_year].copy()
    cum = win["sum"].cumsum().shift(1) / win["count"].cumsum().shift(1)
    prev = per_race[per_race.year == first_year - 1]
    cum.iloc[0] = prev["sum"].sum() / prev["count"].sum()
    win["mean_before"] = cum
    return df["raceId"].map(win.set_index("raceId")["mean_before"])


def _add_overtaking(db: F1DB, df: pd.DataFrame, races: pd.DataFrame, constants: str, first_year: int):
    """How hard overtaking is at the circuit: the mean, over earlier visits since 2006, of
    the race's rank correlation between grid slot and finishing place. Plus grid slot times
    that measure, so the grid can matter more where passing is hard."""
    rr = _results(db).merge(races[["raceId", "date", "year", "circuitId"]], on=["raceId", "year"])
    g = rr.dropna(subset=["gridPositionNumber"])
    rho = (g.groupby(["raceId", "circuitId", "date", "year"])[["gridPositionNumber", "place"]]
           .apply(lambda d: d["gridPositionNumber"].corr(d["place"], method="spearman"))
           .rename("rho").reset_index().sort_values("date"))
    rho = rho[rho.year >= 2005]
    rho_2006 = rho[rho.year >= 2006].copy()
    rho_2006["circ_rho"] = rho_2006.groupby("circuitId")["rho"].transform(lambda s: s.shift(1).expanding().mean())
    x = df.merge(rho_2006[["raceId", "circ_rho"]], on="raceId", how="left")
    if constants == "global":
        fill = centre = pd.Series(rho_2006["rho"].mean(), index=x.index)
    elif constants == "2006_2011":
        fill = centre = pd.Series(rho_2006.loc[rho_2006.year.between(*EARLY), "rho"].mean(), index=x.index)
    else:
        src = rho.assign(sum=rho["rho"], count=1)
        per = src.groupby(["raceId", "date", "year"])[["sum", "count"]].sum().reset_index().sort_values("date")
        win = per[per.year >= first_year].copy()
        cum = win["sum"].cumsum().shift(1) / win["count"].cumsum().shift(1)
        prev = per[per.year == first_year - 1]
        cum.iloc[0] = prev["sum"].sum() / prev["count"].sum()
        fill = centre = x["raceId"].map(pd.Series(cum.to_numpy(), index=win["raceId"]))
    x["circ_rho"] = x["circ_rho"].fillna(fill)
    x["grid_x_rho"] = (x["grid"] - 10.5) * (x["circ_rho"] - centre)
    assert len(x) == len(df)
    return x


def _add_best_practice(db: F1DB, df: pd.DataFrame) -> pd.DataFrame:
    """Best gap to the fastest car over the three practice sessions, in % (log scale)."""
    gaps = []
    for s in ("races-free-practice-1-results", "races-free-practice-2-results", "races-free-practice-3-results"):
        fp = db.read(s)
        fp = fp.assign(gap=100 * (fp["timeMillis"] / fp.groupby("raceId")["timeMillis"].transform("min") - 1))
        gaps.append(fp[["raceId", "driverId", "gap"]])
    best = pd.concat(gaps).groupby(["raceId", "driverId"])["gap"].min().rename("bestfp").reset_index()
    x = df.merge(best, on=["raceId", "driverId"], how="left")
    med = x.groupby("raceId")["bestfp"].transform("median")
    x["bestfp_log"] = np.log1p(x["bestfp"].fillna(med).fillna(2.0).clip(0, 30))
    return x.drop(columns=["bestfp"])


def _add_championship(db: F1DB, df: pd.DataFrame) -> pd.DataFrame:
    """champ_pos: the driver's championship position after the previous round (round 1:
    last season's final position; none: last), ranked 1..N within the race. Known on the
    Monday before the weekend; used by the before-the-weekend cut-off (Checkpoint 2, B5).
    Ties (drivers with no standing) are broken by team standing, then driver id: never by
    row order, which follows the finishing place."""
    ds = db.read("races-driver-standings")[["year", "round", "driverId", "positionNumber"]]
    ds = ds.assign(round=ds["round"] + 1).rename(columns={"positionNumber": "champ_raw"})
    fin = db.read("seasons-driver-standings")[["year", "driverId", "positionNumber"]]
    fin = fin.assign(year=fin["year"] + 1, round=1).rename(columns={"positionNumber": "champ_r1"})
    x = df.merge(ds, on=["year", "round", "driverId"], how="left").merge(fin, on=["year", "round", "driverId"], how="left")
    x["champ_raw"] = x["champ_raw"].fillna(x["champ_r1"]).fillna(99)
    s = x.sort_values(["raceId", "champ_raw", "team_standing", "driverId"], kind="stable")
    x["champ_pos"] = s.groupby("raceId").cumcount().add(1).reindex(x.index).astype(float)
    assert len(x) == len(df)
    return x.drop(columns=["champ_raw", "champ_r1"])


def add_reference_orders(t: pd.DataFrame) -> pd.DataFrame:
    """Grid order and qualifying order ranked 1..N within each race, each breaking ties with
    the other."""
    t = t.copy()
    for col, keys in [("grid_order", ["grid", "quali_pos"]), ("quali_order", ["quali_pos", "grid"])]:
        s = t.sort_values(["raceId"] + keys, kind="stable")
        t[col] = s.groupby("raceId").cumcount().add(1).reindex(t.index)
    return t


def hide_outcomes(te: pd.DataFrame) -> pd.DataFrame:
    return te.drop(columns=[c for c in OUTCOMES if c in te.columns])
