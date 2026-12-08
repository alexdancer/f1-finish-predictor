"""Tests for the data table, the probability layers and the models.

The data tests need an F1DB release (downloaded once into data/, or $F1PRED_F1DB).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1pred import data as D
from f1pred import layers as L
from f1pred import metrics as M
from f1pred import models as Mo
from f1pred import ratings as R


@pytest.fixture(scope="session")
def db():
    return D.F1DB(D.f1db_dir())


@pytest.fixture(scope="session")
def table(db):
    return R.add_ratings(D.build_table(db, 2006), R.rating_features(db))


# ------------------------------------------------------------------ layers
def test_exact_table_is_doubly_stochastic():
    rng = np.random.default_rng(0)
    for lam in (0.0, 1.0, -1.0):
        P = L.exact_table(rng.normal(size=12), rng.uniform(0.02, 0.3, 12), 0.8, lam)
        assert np.allclose(P.sum(1), 1, atol=1e-6)
        assert np.allclose(P.sum(0), 1, atol=1e-3)
        assert (P >= 0).all()


def test_exact_table_matches_simulation():
    """Normal noise: the exact table agrees with 200,000 simulated races."""
    rng = np.random.default_rng(1)
    z, q = rng.normal(size=8), rng.uniform(0.05, 0.2, 8)
    te = pd.DataFrame({"raceId": 1, "x": range(8)})
    sim = L.simulate_tables(te, z, q, 0.7, M=200_000, seed=2)[0]
    assert np.abs(L.exact_table(z, q, 0.7, 0.0) - sim).max() < 0.006


def test_reverse_pl_order_likelihood_matches_closed_form():
    """Minus-Gumbel noise: the numerical order likelihood equals the reverse Plackett-Luce
    closed form."""
    from scipy import special

    rng = np.random.default_rng(3)
    races = [np.sort(rng.normal(size=n))[::-1] for n in (5, 9, 14)]
    s = 0.9
    beta = s / L.PI6
    closed = 0.0
    for a in races:
        x = -np.asarray(a)[::-1] / beta
        closed += sum(x[k] - special.logsumexp(x[k:]) for k in range(len(x) - 1))
    num = L.order_loglik(L._pad(races), s, 1.0)
    assert abs(num - closed) < 1e-3


def test_logloss_floor_and_rps_bounds():
    P = [np.eye(3)]
    ll, rps = M.prob_rows(P, [np.array([1, 2, 3])])
    assert np.allclose(rps, 0)
    ll, _ = M.prob_rows(P, [np.array([3, 2, 1])])
    assert ll.max() <= -np.log(1e-4 / (1 + 2e-4)) + 1e-9  # floored at 1e-4, then renormalised


def test_rps_worked_example():
    """The write-up's example: a driver finishes 5th of 20. All probability on 6th scores
    1/19, all on 15th 10/19, while log loss gives both the same penalty. For any prediction
    that puts everything on one place, RPS x (cars - 1) is the number of places missed."""
    n = 20
    places = [np.r_[5, [k for k in range(1, n + 1) if k != 5]]]
    rps, ll = {}, {}
    for guess in range(1, n + 1):
        P = np.full((n, n), 1 / n)  # only row 0, the driver, is scored here
        P[0] = 0.0
        P[0, guess - 1] = 1.0
        lls, r = M.prob_rows([P], places)
        rps[guess], ll[guess] = r[0], lls[0]
        assert np.isclose(r[0] * (n - 1), abs(guess - 5))
    assert np.isclose(rps[6], 1 / 19) and np.isclose(rps[15], 10 / 19)
    assert np.isclose(ll[6], ll[15])
    # A table that knows nothing (every place equally likely) averages 0.175 over a 20-car race.
    _, r = M.prob_rows([np.full((n, n), 1 / n)], places)
    assert np.isclose(r.mean(), 0.175)


def test_paired_diff_of_identical_scores_is_zero():
    d = pd.DataFrame({"raceId": np.repeat([1, 2, 3], 4), "abs_err": np.arange(12.0), "logloss": 1.0, "RPS": 0.1})
    out = M.paired_diff(d, d)
    assert out["MAE_diff"] == 0 and out["MAE_lo"] == 0 and out["MAE_hi"] == 0


# ------------------------------------------------------------------ data
def test_table_basics(table):
    assert not table.duplicated(["raceId", "driverId"]).any()
    assert not table[Mo.RATINGS_ADDED].isna().any().any()
    per_race = table.groupby("raceId")["place"].agg(["min", "max", "size"])
    assert (per_race["min"] == 1).all() and (per_race["max"] == per_race["size"]).all()


# Tables that describe what happened in a race (known only after it). Everything else in
# F1DB that has a raceId (grid, qualifying, practice, sprint) is known before the race.
POST_RACE = ("races-race-results", "races-driver-standings", "races-constructor-standings",
             "races-fastest-laps", "races-pit-stops", "races-driver-of-the-day-results")
LEAK_FEATURES = Mo.RATINGS_ADDED + [f for f in D.BEFORE_WEEKEND if f not in Mo.RATINGS_ADDED]


def _rebuilt(db, constants, cut, scramble):
    """The table rebuilt from F1DB with every race after `cut` deleted, the result of race
    `scramble` permuted, and every other post-race row of `scramble` (standings, fastest
    laps, pit stops, driver of the day) deleted."""
    races = D.F1DB(db.path).read("races")
    dates = races.set_index("id")["date"]

    class Truncated(D.F1DB):
        def read(self, name):
            df = super().read(name).copy()
            if "raceId" in df.columns:
                df = df[df["raceId"].map(dates) <= cut["date"]]
                m = df["raceId"] == scramble["id"]
                if name == "races-race-results":
                    order = np.random.default_rng(0).permutation(m.sum())
                    for col in ("positionDisplayOrder", "positionText", "positionNumber", "points"):
                        df.loc[m, col] = df.loc[m, col].to_numpy()[order]
                elif name in POST_RACE:
                    df = df[~m]
            elif name == "races":
                df = df[df["date"] <= cut["date"]]
            elif name.startswith("seasons-"):
                df = df[df["year"] < cut["year"]]
            return df

    tdb = Truncated(db.path)
    return R.add_ratings(D.build_table(tdb, 2006, constants=constants), R.rating_features(tdb))


def _race(db, year, rnd):
    races = D.F1DB(db.path).read("races")
    return races[(races.year == year) & (races["round"] == rnd)].iloc[0]


@pytest.mark.parametrize("constants", ["2006_2011", "point_in_time"])
def test_no_input_uses_the_race_or_later(db, constants):
    """Leakage test: rebuild the table with every race after a cut-off deleted and the
    cut-off race's outcome scrambled or deleted. The inputs of the cut-off race and of every
    earlier race must not change, for both look-ahead-free choices of constants."""
    table = R.add_ratings(D.build_table(db, 2006, constants=constants), R.rating_features(db))
    cut = _race(db, 2024, 10)
    trunc = _rebuilt(db, constants, cut, scramble=cut)
    a = table[table.date <= cut["date"]].set_index(["raceId", "driverId"])[LEAK_FEATURES].sort_index()
    b = trunc.set_index(["raceId", "driverId"])[LEAK_FEATURES].sort_index()
    assert a.index.equals(b.index)
    assert np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=0, atol=1e-9)


def test_leakage_test_can_see_a_leak(db):
    """Control for the leakage test: scrambling the race before the cut-off, which the
    cut-off race may legitimately use, must change the cut-off race's inputs. Otherwise the
    test above could pass because the rebuild changes nothing."""
    table = R.add_ratings(D.build_table(db, 2006), R.rating_features(db))
    cut = _race(db, 2024, 10)
    trunc = _rebuilt(db, "2006_2011", cut, scramble=_race(db, 2024, 9))
    a = table[table.raceId == cut["id"]].set_index("driverId")[LEAK_FEATURES].sort_index()
    b = trunc[trunc.raceId == cut["id"]].set_index("driverId")[LEAK_FEATURES].sort_index()
    changed = [f for f in LEAK_FEATURES if not np.allclose(a[f].to_numpy(float), b[f].to_numpy(float))]
    # Points, form, standings and the race rating all depend on the previous race's result.
    assert {"pts_prev3_log", "driver_form5", "team_standing", "champ_pos", "kr_pre_c"} <= set(changed)


# ------------------------------------------------------------------ live prediction
def _before(db, race):
    """The release as it stood before `race`: no rows of it or of any later race, its
    calendar entry kept (F1DB lists the season in advance)."""
    dates = D.F1DB(db.path).read("races").set_index("id")["date"]

    class Before(D.F1DB):
        def read(self, name):
            df = super().read(name).copy()
            if "raceId" in df.columns:
                df = df[df["raceId"].map(dates) < race["date"]]
            elif name == "races":
                df = df[df["date"] <= race["date"]]
            elif name.startswith("seasons-"):
                df = df[df["year"] < race["year"]]
            return df

    return Before


# 2024 round 10: a pit-lane start and a reserve driver in practice. 2026 round 1: two cars
# that qualified but did not start, and two new teams.
@pytest.mark.parametrize("year,rnd", [(2024, 10), (2026, 1)])
def test_live_inputs_match_the_replay(db, table, year, rnd):
    """Predicting before the race: the release cut off before the race plus the race's
    weekend file must give the race exactly the inputs the replay gives it."""
    from f1pred import live as Lv

    race = _race(db, year, rnd)

    class LiveBefore(Lv.WeekendF1DB, _before(db, race)):
        pass

    w = Lv.weekend_from_f1db(db, year, rnd)
    ldb = LiveBefore(db.path, year, rnd, w)
    assert ldb.unknown_ids == []
    assert LiveBefore(db.path, year, rnd, w.assign(driverId=w.driverId.str.replace("a", "4"))).unknown_ids
    lt = R.add_ratings(D.build_table(ldb, 2006), R.rating_features(ldb))
    cols = LEAK_FEATURES + ["starters"]
    a = table[table.raceId == race["id"]].set_index("driverId")[cols].sort_index()
    b = lt[lt.raceId == race["id"]].set_index("driverId")[cols].sort_index()
    assert a.index.equals(b.index)
    assert np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=0, atol=1e-9)


def test_weekend_file_checks():
    from f1pred import live as Lv

    assert Lv.lap_ms("1:22.345") == 82345 and Lv.lap_ms("82.345") == 82345 and Lv.lap_ms("82345") == 82345
    assert np.isnan(Lv.lap_ms(""))
    w = pd.DataFrame({"driverId": ["a", "b", "c"], "constructorId": ["x", "x", "y"], "grid": ["1", "PL", ""],
                      "quali_position": ["1", "2", "3"], "quali_time": ["1:20.000", "", "1:21.0"],
                      "fp1_time": ["", "", "1:25.5"], "fp2_time": "", "fp3_time": ""})
    c = Lv.clean_weekend(w)
    assert c.starts.tolist() == [True, True, False] and c.pit_lane.tolist() == [False, True, False]
    with pytest.raises(ValueError):
        Lv.clean_weekend(w.assign(grid=["1", "1", ""]))


# ------------------------------------------------------------------ models
def test_shap_values_add_up_to_the_score(table):
    """Model A's SHAP values (LightGBM's TreeSHAP) add up to its score for every car."""
    tr, te = table[table.year.between(2016, 2018)], table[table.year == 2019]
    scorer = Mo.LGBMRanker().fit(Mo.finishers_only(tr), Mo.FEATURES)
    c = scorer.contributions(te)
    assert list(c.columns) == [*Mo.FEATURES, "base"]
    assert np.allclose(c.sum(axis=1), scorer.score(te), atol=1e-9)


def _aligned(races, other, tables_a, tables_b):
    """Pairs of the same race's tables from two predictions, rows matched by driver."""
    for (rid, ra), Pa in zip(races.groupby("raceId", sort=False), tables_a):
        rb = other[other.raceId == rid]
        Pb = tables_b[list(other.raceId.drop_duplicates()).index(rid)]
        yield Pa, pd.DataFrame(Pb, index=rb.driverId).loc[ra.driverId].to_numpy()


def test_exact_model_ignores_row_order(table):
    """Model C's tree half (exact tables, no simulation) gives the same table whatever the
    order of a race's rows."""
    hist, te = table[table.year < 2019], table[(table.year == 2019) & (table["round"] <= 2)]
    races = D.hide_outcomes(te)
    shuffled = races.sample(frac=1, random_state=0)
    model = Mo.TreePipeline()
    for Pa, Pb in _aligned(races, shuffled, model.predict(hist, races).tables, model.predict(hist, shuffled).tables):
        assert np.allclose(Pa, Pb, atol=1e-10)


@pytest.mark.parametrize("make", [Mo.model_a, Mo.model_c])
def test_simulated_models_ignore_row_order(table, make):
    """Models A and C simulate races, so row order changes which random draw each car gets:
    rows sorted by finishing place and in the reverse order must give the same tables up to
    simulation noise (measured: at most 0.02 in probability and 0.24 places in expected
    place). A model that read the row order would be off by several places."""
    hist, te = table[table.year < 2019], table[(table.year == 2019) & (table["round"] <= 3)]
    asc = D.hide_outcomes(te.sort_values(["raceId", "place"]))
    desc = D.hide_outcomes(te.sort_values(["raceId", "place"], ascending=[True, False]))
    model = make()
    for Pa, Pb in _aligned(asc, desc, model.predict(hist, asc).tables, model.predict(hist, desc).tables):
        places = np.arange(1, len(Pa) + 1)
        assert np.abs(Pa - Pb).max() < 0.05
        assert np.abs(Pa @ places - Pb @ places).max() < 0.5


def test_model_tables_are_valid(table):
    y = 2019
    hist, te = table[table.year < y], table[(table.year == y) & (table["round"] == 1)]
    for model in (Mo.model_a(), Mo.model_c()):
        pred = model.predict(hist, D.hide_outcomes(te))
        P = pred.tables[0]
        assert P.shape == (len(te), len(te))
        assert np.allclose(P.sum(1), 1, atol=1e-6) and np.allclose(P.sum(0), 1, atol=1e-2)
        assert ((pred.p_dnf > 0) & (pred.p_dnf < 1)).all()
