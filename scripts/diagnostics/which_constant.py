"""Diagnostic: which of the three point-in-time constants moves Model A (2020-2025, unshuffled).

    python scripts/diagnostics/which_constant.py

Starts from the pre-registered point-in-time table and swaps in the all-seasons version of one
constant at a time. Writes results/step5_constant_attribution.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from f1pred import data as D
from f1pred import models as Mo
from f1pred import ratings as R
from f1pred.evaluate import backtest


def main() -> None:
    db = D.F1DB(D.f1db_dir("v2026.22.0"))
    rf = R.rating_features(db)
    g = R.add_ratings(D.build_table(db, 2006, constants="global"), rf)
    p = R.add_ratings(D.build_table(db, 2006, constants="point_in_time"), rf)
    centre = (g.circ_rho - g.grid_x_rho / (g.grid - 10.5)).median()
    first = np.isclose(g.circ_rho, centre, atol=1e-12)
    print("first-visit rows", first.sum(), "of", len(g), "| 2020-2026:", (first & (g.year >= 2020)).sum())
    variants = {
        "all point-in-time (pre-registered)": p,
        "team_dnf10 fill from all seasons": p.assign(team_dnf10=g.team_dnf10),
        "circ_rho fill and centre from all seasons": p.assign(circ_rho=g.circ_rho, grid_x_rho=g.grid_x_rho),
        "point-in-time fills; centre fixed (all-season value)": p.assign(grid_x_rho=(p.grid - 10.5) * (p.circ_rho - centre)),
    }
    rows = []
    for name, t in variants.items():
        d = backtest(Mo.model_a(), t, range(2020, 2026), shuffle=False, quiet=True)
        rows.append({"variant": name, "A_logloss_2020_2025": round(d.logloss.mean(), 4),
                     "A_MAE_2020_2025": round(d.abs_err.mean(), 4)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "step5_constant_attribution.csv", index=False)


if __name__ == "__main__":
    main()
