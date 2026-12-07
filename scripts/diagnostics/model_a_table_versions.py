"""Diagnostic: Model A on 2020-2025 for each F1DB version x constants mode x row order.

    python scripts/diagnostics/model_a_table_versions.py

Writes results/step5_model_a_attribution.csv. Needs F1DB v2026.19.0 (the Checkpoint 2 data):
set F1DB_V19 to its folder, or v2026.19.0 is downloaded like any other release.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from f1pred import data as D
from f1pred import models as Mo
from f1pred import ratings as R
from f1pred.evaluate import backtest


def main() -> None:
    rows = []
    for tag in ("v2026.19.0", "v2026.22.0"):
        path = os.environ.get("F1DB_V19") if tag == "v2026.19.0" else None
        db = D.F1DB(Path(path) if path else D.f1db_dir(tag))
        rf = R.rating_features(db)
        for const in ("global", "point_in_time"):
            t = R.add_ratings(D.build_table(db, 2006, constants=const), rf)
            for shuffle in (False, True):
                d = backtest(Mo.model_a(), t, range(2020, 2026), shuffle=shuffle, quiet=True)
                rows.append({"f1db": tag, "constants": const, "shuffled": shuffle,
                             "A_logloss_2020_2025": d.logloss.mean(), "A_MAE": d.abs_err.mean()})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(ROOT / "results" / "step5_model_a_attribution.csv", index=False)


if __name__ == "__main__":
    main()
