"""E0: does this package reproduce Checkpoint 2's 2020-2026 test predictions?

Runs on F1DB v2026.19.0 with Checkpoint 2's row order and compares with the cached
Checkpoint 2 predictions: Models A and C with the original ("global") constants, Model A
with other seeds (the noise floor, Proposal B3), and Models A and C with the 2006-2011
constants of Checkpoint 2's robustness run (the fix the write-up promised for Step 5).
Needs Checkpoint 2's cached test predictions (the model-search folder of the Checkpoint 2
archive; set CP2_MODEL_SEARCH, default ../ProjectCheckpoint2/model-search), which are not
part of this repository, so outside the team this check cannot be rerun; its output is
saved in results/e0_reproduce.txt. F1DB v2026.19.0: set F1DB_V19 to its folder, or it is
downloaded like any other release.

    python scripts/e0_reproduce.py
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from f1pred import data as D
from f1pred import metrics as M
from f1pred import models as Mo
from f1pred import ratings as R
from f1pred.evaluate import backtest

CP2 = Path(os.environ.get("CP2_MODEL_SEARCH", ROOT.parent / "ProjectCheckpoint2" / "model-search"))
BLEND = "combine_blend_XGB_pairwise_ratings_reverse_PL_layer_and_linear_reverse_PL_rolling_form_replaced_by_ratings_chaos_with_Gumbel_noise"
RUNS = [  # (label, model, constants, Checkpoint 2 cache file)
    ("Model A", Mo.model_a, "global", "A_LightGBM.pkl"),
    ("Model C", Mo.model_c, "global", f"{BLEND}.pkl"),
    ("Model A, other seeds", lambda: Mo.model_a(seed=1, sim_seed=1), "global", "A_LightGBM_other_seeds.pkl"),
    ("Model A, 2006-2011 constants", Mo.model_a, "2006_2011", "A_LightGBM_2006-2011_constants.pkl"),
    ("Model C, 2006-2011 constants", Mo.model_c, "2006_2011", f"{BLEND}_2006-2011_constants.pkl"),
]


def main() -> None:
    v19 = os.environ.get("F1DB_V19")
    db = D.F1DB(Path(v19) if v19 else D.f1db_dir("v2026.19.0"))
    rf = R.rating_features(db)
    tables = {c: R.add_ratings(D.build_table(db, 2006, 2026, constants=c), rf) for c in ("global", "2006_2011")}
    lines = []
    for name, make, constants, file in RUNS:
        new = backtest(make(), tables[constants], range(2020, 2027), shuffle=False)
        o = pickle.loads((CP2 / "cache" / "test" / file).read_bytes())["rows"]
        assert (o.index == new.index).all() and (o.driverId.values == new.driverId.values).all()
        so, sn = M.summarize(o), M.summarize(new)
        max_ll = np.abs(o.logloss.values - new.logloss.values).max()
        same_pred = (o.pred.values == new.pred.values).mean()
        lines.append(f"{name}: CP2 MAE {so['MAE']:.4f} logloss {so['logloss']:.4f} | package MAE {sn['MAE']:.4f} "
                     f"logloss {sn['logloss']:.4f} | max per-row logloss diff {max_ll:.2e} | "
                     f"same predicted place {same_pred:.1%}")
        print(lines[-1], flush=True)
    text = "\n".join(lines)
    print(text)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "e0_reproduce.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
