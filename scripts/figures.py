"""Step 5 figures, from the cached backtests (run scripts/step5.py first).

    python scripts/figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from f1pred import metrics as M

CACHE, FIG = ROOT / "results" / "cache", ROOT / "figures"
INK, MUTED, GRID = "#1f2933", "#6b7280", "#e5e7eb"
COLORS = {"Model C": "#2563eb", "Model A": "#d97706", "Grid order": "#6b7280"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def load(k):
    return pd.read_pickle(CACHE / f"{k}.pkl")


def by_season(a, b, years):
    rows = []
    for y in years:
        d = M.paired_diff(a[a.year == y], b[b.year == y])
        rows.append((y, d["logloss_diff"], d["logloss_lo"], d["logloss_hi"], d["MAE_diff"], d["MAE_lo"], d["MAE_hi"]))
    return pd.DataFrame(rows, columns=["year", "ll", "ll_lo", "ll_hi", "mae", "mae_lo", "mae_hi"])


def fig_season(A, C):
    s = by_season(C, A, range(2020, 2027))
    pooled = M.paired_diff(C, A)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(s))
    ax.axhline(0, color=INK, lw=1)
    ax.errorbar(x, s.ll, yerr=[s.ll - s.ll_lo, s.ll_hi - s.ll], fmt="o", color=COLORS["Model C"], capsize=3)
    ax.errorbar([len(s) + 0.6], [pooled["logloss_diff"]],
                yerr=[[pooled["logloss_diff"] - pooled["logloss_lo"]], [pooled["logloss_hi"] - pooled["logloss_diff"]]],
                fmt="D", color=INK, capsize=3)
    ax.set_xticks(list(x) + [len(s) + 0.6], [str(y) for y in s.year] + ["2020-26"])
    ax.set_ylabel("Log loss, Model C minus Model A")
    ax.set_title("Model C has lower log loss than Model A (negative = C better)", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "c_minus_a_by_season.png", dpi=200)


def fig_reliability(res, event="podium", k=3):
    edges = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    for name, d in res.items():
        p, y = d[f"p_{event}"].to_numpy(), (d.place <= k).to_numpy(int)
        idx = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
        pts = [(p[idx == b].mean(), y[idx == b].mean(), (idx == b).sum()) for b in range(len(edges) - 1) if (idx == b).sum() >= 20]
        px, py, _n = map(np.array, zip(*pts))
        ax.plot(px, py, "o-", color=COLORS[name], label=name, ms=4, lw=1.4)
    ax.set_xlabel(f"Predicted P({event})")
    ax.set_ylabel("Observed share")
    ax.set_title(f"{event.capitalize()} calibration, 2020-2026", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / f"reliability_{event}.png", dpi=200)


def fig_vs_grid(res, grid):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2))
    for ax, (m, lab) in zip(axes, [("MAE", "MAE (places)"), ("logloss", "Log loss")]):
        names = list(res)
        for i, name in enumerate(names):
            d = M.paired_diff(res[name], grid)
            ax.errorbar(d[f"{m}_diff"], i, xerr=[[d[f"{m}_diff"] - d[f"{m}_lo"]], [d[f"{m}_hi"] - d[f"{m}_diff"]]],
                        fmt="o", color=COLORS.get(name, INK), capsize=3)
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_xlabel(f"{lab}, minus grid order")
    fig.suptitle("Both models beat the grid baseline, 2020-2026 (negative = better)", x=0.02, ha="left",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "vs_grid.png", dpi=200)


def main():
    FIG.mkdir(exist_ok=True)
    A, C, G = load("A"), load("C"), load("grid")
    fig_season(A, C)
    fig_reliability({"Model C": C, "Model A": A, "Grid order": G}, "podium", 3)
    fig_reliability({"Model C": C, "Model A": A, "Grid order": G}, "points", 10)
    fig_vs_grid({"Model C": C, "Model A": A}, G)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
