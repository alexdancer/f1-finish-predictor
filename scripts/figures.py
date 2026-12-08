"""Step 5 figures, from the cached backtests (run scripts/step5.py first) and, for the
figures answering the instructor's comments, results/explain_*.csv (scripts/explain.py).

    python scripts/figures.py
"""

from __future__ import annotations

import sys
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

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


def _box(ax, x, y, w, h, title, lines, face="#f8fafc", edge=MUTED):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=face, ec=edge, lw=1))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8.6, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 5.6, "\n".join(lines), ha="center", va="top", fontsize=7.4, color=INK, linespacing=1.35)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.1, "shrinkA": 0, "shrinkB": 0})


def fig_model_c_diagram():
    """Model C: two pipelines, each turning the inputs into a driver x place table; the two
    tables are averaged."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")
    tree, lin = "#eff6ff", "#fff7ed"
    h, top, bot = 13, 26, 5  # box height and the two rows' bottom edges
    _box(ax, 0.5, 9, 14.5, 26, "Inputs", ["known after", "qualifying:", "grid, qualifying", "and practice gaps,",
                                          "recent form,", "standings, circuit", "", "+ 3 driver and", "team ratings",
                                          "(Kalman filter)"])
    cols = [(19, 17), (40, 19), (63, 12)]
    rows = [(top, tree, [("Strength", ["10 XGBoost rankers,", "pairwise loss,", "16 inputs + 3 ratings"]),
                         ("Race-day luck", ["lopsided: easy to lose places,", "hard to gain them;", "size fitted on last 3 seasons"]),
                         ("Place table", ["computed", "exactly"])]),
            (bot, lin, [("Strength", ["weighted sum of", "14 inputs (ratings", "replace short-term form)"]),
                        ("Race-day luck", ["lopsided, plus a chaos factor:", "some races are more random;", "tuned on last 3 seasons"]),
                        ("Place table", ["5,000", "simulated races"])])]
    for y, face, boxes in rows:
        for (x, w), (title, lines) in zip(cols, boxes):
            _box(ax, x, y, w, h, title, lines, face=face)
        for (x0, w0), (x1, _) in pairwise(cols):
            _arrow(ax, x0 + w0 + 0.4, y + h / 2, x1 - 0.4, y + h / 2)
        _arrow(ax, 15.4, 22, 18.6, y + h / 2)
    ax.text(19, top + h + 1.6, "Pipeline 1: trees (extends Model A)", fontsize=8.6, color="#1d4ed8", weight="bold")
    ax.text(19, bot + h + 1.6, "Pipeline 2: linear (extends Model B)", fontsize=8.6, color="#c2410c", weight="bold")
    _box(ax, 79, 15.5, 9, 15, "Average", ["the two", "tables,", "50/50"], face="#f1f5f9")
    for y in (top, bot):
        _arrow(ax, 75.4, y + h / 2, 78.6, 23)
    _box(ax, 91, 13.5, 8.5, 19, "Output", ["each car's", "chance of", "every place;", "order = sort", "by expected", "place"],
         face="#f1f5f9")
    _arrow(ax, 88.4, 23, 90.6, 23)
    ax.text(0.5, 1.2, "Each pipeline also has its own retirement model (logistic regression), "
            "which sets every car's chance of not finishing.", fontsize=7.4, color=MUTED)
    ax.set_title("Model C: two ways of turning the same inputs into a table of finishing chances, averaged",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "model_c_diagram.png", dpi=200)


def fig_shap_importance(imp: pd.DataFrame, k: int = 8):
    top = imp.head(k)
    rest = imp.iloc[k:]
    labels = list(top.label) + [f"The other {len(rest)} inputs"]
    share = list(top.share) + [rest.share.sum()]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, share, color=[COLORS["Model A"]] * k + [MUTED], height=0.62)
    for yi, s in zip(y, share):
        ax.text(s + 0.004, yi, f"{s:.0%}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Share of Model A's total SHAP (mean absolute value)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_title("What Model A's trees use most, 2020-2026 test seasons", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "model_a_shap_importance.png", dpi=200)


def fig_grid_effect(curve: pd.DataFrame):
    c = curve[curve.rows >= 20]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    b = np.polyfit(c.grid, c.shap_grid_all, 1, w=np.sqrt(c.rows))
    xs = np.array([c.grid.min(), c.grid.max()])
    ax.plot(xs, b[1] + b[0] * xs, ls="--", color=MUTED, lw=1.2, label="Best straight line (all a linear model can do)")
    ax.plot(c.grid, c.shap_grid_all, "o-", color=COLORS["Model A"], ms=4, lw=1.4, label="Model A's trees")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(1, int(c.grid.max()) + 1, 2))
    ax.set_xlabel("Grid slot")
    ax.set_ylabel("Effect on Model A's score (SHAP)\npositive = pushes the car forward")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("A grid slot's value is a curve: steep at the front, flat from about 14th back",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "model_a_grid_effect.png", dpi=200)


def fig_back_of_grid(bog: pd.DataFrame):
    d = bog[bog.group == "top-3 team"].set_index("model")
    order = ["Grid order (baseline)", "Qualifying order", "Model B", "Model A", "Model C"]
    names = {"Grid order (baseline)": "Grid order"}
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    real = d.real_place.iloc[0]
    ax.axvline(real, color=INK, lw=1.2)
    ax.text(real + 0.15, -0.72, f"real average finish: {real:.1f}", fontsize=8, color=INK, va="bottom")
    for i, m in enumerate(order[::-1]):
        col = COLORS.get(m, "#7c3aed" if m == "Model B" else MUTED)
        x = d.loc[m, "predicted_place"]
        ax.plot(x, i, "o", color=col, ms=7)
        ax.text(x, i + 0.2, f"{x:.1f}", fontsize=8, color=INK, ha="center", va="bottom")
    ax.set_yticks(range(len(order)), [names.get(m, m) for m in order[::-1]])
    ax.set_ylim(-0.8, len(order) - 0.3)
    ax.set_xlim(7, 20)
    ax.set_xlabel("Average predicted finishing place")
    n, races = int(d.driver_rows.iloc[0]), int(d.races.iloc[0])
    ax.set_title(f"Top-3 teams starting 16th or lower ({n} cars, {races} races, 2020-2026):\n"
                 "the linear Model B predicts the recovery almost as well as Model A", loc="left", fontsize=10,
                 color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "back_of_grid.png", dpi=200)


def fig_rps_example(n: int = 20, place: int = 5):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    k = np.arange(1, n + 1)
    real = (k >= place).astype(float)
    for ax, guess, title in zip(axes, (6, 15), ("Near miss: all probability on 6th", "Far miss: all probability on 15th")):
        pred = (k >= guess).astype(float)
        gap = int(((pred - real) ** 2)[:-1].sum())
        ax.fill_between(k, real, pred, step="post", color=COLORS["Model C"], alpha=0.18, lw=0)
        ax.step(k, real, where="post", color=INK, lw=1.5, label="Real: finished 5th")
        ax.step(k, pred, where="post", color=COLORS["Model C"], lw=1.5, ls="--", label="Predicted")
        ax.set_title(f"{title}\nRPS = {gap}/{n - 1} = {gap / (n - 1):.3f}", fontsize=9, color=INK, loc="left")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("Place k")
    axes[0].set_ylabel("Chance of finishing\nin place k or better")
    axes[0].legend(frameon=False, fontsize=8, loc="center right")
    fig.suptitle("RPS adds up the shaded gaps between the predicted and real staircases: further misses cost more",
                 x=0.02, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "rps_example.png", dpi=200)


def main():
    FIG.mkdir(exist_ok=True)
    A, C, G = load("A"), load("C"), load("grid")
    fig_season(A, C)
    fig_reliability({"Model C": C, "Model A": A, "Grid order": G}, "podium", 3)
    fig_reliability({"Model C": C, "Model A": A, "Grid order": G}, "points", 10)
    fig_vs_grid({"Model C": C, "Model A": A}, G)
    fig_model_c_diagram()
    fig_rps_example()
    res = ROOT / "results"
    if (res / "explain_shap_importance.csv").exists():
        fig_shap_importance(pd.read_csv(res / "explain_shap_importance.csv"))
        fig_grid_effect(pd.read_csv(res / "explain_grid_effect.csv"))
        fig_back_of_grid(pd.read_csv(res / "explain_back_of_grid.csv"))
    print("figures in", FIG)


if __name__ == "__main__":
    main()
