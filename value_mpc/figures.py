"""Figures of the results (runs/figures/). Each function reads result files and draws one figure.

    python value_mpc/figures.py                 # all figures whose inputs exist
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import COST_LABEL, RUNS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import load_split
from evaluate import summary_table

FIGURES = RUNS / "figures"
COLOR = {"myopic": "#8c8c8c", "replan_when_blocked": "#e08a1e", "trend_mpc": "#7a8fa6",
         "mpc_persistence": "#1b8a6b", "learned": "#c2185b", "oracle": "#1f4e9c"}
LABEL = {"myopic": "Myopic rule (best speed towards the port)",
         "replan_when_blocked": "Departure plan, re-planned when blocked",
         "mpc_persistence": "MPC, weather assumed to persist",
         "oracle": "Oracle (knows the future weather)"}


def style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 9, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 300})


def trend_label(name):
    lookback, horizon = name.replace("trend_mpc_", "").split("_")
    return f"MPC on the {lookback[:-1]} h trend, extrapolated {horizon[:-1]} h"


def interval_rows(ax, table, rows):
    """Horizontal dots with 95 % intervals; `rows` = [(label, method, colour)] from top to bottom."""
    table = table.set_index("method")
    for y, (label, method, colour) in enumerate(reversed(rows)):
        r = table.loc[method]
        ax.plot([r.above_oracle_pct_lo, r.above_oracle_pct_hi], [y, y], color=colour, lw=3, alpha=0.45,
                solid_capstyle="round")
        ax.plot(r.above_oracle_pct, y, "o", color=colour, ms=7)
        ax.annotate(f"{r.above_oracle_pct:.1f} %", (r.above_oracle_pct_hi, y), xytext=(6, 0),
                    textcoords="offset points", va="center", color=colour, fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _, _ in reversed(rows)])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.axvline(0, color=COLOR["oracle"], lw=1.5)
    ax.set_xlim(-0.3, 1.16 * table.loc[[method for _, method, _ in rows], "above_oracle_pct_hi"].max())
    ax.tick_params(axis="y", length=0)


def controllers_over_the_year():
    """Cost above the oracle of the controllers without learning, all voyages of 2022."""
    results = pd.read_parquet(RUNS / "controllers.parquet")
    year = summary_table(results)
    trends = year[year.method.str.startswith("trend_mpc")].sort_values("above_oracle_pct")
    rows = [(LABEL["myopic"], "myopic", COLOR["myopic"]),
            (LABEL["replan_when_blocked"], "replan_when_blocked", COLOR["replan_when_blocked"])]
    rows += [(trend_label(m), m, COLOR["trend_mpc"]) for m in trends.method.iloc[[1, 0]]]
    rows += [(LABEL["mpc_persistence"], "mpc_persistence", COLOR["mpc_persistence"])]
    style()
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    interval_rows(ax, year, rows)
    ax.text(0.12, -0.5, "oracle", color=COLOR["oracle"], fontsize=8, va="bottom")
    ax.set_xlabel(f"{COST_LABEL} above the oracle (%, lower is better)")
    fig.suptitle("Planning ahead halves the loss of the departure plan; extrapolating the trend makes it worse",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "controllers_year.png")
    return FIGURES / "controllers_year.png", int(year.n.max())


def test_weeks():
    """Cost above the oracle of every controller on the held-out test weeks (final_test.py)."""
    table = pd.read_csv(RUNS / "test_table.csv")
    trend = table.method[table.method.str.startswith("trend_mpc")].iloc[0]
    forecast = table.method[table.method.str.startswith("forecast_mpc")]
    rows = [(LABEL["myopic"], "myopic", COLOR["myopic"]),
            (LABEL["replan_when_blocked"], "replan_when_blocked", COLOR["replan_when_blocked"]),
            (trend_label(trend), trend, COLOR["trend_mpc"])]
    if len(forecast):
        rows.append(("MPC on a forecast from the usual weather", forecast.iloc[0], COLOR["trend_mpc"]))
    rows.append((LABEL["mpc_persistence"], "mpc_persistence", COLOR["mpc_persistence"]))
    for method, label in [("learned_value_no_history", "MPC + learned correction, no history features"),
                          ("learned_value_rollout", "MPC + learned correction, rollout targets"),
                          ("learned_value", "MPC + learned correction (hindsight targets)")]:
        if method in set(table.method):
            rows.append((label, method, COLOR["learned"]))
    if "rollout_bound" in set(table.method):
        rows.append(("Bound: one-step improvement of MPC, future known", "rollout_bound", COLOR["oracle"]))
    style()
    fig, ax = plt.subplots(figsize=(7.0, 0.42 * len(rows) + 0.9))
    interval_rows(ax, table, rows)
    ax.text(0.12, -0.5, "oracle", color=COLOR["oracle"], fontsize=8, va="bottom")
    ax.set_xlabel(f"{COST_LABEL} above the oracle (%, lower is better)")
    fig.suptitle("Held-out test weeks: learned corrections move MPC by a few tenths of a per cent;\n"
                 "knowing the future would halve its loss", x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "test_weeks.png")
    return FIGURES / "test_weeks.png", int(table.n.max())


def weight_of_the_correction():
    """Validation weeks: gain over MPC as a function of lam, for the network of every aggregation round."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, (tag, title) in zip(axes, [("full", "hindsight targets"), ("rollout", "rollout targets")]):
        history = pd.read_csv(RUNS / f"learning_{tag}.csv")
        shades = plt.cm.RdPu([0.35, 0.55, 0.75, 0.95])
        for r, shade in zip(history["round"], shades):
            table = pd.read_csv(RUNS / "eval" / f"val_{tag}_r{r}.csv")
            learned = table[table.method.str.contains("@")].copy()
            learned["checkpoint"] = learned.method.str.split("@").str[0]
            learned["lam"] = learned.method.str.split("@").str[1].astype(float)
            best = learned.groupby("checkpoint").above_oracle_pct.min().idxmin()     # best checkpoint of the round
            d = learned[learned.checkpoint == best].sort_values("lam")
            d = d[d.lam <= 1.5]
            ax.plot(d.lam, d.ahead_of_mpc_pp, "-o", color=shade, ms=3.5, lw=1.4, label=f"round {r}")
        ax.axhline(0, color=COLOR["mpc_persistence"], lw=1.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel("weight of the learned correction, λ")
        ax.set_xticks([0.25, 0.5, 0.75, 1.0, 1.5])
        ax.margins(0.06)
    axes[0].text(1.5, 0.08, "MPC with persistence", color=COLOR["mpc_persistence"], fontsize=8, ha="right", va="bottom")
    axes[0].set_ylabel("ahead of MPC (% of the oracle's time)\nhigher is better")
    axes[1].legend(frameon=False, loc="lower left")
    fig.suptitle("Validation weeks: a small weight of the learned correction is harmless, the full correction hurts",
                 x=0.01, ha="left", fontsize=9)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.84, bottom=0.17)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "weight_of_the_correction.png")
    return FIGURES / "weight_of_the_correction.png"


if __name__ == "__main__":
    for figure, needs in [(controllers_over_the_year, "controllers.parquet"), (test_weeks, "test_table.csv"),
                          (weight_of_the_correction, "learning_rollout.csv")]:
        if (RUNS / needs).exists():
            print(figure())
