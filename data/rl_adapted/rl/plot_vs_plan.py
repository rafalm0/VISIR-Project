"""Compare all routers against the baseline to beat (the plan made on the weather known at departure).

    python data/rl_adapted/rl/plot_vs_plan.py [--config config_sailboat.yaml]

Baseline (common.BASELINE): for the ferry the departure-time Dijkstra plan followed open loop
("initial_condition"); for the sailboat the same plan re-planned only when its next edge cannot
be sailed ("replan_when_blocked"), because the strict plan usually cannot be completed.
The oracle (time-dependent Dijkstra with perfect knowledge of the future weather) is the
realistic upper bound.

    saving_vs_plan (%) = 100 * (cost_plan - cost_method) / cost_plan      (per voyage)

Cost = CO2 (ferry) or sailing time (sailboat). A saving exists only for voyages on which both
the plan and the method reach the port; methods that arrive on fewer than 90 % of the plan's
voyages are listed in the table but not drawn.

Inputs : test_results.parquet (evaluate.py), controllers.parquet (run_controllers.py), splits.csv
Outputs: fig_savings_vs_departure_plan.png, savings_vs_departure_plan.csv   (in the runs directory)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASELINE, COST, COST_LABEL, COST_UNIT, RUNS, add_config_argument

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLOR = {"oracle": "#1f4e9c", "mpc_persistence": "#1b8a6b", "ppo": "#c2185b", "bc_dagger": "#8a6bb1",
         "dist": "#999999", "initial_condition": "#b9770e", "replan_when_blocked": "#b9770e", "plan": "#e08a1e"}
LABEL = {"oracle": "Oracle (upper bound)", "mpc_persistence": "MPC (persistence)", "ppo": "PPO (RL)",
         "bc_dagger": "Imitation (BC)", "dist": "Least distance", "initial_condition": "Plan, never re-planned",
         "replan_when_blocked": "Plan, re-planned when blocked"}
PORT = {"ITPTO": "Porto Torres", "FRTLN": "Toulon", "GRMON": "Monemvasia", "TRMRM": "Marmaris"}
ORDER = ["dist", "initial_condition", "bc_dagger", "mpc_persistence", "ppo", "oracle"]


def savings_vs_plan(results):
    """Per-voyage cost table (NaN = port not reached) and saving vs the plan (%), one column per method."""
    cost = results.pivot_table(index=["atd", "start"], columns="method", values=COST)
    plan = cost[BASELINE]
    saving = 100 * cost.rsub(plan, axis=0).div(plan, axis=0)
    return cost, saving.drop(columns=BASELINE)


def bootstrap_ci(x, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x)).mean() for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])


def summary_table(sets):
    rows = []
    for name, (cost, saving) in sets.items():
        n_plan = int(cost[BASELINE].notna().sum())
        for method in saving.columns:
            x = saving[method].dropna().values           # voyages on which plan and method both arrive
            lo, hi = bootstrap_ci(x)
            rows.append(dict(set=name, method=method, n_voyages=len(cost), n_plan_arrived=n_plan, n=len(x),
                             mean_saving_pct=x.mean(), ci_lo=lo, ci_hi=hi, median=np.median(x), max=x.max(),
                             pct_better=100 * (x > 1e-9).mean(), pct_worse=100 * (x < -1e-9).mean(),
                             saving_total=(cost[BASELINE] - cost[method]).sum()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    add_config_argument(parser)
    parser.add_argument("--scatter-method", default="ppo", choices=["ppo", "bc_dagger", "mpc_persistence"],
                        help="method shown per voyage in panel b")
    shown = parser.parse_args().scatter_method
    shown_name = LABEL[shown].split(" (")[0]

    test_cost, test_saving = savings_vs_plan(pd.read_parquet(RUNS / "test_results.parquet"))
    year_cost, year_saving = savings_vs_plan(pd.read_parquet(RUNS / "controllers.parquet"))
    summary = summary_table({"test": (test_cost, test_saving), "year": (year_cost, year_saving)})
    summary.round(4).to_csv(RUNS / "savings_vs_departure_plan.csv", index=False)
    print(summary.round(3).to_string())
    plan_label = "departure-time plan" if BASELINE == "initial_condition" else "plan re-planned when blocked"

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1.05, 1, 1.3], wspace=0.38))

    # (a) mean saving with bootstrap CI, test voyages (methods that arrive on >= 90 % of the plan's voyages)
    ax = axes[0]
    test_rows = summary[summary.set == "test"].set_index("method")
    order = [m for m in ORDER if m in test_rows.index and test_rows.loc[m, "n"] >= 0.9 * test_rows.loc[m, "n_plan_arrived"]]
    for i, m in enumerate(order):
        r = test_rows.loc[m]
        ax.errorbar(r.mean_saving_pct, i, xerr=[[r.mean_saving_pct - r.ci_lo], [r.ci_hi - r.mean_saving_pct]],
                    fmt="o", ms=8, color=COLOR[m], elinewidth=3, capsize=0, zorder=3)
        ax.text(r.mean_saving_pct, i + 0.22, f"{r.mean_saving_pct:+.2f} %", ha="center", va="bottom",
                fontsize=9, color=COLOR[m])
    ax.axvline(0, color=COLOR["plan"], lw=1.5)
    ax.axvline(test_rows.loc["oracle"].mean_saving_pct, color=COLOR["oracle"], ls="--", lw=1, zorder=1)
    ax.set_yticks(range(len(order)), [LABEL[m] for m in order], fontsize=9.5)
    ax.set_ylim(-0.6, len(order) - 0.35)
    span = test_rows.loc[order, "ci_hi"].max() - min(0.0, test_rows.loc[order, "ci_lo"].min())
    ax.set_xlim(min(0.0, test_rows.loc[order, "ci_lo"].min()) - 0.12 * span, test_rows.loc[order, "ci_hi"].max() + 0.12 * span)
    ax.text(-0.015 * span, -0.55, "plan", color=COLOR["plan"], fontsize=9, ha="right", va="bottom")
    ax.set_xlabel(f"Mean {COST_LABEL} saving vs {plan_label} (%)")
    ax.set_title(f"Test weeks, {int(test_rows.n.max())} voyages (mean, 95 % CI)", loc="left", fontsize=10.5)

    # (b) per test voyage: saving of one method against the oracle saving
    ax = axes[1]
    pairs = test_saving[["oracle", shown]].dropna()
    for i, (start, sub) in enumerate(pairs.groupby(level="start", sort=False)):
        arrival = [p for p in PORT if p in set(pairs.index.get_level_values("start")) and p != start][0]
        filled = i == 0
        ax.scatter(sub["oracle"], sub[shown], marker="o" if filled else "s", s=24, color=COLOR[shown],
                   alpha=0.55 if filled else 0.9, facecolors=COLOR[shown] if filled else "none",
                   label=f"{PORT[start]} → {PORT[arrival]}")
    lim = 1.08 * pairs["oracle"].max()
    low = min(-0.09 * lim, 1.15 * pairs[shown].min())
    ax.plot([0, lim], [0, lim], color=COLOR["oracle"], ls="--", lw=1)
    ax.text(0.52 * lim, 0.66 * lim, "oracle bound (y = x)", color=COLOR["oracle"], rotation=37, fontsize=8.5)
    ax.axhline(0, color=COLOR["plan"], lw=1.5)
    ax.text(0.98 * lim, -0.02 * lim, "plan", color=COLOR["plan"], fontsize=9, ha="right", va="top")
    ax.set_xlim(-0.03 * lim, lim)
    ax.set_ylim(low, lim)
    ax.set_xlabel(f"Oracle {COST_LABEL} saving vs plan (%)")
    ax.set_ylabel(f"{shown_name} {COST_LABEL} saving vs plan (%)")
    n_better, n_worse = (pairs[shown] > 1e-9).sum(), (pairs[shown] < -1e-9).sum()
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, alignment="left", title_fontsize=8.5,
              title=f"{shown_name} beats plan on {n_better}/{len(pairs)},\nloses on {n_worse}/{len(pairs)}")
    ax.set_title("Per test voyage", loc="left", fontsize=10.5)

    # (c) cumulative saving over the whole year (controllers only; PPO is evaluated on the test weeks)
    ax = axes[2]
    year = year_cost.copy()
    year["date"] = pd.to_datetime(year.index.get_level_values("atd"), format="%Y%m%d_%H%M")
    for m in ["oracle", "mpc_persistence", "dist"]:
        saved = (year[BASELINE] - year[m]).fillna(0.0).groupby(year["date"]).sum().cumsum()
        if year[m].notna().sum() >= 0.9 * year[BASELINE].notna().sum():
            ax.plot(saved.index, saved.values, color=COLOR[m], lw=1.5 if m == "dist" else 2, label=LABEL[m])
    splits = pd.read_csv(RUNS / "splits.csv")
    test_dates = pd.to_datetime(splits.loc[splits.split == "test", "atd"], format="%Y%m%d_%H%M")
    for i, d in enumerate(sorted(test_dates)):
        ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color="0.85", lw=0, zorder=0,
                   label="test departures" if i == 0 else None)
    ax.axhline(0, color=COLOR["plan"], lw=1.5, label=plan_label.capitalize())
    ax.set_ylabel(f"Cumulative {COST_LABEL} saved vs plan ({COST_UNIT})")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"))
    ax.set_xlabel("Departure date (2022), both directions")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    ax.set_title(f"Whole year, {int(year[BASELINE].notna().sum())} voyages", loc="left", fontsize=10.5)

    for ax, letter in zip(axes, "abc"):
        ax.text(-0.02, 1.03, letter, transform=ax.transAxes, fontweight="bold", fontsize=13, ha="right", va="bottom")
        ax.spines[["top", "right"]].set_visible(False)
    out = RUNS / "fig_savings_vs_departure_plan.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
