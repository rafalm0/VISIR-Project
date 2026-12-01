"""When does each router pay off? Results as a function of how far the ship sees the weather.

    python data/rl_adapted/rl/visibility_summary.py [--config config_sailboat.yaml]

Inputs (base output directory of the configuration):
    visibility_sweep.parquet                 run_visibility_sweep.py: non-learning controllers, whole year
    visibility_<v>/test_results.parquet      evaluate.py --visibility <v>: all methods on the test weeks
    test_results.parquet                     the same for full visibility (v = 1)
Outputs:
    visibility_year.csv    per (visibility, method), all voyages of the year, non-learning controllers
    visibility_test.csv    per (visibility, method), test weeks, including the two networks
    fig_visibility.png     both tables as curves

Columns
    above_oracle_pct     mean over voyages of 100 * (cost / cost_oracle - 1)
    saving_pct           mean over voyages of 100 * (cost_baseline - cost) / cost_baseline, where the
                         baseline is the departure-time plan at the SAME visibility (for the ferry
                         the plan does not depend on the visibility; the sailboat's re-plans do)
    ahead_of_mpc_pp      mean over voyages of 100 * (cost_MPC - cost) / cost_oracle: by how many
                         percentage points of the oracle's cost the method beats MPC at the same visibility
    ahead_of_blend_pp    the same against the blend of MPC and the plan (tune_trust.py), where it exists:
                         for PPO this is what gradient training added to its starting point
    mean_legs            (whole-year table) mean number of edges per voyage
    *_lo, *_hi           95 % bootstrap interval; departures are resampled, both directions of a
                         departure stay together (they share the weather), 2,000 times
Only voyages on which the oracle, the baseline, MPC and the method all reach the port are averaged;
`reached` is the share of the voyages with an oracle route on which the method arrives.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find common.py next to this file
from common import BASE_RUNS, BASELINE, COST, COST_LABEL, add_config_argument, runs_dir

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from env import RoutingEnv
from evaluation import KEYS

LABEL = {"dist": "Least distance", "initial_condition": "Departure-time plan, never re-planned",
         "replan_when_blocked": "Departure-time plan, re-planned when blocked",
         "mpc_persistence": "MPC (persistence)", "blend": "Blend of MPC and plan (tuned)",
         "bc_dagger": "Imitation (BC + DAgger)", "ppo": "PPO (RL)",
         "oracle": "Oracle (perfect information)"}
COLOR = {"dist": "#999999", "initial_condition": "#e08a1e", "replan_when_blocked": "#e08a1e",
         "mpc_persistence": "#1b8a6b", "blend": "#8a8f1c", "bc_dagger": "#8a6bb1", "ppo": "#c2185b"}
MARKER = {"dist": "x", "initial_condition": "s", "replan_when_blocked": "s", "mpc_persistence": "o",
          "blend": "v", "bc_dagger": "D", "ppo": "^"}


def bootstrap(values, atds, n_boot=2000, seed=0):
    """95 % interval of the mean of `values`, resampling departures (`atds`) with replacement."""
    groups = pd.Series(values).groupby(np.asarray(atds))
    sums, counts = groups.sum().values, groups.count().values
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return np.percentile(means, [2.5, 97.5])


def rows_for(wide, visibility, methods):
    """Summary rows of one visibility. `wide`: one row per voyage, one cost column per method (NaN = not arrived)."""
    wide = wide[wide["oracle"].notna()]
    rows = []
    for method in methods:
        d = wide.dropna(subset=[BASELINE, "mpc_persistence", method])
        atds = d.index.get_level_values("atd")
        row = dict(visibility=visibility, method=method, n=len(wide), reached=wide[method].notna().mean(),
                   n_compared=len(d), mean_cost=d[method].mean())
        for name, values in [("above_oracle_pct", 100 * (d[method] / d["oracle"] - 1)),
                             ("saving_pct", 100 * (d[BASELINE] - d[method]) / d[BASELINE]),
                             ("ahead_of_mpc_pp", 100 * (d["mpc_persistence"] - d[method]) / d["oracle"])]:
            lo, hi = bootstrap(values.values, atds)
            row.update({name: values.mean(), f"{name}_lo": lo, f"{name}_hi": hi})
        if "blend" in d.columns and d["blend"].notna().any():      # by how much the method beats the untrained blend
            both = d.dropna(subset=["blend"])
            values = 100 * (both["blend"] - both[method]) / both["oracle"]
            lo, hi = bootstrap(values.values, both.index.get_level_values("atd"))
            row.update(ahead_of_blend_pp=values.mean(), ahead_of_blend_pp_lo=lo, ahead_of_blend_pp_hi=hi)
        row.update(better_than_mpc=int((d[method] < d["mpc_persistence"] - 1e-9).sum()),
                   worse_than_mpc=int((d[method] > d["mpc_persistence"] + 1e-9).sum()))
        rows.append(row)
    return rows


def year_table(sweep):
    fixed_rows = sweep[sweep.visibility.isna()]
    fixed = fixed_rows.pivot(index=KEYS, columns="method", values=COST)
    rows = []
    for visibility, part in sweep[sweep.visibility.notna()].groupby("visibility"):
        wide = fixed.join(part.pivot(index=KEYS, columns="method", values=COST))
        new = rows_for(wide, visibility, [m for m in ["dist", "initial_condition", "replan_when_blocked", "mpc_persistence"]
                                          if m in wide.columns])
        both = pd.concat([fixed_rows, part])
        legs = both[both.reached_port].groupby("method").n_legs.mean()       # edges per voyage, arrived voyages
        rows += [dict(row, mean_legs=legs[row["method"]]) for row in new]
    return pd.DataFrame(rows)


def test_table(visibilities):
    rows = []
    for visibility in visibilities:
        results = pd.read_parquet(runs_dir(visibility) / "test_results.parquet")
        wide = results.pivot(index=KEYS, columns="method", values=COST)
        rows += rows_for(wide, visibility, [m for m in ["dist", "initial_condition", "replan_when_blocked",
                                                        "mpc_persistence", "blend", "bc_dagger", "ppo"] if m in wide.columns])
    return pd.DataFrame(rows)


def draw(year, test, span_nm, path):
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw=dict(wspace=0.27, width_ratios=[1.45, 1, 1]))

    def panel(ax, table, column, methods, ylabel, title):
        grid = sorted(table.visibility.unique())
        position = {v: i for i, v in enumerate(grid)}          # evenly spaced: the grid is denser near 0
        shown = [m for m in methods if not table[(table.method == m) & (table.reached >= 0.9)].empty]
        for k, method in enumerate(shown):
            d = table[(table.method == method) & (table.reached >= 0.9)].sort_values("visibility")
            x = np.array([position[v] for v in d.visibility]) + 0.08 * (k - (len(shown) - 1) / 2)
            ax.errorbar(x, d[column], yerr=[d[column] - d[f"{column}_lo"], d[f"{column}_hi"] - d[column]],
                        color=COLOR[method], marker=MARKER[method], ms=5, lw=1.6, capsize=2.5, label=LABEL[method])
        ax.set_xticks(range(len(grid)))
        ax.set_xticklabels([f"{v:g}\n{v * span_nm:.0f}" for v in grid], fontsize=8.5)
        ax.set_xlabel("visibility (second row: range in nautical miles)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", color="#e3e3e3", lw=0.7)

    panel(axes[0], year, "above_oracle_pct", ["dist", BASELINE, "mpc_persistence"], f"{COST_LABEL} above the oracle (%)",
          f"a  Whole year ({int(year.n.max())} voyages), non-learning controllers")
    panel(axes[1], test, "above_oracle_pct", [BASELINE, "mpc_persistence", "blend", "ppo", "bc_dagger"],
          f"{COST_LABEL} above the oracle (%)", f"b  Test weeks ({int(test.n.max())} voyages), all methods")
    panel(axes[2], test, "ahead_of_mpc_pp", [BASELINE, "blend", "ppo", "bc_dagger"],
          "ahead of MPC (% of the oracle's cost)", "c  Test weeks: against MPC (above 0 = better)")
    axes[2].axhline(0, color=COLOR["mpc_persistence"], lw=1.2)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    entries = {}                                               # one legend for the three panels
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    fig.legend(entries.values(), entries.keys(), frameon=False, fontsize=9, loc="lower center", ncol=len(entries),
               bbox_to_anchor=(0.5, -0.06))
    fig.savefig(path, dpi=160, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser()
    add_config_argument(parser)
    parser.parse_args()
    sweep = pd.read_parquet(BASE_RUNS / "visibility_sweep.parquet")
    grid = sorted(sweep.visibility.dropna().unique())
    trained = [float(v) for v in grid if (runs_dir(v) / "test_results.parquet").exists()]
    year, test = year_table(sweep), test_table(trained)
    year.to_csv(BASE_RUNS / "visibility_year.csv", index=False)
    test.to_csv(BASE_RUNS / "visibility_test.csv", index=False)
    span_nm = RoutingEnv()._span_nm
    draw(year, test, span_nm, BASE_RUNS / "fig_visibility.png")
    show = ["visibility", "method", "reached", "n_compared", "mean_cost", "above_oracle_pct", "saving_pct",
            "saving_pct_lo", "saving_pct_hi", "ahead_of_mpc_pp", "ahead_of_mpc_pp_lo", "ahead_of_mpc_pp_hi",
            "better_than_mpc", "worse_than_mpc"]
    print(f"largest distance across the graph: {span_nm:.0f} nm; networks trained at visibility {trained}")
    print("WHOLE YEAR\n" + year[show].round(3).to_string(index=False))
    print("TEST WEEKS\n" + test[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
