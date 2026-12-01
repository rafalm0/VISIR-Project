"""When does each router pay off? Results as a function of how wrong the forecast is (DESIGN.md, Section 13).

    python data/rl_adapted/rl/forecast_summary.py [--config config_sailboat.yaml]

The ship sees the current weather everywhere (visibility 1) and has a forecast with timing error
`forecast_noise` (forecast.py).
Inputs (base output directory of the configuration):
    controllers.parquet                      run_controllers.py: the controllers that ignore the forecast, whole year
    forecast_sweep.parquet                   run_forecast_sweep.py: MPC on the forecast, whole year, every noise level
    forecast_<noise>/test_results.parquet    evaluate.py --forecast-noise <noise>: all methods on the test weeks
    forecast_<noise>/trust_search.csv        tune_trust.py --trust forecast: the line search on the validation weeks
    forecast_<noise>/blend.pt, ppo_lr1e-3.pt the networks (for the trust in the forecast they ended with)
Outputs:
    forecast_year.csv    per (noise, method), all voyages of the year, controllers without a network
    forecast_test.csv    per (noise, method), test weeks, including the blend and PPO
    forecast_trust.csv   per noise: trust in the forecast chosen by the line search and learned by PPO
    fig_forecast.png     the three tables as curves

Columns
    above_oracle_pct            mean over voyages of 100 * (cost / cost_oracle - 1)
    saving_pct                  mean over voyages of 100 * (cost_baseline - cost) / cost_baseline (baseline: the
                                plan made with the weather at departure; it does not use the forecast)
    ahead_of_mpc_pp             mean over voyages of 100 * (cost_MPC_persistence - cost) / cost_oracle: by how many
                                percentage points of the oracle's cost the method beats MPC with persistence
    ahead_of_forecast_mpc_pp    the same against MPC on the forecast at the same noise
    ahead_of_blend_pp           the same against the blend (tune_trust.py): for PPO, what gradient training added
    *_lo, *_hi                  95 % bootstrap interval; departures are resampled, both directions of a departure
                                stay together (they share the weather), 2,000 times
Only voyages on which the oracle, the baseline, both MPCs and the method all reach the port are averaged;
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
import torch

from evaluation import KEYS
from visibility_summary import COLOR, LABEL, MARKER, bootstrap

LABEL = dict(LABEL, mpc_forecast="MPC (forecast)", blend="Blend of the two MPCs (tuned)")
COLOR = dict(COLOR, mpc_forecast="#2b6cb0")
MARKER = dict(MARKER, mpc_forecast="P")
REFERENCES = {"ahead_of_mpc_pp": "mpc_persistence", "ahead_of_forecast_mpc_pp": "mpc_forecast", "ahead_of_blend_pp": "blend"}
PPO_CHECKPOINT = "ppo_lr1e-3.pt"


def rows_for(wide, noise, methods):
    """Summary rows of one noise level. `wide`: one row per voyage, one cost column per method (NaN = not arrived)."""
    wide = wide[wide["oracle"].notna()]
    rows = []
    for method in methods:
        d = wide.dropna(subset=[BASELINE, "mpc_persistence", "mpc_forecast", method])
        row = dict(forecast_noise=noise, method=method, n=len(wide), reached=wide[method].notna().mean(),
                   n_compared=len(d), mean_cost=d[method].mean())
        measures = {"above_oracle_pct": (d, 100 * (d[method] / d["oracle"] - 1)),
                    "saving_pct": (d, 100 * (d[BASELINE] - d[method]) / d[BASELINE])}
        for name, reference in REFERENCES.items():
            if reference in d.columns and d[reference].notna().any():
                both = d.dropna(subset=[reference])
                measures[name] = (both, 100 * (both[reference] - both[method]) / both["oracle"])
        for name, (voyages, values) in measures.items():
            lo, hi = bootstrap(values.values, voyages.index.get_level_values("atd"))
            row.update({name: values.mean(), f"{name}_lo": lo, f"{name}_hi": hi})
        rows.append(row)
    return rows


def year_table(controllers, sweep):
    fixed = controllers.pivot(index=KEYS, columns="method", values=COST)
    rows = []
    for noise, part in sweep.groupby("forecast_noise"):
        wide = fixed.join(part.pivot(index=KEYS, columns="method", values=COST))
        new = rows_for(wide, noise, [m for m in ["dist", BASELINE, "mpc_persistence", "mpc_forecast"] if m in wide.columns])
        legs = pd.concat([controllers, part]).query("reached_port").groupby("method").n_legs.mean()
        rows += [dict(row, mean_legs=legs[row["method"]]) for row in new]
    return pd.DataFrame(rows)


def test_table(grid):
    rows = []
    for noise in grid:
        results = pd.read_parquet(runs_dir(1.0, noise) / "test_results.parquet")
        wide = results.pivot(index=KEYS, columns="method", values=COST)
        rows += rows_for(wide, noise, [m for m in ["dist", BASELINE, "mpc_persistence", "mpc_forecast", "blend", "ppo"]
                                       if m in wide.columns])
    return pd.DataFrame(rows)


def trust_table(grid):
    """Per noise level: the trust in the forecast after the line search and after PPO, and the line search itself."""
    rows, searches = [], []
    for noise in grid:
        folder = runs_dir(1.0, noise)
        search = pd.read_csv(folder / "trust_search.csv")
        searches.append(search.assign(forecast_noise=noise))
        row = dict(forecast_noise=noise)
        for name, file in [("blend", "blend.pt"), ("ppo", PPO_CHECKPOINT)]:
            if (folder / file).exists():
                state = torch.load(folder / file, map_location="cpu", weights_only=False)["state_dict"]
                row[f"forecast_trust_{name}"] = float(state["forecast_trust"])
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(searches, ignore_index=True)


def draw(year, test, trust, path):
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(wspace=0.25, width_ratios=[1.2, 1.2, 0.9]))
    grid = sorted(year.forecast_noise.unique())
    position = {noise: i for i, noise in enumerate(grid)}                  # evenly spaced: the grid doubles

    def panel(ax, table, methods, title):
        shown = [m for m in methods if not table[table.method == m].empty]
        for k, method in enumerate(shown):
            d = table[table.method == method].sort_values("forecast_noise")
            x = np.array([position[v] for v in d.forecast_noise]) + 0.07 * (k - (len(shown) - 1) / 2)
            ax.errorbar(x, d.above_oracle_pct, yerr=[d.above_oracle_pct - d.above_oracle_pct_lo,
                                                     d.above_oracle_pct_hi - d.above_oracle_pct],
                        color=COLOR[method], marker=MARKER[method], ms=5, lw=1.6, capsize=2.5, label=LABEL[method])
        ax.set_ylabel(f"{COST_LABEL} above the oracle (%)")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylim(bottom=0)

    panel(axes[0], year, [BASELINE, "mpc_persistence", "mpc_forecast"],
          f"a  Whole year ({int(year.n.max())} voyages), controllers without a network")
    panel(axes[1], test, [BASELINE, "mpc_persistence", "mpc_forecast", "blend", "ppo"],
          f"b  Test weeks ({int(test.n.max())} voyages), all methods")
    for column, method, label in [("forecast_trust_blend", "blend", "line search (validation weeks)"),
                                  ("forecast_trust_ppo", "ppo", "after PPO")]:
        if column in trust.columns:
            d = trust.dropna(subset=[column])
            axes[2].plot([position[v] for v in d.forecast_noise], d[column], color=COLOR[method], marker=MARKER[method],
                         ms=6, lw=1.6, ls="-" if method == "blend" else "none", label=label)
    axes[2].set_ylabel("trust in the forecast α")
    axes[2].set_title("c  Trust chosen (0 = MPC with persistence, 1 = MPC on the forecast)", loc="left", fontsize=10)
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.set_xticks(range(len(grid)))
        ax.set_xticklabels([f"{v:g}" for v in grid])
        ax.set_xlabel("forecast noise σ (timing error as a multiple of the lead time)")
        ax.grid(axis="y", color="#e3e3e3", lw=0.7)
    entries = {}                                                           # one legend for panels a and b
    for ax in axes[:2]:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    fig.legend(entries.values(), entries.keys(), frameon=False, fontsize=9, loc="lower center", ncol=len(entries),
               bbox_to_anchor=(0.42, -0.07))
    fig.savefig(path, dpi=160, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser()
    add_config_argument(parser)
    parser.parse_args()
    sweep = pd.read_parquet(BASE_RUNS / "forecast_sweep.parquet")
    controllers = pd.read_parquet(BASE_RUNS / "controllers.parquet")
    grid = [float(v) for v in sorted(sweep.forecast_noise.unique())]
    tested = [v for v in grid if (runs_dir(1.0, v) / "test_results.parquet").exists()]
    year, test = year_table(controllers, sweep), test_table(tested)
    trust, search = trust_table(tested)
    year.to_csv(BASE_RUNS / "forecast_year.csv", index=False)
    test.to_csv(BASE_RUNS / "forecast_test.csv", index=False)
    trust.to_csv(BASE_RUNS / "forecast_trust.csv", index=False)
    search.to_csv(BASE_RUNS / "forecast_trust_search.csv", index=False)
    draw(year, test, trust, BASE_RUNS / "fig_forecast.png")
    show = ["forecast_noise", "method", "reached", "n_compared", "above_oracle_pct", "above_oracle_pct_lo",
            "above_oracle_pct_hi", "saving_pct", "ahead_of_mpc_pp", "ahead_of_mpc_pp_lo", "ahead_of_mpc_pp_hi"]
    more = [c for c in ["ahead_of_forecast_mpc_pp", "ahead_of_forecast_mpc_pp_lo", "ahead_of_forecast_mpc_pp_hi",
                        "ahead_of_blend_pp", "ahead_of_blend_pp_lo", "ahead_of_blend_pp_hi"] if c in test.columns]
    pd.set_option("display.width", 250)
    print(f"noise levels with a test: {tested}")
    print("WHOLE YEAR\n" + year[show].round(3).to_string(index=False))
    print("TEST WEEKS\n" + test[show[:5] + show[8:] + more].round(3).to_string(index=False))
    print("TRUST IN THE FORECAST\n" + trust.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
