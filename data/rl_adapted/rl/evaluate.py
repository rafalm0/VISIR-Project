"""Held-out evaluation of all controllers on the TEST weeks (DESIGN.md, Section 5).

    python data/rl_adapted/rl/evaluate.py [--config config_sailboat.yaml] --workers 3

Methods: least-distance route, initial-condition plan, (the plan re-planned when blocked,) MPC
with persistence (from run_controllers.py), the BC network (bc_dagger.pt), the blend of MPC and
the departure plan (blend.pt, tune_trust.py), the PPO network (ppo.pt), and the oracle.
A network whose checkpoint file does not exist is left out.
Outputs (runs directory of the configuration):
    test_results.parquet   one row per (method, departure, direction)
    test_summary.csv       per method (and direction): share of voyages reaching the port, mean
                           cost, excess over the oracle, pooled gap closed vs the baseline and vs
                           MPC with bootstrap 95 % intervals, wins and losses against MPC, mean time
Cost = the configured objective (CO2 or sailing time). Pooled gaps count a failed voyage with a
fixed penalty (evaluation.cost_with_failures); means and excesses use arrived voyages only.
Bootstrap: departures are resampled with replacement (both directions of a departure stay
together, because they share the weather), 2,000 times.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find common.py next to this file
from common import BASELINE, COST, RUNS, add_config_argument

import argparse

import numpy as np
import pandas as pd

from evaluation import KEYS, episodes_for_split, load_model, rollout_network, wide_costs

LABELS = {"dist": "Least distance", "initial_condition": "Departure-time plan",
          "replan_when_blocked": "Departure-time plan, re-planned when blocked",
          "mpc_persistence": "MPC (persistence)", "mpc_forecast": "MPC (forecast)",
          "blend": "Blend (trust tuned)",
          "bc_dagger": "Imitation (BC)", "ppo": "PPO (RL)",
          "oracle": "Oracle (perfect information)"}


def pooled_gap(d, method, reference):
    return (d[reference] - d[method]).sum() / (d[reference] - d["oracle"]).sum()


def bootstrap_gap(wide, method, reference, n_boot=2000, seed=0):
    """95 % interval of the pooled gap closed, resampling departures."""
    rng = np.random.default_rng(seed)
    atds = wide.atd.unique()
    groups = {a: g for a, g in wide.groupby("atd")}
    values = []
    for _ in range(n_boot):
        sample = pd.concat([groups[a] for a in rng.choice(atds, size=len(atds), replace=True)])
        values.append(pooled_gap(sample, method, reference))
    return np.percentile(values, [2.5, 97.5])


def summarise(results):
    methods = [m for m in LABELS if m in set(results.method)]
    wide = wide_costs(results)                                    # failures counted; voyages with an oracle route
    cost = results.pivot_table(index=KEYS, columns="method", values=COST).reset_index()       # NaN = not arrived
    times = results.pivot_table(index=KEYS, columns="method", values="time_h").reset_index()
    arrived = results.pivot_table(index=KEYS, columns="method", values="reached_port").reset_index()
    rows = []
    for direction, d in [("both", wide)] + [(f"{a}->{b}", g) for (a, b), g in wide.groupby(["start", "arrival"])]:
        c, t, a = (x.merge(d[KEYS], on=KEYS) for x in (cost, times, arrived))
        for m in methods:
            row = dict(direction=direction, method=m, label=LABELS[m], n=len(d),
                       reached_port=float(a[m].mean()), mean_cost=c[m].mean(),
                       excess_vs_oracle_pct=100 * (c[m] / c["oracle"] - 1).mean(), mean_time_h=t[m].mean(),
                       saving_vs_baseline_pct=100 * ((c[BASELINE] - c[m]) / c[BASELINE]).mean())
            for ref, tag in [(BASELINE, "baseline"), ("mpc_persistence", "mpc")]:
                row[f"gap_closed_vs_{tag}"] = pooled_gap(d, m, ref)
                if direction == "both" and m not in (ref, "oracle"):
                    lo, hi = bootstrap_gap(d, m, ref)
                    row[f"gap_closed_vs_{tag}_ci_low"], row[f"gap_closed_vs_{tag}_ci_high"] = lo, hi
            row["better_than_mpc_pct"] = 100 * (d[m] < d["mpc_persistence"] - 1e-9).mean()
            row["worse_than_mpc_pct"] = 100 * (d[m] > d["mpc_persistence"] + 1e-9).mean()
            row["worst_excess_vs_oracle_pct"] = 100 * (c[m] / c["oracle"] - 1).max()
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    add_config_argument(ap)
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--bc-checkpoint", default="bc_dagger.pt")
    ap.add_argument("--ppo-checkpoint", default="ppo.pt",
                    help="choose by VALIDATION results only (here: the best of the PPO runs)")
    args = ap.parse_args()

    episodes = episodes_for_split(args.split)
    keys = pd.DataFrame([(a, d[0], d[1]) for a, d in episodes], columns=KEYS)
    controllers = pd.read_parquet(RUNS / "controllers.parquet").merge(keys, on=KEYS)
    parts = [controllers]
    for name, file in [("bc_dagger", args.bc_checkpoint), ("blend", "blend.pt"), ("ppo", args.ppo_checkpoint)]:
        if not (RUNS / file).exists():
            print(f"{name}: no checkpoint {file} in {RUNS}, left out", flush=True)
            continue
        model, ckpt = load_model(RUNS / file)
        print(f"{name}: {file}, checkpoint from round / iteration {ckpt.get('round', ckpt.get('iteration'))}, "
              f"plan trust {model.plan_trust.item():.3f}, forecast trust {model.forecast_trust.item():.3f}", flush=True)
        parts.append(rollout_network(model.state_dict(), episodes, ckpt["hidden"], args.workers, name=name,
                                     mpc_prior=ckpt.get("mpc_prior", True)))
    results = pd.concat(parts, ignore_index=True)
    results.to_parquet(RUNS / f"{args.split}_results.parquet", index=False)
    summary = summarise(results)
    summary.to_csv(RUNS / f"{args.split}_summary.csv", index=False)
    cols = ["direction", "label", "n", "reached_port", "excess_vs_oracle_pct", "saving_vs_baseline_pct",
            "gap_closed_vs_baseline", "gap_closed_vs_mpc", "better_than_mpc_pct", "worse_than_mpc_pct"]
    print(summary[cols].round(4).to_string(index=False))
    both = summary[summary.direction == "both"].set_index("method")
    for m in [m for m in ["bc_dagger", "blend", "ppo"] if m in both.index]:
        print(f"{LABELS[m]}: gap closed vs MPC {both.loc[m, 'gap_closed_vs_mpc']:.3f} "
              f"[{both.loc[m, 'gap_closed_vs_mpc_ci_low']:.3f}, {both.loc[m, 'gap_closed_vs_mpc_ci_high']:.3f}]")


if __name__ == "__main__":
    main()
