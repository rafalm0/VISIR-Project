"""Run the non-learning controllers on every departure and direction, and summarise.

    python data/rl_adapted/rl/run_controllers.py --workers 3                              # ferry
    python data/rl_adapted/rl/run_controllers.py --config config_sailboat.yaml --workers 3

Controllers: least-distance route, initial-condition plan (open loop), the same plan re-planned
when blocked (only if it is the configured baseline), MPC with persistence, oracle.
Outputs (runs directory of the configuration):
    controllers.parquet          one row per (method, departure, direction)
    controllers_summary.csv      per direction and split: share of voyages reaching the port, mean
                                 cost, excess over the oracle, pooled gap closed vs the baseline
Checks: distance / initial-condition / oracle results must equal baselines/routes.parquet.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find common.py next to this file
from common import BASELINE, CONFIG, COST, DIRECTIONS, OBJECTIVE, REPO, RUNS, add_config_argument

import argparse
import multiprocessing as mp

import numpy as np
import pandas as pd

from env import RoutingEnv
from evaluation import KEYS, wide_costs
from policies import (MPCPersistencePolicy, PlannedRoutePolicy, ReplanWhenBlockedPolicy,
                      initial_condition_route, oracle_route, run_episode)
from splits import load_splits

METHODS = ["dist", "initial_condition"] + (["replan_when_blocked"] if BASELINE == "replan_when_blocked" else []) \
          + ["mpc_persistence", "oracle"]


def distance_paths_from_baselines():
    """VISIR's least-distance route per direction (weather independent), as node indices."""
    routes = pd.read_parquet(REPO / CONFIG["data"]["baselines"])
    dist = routes[routes.method == "dist"].drop_duplicates(["start", "arrival"])
    return {(r.start, r.arrival): r.path_visir_ids for r in dist.itertuples()}


def run_departure(atd):
    """All controllers, both directions, for one departure (one worker task)."""
    env = RoutingEnv()
    dist_ids = distance_paths_from_baselines()
    rows = []
    for direction in DIRECTIONS:
        path = [env.graph.idx[int(n)] for n in dist_ids[direction].split()]
        controllers = {
            "dist": PlannedRoutePolicy("dist", lambda env, path=path: path),
            "initial_condition": PlannedRoutePolicy("initial_condition", initial_condition_route),
            "replan_when_blocked": ReplanWhenBlockedPolicy(),
            "mpc_persistence": MPCPersistencePolicy(),
            "oracle": PlannedRoutePolicy("oracle", oracle_route),
        }
        for method in METHODS:
            rows.append(run_episode(env, controllers[method], atd, direction))
    return rows


def summarise(results, splits):
    """Per direction x split: arrival rate and mean cost per method, pooled gap closed by MPC."""
    wide = wide_costs(results).merge(splits[["atd", "split"]], on="atd")      # failures counted, oracle routes only
    wide["direction"] = wide.start + "->" + wide.arrival
    reached = results.pivot_table(index=KEYS, columns="method", values="reached_port").reset_index()
    arrived = wide[KEYS].merge(reached, on=KEYS)                 # same rows and order as `wide`
    rows = []
    groups = list(wide.groupby(["direction", "split"])) + [((name, "all"), g) for name, g in wide.groupby("direction")]
    for (direction, split), d in groups:
        a = arrived.loc[d.index]
        row = dict(direction=direction, split=split, n=len(d))
        for m in METHODS:
            own = d[a[m].values.astype(bool)]                    # voyages on which this method arrives
            row[f"reached_port_{m}"] = a[m].mean()
            row[f"cost_{m}"] = own[m].mean()
            row[f"excess_vs_oracle_pct_{m}"] = 100 * (own[m] / own["oracle"] - 1).mean()
        # pooled over departures: share of the (baseline -> oracle) gap that MPC recovers
        row["gap_closed_mpc_vs_baseline"] = (d[BASELINE] - d["mpc_persistence"]).sum() / (d[BASELINE] - d["oracle"]).sum()
        row["mpc_better_than_baseline_pct"] = 100 * (d["mpc_persistence"] < d[BASELINE] - 1e-9).mean()
        row["mpc_worse_than_baseline_pct"] = 100 * (d["mpc_persistence"] > d[BASELINE] + 1e-9).mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["direction", "split"])


def check_against_baselines(results):
    """Open-loop routes sailed in the environment must reproduce run_baselines.py (cost and feasibility)."""
    routes = pd.read_parquet(REPO / CONFIG["data"]["baselines"])
    routes = routes[routes["set"] == CONFIG["data"]["weight_set"]]
    name = {"dist": "dist", f"ic_{OBJECTIVE}": "initial_condition", f"oracle_{OBJECTIVE}": "oracle"}
    ref = routes[routes.method.isin(name)].assign(method=lambda x: x.method.map(name))
    m = results.merge(ref[["method"] + KEYS + [COST]], on=["method"] + KEYS, suffixes=("", "_ref"))
    same_feasibility = (m[COST].isna() == m[f"{COST}_ref"].isna()).all()
    print(f"check vs baselines/routes.parquet: {len(m)} episodes, same feasibility: {same_feasibility}, "
          f"max |{COST} diff| {np.nanmax(np.abs(m[COST] - m[f'{COST}_ref'])):.2e}")


def main():
    ap = argparse.ArgumentParser()
    add_config_argument(ap)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    splits = load_splits()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = [r for part in pool.imap_unordered(run_departure, list(splits.atd)) for r in part]
    results = pd.DataFrame(rows)
    results.to_parquet(RUNS / "controllers.parquet", index=False)
    print(f"{len(results)} episodes; reached port: {results.groupby('method').reached_port.mean().round(4).to_dict()}")
    print("failures:", results[results.failure != ""].groupby(["method", "failure"]).size().to_dict())
    check_against_baselines(results)
    summary = summarise(results, splits)
    summary.to_csv(RUNS / "controllers_summary.csv", index=False)
    cols = ["direction", "split", "n"] + [f"reached_port_{m}" for m in METHODS if m != "oracle"] + \
           [f"excess_vs_oracle_pct_{m}" for m in METHODS if m != "oracle"] + \
           ["gap_closed_mpc_vs_baseline", "mpc_better_than_baseline_pct", "mpc_worse_than_baseline_pct"]
    print(summary[cols].round(3).T.to_string())


if __name__ == "__main__":
    main()
