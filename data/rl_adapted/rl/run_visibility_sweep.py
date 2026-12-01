"""Non-learning controllers as a function of how far the ship sees the current weather.

    python data/rl_adapted/rl/run_visibility_sweep.py [--config config_sailboat.yaml] --workers 3
    python data/rl_adapted/rl/run_visibility_sweep.py --grid 0 0.1 1 --limit 20          # quick test

`visibility` (features.py): the ship sees the current weather within  visibility x (largest
distance across the graph)  of its position, and remembers older values elsewhere.
For every departure the weights are loaded once and every visibility of the grid is sailed:
    depends on visibility   MPC with persistence; the plan re-planned when blocked (sailboat baseline)
    does not                least distance, departure-time plan (open loop), oracle
Outputs (base output directory of the configuration):
    visibility_sweep_parts/<departure>.parquet    the rows of each finished departure; a run that was
                                                  interrupted continues from these files when started again
    visibility_sweep.parquet                      one row per (method, visibility, departure, direction)
    visibility_<v>/controllers.parquet            the same table as run_controllers.py writes, for each
                                                  visibility < 1 (needed to train and evaluate there)
Check: the rows of visibility 1 must equal the existing controllers.parquet.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find common.py next to this file
from common import BASE_RUNS, BASELINE, COST, DIRECTIONS, add_config_argument, runs_dir

import argparse
import multiprocessing as mp

import numpy as np
import pandas as pd

from env import RoutingEnv
from evaluation import KEYS
from policies import (MPCPersistencePolicy, PlannedRoutePolicy, ReplanWhenBlockedPolicy,
                      initial_condition_route, oracle_route, run_episode)
from run_controllers import distance_paths_from_baselines
from splits import load_splits

DEFAULT_GRID = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
PARTS = BASE_RUNS / "visibility_sweep_parts"
STALL_SECONDS = 900            # no departure finished for this long: stop, so that the run can be started again
_worker = {}


def _init_worker(grid):
    _worker["env"] = RoutingEnv()
    _worker["grid"] = grid
    _worker["dist"] = distance_paths_from_baselines()


def run_departure(atd):
    """All controllers, both directions, every visibility, for one departure (one worker task)."""
    env, rows = _worker["env"], []
    for direction in DIRECTIONS:
        path = [env.graph.idx[int(n)] for n in _worker["dist"][direction].split()]
        env.visibility = 1.0                                   # these three do not use the visibility
        for policy in [PlannedRoutePolicy("dist", lambda env, path=path: path),
                       PlannedRoutePolicy("initial_condition", initial_condition_route),
                       PlannedRoutePolicy("oracle", oracle_route)]:
            rows.append(dict(run_episode(env, policy, atd, direction), visibility=np.nan))
        for visibility in _worker["grid"]:
            env.visibility = visibility
            policies = [MPCPersistencePolicy()] + ([ReplanWhenBlockedPolicy()] if BASELINE == "replan_when_blocked" else [])
            for policy in policies:
                rows.append(dict(run_episode(env, policy, atd, direction), visibility=visibility))
    return atd, rows


def sail_all(atds, grid, workers, keep_parts):
    """Rows of all departures. With keep_parts, finished departures are stored in PARTS and not sailed again."""
    grid_file = PARTS / "grid.txt"
    if keep_parts:
        PARTS.mkdir(exist_ok=True)
        if grid_file.exists() and grid_file.read_text() != repr(grid):
            sys.exit(f"{PARTS} holds results of another visibility grid ({grid_file.read_text()}); move it away first")
        grid_file.write_text(repr(grid))
    done = {atd: pd.read_parquet(PARTS / f"{atd}.parquet") for atd in atds
            if keep_parts and (PARTS / f"{atd}.parquet").exists()}
    todo = [atd for atd in atds if atd not in done]
    print(f"{len(done)} departures already done, {len(todo)} to sail", flush=True)
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(grid,)) as pool:
        finished = pool.imap_unordered(run_departure, todo)
        for n in range(1, len(todo) + 1):
            try:
                atd, rows = finished.next(timeout=STALL_SECONDS)
            except mp.TimeoutError:
                missing = sorted(set(todo) - set(done))
                sys.exit(f"no departure finished for {STALL_SECONDS} s (a worker process may have died); "
                         f"{len(missing)} departures are missing, e.g. {missing[:6]}. Start the script again to continue.")
            done[atd] = pd.DataFrame(rows)
            if keep_parts:
                done[atd].to_parquet(PARTS / f"{atd}.tmp", index=False)
                os.replace(PARTS / f"{atd}.tmp", PARTS / f"{atd}.parquet")
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} departures sailed", flush=True)
    return pd.concat([done[atd] for atd in atds], ignore_index=True)


def summarise(results, grid):
    """Per visibility: arrival rate and mean cost above the oracle, over voyages that have an oracle route."""
    oracle = results[results.method == "oracle"].set_index(KEYS)[COST].rename("oracle")
    rows = []
    for visibility in grid:
        for method, d in results[results.visibility == visibility].groupby("method"):
            d = d.join(oracle, on=KEYS)
            d = d[d.oracle.notna()]
            arrived = d[d.reached_port]
            rows.append(dict(visibility=visibility, method=method, n=len(d), reached_port=d.reached_port.mean(),
                             mean_cost=arrived[COST].mean(), above_oracle_pct=100 * (arrived[COST] / arrived.oracle - 1).mean()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    add_config_argument(ap)
    ap.add_argument("--grid", type=float, nargs="+", default=DEFAULT_GRID)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, help="only every k-th departure (quick tests; nothing is written per visibility)")
    args = ap.parse_args()
    grid = sorted(set(args.grid))
    atds = list(load_splits().atd)
    if args.limit:
        atds = atds[::max(1, len(atds) // args.limit)]
    results = sail_all(atds, grid, args.workers, keep_parts=not args.limit)
    span = RoutingEnv()._span_nm
    print(f"{len(results)} episodes, {len(atds)} departures; largest distance across the graph {span:.0f} nm, "
          f"so the visibility range is " + ", ".join(f"{v:g}: {v * span:.0f} nm" for v in grid))

    # check against the full-visibility results that already exist
    existing = BASE_RUNS / "controllers.parquet"
    if 1.0 in grid and existing.exists():
        new = pd.concat([results[results.visibility == 1.0], results[results.visibility.isna()]])
        m = new.merge(pd.read_parquet(existing), on=["method"] + KEYS, suffixes=("", "_old"))
        same = (m.path_visir_ids == m.path_visir_ids_old).all() and np.nanmax(np.abs(m[COST] - m[f"{COST}_old"])) < 1e-9
        print(f"check vs {existing.name} (visibility 1): {len(m)} episodes, identical routes and costs: {same}")

    if not args.limit:
        results.to_parquet(BASE_RUNS / "visibility_sweep.parquet", index=False)
        fixed = results[results.visibility.isna()]
        for visibility in [v for v in grid if v < 1.0]:
            out = runs_dir(visibility)
            out.mkdir(parents=True, exist_ok=True)
            table = pd.concat([fixed, results[results.visibility == visibility]]).drop(columns="visibility")
            table.to_parquet(out / "controllers.parquet", index=False)
    print(summarise(results, grid).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
