"""MPC on a forecast, as a function of how wrong the forecast is (DESIGN.md, Section 13).

    python data/rl_adapted/rl/run_forecast_sweep.py [--config config_sailboat.yaml] --workers 3
    python data/rl_adapted/rl/run_forecast_sweep.py --grid 0 0.5 --limit 20          # quick test

The ship sees the current weather everywhere (visibility 1) and gets a forecast whose timing error
is `forecast_noise` (forecast.py). For every departure and every noise level of the grid, the
controller "MPC on the forecast" (policies.MPCForecastPolicy) is sailed. The controllers that do not
use the forecast (least distance, the baseline plan, MPC with persistence, the oracle) are taken
from the existing controllers.parquet (run_controllers.py).
Outputs (base output directory of the configuration):
    forecast_sweep_parts/<departure>.parquet   the rows of each finished departure; a run that was
                                               interrupted continues from these files when started again
    forecast_sweep.parquet                     one row per (noise, departure, direction) for mpc_forecast
    forecast_<noise>/controllers.parquet       controllers.parquet plus the mpc_forecast rows of that noise
                                               (needed to tune, train and evaluate there)
Check: with noise 0 the cost must equal the oracle's, except on the few voyages where VISIR's oracle
is itself not exactly optimal (weights that violate first-in-first-out), where re-planning at every
node can end slightly above or below it.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find common.py next to this file
from common import BASE_RUNS, COST, DIRECTIONS, add_config_argument, runs_dir

import argparse
import multiprocessing as mp

import numpy as np
import pandas as pd

from env import RoutingEnv
from evaluation import KEYS
from policies import MPCForecastPolicy, run_episode
from splits import load_splits

DEFAULT_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
PARTS = BASE_RUNS / "forecast_sweep_parts"
STALL_SECONDS = 900            # no departure finished for this long: stop, so that the run can be started again
_worker = {}


def _init_worker(grid):
    _worker["env"] = RoutingEnv()
    _worker["grid"] = grid


def run_departure(atd):
    """MPC on the forecast, both directions, every noise level, for one departure (one worker task)."""
    env, rows = _worker["env"], []
    for direction in DIRECTIONS:
        for noise in _worker["grid"]:
            env.forecast_noise = noise
            rows.append(dict(run_episode(env, MPCForecastPolicy(), atd, direction), forecast_noise=noise))
    return atd, rows


def sail_all(atds, grid, workers, keep_parts):
    """Rows of all departures. With keep_parts, finished departures are stored in PARTS and not sailed again."""
    grid_file = PARTS / "grid.txt"
    if keep_parts:
        PARTS.mkdir(exist_ok=True)
        if grid_file.exists() and grid_file.read_text() != repr(grid):
            sys.exit(f"{PARTS} holds results of another noise grid ({grid_file.read_text()}); move it away first")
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
                sys.exit(f"no departure finished for {STALL_SECONDS} s; start the script again to continue")
            done[atd] = pd.DataFrame(rows)
            if keep_parts:
                done[atd].to_parquet(PARTS / f"{atd}.tmp", index=False)
                os.replace(PARTS / f"{atd}.tmp", PARTS / f"{atd}.parquet")
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} departures sailed", flush=True)
    return pd.concat([done[atd] for atd in atds], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    add_config_argument(ap)
    ap.add_argument("--grid", type=float, nargs="+", default=DEFAULT_GRID)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, help="only every k-th departure (quick tests; nothing is written)")
    args = ap.parse_args()
    grid = sorted(set(args.grid))
    atds = list(load_splits().atd)
    if args.limit:
        atds = atds[::max(1, len(atds) // args.limit)]
    results = sail_all(atds, grid, args.workers, keep_parts=not args.limit)

    controllers = pd.read_parquet(BASE_RUNS / "controllers.parquet")          # methods that ignore the forecast
    wide = controllers.pivot(index=KEYS, columns="method", values=COST)
    if not args.limit:
        results.to_parquet(BASE_RUNS / "forecast_sweep.parquet", index=False)
        for noise in grid:
            out = runs_dir(1.0, noise)
            out.mkdir(parents=True, exist_ok=True)
            table = pd.concat([controllers, results[results.forecast_noise == noise].drop(columns="forecast_noise")])
            table.to_parquet(out / "controllers.parquet", index=False)

    print(f"{len(results)} episodes, {len(atds)} departures")
    for noise, part in results.groupby("forecast_noise"):
        d = part.set_index(KEYS).join(wide)
        d = d[d.oracle.notna()]
        arrived = d[d.reached_port]
        line = (f"noise {noise:4.2f}: reaches the port {d.reached_port.mean():.3f}, above the oracle "
                f"{100 * (arrived[COST] / arrived.oracle - 1).mean():.3f} %  (MPC with persistence on the same voyages "
                f"{100 * (arrived.mpc_persistence / arrived.oracle - 1).mean():.3f} %)")
        if noise == 0.0:
            line += f"; largest |cost - oracle| {np.abs(arrived[COST] - arrived.oracle).max():.2e}"
        print(line)


if __name__ == "__main__":
    main()
