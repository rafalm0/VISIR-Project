"""Sail every voyage of the year with the controllers that need no learning.

    python value_mpc/run_controllers.py --workers 3          # about 15 min
    python value_mpc/run_controllers.py --limit 10           # quick test: every 36th day, nothing stored

Controllers: myopic rule, departure plan (re-planned when blocked), MPC with persistence, MPC on
an extrapolated map (several look-back / horizon pairs), oracle.
Outputs (runs/):
    controllers_parts/<departure>.parquet   finished departures; an interrupted run continues from them
    controllers.parquet                     one row per (controller, departure, direction)
    controllers_summary.csv                 evaluate.summary_table for the whole year and per split
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))    # the modules of this folder
from common import DIRECTIONS, RUNS

import argparse
import multiprocessing as mp

import pandas as pd

from controllers import DeparturePlan, MPCPersistence, Myopic, Oracle, TrendMPC
from data import Graph, load_split
from evaluate import summary_table
from simulate import Departure, sail

TREND_SETTINGS = [(3.0, 1.5), (3.0, 3.0), (3.0, 6.0), (6.0, 3.0), (6.0, 6.0)]     # (look-back, horizon) in hours
PARTS = RUNS / "controllers_parts"
_worker = {}


def make_controllers():
    return [Myopic(), DeparturePlan(), MPCPersistence()] + [TrendMPC(*s) for s in TREND_SETTINGS] + [Oracle()]


def run_departure(atd):
    """All controllers, both directions, for one departure (one worker task)."""
    if "graph" not in _worker:
        _worker["graph"] = Graph()
    departure = Departure(_worker["graph"], atd)
    rows = [sail(controller, departure.voyage(direction))
            for direction in DIRECTIONS for controller in make_controllers()]
    return atd, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, help="only about this many departures (nothing is stored)")
    args = parser.parse_args()
    split = load_split()
    atds = list(split.atd)
    if args.limit:
        atds = atds[::max(1, len(atds) // args.limit)]
    keep = not args.limit
    if keep:
        PARTS.mkdir(exist_ok=True)
        names = repr([c.name for c in make_controllers()])
        listed = PARTS / "controllers.txt"
        if listed.exists() and listed.read_text() != names:
            sys.exit(f"{PARTS} holds results of another list of controllers; move it away first")
        listed.write_text(names)
    done = {atd: pd.read_parquet(PARTS / f"{atd}.parquet") for atd in atds if keep and (PARTS / f"{atd}.parquet").exists()}
    todo = [atd for atd in atds if atd not in done]
    print(f"{len(done)} departures already done, {len(todo)} to sail", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for n, (atd, rows) in enumerate(pool.imap_unordered(run_departure, todo), start=1):
            done[atd] = rows
            if keep:
                rows.to_parquet(PARTS / f"{atd}.tmp", index=False)
                os.replace(PARTS / f"{atd}.tmp", PARTS / f"{atd}.parquet")
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} departures sailed", flush=True)
    results = pd.concat([done[atd] for atd in atds], ignore_index=True)

    tables = [summary_table(results).assign(split="all")]
    for name in ["train", "val", "test"]:
        part = results[results.atd.isin(split.atd[split.split == name])]
        if len(part):
            tables.append(summary_table(part).assign(split=name))
    summary = pd.concat(tables, ignore_index=True)
    if keep:
        results.to_parquet(RUNS / "controllers.parquet", index=False)
        summary.to_csv(RUNS / "controllers_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print("failures:", results[results.failure != ""].groupby(["method", "failure"]).size().to_dict())
    print(summary[["split", "method", "n", "reached", "n_compared", "above_oracle_pct", "above_oracle_pct_lo",
                   "above_oracle_pct_hi", "saving_pct", "ahead_of_mpc_pp", "ahead_of_mpc_pp_lo",
                   "ahead_of_mpc_pp_hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
