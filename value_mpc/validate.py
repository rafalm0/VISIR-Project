"""Sail a set of voyages with learned controllers and compare them in closed loop.

    python value_mpc/validate.py --name val_r0 --models runs/models/r0_e20.pt runs/models/r0_e40.pt --lams 0.5 1 1.5

Every (checkpoint, lam) pair sails every voyage of the split (default: the validation weeks),
together with the departure plan, MPC with persistence and the oracle as references. This is how
the checkpoint, the aggregation round and lam are chosen: by the cost of the voyages they produce,
not by the regression loss.

Outputs (runs/eval/): <name>.parquet (one row per controller and voyage), <name>.csv (evaluate.summary_table).
Finished departures are kept in <name>_parts/, so an interrupted run continues.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DIRECTIONS, RUNS

import argparse
import multiprocessing as mp
from pathlib import Path

import pandas as pd

from controllers import DeparturePlan, LearnedValueMPC, MPCPersistence, Oracle
from data import Graph, departures
from evaluate import summary_table
from model import load_model
from simulate import Departure, sail

_worker = {}


def controller_name(model_path, lam):
    return f"{Path(model_path).stem}@{lam:g}"


def sail_departure(task):
    atd, model_paths, lams = task
    if "graph" not in _worker:
        _worker["graph"] = Graph()
        _worker["models"] = {path: load_model(path) for path in model_paths}
    departure = Departure(_worker["graph"], atd)
    controllers = [DeparturePlan(), MPCPersistence(), Oracle()]
    controllers += [LearnedValueMPC(model, lam, controller_name(path, lam))
                    for path, model in _worker["models"].items() for lam in lams]
    rows = [sail(controller, departure.voyage(direction)) for direction in DIRECTIONS for controller in controllers]
    return atd, pd.DataFrame(rows)


def run(name, model_paths, lams, split="val", workers=3):
    """Sail and summarise; returns the summary table (also written to runs/eval/<name>.csv)."""
    folder = RUNS / "eval"
    parts = folder / f"{name}_parts"
    parts.mkdir(parents=True, exist_ok=True)
    atds = departures(split)
    done = {atd: pd.read_parquet(parts / f"{atd}.parquet") for atd in atds if (parts / f"{atd}.parquet").exists()}
    todo = [(atd, list(model_paths), list(lams)) for atd in atds if atd not in done]
    print(f"{name}: {len(done)} departures already sailed, {len(todo)} to sail", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        for atd, rows in pool.imap_unordered(sail_departure, todo):
            rows.to_parquet(parts / f"{atd}.tmp", index=False)
            os.replace(parts / f"{atd}.tmp", parts / f"{atd}.parquet")
            done[atd] = rows
    results = pd.concat([done[atd] for atd in atds], ignore_index=True)
    results.to_parquet(folder / f"{name}.parquet", index=False)
    summary = summary_table(results)
    summary.to_csv(folder / f"{name}.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--lams", type=float, nargs="+", default=[0.5, 1.0, 1.5])
    parser.add_argument("--split", default="val")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    summary = run(args.name, args.models, args.lams, args.split, args.workers)
    pd.set_option("display.width", 200)
    print(summary[["method", "n", "reached", "above_oracle_pct", "ahead_of_mpc_pp", "ahead_of_mpc_pp_lo",
                   "ahead_of_mpc_pp_hi", "better_than_mpc", "worse_than_mpc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
