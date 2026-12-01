"""The forecasting controller on the TRAINING days, each day with a climatology that excludes it.

    python value_mpc/climatology.py --folds 5
    python value_mpc/crossfit_forecast.py --workers 3

The 110 test voyages give wide intervals. The climatology is cheap to refit, so the controller
chosen on the validation weeks (runs/selected_forecast.json) can also be judged on the training
days without having seen them: the training weeks are divided into 5 groups, and the voyages of a
group are sailed with the climatology of the other four (climatology_fold<k>.npz). Nothing is
chosen here. MPC with persistence, the departure plan and the oracle of the same voyages come from
runs/controllers.parquet.

Output: runs/crossfit_forecast.parquet, runs/crossfit_forecast.csv (evaluate.summary_table).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DIRECTIONS, RUNS

import argparse
import json
import multiprocessing as mp

import pandas as pd

from controllers import ForecastMPC
from data import Graph
from evaluate import summary_table
from simulate import Departure, sail

_worker = {}


def sail_departure(task):
    atd, fold, memory_h, anomaly = task
    if "graph" not in _worker:
        _worker["graph"] = Graph()
    departure = Departure(_worker["graph"], atd)
    controller = ForecastMPC(memory_h, anomaly, climatology=f"climatology_fold{fold}.npz")
    return pd.DataFrame([sail(controller, departure.voyage(direction)) for direction in DIRECTIONS])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    chosen = json.loads((RUNS / "selected_forecast.json").read_text())
    folds = pd.read_csv(RUNS / "crossfit_folds.csv")
    tasks = [(row.atd, row.fold, chosen["memory_h"], chosen["anomaly"]) for row in folds.itertuples()]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        forecast = pd.concat(pool.map(sail_departure, tasks, chunksize=1), ignore_index=True)
    references = pd.read_parquet(RUNS / "controllers.parquet")
    references = references[references.atd.isin(folds.atd)
                            & references.method.isin(["replan_when_blocked", "mpc_persistence", "oracle"])]
    results = pd.concat([references, forecast], ignore_index=True)
    results.to_parquet(RUNS / "crossfit_forecast.parquet", index=False)
    table = summary_table(results)
    table.to_csv(RUNS / "crossfit_forecast.csv", index=False)
    pd.set_option("display.width", 200)
    print(table[["method", "n", "reached", "above_oracle_pct", "ahead_of_mpc_pp", "ahead_of_mpc_pp_lo",
                 "ahead_of_mpc_pp_hi", "better_than_mpc", "worse_than_mpc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
