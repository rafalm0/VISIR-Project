"""Choose how long the forecasting controller trusts the present weather, by routing cost.

    python value_mpc/tune_forecast.py --workers 3            (after climatology.py)

controllers.ForecastMPC plans on a forecast that fades from the present weather into the usual
weather of the hour (climatology.py) with a memory of `memory_h` hours, in one of two forms
(plain, or with the present anomaly from the usual weather). Every candidate sails the validation
weeks; the one with the lowest mean cost above the oracle is kept. The forecast is thus fitted to
the decision it is used for, not to a weather-prediction error.

Outputs (runs/): eval/val_forecast.parquet and .csv (all candidates), selected_forecast.json (the choice).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DIRECTIONS, RUNS

import argparse
import json
import multiprocessing as mp

import pandas as pd

from controllers import DeparturePlan, ForecastMPC, MPCPersistence, Oracle
from data import Graph, departures
from evaluate import summary_table
from simulate import Departure, sail

MEMORIES_H = [3.0, 6.0, 12.0, 24.0, 48.0, float("inf")]
_worker = {}


def candidates():
    return [ForecastMPC(memory, anomaly) for anomaly in (False, True) for memory in MEMORIES_H]


def sail_departure(atd):
    if "graph" not in _worker:
        _worker["graph"] = Graph()
    departure = Departure(_worker["graph"], atd)
    controllers = [DeparturePlan(), MPCPersistence(), Oracle()] + candidates()
    return pd.DataFrame([sail(c, departure.voyage(d)) for d in DIRECTIONS for c in controllers])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--split", default="val")
    args = parser.parse_args()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pd.concat(pool.map(sail_departure, departures(args.split)), ignore_index=True)
    (RUNS / "eval").mkdir(exist_ok=True)
    results.to_parquet(RUNS / "eval" / f"{args.split}_forecast.parquet", index=False)
    table = summary_table(results)
    table.to_csv(RUNS / "eval" / f"{args.split}_forecast.csv", index=False)
    pd.set_option("display.width", 200)
    print(table[["method", "n", "reached", "above_oracle_pct", "ahead_of_mpc_pp", "ahead_of_mpc_pp_lo",
                 "ahead_of_mpc_pp_hi", "better_than_mpc", "worse_than_mpc"]].round(3).to_string(index=False))
    if args.split == "val":
        by_name = {c.name: c for c in candidates()}
        forecasts = table[table.method.isin(by_name) & (table.reached >= table.reached.max() - 1e-9)]
        best = forecasts.loc[forecasts.above_oracle_pct.idxmin()]
        chosen = by_name[best.method]
        selection = dict(name=best.method, memory_h=chosen.memory_h, anomaly=chosen.anomaly,
                         val_above_oracle_pct=float(best.above_oracle_pct), val_ahead_of_mpc_pp=float(best.ahead_of_mpc_pp),
                         val_ahead_lo=float(best.ahead_of_mpc_pp_lo), val_ahead_hi=float(best.ahead_of_mpc_pp_hi))
        (RUNS / "selected_forecast.json").write_text(json.dumps(selection, indent=2))
        print("selected:", selection)


if __name__ == "__main__":
    main()
