"""The held-out test weeks: every controller, once.

    python value_mpc/final_test.py --workers 3

Everything that was chosen was chosen on the validation weeks:
    learned-value MPC   runs/selected.json (learn.py): aggregation round, checkpoint and lam
    its variants        runs/selected_<tag>.json (learn.py --tag <tag> ...), if present: the rollout
                        targets, the ablation without history features
    forecast MPC        runs/selected_forecast.json (tune_forecast.py): memory and form of the forecast
    trend MPC           the look-back / horizon pair with the lowest validation cost (run_controllers.py)
The oracle and the rollout bound know the future weather and are reported as bounds.
The script refuses to run a second time (use --again to overwrite), so that the test weeks are not
used for choosing anything.

Outputs (runs/):
    test_results.parquet   one row per controller and voyage
    test_table.csv         evaluate.summary_table: reached, % above the oracle, saving against the
                           departure plan, ahead of MPC with persistence, 95 % bootstrap intervals
    test_differences.csv   paired differences between the learned controller and the others
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DIRECTIONS, RUNS

import argparse
import json
import multiprocessing as mp

import pandas as pd

from controllers import (DeparturePlan, ForecastMPC, LearnedValueMPC, MPCPersistence, Myopic, Oracle,
                         RolloutBound, TrendMPC)
from data import Graph, departures, load_split
from evaluate import paired_difference, summary_table
from model import load_model
from simulate import Departure, sail

_worker = {}


def chosen_trend_setting():
    """(look-back, horizon) of the trend MPC with the lowest cost above the oracle on the validation weeks."""
    results = pd.read_parquet(RUNS / "controllers.parquet")
    split = load_split()
    validation = results[results.atd.isin(split.atd[split.split == "val"])]
    table = summary_table(validation)
    trends = table[table.method.str.startswith("trend_mpc")]
    name = trends.loc[trends.above_oracle_pct.idxmin(), "method"]
    lookback, horizon = name.replace("trend_mpc_", "").split("_")
    return float(lookback[:-1]), float(horizon[:-1])


def learned_selections():
    """{controller name: selection dict} for the main run and every ablation that has been selected."""
    selections = {}
    for file in sorted(RUNS.glob("selected*.json")):
        if file.stem == "selected_forecast":
            continue
        tag = "full" if file.stem == "selected" else file.stem.replace("selected_", "")
        selections["learned_value" if tag == "full" else f"learned_value_{tag}"] = json.loads(file.read_text())
    return selections


def sail_departure(task):
    atd, trend, forecast, selections = task
    if "graph" not in _worker:
        _worker["graph"] = Graph()
        _worker["models"] = {name: load_model(RUNS / "models" / f"{s['checkpoint']}.pt") for name, s in selections.items()}
    departure = Departure(_worker["graph"], atd)
    controllers = [Myopic(), DeparturePlan(), MPCPersistence(), TrendMPC(*trend), RolloutBound(), Oracle()]
    if forecast:
        controllers.append(ForecastMPC(forecast["memory_h"], forecast["anomaly"]))
    controllers += [LearnedValueMPC(_worker["models"][name], s["lam"], name) for name, s in selections.items()]
    return pd.DataFrame([sail(c, departure.voyage(d)) for d in DIRECTIONS for c in controllers])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--again", action="store_true", help="overwrite an existing test result")
    args = parser.parse_args()
    out = RUNS / "test_results.parquet"
    if out.exists() and not args.again:
        sys.exit(f"{out} exists: the test weeks have been sailed already (--again to overwrite)")
    trend, selections = chosen_trend_setting(), learned_selections()
    forecast_file = RUNS / "selected_forecast.json"
    forecast = json.loads(forecast_file.read_text()) if forecast_file.exists() else None
    print(f"trend MPC chosen on validation: look-back {trend[0]:g} h, horizon {trend[1]:g} h")
    if forecast:
        print(f"forecast MPC chosen on validation: {forecast['name']} ({forecast['val_above_oracle_pct']:.3f} % above the oracle)")
    for name, s in selections.items():
        print(f"{name}: {s['checkpoint']} with lam {s['lam']:g} (validation: {s['val_above_oracle_pct']:.3f} % above the oracle)")
    tasks = [(atd, trend, forecast, selections) for atd in departures("test")]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pd.concat(pool.map(sail_departure, tasks), ignore_index=True)
    results.to_parquet(out, index=False)
    table = summary_table(results)
    table.to_csv(RUNS / "test_table.csv", index=False)
    differences = pd.DataFrame([paired_difference(results, method, other)
                                for method in table.method if method.startswith(("learned_value", "forecast_mpc"))
                                for other in table.method if other != method])
    differences.to_csv(RUNS / "test_differences.csv", index=False)
    pd.set_option("display.width", 220)
    print(table[["method", "n", "reached", "mean_cost", "above_oracle_pct", "above_oracle_pct_lo", "above_oracle_pct_hi",
                 "saving_pct", "ahead_of_mpc_pp", "ahead_of_mpc_pp_lo", "ahead_of_mpc_pp_hi", "better_than_mpc",
                 "worse_than_mpc"]].round(3).to_string(index=False))
    if len(differences):
        print("`method` ahead of `other` (per cent of the oracle's cost; positive = `method` is better)")
        print(differences[differences.other.isin(["mpc_persistence", "replan_when_blocked", "learned_value"])]
              .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
