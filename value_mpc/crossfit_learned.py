"""The learned correction on the TRAINING days, each day with a network that was not trained on it.

    python value_mpc/crossfit_learned.py --data full_round0 --target hindsight --epochs 40 --lam 0.25

The 110 test voyages give wide intervals. For a tighter answer to "does the learned correction
help?", the training weeks are divided into 5 groups (runs/crossfit_folds.csv, written by
climatology.py --folds 5); for each group a network is trained on the states of the other four
and then sails the voyages of that group. The settings (dataset, target, epochs, lam) are given on
the command line and should be the ones chosen on the validation weeks; nothing is chosen here.
MPC with persistence, the departure plan and the oracle come from runs/controllers.parquet.

Output: runs/crossfit_<name>.parquet and .csv (evaluate.summary_table).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DIRECTIONS, HERE, RUNS

import argparse
import multiprocessing as mp
import subprocess

import pandas as pd

from controllers import LearnedValueMPC
from data import Graph
from evaluate import summary_table
from model import load_model
from simulate import Departure, sail

_worker = {}


def sail_departure(task):
    atd, checkpoint, lam = task
    if "graph" not in _worker:
        _worker["graph"], _worker["models"] = Graph(), {}
    if checkpoint not in _worker["models"]:
        _worker["models"][checkpoint] = load_model(checkpoint)
    departure = Departure(_worker["graph"], atd)
    controller = LearnedValueMPC(_worker["models"][checkpoint], lam, "learned_value")
    return pd.DataFrame([sail(controller, departure.voyage(direction)) for direction in DIRECTIONS])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--target", default="hindsight")
    parser.add_argument("--groups", nargs="+", default=["now", "history", "time", "place"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lam", type=float, default=0.25)
    parser.add_argument("--name", default="learned")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    folds = pd.read_csv(RUNS / "crossfit_folds.csv")
    tasks = []
    for k in sorted(folds.fold.unique()):
        model_name = f"crossfit_{args.name}_fold{k}"
        checkpoint = RUNS / "models" / f"{model_name}_e{args.epochs}.pt"
        if not checkpoint.exists():
            subprocess.run([sys.executable, str(HERE / "train.py"), "--data", *args.data, "--name", model_name,
                            "--target", args.target, "--groups", *args.groups, "--epochs", str(args.epochs),
                            "--save-every", str(args.epochs), "--without-fold", str(k)], check=True)
        tasks += [(atd, str(checkpoint), args.lam) for atd in folds.atd[folds.fold == k]]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        learned = pd.concat(pool.map(sail_departure, sorted(tasks), chunksize=1), ignore_index=True)
    references = pd.read_parquet(RUNS / "controllers.parquet")
    references = references[references.atd.isin(folds.atd)
                            & references.method.isin(["replan_when_blocked", "mpc_persistence", "oracle"])]
    results = pd.concat([references, learned], ignore_index=True)
    results.to_parquet(RUNS / f"crossfit_{args.name}.parquet", index=False)
    table = summary_table(results)
    table.to_csv(RUNS / f"crossfit_{args.name}.csv", index=False)
    pd.set_option("display.width", 200)
    print(table[["method", "n", "reached", "above_oracle_pct", "ahead_of_mpc_pp", "ahead_of_mpc_pp_lo",
                 "ahead_of_mpc_pp_hi", "better_than_mpc", "worse_than_mpc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
