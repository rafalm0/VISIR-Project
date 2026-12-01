"""Sail voyages with a forecast of every error level sigma and compare the controllers in closed loop.

    python value_mpc/run_forecast.py --name val_fixed --split val --controllers mpc_forecast forecast_plan trust:0.25 trust:0.5 skill
    python value_mpc/run_forecast.py --name val_r0 --split val --controllers learned:runs/models/trust_r0.pt learned:runs/models/trust_r0.pt:-1

Controllers:  mpc_forecast | forecast_plan | trust:<w> | skill | learned:<network file>[:<shift>] | told
Every voyage of the split is sailed by every controller with every sigma of the configuration; the
controllers are not told sigma. The exception is `told`, a reference that is not available to a real
ship: the fixed trust that was best on the validation weeks for exactly this sigma
(runs/forecast_selected.json, written by select_trust.py). MPC with persistence, the departure plan without forecast and the
oracle do not use the forecast: they are sailed once and repeated for every sigma.

Outputs (runs/forecast/): <name>.parquet, one row per controller, voyage and sigma (column `noise`).
Finished departures are kept in <name>_parts/, so an interrupted run continues.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CONFIG, DIRECTIONS, RUNS

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from controllers import DeparturePlan, MPCPersistence, Oracle
from data import Graph, departures
from simulate import Departure, sail
from trust import ForecastPlan, LearnedTrustMPC, MPCOnForecast, SkillTrustMPC, TrustMPC, load_trust_net

NOISES = CONFIG["forecast"]["noises"]
_worker = {}


def make_controller(spec, noise):
    kind, _, rest = spec.partition(":")
    if kind == "told":
        if "told" not in _worker:
            _worker["told"] = json.loads((RUNS / "forecast_selected.json").read_text())["trust_told_sigma"]
        return TrustMPC(_worker["told"][f"{noise:g}"], "trust_told_sigma")
    if kind == "mpc_forecast":
        return MPCOnForecast()
    if kind == "forecast_plan":
        return ForecastPlan()
    if kind == "skill":
        return SkillTrustMPC()
    if kind == "trust":
        return TrustMPC(float(rest))
    if kind == "learned":
        path, _, shift = rest.partition(":")
        if path not in _worker:
            _worker[path] = load_trust_net(RUNS.parent / path if not os.path.isabs(path) else path)
        shift = float(shift or 0.0)
        return LearnedTrustMPC(_worker[path], shift, f"learned:{Path(path).stem}" + (f"{shift:+g}" if shift else ""))
    raise ValueError(f"unknown controller {spec}")


def sail_departure(task):
    atd, specs, noises = task
    if "graph" not in _worker:
        _worker["graph"] = Graph()
    departure = Departure(_worker["graph"], atd)
    rows = []
    for direction in DIRECTIONS:
        for controller in (DeparturePlan(), MPCPersistence(), Oracle()):
            row = sail(controller, departure.voyage(direction))
            rows += [dict(row, noise=noise) for noise in noises]
        for noise in noises:
            for spec in specs:
                controller = make_controller(spec, noise)
                row = sail(controller, departure.voyage(direction, noise))
                trusts = getattr(controller, "trusts", [])
                rows.append(dict(row, noise=noise, mean_trust=float(np.mean(trusts)) if trusts else np.nan,
                                 trusts=" ".join(f"{w:.2f}" for w in trusts),
                                 hours=" ".join(f"{h:.1f}" for h in getattr(controller, "hours", []))))
    return atd, pd.DataFrame(rows)


def run(name, specs, split="val", workers=4, noises=NOISES, atds=None):
    folder = RUNS / "forecast"
    parts = folder / f"{name}_parts"
    parts.mkdir(parents=True, exist_ok=True)
    atds = departures(split) if atds is None else atds
    done = {atd: pd.read_parquet(parts / f"{atd}.parquet") for atd in atds if (parts / f"{atd}.parquet").exists()}
    todo = [(atd, list(specs), list(noises)) for atd in atds if atd not in done]
    print(f"{name}: {len(done)} departures already sailed, {len(todo)} to sail", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, (atd, rows) in enumerate(pool.imap_unordered(sail_departure, todo)):
            rows.to_parquet(parts / f"{atd}.tmp", index=False)
            os.replace(parts / f"{atd}.tmp", parts / f"{atd}.parquet")
            done[atd] = rows
            if i % 10 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
    results = pd.concat([done[atd] for atd in atds], ignore_index=True)
    results.to_parquet(folder / f"{name}.parquet", index=False)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--controllers", nargs="+", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    results = run(args.name, args.controllers, args.split, args.workers)
    from forecast_tables import by_noise
    pd.set_option("display.width", 220)
    print(by_noise(results).round(2).to_string())


if __name__ == "__main__":
    main()
