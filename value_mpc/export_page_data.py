"""Data for the one-page website: results tables and the routes of the test voyages for every lam.

    python value_mpc/export_page_data.py --workers 3        (after learn.py and final_test.py)

For the interactive figure the selected network sails every test voyage with each value of lam on
the slider (0 = MPC with persistence), next to the departure plan, the myopic rule and the oracle.
This sweep is for illustration only: the lam of the reported result was chosen on the validation
weeks (runs/selected.json) before the test weeks were sailed.

Output: runs/page_data.json (read by build_page.py).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CONFIG, COST_KEY, COST_UNIT, DIRECTIONS, RUNS

import argparse
import datetime
import json
import math
import multiprocessing as mp

import numpy as np
import pandas as pd

from controllers import DeparturePlan, LearnedValueMPC, Myopic, Oracle
from data import Graph, departures
from evaluate import summary_table
from model import load_model
from simulate import Departure, sail

LAMS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
PORT_NAMES = {"GRMON": "Monemvasia", "TRMRM": "Marmaris", "ITPTO": "Porto Torres", "FRTLN": "Toulon"}
_worker = {}


def sail_departure(task):
    atd, checkpoint = task
    if "graph" not in _worker:
        _worker["graph"] = Graph()
        _worker["model"] = load_model(checkpoint)
    graph = _worker["graph"]
    departure = Departure(graph, atd)
    voyages = []
    for direction in DIRECTIONS:
        def run(controller):
            voyage = departure.voyage(direction)
            result = sail(controller, voyage)
            nodes = [voyage.start] + [int(graph.head[e]) for e in voyage.edges_sailed]
            return dict(cost=result[COST_KEY] if result["reached_port"] else None, path=nodes)
        voyages.append(dict(atd=atd, start=direction[0], arrival=direction[1],
                            myopic=run(Myopic()), plan=run(DeparturePlan()), oracle=run(Oracle()),
                            learned=[run(LearnedValueMPC(_worker["model"], lam)) for lam in LAMS]))
    return voyages


def clean(value):
    """JSON-safe: NaN / inf -> None, NumPy numbers -> Python numbers."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def sweep_table(voyages):
    """Mean result on the test voyages for every lam of the slider (rows as evaluate.summary_table)."""
    rows = []
    for voyage in voyages:
        key = dict(atd=voyage["atd"], start=voyage["start"], arrival=voyage["arrival"])
        rows.append(dict(key, method="replan_when_blocked", **{COST_KEY: voyage["plan"]["cost"]}))
        rows.append(dict(key, method="oracle", **{COST_KEY: voyage["oracle"]["cost"]}))
        rows.append(dict(key, method="mpc_persistence", **{COST_KEY: voyage["learned"][0]["cost"]}))
        rows += [dict(key, method=f"lam_{lam:g}", **{COST_KEY: run["cost"]}) for lam, run in zip(LAMS, voyage["learned"])]
    results = pd.DataFrame(rows).astype({COST_KEY: float})
    table = summary_table(results, [f"lam_{lam:g}" for lam in LAMS])
    table.insert(0, "lam", LAMS)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    selected = json.loads((RUNS / "selected.json").read_text())
    checkpoint = str(RUNS / "models" / f"{selected['checkpoint']}.pt")
    with mp.get_context("spawn").Pool(args.workers) as pool:
        voyages = [v for part in pool.map(sail_departure, [(atd, checkpoint) for atd in departures("test")]) for v in part]
    graph = Graph()
    year = summary_table(pd.read_parquet(RUNS / "controllers.parquet"))
    data = dict(
        built=datetime.date.today().isoformat(), cost_unit=COST_UNIT, lams=LAMS, selected=selected,
        graph=dict(lat=np.round(graph.lat, 4).tolist(), lon=np.round(graph.lon, 4).tolist()),
        ports={code: dict(node=graph.port(code), name=PORT_NAMES.get(code, code)) for code in CONFIG["ports"]},
        test=pd.read_csv(RUNS / "test_table.csv").to_dict(orient="records"),
        differences=pd.read_csv(RUNS / "test_differences.csv").to_dict(orient="records"),
        year=year.to_dict(orient="records"),
        learning=pd.read_csv(RUNS / "learning_full.csv").to_dict(orient="records"),
        sweep=sweep_table(voyages).to_dict(orient="records"),
        voyages=voyages)
    out = RUNS / "page_data.json"
    out.write_text(json.dumps(clean(data), separators=(",", ":")))
    print(f"{out}: {out.stat().st_size / 1e6:.2f} MB, {len(voyages)} voyages x {len(LAMS)} values of lam")


if __name__ == "__main__":
    main()
