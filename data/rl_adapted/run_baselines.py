#!/usr/bin/env python
"""Oracle and baseline routes for every departure / engine load / forcing / direction.

    python data/rl_adapted/run_baselines.py --graph-dir data/rl_adapted/Tyrrhenian_nu04_inv012_T06 --workers 2

Methods (each route is evaluated with `replay` on the TRUE time-dependent weights):
    oracle_time   VISIR time-dependent Dijkstra, least time          (perfect information)
    oracle_co2    VISIR time-dependent Dijkstra, least CO2           (perfect information)
    ic_time       Dijkstra on the departure-time weights (column 0), least time
    ic_co2        Dijkstra on the departure-time weights (column 0), least CO2
    dist          VISIR least-distance route (weather independent)
Directions are taken from the Tracce namelists of each configuration (portCodes start/arrival).
Output: <graph-dir>/baselines/routes.csv (appended per departure, resumable) -> routes.parquet.
"""
import argparse, csv, json, os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import multiprocessing as mp

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE)]
os.environ.setdefault("PYTHONPATH", str(REPO))
from rl_data import VisirGraph, WeightStore                                    # noqa: E402
from oracle import tdep_dijkstra, replay, initial_condition_route, distance_route  # noqa: E402

COLS = ["set", "vessel", "chi", "forcing", "atd", "start", "arrival", "method", "time_h", "co2_t",
        "dist_nm", "n_legs", "path_visir_ids"]
_G = _W = _DIRS = _DIST = None


def _init(graph_dir, dirs, dist_paths):
    global _G, _W, _DIRS, _DIST
    _G, _W, _DIRS, _DIST = VisirGraph(graph_dir), WeightStore(graph_dir), dirs, dist_paths


def _row(wset, atd, a, b, method, path, w):
    g = _G
    vessel, tag, forcing = wset.split("__")
    T, C = replay(g, path, w["time_h"], w["co2_t"], w["Dtau_h"])
    d = float(g.length_nm[g.path_edges(path)].sum()) if path else float("nan")
    return dict(set=wset, vessel=vessel, chi=int(tag[1:]) / 100, forcing=forcing, atd=atd, start=a, arrival=b,
                method=method, time_h=T, co2_t=C if w["co2_t"] is not None else float("nan"), dist_nm=d,
                n_legs=len(path) - 1 if path else 0,
                path_visir_ids=" ".join(map(str, g.visir_path(path))) if path else "")


def run_one(task):
    wset, atd = task
    w = _W.load(wset, atd)
    rows = []
    for (a, b), (s, t) in _DIRS.items():
        args = (_G, w["time_h"], w["co2_t"], s, t, w["Dtau_h"])
        rows.append(_row(wset, atd, a, b, "oracle_time", tdep_dijkstra(*args, objective="time")[0], w))
        rows.append(_row(wset, atd, a, b, "ic_time", initial_condition_route(*args, objective="time")[0], w))
        if w["co2_t"] is not None:
            rows.append(_row(wset, atd, a, b, "oracle_co2", tdep_dijkstra(*args, objective="co2")[0], w))
            rows.append(_row(wset, atd, a, b, "ic_co2", initial_condition_route(*args, objective="co2")[0], w))
        rows.append(_row(wset, atd, a, b, "dist", _DIST[(a, b)], w))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-dir", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    g = VisirGraph(args.graph_dir)
    ws = WeightStore(g.root)
    ext = g.root.name
    out = g.root / "baselines"
    out.mkdir(exist_ok=True)
    # directions from the Tracce namelists of the exported configurations
    dirs = {}
    for c in json.load(open(g.root / "configs.json")):
        for n in c["namelists"]:
            raw = yaml.safe_load(open(REPO / "__namelist/_d_Tracce" / f"{n}.yaml"))
            a, b = raw["portCodes"]["start"], raw["portCodes"]["arrival"]
            dirs[(a, b)] = g.ports(a, b)
    edgelist = REPO / "__product/_a_Grafi" / ext / f"{ext}.weighted_edgelist"
    dist_paths = {k: distance_route(g, s, t, edgelist) for k, (s, t) in dirs.items()}
    csv_path = out / "routes.csv"
    done = set()
    if csv_path.exists():
        d0 = pd.read_csv(csv_path, usecols=["set", "atd"], dtype=str)
        done = set(zip(d0["set"], d0["atd"]))
    tasks = [(s, a) for s in ws.sets() for a in ws.departures(s) if (s, a) not in done]
    tasks = tasks[: args.limit] if args.limit else tasks
    print(f"directions {sorted(dirs)}; {len(tasks)} (set, departure) tasks to do, {len(done)} done", flush=True)
    t0 = time.time()
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as fh, mp.get_context("spawn").Pool(
            args.workers, initializer=_init, initargs=(str(g.root), dirs, dist_paths)) as pool:
        wr = csv.DictWriter(fh, fieldnames=COLS)
        if new:
            wr.writeheader()
        for i, rows in enumerate(pool.imap_unordered(run_one, tasks, chunksize=4), 1):
            wr.writerows(rows)
            if i % 100 == 0 or i == len(tasks):
                fh.flush()
                el = time.time() - t0
                print(f"  {i}/{len(tasks)}  {el / 60:.1f} min, ~{el / i * (len(tasks) - i) / 60:.0f} min left", flush=True)
    df = pd.read_csv(csv_path, dtype={"atd": str})
    df.to_parquet(out / "routes.parquet", index=False)
    print(f"{len(df)} routes -> {out / 'routes.parquet'}", flush=True)


if __name__ == "__main__":
    main()
