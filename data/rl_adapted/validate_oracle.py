#!/usr/bin/env python
"""Check the re-implemented solvers against VISIR-2's own routes.

    python data/rl_adapted/validate_oracle.py --graph-dir data/rl_adapted/Tyrrhenian_nu04_inv012_T06

For every VISIR voyage plan of the current-code re-runs
(__product/_d_Tracce/<graph>/*_rerun2026/<set>/<ports>/<ATD>/{dist,time,CO2t}_voyageplan.json)
the same route is recomputed from the exported float32 arrays
(dist -> distance_route, time / CO2t -> tdep_dijkstra) and compared:
identical node sequence, and |replayed time / CO2 - VISIR cumTime / cumCO2|.
Writes <graph-dir>/baselines/validate_oracle.csv.
"""
import argparse, glob, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE)]
os.environ.setdefault("PYTHONPATH", str(REPO))
from rl_data import VisirGraph, WeightStore          # noqa: E402
from oracle import tdep_dijkstra, replay, distance_route   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-dir", required=True)
    args = ap.parse_args()
    g = VisirGraph(args.graph_dir)
    ws = WeightStore(g.root)
    ext = g.root.name
    edgelist = REPO / "__product/_a_Grafi" / ext / f"{ext}.weighted_edgelist"
    plans = sorted(glob.glob(str(REPO / "__product/_d_Tracce" / ext / "*_rerun2026" / "*" / "*" / "*" / "*_voyageplan.json")))
    dist_cache, rows = {}, []
    loaded = (None, None)
    for vp in plans:
        p = Path(vp)
        atd, ports, wset, run = p.parent.name, p.parent.parent.name, p.parent.parent.parent.name, p.parents[3].name
        obj = p.name.split("_voyageplan")[0]
        if not (g.root / "weights" / wset / f"{atd}.npz").exists():
            continue
        if loaded[0] != (wset, atd):
            loaded = ((wset, atd), ws.load(wset, atd))
        w = loaded[1]
        plan = json.load(open(vp))
        visir_nodes = [int(x["node_ID"]) for x in plan]
        s, t = g.idx[visir_nodes[0]], g.idx[visir_nodes[-1]]
        if obj == "dist":
            if (s, t) not in dist_cache:
                dist_cache[(s, t)] = distance_route(g, s, t, edgelist)
            path = dist_cache[(s, t)]
        else:
            path, _ = tdep_dijkstra(g, w["time_h"], w["co2_t"], s, t, w["Dtau_h"],
                                    objective="time" if obj == "time" else "co2")
        T, C = replay(g, path, w["time_h"], w["co2_t"], w["Dtau_h"])
        VT, VC = (np.nan if plan[-1][k] is None else float(plan[-1][k]) for k in ("cumTime", "cumCO2"))
        rows.append(dict(run=run, set=wset, ports=ports, atd=atd, objective=obj,
                         same_path=g.visir_path(path) == visir_nodes if path else False,
                         n_legs=len(visir_nodes) - 1, visir_time_h=VT, time_h=T, visir_co2_t=VC, co2_t=C,
                         abs_diff_time_h=abs(T - VT), abs_diff_co2_t=abs(C - VC)))
    df = pd.DataFrame(rows)
    out = g.root / "baselines"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "validate_oracle.csv", index=False)
    print(f"{len(df)} VISIR routes compared ({df.atd.nunique()} departures, {df.set.nunique()} weight sets)")
    for obj, d in df.groupby("objective"):
        print(f"  {obj:5s}: identical node sequence {int(d.same_path.sum())}/{len(d)}; "
              f"max |dT| {d.abs_diff_time_h.max():.2e} h, max |dCO2| {d.abs_diff_co2_t.max():.2e} t")
    bad = df[~df.same_path]
    if len(bad):
        print(bad[["set", "ports", "atd", "objective", "visir_time_h", "time_h", "visir_co2_t", "co2_t"]].to_string())
    print(f"report: {out / 'validate_oracle.csv'}")


if __name__ == "__main__":
    main()
