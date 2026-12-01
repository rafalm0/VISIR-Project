#!/usr/bin/env python
"""Check exported RL edge weights against VISIR-2's own products.

    python data/rl_adapted/verify_edge_weights.py --graph-dir data/rl_adapted/Tyrrhenian_nu04_inv012_T06

1) arrays: every exported weights/<set>/<ATD>.npz that has a native Pesi file
   (__product/_c_Pesi/<graph>/<vessel>/[<chi*100>/]k*/<forcing>_<ATD>_*.npz) is
   compared element-wise with its sh_delay / sh_CO2t (NaN masks must agree).
2) routes: every VISIR voyage plan in __product/_d_Tracce/<graph>/*/<set>/<ports>/<ATD>/
   (dist/time/CO2t optimal, both directions) is replayed on the exported arrays with
   the transition rule of _d_Tracce/get_trackMetrics.trackMetrics:
       col = min(int(60 * t // Dtau), Ntau);  t += time_h[e, col];  CO2 += co2_t[e, col]
   and the final time / CO2 are compared with the plan's cumTime / cumCO2.
Writes <graph-dir>/verify_report.csv and prints a summary.
"""
import argparse, glob, json, os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def replay(nodes, eidx, time_h, co2_t, dtau_min):
    t = c = 0.0
    ncol = time_h.shape[1]
    for u, v in zip(nodes[:-1], nodes[1:]):
        if not np.isfinite(t):      # trackMetrics: route not possible -> NaN
            return np.nan, np.nan
        e = eidx[(u, v)]
        col = min(int((60.0 * t) // dtau_min), ncol - 1)
        t += float(time_h[e, col])
        c += float(co2_t[e, col]) if co2_t is not None else 0.0
    return t, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-dir", required=True)
    args = ap.parse_args()
    root = Path(args.graph_dir).resolve()
    ext = root.name
    edges = np.load(root / "graph" / "edges.npy")
    eidx = {(int(a), int(b)): i for i, (a, b) in enumerate(edges)}
    if len(eidx) != len(edges):
        raise SystemExit("duplicate (tail, head) pairs in edges.npy: replay needs a multigraph-aware lookup")
    rows = []
    n_files = 0
    for wf in sorted(root.glob("weights/*/*.npz")):
        n_files += 1
        sett, atd = wf.parent.name, wf.stem
        vessel, tag, forcing = sett.split("__")
        t0 = atd.replace("_", "T") + "00"
        sub = vessel if tag == "P000" else f"{vessel}/{int(tag[1:])}"
        native = sorted(glob.glob(str(REPO / "__product/_c_Pesi" / ext / sub / "k*" / f"{forcing}_{t0}_*.npz")))
        plans = sorted(glob.glob(str(REPO / "__product/_d_Tracce" / ext / "*" / sett / "*" / atd / "*_voyageplan.json")))
        if not native and not plans:
            continue                      # nothing to compare with: do not read the arrays
        z = np.load(wf)
        meta = json.loads(str(z["meta"]))
        th = z["time_h"]
        co2 = z["co2_t"] if "co2_t" in z.files else None
        base = dict(set=sett, atd=atd, dtype=str(th.dtype))
        if native:
            nz = np.load(native[0], allow_pickle=True)
            nd = nz["sh_delay"]
            same_nan = bool(np.array_equal(np.isnan(nd), np.isnan(th)))
            m = ~np.isnan(nd)
            r = dict(base, check="native_array", ref=os.path.basename(native[0]), nan_mask_equal=same_nan,
                     max_abs_diff_time_h=float(np.max(np.abs(nd[m] - th[m]))),
                     max_rel_diff_time=float(np.max(np.abs(nd[m] - th[m]) / np.abs(nd[m]))))
            if co2 is not None:
                nc = nz["sh_CO2t"]; mc = ~np.isnan(nc)
                r["max_abs_diff_co2_t"] = float(np.max(np.abs(nc[mc] - co2[mc])))
            else:
                nc = nz["sh_CO2t"]
                r["max_abs_diff_co2_t"] = float(np.nanmax(np.abs(nc))) if np.isfinite(nc).any() else 0.0
            rows.append(r)
        # 2) voyage plans
        for vp in plans:
            plan = json.load(open(vp))
            nodes = [int(p["node_ID"]) for p in plan]
            t, c = replay(nodes, eidx, th, co2, meta["Dtau_min"])
            T, C = (np.nan if plan[-1][k] is None else float(plan[-1][k]) for k in ("cumTime", "cumCO2"))
            parts = Path(vp).parts
            both_nan = np.isnan(t) and np.isnan(T)
            rows.append(dict(base, check="route_replay", both_nan=both_nan, ref="/".join(parts[-5:-4] + parts[-3:-2] + (Path(vp).stem,)),
                             route_time_h=T, replay_time_h=t, abs_diff_time_h=0.0 if both_nan else abs(t - T),
                             route_co2_t=C, replay_co2_t=c,
                             abs_diff_co2_t=(0.0 if both_nan else abs(c - C)) if co2 is not None else np.nan, n_legs=len(nodes) - 1))
    df = pd.DataFrame(rows)
    df.to_csv(root / "verify_report.csv", index=False)
    if df.empty:
        print("nothing to verify"); return
    for chk, g in df.groupby("check"):
        cols = [c for c in g.columns if c.startswith(("max_abs", "max_rel", "abs_diff"))]
        print(f"{chk}: {len(g)} comparisons; worst " +
              ", ".join(f"{c}={g[c].max():.3g}" for c in cols if g[c].notna().any()) +
              (f"; routes NaN in both (infeasible) {int(g['both_nan'].sum())}" if chk == "route_replay" else "") +
              (f"; NaN masks equal in {int(g['nan_mask_equal'].sum())}/{len(g)}" if "nan_mask_equal" in g and chk == "native_array" else ""))
    print(f"{n_files} weight files present; {df['atd'].nunique()} departures had reference products")
    print(f"report: {root / 'verify_report.csv'}")


if __name__ == "__main__":
    main()
