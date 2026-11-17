"""Analysis B - compare the graphs shipped with the paper data against the graphs
rebuilt by the current code (step 3a), to show they differ only in the
projection origin of x (lon_0 = 0 in 2024, lon_0 = lonMin now).

Run after 03_run_pipeline.sh (step 3a):  python paper_replication/11_check_graphs.py
Writes paper_replication/outputs/graph_check.csv
"""
import numpy as np, pandas as pd
from common import INDATA, PRODUCT, GRAPH, OUT

LONMIN = {"Tyrrhenian_nu04_inv012_T06": 4.8, "Aegean_nu05_inv015_T06": 23.1}
rows = []
for case, g in GRAPH.items():
    a, b = INDATA + f"__product/{g}/", PRODUCT + f"_a_Grafi/{g}/"
    na, nb = np.load(a + "node_location.npz"), np.load(b + "node_location.npz")
    da = pd.DataFrame({k: na[k] for k in ["node", "lat", "lon"]}).set_index("node")
    db = pd.DataFrame({k: nb[k] for k in ["node", "lat", "lon"]}).set_index("node")
    j = da.join(db, lsuffix="_s", rsuffix="_r", how="outer")
    ea, eb = np.load(a + "edgeCenters.npz"), np.load(b + "edgeCenters.npz")
    la, lb = np.load(a + "edgeLengths.npz"), np.load(b + "edgeLengths.npz")
    same_order = ea["edges"].shape == eb["edges"].shape and np.array_equal(ea["edges"], eb["edges"])
    dx = na["x"] - nb["x"]
    rows.append(dict(graph=g, nodes_shipped=len(na["node"]), nodes_rebuilt=len(nb["node"]),
                     node_ids_and_latlon_identical=bool(j.notna().all().all() and (j.lat_s == j.lat_r).all() and (j.lon_s == j.lon_r).all()),
                     edges_shipped=len(ea["edges"]), edges_rebuilt=len(eb["edges"]), edge_order_identical=bool(same_order),
                     max_rel_edge_length_diff=float(np.nanmax(np.abs(la["edges_lengths"] - lb["edges_lengths"]) / np.abs(la["edges_lengths"]))) if same_order else np.nan,
                     x_offset_min_m=float(dx.min()), x_offset_max_m=float(dx.max()),
                     lonMin_times_111319p5_m=LONMIN[g] * 111319.49079327357))
res = pd.DataFrame(rows); res.to_csv(OUT + "graph_check.csv", index=False)
print(res.T.to_string())
