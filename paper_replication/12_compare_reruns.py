"""Analysis C - current-code re-runs (step 3c) against the published 2024 routes.

Needs outputs of 10_published_tables.py (the two paper_routes_*.parquet) and the
re-run products under __product/_d_Tracce/<graph>/<run>_rerun2026/.
Writes to paper_replication/outputs/:
  rerun_routes.parquet         every re-run route
  rerun_vs_published.csv       route-by-route differences, track deviation, calm-water flag
  fig_rerun_vs_published.png
Run:  python paper_replication/12_compare_reruns.py
"""
import glob, json, os
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
from scipy.spatial import cKDTree
import shapefile                      # pyshp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MPoly
from common import REPO, PRODUCT, INTERMEDIATE as MI, OUT, GRAPH
from figstyle import apply_figure_style, panel_letter

SUFFIX = "_rerun2026"
PF = pq.read_table(OUT + "paper_routes_ferry.parquet").to_pandas()
PS = pq.read_table(OUT + "paper_routes_sailboat.parquet").to_pandas()

# ------------------------------------------------------------ collect re-runs
rows = []
for case, g in GRAPH.items():
    for f in sorted(glob.glob(PRODUCT + f"_d_Tracce/{g}/*{SUFFIX}/*/*/*/Solutions.csv")):
        s = pd.read_csv(f); rel = f.split("/_d_Tracce/")[1].split("/")
        s["case"] = case; s["config"] = rel[2]; s["od"] = rel[3]; s["dep_dir"] = rel[4]; s["dir_new"] = os.path.dirname(f) + "/"
        rows.append(s)
rr = pd.concat(rows, ignore_index=True)
rr["route_type"] = rr["Type"]; rr["direction"] = rr["Departure"] + "_" + rr["Arrival"]
rr["forcing"] = rr["Forcing"].str.lstrip("F"); rr["engine_load"] = rr["Power"].astype(float)
rr["departure_utc"] = pd.to_datetime(rr["dep_dir"], format="%Y%m%d_%H%M")
rr["failed"] = rr["Duration"].isna(); rr["source"] = "rerun_2026"
out = rr.drop(columns=["dir_new"]).copy()
for c in out.columns:
    if out[c].dtype == object:
        out[c] = out[c].astype("string")
pq.write_table(pa.Table.from_pandas(out, preserve_index=False), OUT + "rerun_routes.parquet")
print("re-run routes:", rr.groupby(["case", "route_type"]).size().to_dict())

# ------------------------------------------------------------ track deviation (symmetric mean / max distance, nmi)
def densify(xy, step_nmi=0.5):
    pts = [xy[0]]
    for a, b in zip(xy[:-1], xy[1:]):
        dl = np.hypot((b[0] - a[0]) * np.cos(np.radians((a[1] + b[1]) / 2)), b[1] - a[1]) * 60
        n = max(int(dl / step_nmi), 1); pts += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(pts)
def track_dev(p1, p2):
    a, b = [np.array([[w["lon"], w["lat"]] for w in json.load(open(p))]) for p in (p1, p2)]
    p, q = densify(a), densify(b); lat0 = np.radians(np.mean(np.r_[p[:, 1], q[:, 1]]))
    P = np.c_[p[:, 0] * np.cos(lat0) * 60, p[:, 1] * 60]; Q = np.c_[q[:, 0] * np.cos(lat0) * 60, q[:, 1] * 60]
    d1, _ = cKDTree(Q).query(P); d2, _ = cKDTree(P).query(Q)
    return 0.5 * (d1.mean() + d2.mean()), max(d1.max(), d2.max())

# ------------------------------------------------------------ match with published routes
pub = pd.concat([PF, PS], ignore_index=True); pub["engine_load"] = pub["engine_load"].astype(float)
keys = ["case", "direction", "forcing", "engine_load", "departure_utc", "route_type"]
m = rr.merge(pub[keys + ["Distance", "Duration", "CO2t", "dDuration", "dCO2t", "failed", "run", "config", "od", "dep_dir"]],
             on=keys, how="left", suffixes=("_new", "_pub"), indicator="match")
assert (m.match == "both").all(), "some re-run routes have no published counterpart"
for q in ["Distance", "Duration", "CO2t"]:
    m[f"rel_diff_{q}_pct"] = 100 * (m[f"{q}_new"] / m[f"{q}_pub"] - 1)
devs, calm_pub, calm_new = [], [], []
for r in m.to_dict("records"):
    pdir = f"{MI}{GRAPH[r['case']]}/{r['run']}/{r['config_pub']}/{r['od_pub']}/{r['dep_dir_pub']}/"
    p1, p2 = pdir + f"{r['route_type']}_voyageplan.json", r["dir_new"] + f"{r['route_type']}_voyageplan.json"
    devs.append(track_dev(p1, p2) if os.path.exists(p1) and os.path.exists(p2) else (np.nan, np.nan))
    if r["case"] == "ferry":     # calm water = a waypoint (except the arrival) with Hs exactly 0
        calm_pub.append(any(w.get("Hs") == 0 for w in json.load(open(p1))[:-1]))
        calm_new.append(any(w.get("Hs") == 0 for w in json.load(open(p2))[:-1]))
    else:
        calm_pub.append(np.nan); calm_new.append(np.nan)
m["track_dev_mean_nmi"], m["track_dev_max_nmi"] = zip(*devs)
m["calm_segment_pub"], m["calm_segment_new"] = calm_pub, calm_new
m["identical"] = ((m[["rel_diff_Duration_pct", "rel_diff_Distance_pct"]].abs().fillna(0) < 1e-6).all(axis=1)
                  & ((m.rel_diff_CO2t_pct.abs() < 1e-6) | m.rel_diff_CO2t_pct.isna()) & (m.failed_new == m.failed_pub))
cols = ["case", "direction", "forcing", "engine_load", "departure_utc", "route_type", "failed_pub", "failed_new",
        "Distance_pub", "Distance_new", "Duration_pub", "Duration_new", "CO2t_pub", "CO2t_new", "dDuration_pub", "dDuration_new",
        "dCO2t_pub", "dCO2t_new", "rel_diff_Distance_pct", "rel_diff_Duration_pct", "rel_diff_CO2t_pct",
        "track_dev_mean_nmi", "track_dev_max_nmi", "identical", "calm_segment_pub", "calm_segment_new"]
m[cols].sort_values(keys).to_csv(OUT + "rerun_vs_published.csv", index=False)

print(m.groupby(["case", "route_type"]).agg(n=("identical", "size"), identical=("identical", "sum"),
      max_abs_dCO2=("rel_diff_CO2t_pct", lambda s: s.abs().max()), max_abs_dDur=("rel_diff_Duration_pct", lambda s: s.abs().max()),
      max_track_dev_nmi=("track_dev_max_nmi", "max")).round(3).to_string())
f = m[m.case == "ferry"]
print("ferry: identical vs calm segment on published OR re-run track:")
print(pd.crosstab(f.identical, f.calm_segment_pub.astype(bool) | f.calm_segment_new.astype(bool)))
o = f[f.route_type == "CO2t"]
print("mean CO2 saving of sampled CO2-optimal routes: published %.3f %%, re-run %.3f %%" % (-o.dCO2t_pub.mean(), -o.dCO2t_new.mean()))

# ------------------------------------------------------------ figure
apply_figure_style(sizes=(8, 7, 6))
shapes = shapefile.Reader(REPO + "__data/shoreline/ne_10m_land/ne_10m_land.shp").shapes()
rcol = {"dist": "#4c72b0", "time": "#dd8452", "CO2t": "#8172b3"}
rlab = {"dist": "least distance", "time": "least time", "CO2t": "least CO$_2$"}
def land(ax, bbox):
    x0, x1, y0, y1 = bbox
    for s in shapes:
        bx = s.bbox
        if bx[2] < x0 or bx[0] > x1 or bx[3] < y0 or bx[1] > y1:
            continue
        pts = np.array(s.points); parts = list(s.parts) + [len(pts)]
        for a, b in zip(parts[:-1], parts[1:]):
            p = pts[a:b]
            if p[:, 0].max() < x0 or p[:, 0].min() > x1 or p[:, 1].max() < y0 or p[:, 1].min() > y1:
                continue
            ax.add_patch(MPoly(p, closed=True, fc="#ece6da", ec="0.55", lw=0.4, zorder=1))
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect(1 / np.cos(np.radians((y0 + y1) / 2)))
def overlay(ax, g, run, cfg, od, dep, types, bbox, title):
    land(ax, bbox)
    pdir = f"{MI}{g}/{run}/{cfg}/{od}/{dep}/"; ndir = f"{PRODUCT}_d_Tracce/{g}/{run}{SUFFIX}/{cfg}/{od}/{dep}/"
    for t in types:
        for d, ls, lw, al in [(pdir, "-", 2.6, 0.35), (ndir, "--", 1.0, 1.0)]:
            xy = np.array([[w["lon"], w["lat"]] for w in json.load(open(d + f"{t}_voyageplan.json"))])
            ax.plot(xy[:, 0], xy[:, 1], ls=ls, lw=lw, color=rcol[t], alpha=al, zorder=3, solid_capstyle="round")
    ax.set_title(title, loc="left"); ax.set_xlabel("Longitude [°E]"); ax.set_ylabel("Latitude [°N]")
    return [Line2D([], [], color=rcol[t], lw=1.4, label=rlab[t]) for t in types] + \
           [Line2D([], [], color="0.4", lw=2.6, alpha=0.35, label="published 2024"), Line2D([], [], color="0.4", lw=1.0, ls="--", label="re-run 2026")]

n_id = int(f.identical.sum()); s_all = m[m.case == "sailboat"]
fig = plt.figure(figsize=(7.0, 5.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.42, wspace=0.28)
ax = fig.add_subplot(gs[0, :]); dates = sorted(f.departure_utc.unique()); xi = {d: i for i, d in enumerate(dates)}
rng = np.random.default_rng(0)
for t, off in [("dist", -0.22), ("time", 0), ("CO2t", 0.22)]:
    s = f[f.route_type == t]; x = np.array([xi[d] for d in s.departure_utc]) + off + rng.uniform(-0.06, 0.06, len(s))
    ax.scatter(x, s.rel_diff_CO2t_pct, s=9, color=rcol[t], alpha=0.85, lw=0, label=rlab[t], zorder=3)
ax.axhline(0, color="0.6", lw=0.6, zorder=0)
ax.set_xticks(range(len(dates))); ax.set_xticklabels([pd.Timestamp(d).strftime("%d %b") for d in dates])
ax.set_ylabel("CO$_2$ difference,\nre-run vs published [%]"); ax.set_xlim(-0.6, len(dates) - 0.4)
ax.set_title(f"Ferry: {n_id} of {len(f)} routes identical; every difference involves a calm-water (Hs = 0) segment", loc="left")
ax.legend(loc="lower left", frameon=False, fontsize=6, ncol=3, handletextpad=0.2); ax.margins(y=0.15)
ax.text(0.995, 0.04, f"sailboat: {int(s_all.identical.sum())} of {len(s_all)} routes identical (not shown)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color="0.35")
panel_letter(ax, "a")
ax = fig.add_subplot(gs[1, 0])
h = overlay(ax, GRAPH["ferry"], "ptorres_toulon", "unizd_Ferry__P070__Fcu-wa", "ITPTO_FRTLN", "20220109_0300",
            ["dist", "time", "CO2t"], (5.4, 9.9, 40.6, 43.4), "Fig. 11a departure, 9 Jan (χ = 70 %)")
ax.legend(handles=h, loc="lower left", frameon=False, fontsize=6); panel_letter(ax, "b")
ax = fig.add_subplot(gs[1, 1])
h = overlay(ax, GRAPH["sailboat"], "Aegean__SP_rev", "unige_First_367__P000__Fcu-wi", "GRMON_TRMRM", "20220824_0300",
            ["dist", "time"], (22.9, 28.6, 35.2, 37.6), "Fig. 13a departure, 24 Aug (sailboat)")
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False, fontsize=6, ncol=2); panel_letter(ax, "c")
fig.savefig(OUT + "fig_rerun_vs_published.png", dpi=300, bbox_inches="tight")
print("wrote", OUT)
