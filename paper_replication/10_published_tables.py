"""Analysis A - the published 2024 routes (Zenodo 10674082) against the paper.

Reads only data/intermediate/. Writes to paper_replication/outputs/:
  data_inventory.csv              route folders and log files per configuration
  paper_routes_ferry.parquet      all published ferry routes (one row per route type)
  paper_routes_sailboat.parquet   all published sailboat routes
  paper_vs_published_tables.csv   Tables 9, 10, 11 + text statistics: paper vs recomputed
  fig_reproduce_fig12b_fig14b.png
Runtime ~2 min (parsing 8,760 Solutions.csv files).
Run:  python paper_replication/10_published_tables.py
"""
import glob, os
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import INTERMEDIATE as M, OUT, GRAPH
from figstyle import apply_figure_style, panel_letter

# ------------------------------------------------------------ inventory
rows = []
for case, base in GRAPH.items():
    for run in sorted(os.listdir(M + base)):
        p = M + base + "/" + run
        if not os.path.isdir(p):
            continue
        for cfg in sorted(x for x in os.listdir(p) if os.path.isdir(p + "/" + x)):
            for od in sorted(x for x in os.listdir(p + "/" + cfg) if os.path.isdir(f"{p}/{cfg}/{x}")):
                po = f"{p}/{cfg}/{od}"
                deps = sorted(d for d in os.listdir(po) if os.path.isdir(po + "/" + d))
                cnt = {k: 0 for k in ["Solutions.csv", "dist_log.yaml", "time_log.yaml", "CO2t_log.yaml"]}
                for d in deps:
                    fs = set(os.listdir(po + "/" + d))
                    for k in cnt:
                        cnt[k] += k in fs
                dates = pd.to_datetime([d[:8] for d in deps], format="%Y%m%d")
                missing = pd.date_range("2022-01-01", "2022-12-31").difference(dates)
                rows.append(dict(case=case, run=run, config=cfg, od=od, n_departures=len(deps),
                                 first=str(dates.min().date()), last=str(dates.max().date()),
                                 missing_dates=",".join(str(x.date()) for x in missing),
                                 n_Solutions=cnt["Solutions.csv"], n_dist_log=cnt["dist_log.yaml"],
                                 n_time_log=cnt["time_log.yaml"], n_CO2t_log=cnt["CO2t_log.yaml"]))
inv = pd.DataFrame(rows)
inv.to_csv(OUT + "data_inventory.csv", index=False)
print(inv.groupby("case").n_departures.agg(["count", "sum"]))

# ------------------------------------------------------------ tidy route tables
def tidy(d, case):
    d = d.copy(); d.insert(0, "case", case)
    d["direction"] = d["Departure"] + "_" + d["Arrival"]
    d["forcing"] = d["Forcing"].str.lstrip("F")
    d["engine_load"] = d["Power"].astype(float)
    d["departure_utc"] = pd.to_datetime(d["dep_dir"], format="%Y%m%d_%H%M")
    d["route_type"] = d["Type"]
    d["failed"] = d["Duration"].isna()          # infeasible route (e.g. sailboat no-go zone)
    d["source"] = "published_2024"
    lead = ["case", "source", "direction", "forcing", "engine_load", "departure_utc", "route_type", "failed",
            "Distance", "Duration", "CO2t", "dDistance", "dDuration", "dCO2t", "dCII"]
    return d[lead + [c for c in d.columns if c not in lead]]

pt = {}
for case, base in GRAPH.items():
    frames = []
    for f in sorted(glob.glob(M + base + "/*/*/*/*/Solutions.csv")):
        s = pd.read_csv(f); parts = f[len(M):].split("/")
        s.insert(0, "run", parts[1]); s.insert(1, "config", parts[2]); s.insert(2, "od", parts[3]); s.insert(3, "dep_dir", parts[4])
        frames.append(s)
    pt[case] = tidy(pd.concat(frames, ignore_index=True), case)
    out = pt[case].copy()
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].astype("string")
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), OUT + f"paper_routes_{case}.parquet")
    print(case, pt[case].shape, pt[case].groupby("route_type").size().to_dict())
F, S = pt["ferry"], pt["sailboat"]

# ------------------------------------------------------------ Table 9: ferry CO2 savings (CO2-optimal vs least distance)
c = F[F.route_type == "CO2t"].copy(); c["save"] = -c.dCO2t
t9 = c.groupby(["direction", "forcing", "engine_load"]).save.mean().unstack(); t9["Avg"] = t9.mean(axis=1)
paper9 = {("ITPTO_FRTLN", "wa"): [2.9, 2.2, 1.4, 1.0, 1.9], ("ITPTO_FRTLN", "cu-wa"): [3.4, 2.5, 1.7, 1.2, 2.2],
          ("FRTLN_ITPTO", "wa"): [0.9, 0.6, 0.4, 0.3, 0.6], ("FRTLN_ITPTO", "cu-wa"): [1.4, 1.2, 0.7, 0.6, 1.0]}
rows = []
for (d, f), vals in paper9.items():
    for col, pv in zip([0.7, 0.8, 0.9, 1.0, "Avg"], vals):
        rows.append(dict(table="Table 9", quantity="mean CO2 saving [%]", direction=d, forcing=f, engine_load=col,
                         paper=pv, recomputed=t9.loc[(d, f), col]))

# ------------------------------------------------------------ Table 11: sailboat time savings and failure counts
tm = S[S.route_type == "time"].copy(); tm["save"] = -tm.dDuration
paper11 = {("GRMON_TRMRM", "wi"): (2.5, 256, 1), ("GRMON_TRMRM", "wi-le"): (2.3, 275, 1), ("GRMON_TRMRM", "cu-wi"): (3.1, 254, 1),
           ("GRMON_TRMRM", "cu-wi-le"): (3.2, 267, 0), ("TRMRM_GRMON", "wi"): (2.3, 308, 1), ("TRMRM_GRMON", "wi-le"): (2.4, 328, 3),
           ("TRMRM_GRMON", "cu-wi"): (3.1, 320, 1), ("TRMRM_GRMON", "cu-wi-le"): (3.5, 326, 6)}
for (d, f), (pdT, pNg, pNo) in paper11.items():
    sub = tm[(tm.direction == d) & (tm.forcing == f)]
    ng = int(S[(S.route_type == "dist") & (S.direction == d) & (S.forcing == f)].failed.sum())
    no = 365 - len(sub)        # a failed least-time route has no row in Solutions.csv
    rows += [dict(table="Table 11", quantity="mean time saving -dT* [%]", direction=d, forcing=f, paper=pdT,
                  recomputed=sub.save.mean(), n_used=int(sub.save.notna().sum())),
             dict(table="Table 11", quantity="failed least-distance N_f(g)", direction=d, forcing=f, paper=pNg, recomputed=ng),
             dict(table="Table 11", quantity="failed least-time N_f(o)", direction=d, forcing=f, paper=pNo, recomputed=no)]

# ------------------------------------------------------------ Table 10: bi-exponential fits of the CO2-saving histogram
def biexp(x, a, b, d1, d2):
    return a * (np.exp(-x / d1) + b * np.exp(-x / d2))
paper10 = {0.7: (638, 0.017, 1.7, 29.1), 0.8: (646, 0.022, 1.6, 19.0), 0.9: (662, 0.030, 1.3, 11.3), 1.0: (667, 0.029, 1.4, 8.8)}
cw = c[c.forcing == "cu-wa"]                     # Fig. 12: waves + currents, both directions pooled
edges = np.arange(-2.5, 60, 5); centers = edges[:-1] + 2.5   # 5 % bins centred on 0, 5, 10, ...
hist, fit10 = {}, {}
for chi, pv in paper10.items():
    hist[chi], _ = np.histogram(cw[cw.engine_load == chi].save, bins=edges)
    fit10[chi], _ = curve_fit(biexp, centers, hist[chi], p0=[650, 0.02, 1.5, 15],
                              bounds=([0, 0, 0.1, 0.5], [5000, 1, 20, 200]), maxfev=20000)
    for nm, p, r in zip(["a", "b", "d1", "d2"], pv, fit10[chi]):
        rows.append(dict(table="Table 10", quantity=f"bi-exp fit {nm}", direction="pooled", forcing="cu-wa",
                         engine_load=chi, paper=p, recomputed=r))

# ------------------------------------------------------------ text statistics and example routes
nf = tm[tm.dDuration > 0]
def one(df):
    return float(df.iloc[0])
extra = [
    dict(table="Sect. 5.2.1 text", quantity="ferry routes (cu-wa) with CO2 saving >2 % [share]", direction="pooled", forcing="cu-wa",
         paper=0.10, recomputed=(cw.save > 2).mean(), note="paper: 'more than 1/10'"),
    dict(table="Sect. 5.2.1 text", quantity="ferry routes (cu-wa) with CO2 saving >10 % [1/x]", direction="pooled", forcing="cu-wa",
         paper=38, recomputed=len(cw) / (cw.save > 10).sum(), note="paper: 'about 1/38'"),
    dict(table="Sect. 6.1 text", quantity="max ferry CO2 saving [%]", direction="pooled", forcing="cu-wa",
         paper=50, recomputed=cw.save.max(), note="paper: 'can be halved'"),
    dict(table="Sect. 5.2.2 text", quantity="non-FIFO least-time routes (time route slower than dist)", direction="pooled",
         forcing="all", paper=5, recomputed=len(nf),
         note=", ".join(f"{r.direction} {r.forcing} {r.departure_utc:%Y-%m-%d}" for r in nf.itertuples())),
    dict(table="Fig. 11a", quantity="CO2 saving of example route [%]", direction="ITPTO_FRTLN", forcing="cu-wa", engine_load=0.7,
         paper=35.1, recomputed=one(cw[(cw.engine_load == 0.7) & (cw.direction == "ITPTO_FRTLN") & (cw.departure_utc == "2022-01-09 03:00")].save)),
    dict(table="Fig. 11b", quantity="northbound CO2-optimal routes in bundle", direction="ITPTO_FRTLN", forcing="cu-wa",
         paper=1460, recomputed=len(cw[cw.direction == "ITPTO_FRTLN"])),
    dict(table="Fig. 13a", quantity="time saving of example route [%]", direction="GRMON_TRMRM", forcing="cu-wi",
         paper=14.6, recomputed=one(tm[(tm.direction == "GRMON_TRMRM") & (tm.forcing == "cu-wi") & (tm.departure_utc == "2022-08-24 03:00")].save)),
    dict(table="Sect. 5.2", quantity="ferry route count", paper=5840, recomputed=int((F.route_type == "dist").sum())),
    dict(table="Sect. 5.2", quantity="sailboat route count", paper=2920, recomputed=int((S.route_type == "dist").sum())),
]
cmp = pd.DataFrame(rows + extra); cmp["diff"] = cmp.recomputed - cmp.paper
cmp.to_csv(OUT + "paper_vs_published_tables.csv", index=False)
with pd.option_context("display.width", 200, "display.max_colwidth", 50):
    print(cmp[["table", "quantity", "direction", "forcing", "engine_load", "paper", "recomputed"]].round(3).to_string())

# ------------------------------------------------------------ figure: Fig. 12b and Fig. 14b reproduced
apply_figure_style(sizes=(8, 7, 6))
tt = tm.pivot_table(index=["direction", "departure_utc"], columns="forcing", values="Duration")
rel = {f: 100 * (tt[f] / tt["wi"] - 1) for f in ["cu-wi", "wi-le", "cu-wi-le"]}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(wspace=0.32))
ax = axs[0]; cmap = plt.get_cmap("Blues")
cols = {chi: cmap(v) for chi, v in zip(paper10, [0.45, 0.62, 0.8, 0.95])}
xx = np.linspace(0, 55, 200); hs = []
for chi in paper10:
    h = hist[chi]; nz = h > 0
    ax.plot(centers[nz], h[nz], "o", ms=3.5, color=cols[chi], zorder=3)
    ax.plot(xx, biexp(xx, *fit10[chi]), "-", lw=1.2, color=cols[chi])
    ax.plot(xx, biexp(xx, *paper10[chi]), "--", lw=0.9, color=cols[chi], alpha=0.8)
    hs.append(Line2D([], [], marker="o", ms=3.5, lw=1.2, color=cols[chi], label=f"χ = {int(chi*100)} %"))
ax.set_yscale("log"); ax.set_ylim(0.6, 1500); ax.set_xlim(-3, 58)
ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(["1", "10", "100", "1k"])
ax.set_xlabel("CO$_2$ saving vs least-distance route [%]"); ax.set_ylabel("Routes per 5 % bin")
ax.set_title("Ferry CO$_2$ savings: published routes", loc="left")
l1 = ax.legend(handles=[Line2D([], [], marker="o", ls="", color="0.35", ms=3.5, label="published routes (counts)"),
                        Line2D([], [], ls="-", color="0.35", label="bi-exponential fit, this check"),
                        Line2D([], [], ls="--", color="0.35", label="paper Table 10 fit")],
               loc="upper right", frameon=False, fontsize=6)
ax.add_artist(l1)
ax.legend(handles=hs, loc="center right", bbox_to_anchor=(1.0, 0.55), frameon=False, fontsize=6, title="engine load", title_fontsize=6)
panel_letter(ax, "a")
ax = axs[1]
fcol = {"cu-wi": "#1b9e77", "wi-le": "#d95f02", "cu-wi-le": "#7570b3"}
flab = {"cu-wi": "wind + currents", "wi-le": "wind + leeway", "cu-wi-le": "wind + currents + leeway"}
bins = np.arange(-10, 10.5, 1)
for f in ["cu-wi", "wi-le", "cu-wi-le"]:
    v = rel[f].dropna()
    ax.hist(v, bins=bins, histtype="step", lw=1.3, color=fcol[f], label=f"{flab[f]}\n(n = {len(v)})")
ax.axvline(0, color="0.6", lw=0.6, zorder=0)
ax.set_xlabel("Duration relative to wind-only route [%]"); ax.set_ylabel("Least-time routes")
ax.set_title("Sailboat: effect of currents and leeway", loc="left")
ax.legend(loc="upper left", frameon=False, fontsize=6, labelspacing=0.9, bbox_to_anchor=(0.0, 1.0)); ax.margins(y=0.08)
panel_letter(ax, "b")
fig.savefig(OUT + "fig_reproduce_fig12b_fig14b.png", dpi=300, bbox_inches="tight")
print("wrote", OUT)
