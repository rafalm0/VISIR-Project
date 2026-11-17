"""Step 2 - write the adapted paper namelists and the job lists.

Adapts the 16 namelists shipped in data/indata/.../__namelist (2024 schema) to
the current template schema (see namelist_adaptations.md for every change) and
writes them with the prefix `paper_` into __namelist/:

  _a_Grafi/paper_{Tyrrhenian,Aegean}.yaml
  _b_Campi/paper_{tyrr_cuwa,aegean_cuwi}.yaml          full year, as in the paper
  _b_Campi/paper_campi_<case>_<YYYYMMDD>.yaml           per-departure windows (re-run)
  _d_Tracce/paper_<job>.yaml                            all 365 departures, as in the paper
  _d_Tracce/paper_<job>_d<YYYYMMDD>.yaml                one departure each (re-run)

and the job lists consumed by run_jobs.py into paper_replication/work/:
  jobs_grafi.tsv, jobs_campi.tsv, jobs_tracce_ferry.tsv, jobs_tracce_sailboat.tsv

Run:  python paper_replication/02_make_namelists.py [--out <dir>]
      (--out writes the namelists to <dir>/<module>/ instead of __namelist/, for diffing)
"""
import os, re, sys
import datetime as dt
from common import NAMELIST, PRODUCT, WORK, GRAPH, SAMPLE, CAMPI_DATES, CAMPI_NDAYS, SAILBOAT_MONTHS_RUN, SAILBOAT_SPECIAL

out_root = sys.argv[sys.argv.index("--out") + 1].rstrip("/") + "/" if "--out" in sys.argv else NAMELIST
def write(module, name, text):
    os.makedirs(out_root + module, exist_ok=True)
    open(f"{out_root}{module}/{name}.yaml", "w").write(text)

# ---------------------------------------------------------------- Grafi
grafi = {"Tyrrhenian": dict(latMin=40.48, latMax=43.6, lonMin=4.8, lonMax=12.6, nu=4, invDx=12),
         "Aegean": dict(latMin=35.1, latMax=38.1, lonMin=23.1, lonMax=28.5, nu=5, invDx=14.84)}
for g, v in grafi.items():
    write("_a_Grafi", f"paper_{g}", f"""# Adapted from GMD-2024 paper namelist __namelist/_a_Grafi/{g}.yaml (Zenodo 10674079). See namelist_adaptations.md
productName: '{g}'
extremes:
   latMin: {v['latMin']}
   latMax: {v['latMax']}
   lonMin: {v['lonMin']}
   lonMax: {v['lonMax']}
geometry:
   nu: {v['nu']}
   invDx: {v['invDx']}
prune_collinear: 1
forbidden_area_polygon:   # added (current template key); empty = none, as in 2024
bathymetry:
   file_name: MED_BS_EMODNET2020_s27.4n48.5w-9.e45.nc
   var_name: 'elevation'
   maxDraught: 6
   minCoastDistance: 0   # added (current template default)
   check_coast: 1
profiling: 0   # added
""")

# ---------------------------------------------------------------- Campi
campi = {"tyrr_cuwa": ("Tyrrhenian", 1, 1, 0, "ferry"), "aegean_cuwi": ("Aegean", 1, 0, 1, "sailboat")}
campi_base = {}
for name, (g, cu, wa, wi, case) in campi.items():
    txt = f"""# Adapted from GMD-2024 paper namelist __namelist/_b_Campi/{name}.yaml. See namelist_adaptations.md
graph: paper_{g}
forcing:
  current: {cu}
  wave: {wa}
  wind: {wi}
Sint: 0
startTime: 2022-01-01T00:00:00Z   # paper value (aegean file had the typo 2022-01-091T00:00:00Z)
n_days: 367
forcing_fileNames:   # empty = daily-file archive under __data/envFields/<forcing>/<YYYYMM01>/ (paper layout)
  current:
  wave:
  wind:
forcing_varNames:   # added; names as in the paper's CMEMS/ECMWF files
  wave_height: VHM0_WW
  wave_direction: VMDR_WW
  wind_U10M: U10M
  wind_V10M: V10M
  curr_U: uo
  curr_V: vo
profiling: 0
"""
    write("_b_Campi", f"paper_{name}", txt)
    campi_base[case] = txt

campi_jobs = []
for case in ["sailboat", "ferry"]:
    for d in CAMPI_DATES:
        txt = re.sub(r"(?m)^startTime: .*$", f"startTime: {d}T00:00:00Z   # per-departure window (paper: 2022-01-01, 367 days)", campi_base[case])
        txt = re.sub(r"(?m)^n_days: .*$", f"n_days: {CAMPI_NDAYS[case]}   # covers voyage horizon + 24 h lookup margin", txt)
        name = f"paper_campi_{case}_{d.replace('-', '')}"
        write("_b_Campi", name, txt)
        campi_jobs.append(f"Campi\t{name}\t")

# ---------------------------------------------------------------- Tracce
jobs = []
for cu in (1, 0):
    for rev in (False, True):
        jobs.append(dict(name=f"tyrr_{'cu' if cu else ''}wa{'R' if rev else ''}", case="ferry", graph="Tyrrhenian",
                         run="toulon_ptorres" if rev else "ptorres_toulon",
                         start="FRTLN" if rev else "ITPTO", arrival="ITPTO" if rev else "FRTLN", vessel="unizd_Ferry",
                         current=cu, wave=1, wind=0, leeway=0, Ntau=40, chi="(.7, .8, .9, 1)", EvalType="n", Iter=1,
                         full="np.arange(0, 8758, 24)"))
for cu in (1, 0):
    for le in (0, 1):
        for rev in (False, True):
            # NB: as in the paper, GRMON->TRMRM writes to run Aegean__SP_rev and TRMRM->GRMON to Aegean__SP
            jobs.append(dict(name=f"aegean_{'cu' if cu else ''}wi{'le' if le else ''}{'R' if rev else ''}", case="sailboat",
                             graph="Aegean", run="Aegean__SP" if rev else "Aegean__SP_rev",
                             start="TRMRM" if rev else "GRMON", arrival="GRMON" if rev else "TRMRM", vessel="unige_First_367",
                             current=cu, wave=0, wind=1, leeway=le, Ntau=120, chi="1", EvalType="s", Iter=2,
                             full="np.arange(0, 8757, 24)"))

def tracce(j, delays, suffix):
    return f"""# Adapted from GMD-2024 paper namelist __namelist/_d_Tracce/{j['name']}.yaml. See namelist_adaptations.md
run: {j['run']}{suffix}
graph: paper_{j['graph']}
endpoints: portCodes
coords:
  start_lat:
  start_lon:
  end_lat:
  end_lon:
portCodes:
  start: {j['start']}
  arrival: {j['arrival']}
vessel: {j['vessel']}
departureDateTime: 2022-01-01T03:00:00Z   # was ETD
forcing:
  current : {j['current']}
  wave    : {j['wave']}
  wind    : {j['wind']}
  leeway  : {j['leeway']}
timeGrid:
  Dtau: 30
  Ntau: {j['Ntau']}
dep_delays: {delays}
power_levels:
   chi_values: {j['chi']}
VesselFunEval:
  EvalType: {j['EvalType']}
  deltaMethod: it
  IterNumArcsin: {j['Iter']}
Sint: 0   # added; paper Sect. 5.2 states Sint = 0
profiling: 0
"""

tracce_jobs = {"ferry": [], "sailboat": []}
for j in jobs:
    write("_d_Tracce", f"paper_{j['name']}", tracce(j, j["full"], ""))      # full year, as in the paper
    g = GRAPH[j["case"]]; od = f"{j['start']}_{j['arrival']}"
    if j["case"] == "ferry":
        cfgs = [f"unizd_Ferry__P{p:03d}__F{'cu-' if j['current'] else ''}wa" for p in (70, 80, 90, 100)]
    else:
        cfgs = [f"unige_First_367__P000__F{'cu-' if j['current'] else ''}wi{'-le' if j['leeway'] else ''}"]
    base = j["name"]    # special cases are all GRMON->TRMRM, i.e. job names without the trailing R
    for d in SAMPLE[j["case"]]:
        off = int((dt.date.fromisoformat(d) - dt.date(2022, 1, 1)).days * 24)
        name = f"paper_{j['name']}_d{d.replace('-', '')}"
        write("_d_Tracce", name, tracce(j, f"{off}   # {d}T03:00", "_rerun2026"))
        if j["case"] == "sailboat" and not (d in SAILBOAT_MONTHS_RUN or (base, d) in SAILBOAT_SPECIAL):
            continue        # namelist written, but not in the job list (runtime trim)
        done = ";".join(f"{PRODUCT}_d_Tracce/{g}/{j['run']}_rerun2026/{c}/{od}/{d.replace('-', '')}_0300/Solutions.csv" for c in cfgs)
        tracce_jobs[j["case"]].append(f"Tracce\t{name}\t\t{done}")

open(WORK + "jobs_grafi.tsv", "w").write("Grafi\tpaper_Tyrrhenian\t\nGrafi\tpaper_Aegean\t\n")
open(WORK + "jobs_campi.tsv", "w").write("\n".join(campi_jobs) + "\n")
# special sailboat cases first, so they are covered even if the run is cut short
sb = sorted(tracce_jobs["sailboat"], key=lambda l: 0 if any(l.split("\t")[1] == f"paper_{b}_d{d.replace('-', '')}" for b, d in SAILBOAT_SPECIAL) else 1)
open(WORK + "jobs_tracce_sailboat.tsv", "w").write("\n".join(sb) + "\n")
open(WORK + "jobs_tracce_ferry.tsv", "w").write("\n".join(tracce_jobs["ferry"]) + "\n")
print(f"namelists -> {out_root}; jobs: grafi 2, campi {len(campi_jobs)}, "
      f"tracce ferry {len(tracce_jobs['ferry'])}, tracce sailboat {len(sb)}  (lists in {WORK})")
