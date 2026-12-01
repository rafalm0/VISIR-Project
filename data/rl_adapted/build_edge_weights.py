#!/usr/bin/env python
"""Export VISIR-2 edge weights for every Tracce namelist of one graph (RL input).

For an RL agent the edge weights (sailing time and CO2 per edge and per departure
time step) are the environment's transition costs. VISIR-2 computes them in
_c_Pesi.MAIN_Pesi.makePesi from the Tracce namelist (vessel, forcing, engine load
chi, departure time, time grid). This script calls exactly that function -- the
same per-departure set-up as _d_Tracce/MAIN_Tracce.py -- and writes compact float32
arrays under data/rl_adapted/<extended graph name>/.

Deduplication: edge weights do not depend on the route end points. Namelists that
differ only in `run`, `endpoints`, `coords`, `portCodes` (e.g. tyrr_cuwa and
tyrr_cuwaR) are merged into one configuration; their departure times are united.

Usage (from anywhere; uses the repo this file sits in):
    python data/rl_adapted/build_edge_weights.py plan    --graph paper_Tyrrhenian
    python data/rl_adapted/build_edge_weights.py campi   --graph paper_Tyrrhenian --workers 6
    python data/rl_adapted/build_edge_weights.py weights --graph paper_Tyrrhenian --workers 6
options for plan/weights: --jobs J1,J2  (default: all Tracce namelists of the graph
    matching --pattern 'paper_*', minus *_sample, *_dYYYYMMDD, zz_*, template*)
    --dates 2022-01-09,2022-08-24 | --date-range 2022-01-01:2022-01-31
    --chi 0.7,1.0   --fields (also store edge-level met-ocean fields)
    --dtype float32|float64   --limit N (first N tasks, for tests)
    --mode direct|makepesi (default direct: same numerics, fields interpolated once per departure)

Output layout (data/rl_adapted/<graph_ext>/):
    graph/                       copies of the _a_Grafi product + edges.npy (row order of
                                 every weight array) + graph_meta.json
    configs.json                 merged configurations and their source namelists
    weights/<vessel>__P<chi*100>__<forcing>/<YYYYMMDD_HHMM>.npz
        time_h  (n_edges, Ntau+1)  sailing time on the edge [h] when entering it at
                                   ATD + j*Dtau (VISIR sh_delay)
        co2_t   (n_edges, Ntau+1)  CO2 emitted on the edge [t] (VISIR sh_CO2t); omitted
                                   when identically zero (sailboat)
        delta_deg                  drift angle [deg]   (only with --fields)
        times   (Ntau+1,)          ISO time stamps of the columns
        meta                       JSON string (namelist settings, Campi files used, ...)
    fields/<vessel>__<forcing>/<YYYYMMDD_HHMM>.npz   (only with --fields; chi independent)
        Hs, wave_psiTrue, gamma_a, curr_parall, curr_cross, wind_magn, wind_psiRel, ...
    manifest.csv                 one row per written/failed weight file
    logs/                        VISIR console output of the workers, campi job lists
NaN in time_h marks an edge that cannot be sailed at that time (VISIR convention).
"""
import os
# One core per worker process. Forced (not setdefault): the sandbox exports these as 8,
# and 7 workers x 8 BLAS/OpenMP threads on 8 cores ran ~5x slower per file.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = os.environ.get("RL_EXPORT_THREADS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")  # VISIR progress bars ignore disable_prints

import argparse, calendar, csv, datetime as dt, glob, hashlib, json, math, re, shutil
import subprocess, sys, time, traceback
import multiprocessing as mp
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent          # <repo>/data/rl_adapted
REPO = HERE.parents[1]
os.environ.setdefault("PYTHONPATH", str(REPO))   # VISIR modules refuse to import without it
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.chdir(REPO)                                   # VISIR resolves its root from the cwd

NAMELIST_DIR = REPO / "__namelist"
ENDPOINT_KEYS = {"run", "endpoints", "coords", "portCodes"}
DEPARTURE_KEYS = {"departureDateTime", "ETD", "dep_delays"}
EXCLUDE = re.compile(r"(_sample$|_d\d{8}$|^zz_|^template)")
FIELD_KEYS = [("wave", "Hs", "Hs"), ("wave", "psiTrue", "wave_psiTrue"), ("wave", "gamma_a", "gamma_a"),
              ("curr", "curr_parall", "curr_parall"), ("curr", "curr_cross", "curr_cross"),
              ("wind", "wind_magn", "wind_magn"), ("wind", "psi_rel", "wind_psiRel"),
              ("wind", "wind_dir", "wind_dir"), ("wind", "wind_parall", "wind_parall"),
              ("wind", "wind_cross", "wind_cross"),
              ("stokes", "stokes_parall", "stokes_parall"), ("stokes", "stokes_cross", "stokes_cross")]
ISO = "%Y-%m-%dT%H:%M:%SZ"
MANIFEST_COLS = ["file", "config", "vessel", "forcing", "chi", "atd", "status", "seconds", "n_edges",
                 "n_cols", "nan_frac_time", "size_mb", "campi_folder", "error"]


# ----------------------------------------------------------------------------- helpers
def visir_commit():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def ext_graph_name(graph):
    from _a_Grafi.utils_Grafi import get_extended_graph_name
    return get_extended_graph_name(graph)


def out_root(graph):
    return HERE / ext_graph_name(graph)


def atomic_savez(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def sha1(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


def plevels_for(namelist):
    """Engine loads exactly as _d_Tracce/MAIN_Tracce.py (lines ~103-150) chooses them.
    Returns (list of (chi, tag)), is_sailboat."""
    from Utilita.read_namelists import read_namelist
    from Utilita.pathDefinition import get_path
    from Utilita.readConstatsFile import read_const_speed
    if read_const_speed() > 0:
        raise RuntimeError("const_speed > 0 in the constants file: weights would be constant-speed ones")
    nave = read_namelist(namelist.vessel, "Navi")
    sail = "sail" in nave.model.type.casefold()
    if namelist.power_levels.iterate == 1:
        try:
            pl = list(np.load(get_path("navi") + "LUT/%s.npz" % namelist.vessel)["Plevels"])
        except Exception:
            pl = [.7, .85, 1]
    elif namelist.anlt_flag:
        pl = [1]
    elif nave.model.method.casefold() == "lut":
        try:
            z = np.load(get_path("navi_models") + "LUT/%s.npz" % namelist.vessel)
            v = z["Plevels" if "Plevels" in list(z) else "Plevel"]
            pl = [v[(np.abs(v - [namelist.power_levels.chi_values])).argmin()]]
        except Exception:
            pl = [1]
    else:
        c = namelist.power_levels.chi_values
        pl = list(c) if isinstance(c, tuple) else [c]
    if sail:
        return [(1, "P000")], True
    return [(float(p), "P" + str(int(float(p) * 100)).zfill(3)) for p in pl], False


# ----------------------------------------------------------------------------- discovery
def discover_configs(graph, jobs=None, pattern="paper_*"):
    """Group Tracce namelists of `graph` into end-point-independent configurations."""
    from Utilita.read_namelists import read_namelist
    files = ([NAMELIST_DIR / "_d_Tracce" / f"{j}.yaml" for j in jobs] if jobs
             else sorted((NAMELIST_DIR / "_d_Tracce").glob(f"{pattern}.yaml")))
    groups = {}
    for f in files:
        name = f.stem
        if not jobs and EXCLUDE.search(name):
            continue
        raw = yaml.safe_load(open(f, encoding="utf-8"))
        if raw.get("graph") != graph:
            if jobs:
                raise ValueError(f"{name}: graph {raw.get('graph')!r} != {graph!r}")
            continue
        key = json.dumps({k: v for k, v in raw.items() if k not in ENDPOINT_KEYS | DEPARTURE_KEYS},
                         sort_keys=True, default=str)
        groups.setdefault(key, []).append(name)
    configs = []
    for key, names in groups.items():
        nl = read_namelist(names[0], "Tracce")
        plv, sail = plevels_for(nl)
        deps = set()
        for n in names:
            nn = read_namelist(n, "Tracce")
            etd = dt.datetime.fromisoformat(str(nn.ETD).replace("Z", ""))
            deps |= {etd + dt.timedelta(hours=int(d)) for d in nn.dep_delays}
        cfg_id = f"{nl.vessel}__{nl.forcing.string}"
        configs.append(dict(id=cfg_id, job=names[0], namelists=names, vessel=nl.vessel,
                            forcing=nl.forcing.string, plevels=plv, sailboat=sail,
                            Ntau=int(nl.timeGrid.Ntau), Dtau=float(nl.timeGrid.Dtau),
                            Sint=int(nl.Sint), departures=sorted(deps),
                            forcing_flags={k: int(nl.forcing.get(k, 0) or 0)
                                           for k in ("wave", "current", "wind", "stokes", "leeway")}))
    ids = [c["id"] for c in configs]
    if len(ids) != len(set(ids)):   # same vessel+forcing but other settings: make ids unique
        for i, c in enumerate(configs):
            c["id"] += f"__cfg{i}"
    return sorted(configs, key=lambda c: c["id"])


def select_departures(cfg, dates=None, date_range=None):
    deps = cfg["departures"]
    if dates:
        want = {dt.date.fromisoformat(d) for d in dates.split(",")}
        deps = [d for d in deps if d.date() in want]
    if date_range:
        a, b = (dt.date.fromisoformat(x) for x in date_range.split(":"))
        deps = [d for d in deps if a <= d.date() <= b]
    return deps


def weight_path(root, cfg, tag, atd):
    return root / "weights" / f"{cfg['vessel']}__{tag}__{cfg['forcing']}" / f"{atd:%Y%m%d_%H%M}.npz"


def field_path(root, cfg, atd):
    return root / "fields" / f"{cfg['vessel']}__{cfg['forcing']}" / f"{atd:%Y%m%d_%H%M}.npz"


def build_tasks(graph, configs, args):
    root = out_root(graph)
    chi_sel = {round(float(c), 4) for c in args.chi.split(",")} if args.chi else None
    tasks = []
    for cfg in configs:
        plv = [p for p in cfg["plevels"] if chi_sel is None or cfg["sailboat"] or round(p[0], 4) in chi_sel]
        for atd in select_departures(cfg, args.dates, args.date_range):
            todo = [p for p in plv if not weight_path(root, cfg, p[1], atd).exists()]
            need_fields = args.fields and not field_path(root, cfg, atd).exists()
            if todo or need_fields:
                tasks.append(dict(graph=graph, cfg=cfg, atd=atd, plevels=todo or plv[:1],
                                  write_tags=[t for _, t in todo], fields=args.fields, dtype=args.dtype,
                                  root=str(root), mode=args.mode))
    tasks.sort(key=lambda t: (t["atd"], t["cfg"]["id"]))
    return tasks[: args.limit] if args.limit else tasks


# ----------------------------------------------------------------------------- campi coverage
FORCING_FILES = {"wave": "waves", "current": "curr", "wind": "wind", "stokes": "stokes"}


def check_campi_coverage(namelist, cfg, atd):
    """Which Campi files would Pesi read, and do they cover [ATD, ATD + Ntau*Dtau]?
    Pesi takes the nearest Campi folder at or before ATD (<= 744 h back) that holds
    the forcing; a short window from another run can therefore shadow full coverage."""
    from _c_Pesi.loadEnvFields import select_files
    horizon_h = cfg["Ntau"] * cfg["Dtau"] / 60.0
    end = atd + dt.timedelta(hours=horizon_h)
    folders = set()
    for flag, prefix in FORCING_FILES.items():
        if not cfg["forcing_flags"].get(flag):
            continue
        files = select_files(namelist, prefix, horizon_h)
        folders |= {os.path.basename(os.path.dirname(f)) for f in files}
        spans = []
        for f in files:
            _, t0, t1, _, _ = os.path.basename(f)[:-4].split("_")
            spans.append((dt.datetime.strptime(t0, "%Y%m%dT%H%M%S"), dt.datetime.strptime(t1, "%Y%m%dT%H%M%S")))
        days = {s[0].date() for s in spans}
        need = {(atd + dt.timedelta(days=i)).date() for i in range((end.date() - atd.date()).days + 1)}
        if min(s[0] for s in spans) > atd or max(s[1] for s in spans) < end or not need <= days:
            raise RuntimeError(f"Campi coverage: {prefix} files in {sorted(folders)} span "
                               f"{min(s[0] for s in spans)}..{max(s[1] for s in spans)}, missing days "
                               f"{sorted(str(d) for d in need - days)}; need {atd}..{end}. "
                               f"Run the 'campi' sub-command.")
    return ",".join(sorted(folders))


# ----------------------------------------------------------------------------- worker
_LOGFILE = None


def _worker_init(logdir):
    """Route VISIR console rows to a per-worker file instead of <repo>/_tmp_console_log.txt."""
    global _LOGFILE
    import Utilita.console_logger as cl
    _LOGFILE = os.path.join(logdir, f"visir_worker_{os.getpid()}.log")

    def _append(row, _f=_LOGFILE):
        with open(_f, "a", encoding="utf-8") as fh:
            fh.write(f"{row}\n")
    cl.append_console_outrow_to_log = _append


def _pesi_direct(nl, cfg, chis, disable_prints=True):
    """The makePesi pipeline without the NetworkX graph and the save: the met-ocean
    fields are interpolated once and reused for every chi (they do not depend on it).
    Yields (chi, sh_delay, sh_CO2t, delta, timeStamps, fields_dict, b_dates)."""
    from _c_Pesi.envField_tInterp import envFields_timeInterp
    from _c_Pesi.velocity_eval import vessel_response
    from _c_Pesi.make_edge_weights import edge_weight
    from _c_Pesi.Pesi_analytic import analytic_response
    wave, curr, wind, stokes, tauGrid, _campi_nl = envFields_timeInterp(nl, disable_prints=disable_prints)
    timeStamps = [(nl.ATD + dt.timedelta(minutes=float(x))).strftime(ISO) for x in tauGrid]
    b_dates = {k: str(d.get("b_date")) if isinstance(d, dict) else "" for k, d in
               dict(wave=wave, curr=curr, wind=wind, stokes=stokes).items()}
    for chi in chis:
        nl.power_levels.chi_values = chi
        if nl.anlt_flag:
            F, om_par, om_cross, co2_rate, delta = analytic_response(nl, wave, curr, wind, stokes)
        else:
            method = "tr" if nl.VesselFunEval.deltaMethod.lower() == "tr" else "it"
            F, om_par, om_cross, co2_rate, delta = vessel_response(nl, wave, curr, wind, stokes, delta_method=method,
                                                                   disable_prints=disable_prints)
        _sog, sh_delay, sh_CO2t, _ = edge_weight(nl, F, om_par, om_cross, co2_rate)
        yield chi, sh_delay, sh_CO2t, delta, timeStamps, dict(wave=wave, curr=curr, wind=wind, stokes=stokes), b_dates


def _pesi_makepesi(nl, cfg, chis, disable_prints=True):
    """Reference path: VISIR's own makePesi per chi (also builds the unused NetworkX graph)."""
    from _c_Pesi.MAIN_Pesi import makePesi
    for chi in chis:
        nl.power_levels.chi_values = chi
        (g, sh_delay, sh_CO2t, _edges, timeStamps, wave, curr, wind, stokes, delta,
         wb, cb, wib, sb, *_r) = makePesi(nl, saveFlag=0, jobName=cfg["job"], disable_prints=disable_prints)
        del g
        yield (chi, sh_delay, sh_CO2t, delta, timeStamps, dict(wave=wave, curr=curr, wind=wind, stokes=stokes),
               dict(wave=str(wb), curr=str(cb), wind=str(wib), stokes=str(sb)))


def run_task(task):
    """Compute the weights of one (configuration, departure) for all requested chi."""
    from Utilita.read_namelists import read_namelist
    cfg, atd, root = task["cfg"], task["atd"], Path(task["root"])
    dtype = np.dtype(task["dtype"])
    edges_ref = np.load(root / "graph" / "edges.npy")
    tags = dict(task["plevels"])
    results, t_start = [], time.perf_counter()

    def row_for(chi, status="", error="", **kw):
        return dict(dict(file=str(weight_path(root, cfg, tags[chi], atd).relative_to(root)), config=cfg["id"],
                         vessel=cfg["vessel"], forcing=cfg["forcing"], chi=chi, atd=atd.strftime(ISO),
                         status=status, error=error, seconds=0.0, n_edges="", n_cols="", nan_frac_time="",
                         size_mb="", campi_folder=""), **kw)

    try:
        nl = read_namelist(cfg["job"], "Tracce")
        etd = dt.datetime.fromisoformat(str(nl.ETD).replace("Z", ""))
        nl.profiling = 0
        nl.power_levels.chi_values = task["plevels"][0][0]
        nl.delay = int(round((atd - etd).total_seconds() / 3600))
        nl.ATD = atd
        campi_folder = check_campi_coverage(nl, cfg, atd)
        engine = _pesi_direct if task.get("mode", "direct") == "direct" else _pesi_makepesi
        t0 = time.perf_counter()
        for chi, sh_delay, sh_CO2t, delta, timeStamps, src, b_dates in engine(nl, cfg, [c for c, _ in task["plevels"]]):
            out = weight_path(root, cfg, tags[chi], atd)
            sh_delay = np.asarray(sh_delay)
            if sh_delay.shape != (len(edges_ref), cfg["Ntau"] + 1):
                raise RuntimeError(f"sh_delay shape {sh_delay.shape} != ({len(edges_ref)}, {cfg['Ntau'] + 1}):"
                                   f" forcing does not cover the horizon")
            co2 = np.asarray(sh_CO2t)
            co2_zero = not np.any(np.nan_to_num(co2) != 0)
            secs = round(time.perf_counter() - t0, 1)
            meta = dict(graph=task["graph"], vessel=cfg["vessel"], forcing=cfg["forcing"], chi=chi, tag=tags[chi],
                        atd=atd.strftime(ISO), delay_h=nl.delay, Ntau=cfg["Ntau"], Dtau_min=cfg["Dtau"],
                        Sint=cfg["Sint"], VesselFunEval=dict(nl.VesselFunEval), namelists=cfg["namelists"],
                        campi_folder=campi_folder, b_dates=b_dates, mode=task.get("mode", "direct"),
                        units=dict(time_h="hours", co2_t="tonnes CO2", delta_deg="degrees"),
                        co2_t_omitted=bool(co2_zero), dtype=str(dtype), visir_commit=visir_commit(),
                        created=dt.datetime.utcnow().strftime(ISO), seconds=secs)
            arrays = dict(time_h=sh_delay.astype(dtype), times=np.array(timeStamps), meta=json.dumps(meta))
            if not co2_zero:
                arrays["co2_t"] = co2.astype(dtype)
            if task["fields"]:
                arrays["delta_deg"] = np.asarray(delta).astype(dtype)
                fp = field_path(root, cfg, atd)
                if not fp.exists():
                    fa = {name: np.asarray(src[d][k]).astype(dtype) for d, k, name in FIELD_KEYS
                          if isinstance(src[d], dict) and k in src[d] and np.ndim(src[d][k]) == 2
                          and np.shape(src[d][k])[0] == len(edges_ref)}
                    atomic_savez(fp, times=np.array(timeStamps), meta=json.dumps(
                        dict(graph=task["graph"], vessel=cfg["vessel"], forcing=cfg["forcing"],
                             atd=atd.strftime(ISO), campi_folder=campi_folder, fields=sorted(fa))), **fa)
            if tags[chi] in task.get("write_tags", tags.values()):
                atomic_savez(out, **arrays)
                results.append(row_for(chi, "ok", seconds=secs, n_edges=sh_delay.shape[0], n_cols=sh_delay.shape[1],
                                       nan_frac_time=round(float(np.isnan(sh_delay).mean()), 6),
                                       size_mb=round(out.stat().st_size / 1e6, 2), campi_folder=campi_folder))
            t0 = time.perf_counter()
    except Exception as e:
        err = f"{type(e).__name__}: {e}".replace("\n", " | ")[:500]
        if _LOGFILE:
            with open(_LOGFILE, "a") as fh:
                fh.write(traceback.format_exc())
        done = {r["chi"] for r in results}
        results += [row_for(c, "error", err, seconds=round(time.perf_counter() - t_start, 1))
                    for c, _ in task["plevels"] if c not in done]
    return results


# ----------------------------------------------------------------------------- graph folder
def prepare_graph_dir(graph, configs):
    from Utilita.pathDefinition import get_path
    root = out_root(graph)
    gdir = root / "graph"
    gdir.mkdir(parents=True, exist_ok=True)
    ext = ext_graph_name(graph)
    src = Path(get_path("graph")) / ext
    for f in src.iterdir():
        if f.is_file() and f.suffix in (".npz", ".yaml") and not (gdir / f.name).exists():
            shutil.copy2(f, gdir / f.name)
    z = np.load(src / f"{ext}.npz")
    edges = z["edges"]
    if (gdir / "edges.npy").exists():
        if not np.array_equal(np.load(gdir / "edges.npy"), edges):
            raise RuntimeError(f"{gdir}/edges.npy differs from the current graph product: graph was rebuilt")
    else:
        np.save(gdir / "edges.npy", edges)
    nodes = np.load(src / "node_location.npz")
    meta = dict(graph_namelist=graph, extended_name=ext, n_nodes=int(len(nodes["node"])),
                n_edges=int(len(edges)), edges_sha1=sha1(edges), source=str(src),
                note="Row i of every weight array is the directed edge edges[i] = (tail node, head node); "
                     "node ids are VISIR grid ids, see node_location.npz (node, lat, lon, x, y).")
    json.dump(meta, open(gdir / "graph_meta.json", "w"), indent=2)
    json.dump([dict(c, departures=[d.strftime(ISO) for d in c["departures"]]) for c in configs],
              open(root / "configs.json", "w"), indent=1)
    return root, meta


def append_manifest(root, rows):
    mf = root / "manifest.csv"
    new = not mf.exists()
    with open(mf, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in MANIFEST_COLS})


# ----------------------------------------------------------------------------- sub-commands
def cmd_plan(args):
    from Utilita.pathDefinition import get_path
    configs = discover_configs(args.graph, args.jobs.split(",") if args.jobs else None, args.pattern)
    root = out_root(args.graph)
    ext = ext_graph_name(args.graph)
    n_e = len(np.load(Path(get_path("graph")) / ext / f"{ext}.npz")["edges"])
    tot_files = tot_gb = 0
    print(f"graph {args.graph} -> {root}  ({n_e} edges)")
    for c in configs:
        deps = select_departures(c, args.dates, args.date_range)
        if not deps:
            print(f"  {c['id']}: no departures selected")
            continue
        nchi = len(c["plevels"]) if (c["sailboat"] or not args.chi) else len(args.chi.split(","))
        b = n_e * (c["Ntau"] + 1) * np.dtype(args.dtype).itemsize * (1 if c["sailboat"] else 2)
        done = sum(weight_path(root, c, t, d).exists() for d in deps for _, t in c["plevels"])
        print(f"  {c['id']:28s} chi={[p[0] for p in c['plevels']]} Ntau={c['Ntau']} Dtau={c['Dtau']:g} "
              f"departures={len(deps)} ({deps[0]:%Y-%m-%d}..{deps[-1]:%Y-%m-%d}) files={len(deps) * nchi} "
              f"done={done} ~{b / 1e6:.0f} MB/file  from {c['namelists']}")
        tot_files += len(deps) * nchi
        tot_gb += len(deps) * nchi * b / 1e9
    print(f"total {tot_files} weight files, ~{tot_gb:.0f} GB ({args.dtype}, without --fields)")


def cmd_weights(args):
    configs = discover_configs(args.graph, args.jobs.split(",") if args.jobs else None, args.pattern)
    root, gmeta = prepare_graph_dir(args.graph, configs)
    logdir = root / "logs"
    logdir.mkdir(exist_ok=True)
    ctx = mp.get_context("spawn")
    for attempt in range(args.max_restarts + 1):
        tasks = build_tasks(args.graph, configs, args)   # rebuilt from disk: finished files are skipped
        n_files = sum(len(t["plevels"]) for t in tasks)  # fields-only tasks count once
        print(f"{len(tasks)} tasks ({n_files} weight files) -> {root}, {args.workers} workers"
              + (f"  [restart {attempt}]" if attempt else ""), flush=True)
        if not tasks:
            return
        t0 = time.time()
        done = ok = 0
        stalled = stop = False
        with ctx.Pool(args.workers, initializer=_worker_init, initargs=(str(logdir),),
                      maxtasksperchild=args.max_tasks_per_child) as pool:
            it = pool.imap_unordered(run_task, tasks)
            while True:
                # A worker that dies without a Python exception (OOM kill, segfault) loses its
                # task and Pool waits forever; give up after --stall-timeout-min without results.
                try:
                    rows = it.next(timeout=args.stall_timeout_min * 60)
                except StopIteration:
                    break
                except mp.TimeoutError:
                    print(f"STALL: no result for {args.stall_timeout_min} min (a worker probably died); "
                          f"restarting the pool", flush=True)
                    pool.terminate()
                    stalled = True
                    break
                append_manifest(root, rows)
                done += len(rows)
                ok += sum(r["status"] == "ok" for r in rows)
                for r in rows:
                    if r["status"] != "ok":
                        print(f"  [error] {r['file']}: {r['error'][:300]}", flush=True)
                el = time.time() - t0
                if rows:
                    print(f"  {done}/{n_files} files ({ok} ok)  {el / 60:.1f} min elapsed, "
                          f"~{el / max(done, 1) * max(n_files - done, 0) / 60:.0f} min left   last: {rows[-1]['file']} "
                          f"{rows[-1]['seconds']} s", flush=True)
                free_gb = shutil.disk_usage(root).free / 1e9
                if free_gb < args.min_free_gb:
                    print(f"STOP: {free_gb:.1f} GB free < --min-free-gb {args.min_free_gb}; finished files are kept, "
                          f"rerun the same command to resume", flush=True)
                    pool.terminate()
                    stop = True
                    break
        print(f"finished: {ok}/{n_files} ok in {(time.time() - t0) / 60:.1f} min", flush=True)
        if not stalled or stop:
            return
    print(f"gave up after {args.max_restarts} restarts", flush=True)


def cmd_campi(args):
    """Monthly Campi windows covering every departure of the graph's configurations."""
    from Utilita.pathDefinition import get_path
    configs = discover_configs(args.graph, args.jobs.split(",") if args.jobs else None, args.pattern)
    ext = ext_graph_name(args.graph)
    campi_dir = Path(get_path("campi", ext))
    base_name = args.campi_base
    if not base_name:
        cands = []
        for f in sorted((NAMELIST_DIR / "_b_Campi").glob("*.yaml")):
            y = yaml.safe_load(open(f))
            if y.get("graph") == args.graph and not re.search(r"(_\d{8}$|^rl_|^zz_)", f.stem):
                cands.append((int(y.get("n_days", 0)), f.stem))
        if not cands:
            raise SystemExit("no Campi namelist for this graph; pass --campi-base")
        base_name = max(cands)[1]
    base_txt = open(NAMELIST_DIR / "_b_Campi" / f"{base_name}.yaml", encoding="utf-8").read()
    base = yaml.safe_load(base_txt)
    need = {k for c in configs for k, v in c["forcing_flags"].items() if v and k in FORCING_FILES}
    have = {k for k, v in (base.get("forcing") or {}).items() if int(v or 0)}
    if not need <= have:
        raise SystemExit(f"base Campi namelist {base_name} lacks forcings {need - have}")
    deps = sorted({d for c in configs for d in select_departures(c, args.dates, args.date_range)})
    months = sorted({(d.year, d.month) for d in deps})
    # Campi reads every day of a window from ONE input folder, the latest
    # __data/envFields/<field>/<YYYYMMDD>/ at or before startTime (readEnvFields), and the
    # archive is organised by month. A window therefore cannot cross a month boundary.
    # Monthly windows cover the month; voyages that run into the next month (sailboat:
    # 60 h) get a "bridge" window that starts on the first such departure day and reads a
    # bridge input folder of symlinks to the original daily files (nothing is copied or
    # changed). Pesi takes the nearest Campi folder at or before ATD, so those departures
    # use the bridge window and all others the monthly one.
    bridges = {}
    for c in configs:
        horizon = dt.timedelta(hours=c["Ntau"] * c["Dtau"] / 60)
        for d in select_departures(c, args.dates, args.date_range):
            end = d + horizon
            if (end.year, end.month) != (d.year, d.month):
                k = (end.year, end.month)
                b0, b1 = bridges.get(k, (d.date(), end.date()))
                bridges[k] = (min(b0, d.date()), max(b1, end.date()))
    windows = []                          # (name, startTime date, n_days, kind)
    for y, m in months:
        windows.append((f"rl_campi_{ext}_{y}{m:02d}", dt.date(y, m, 1), calendar.monthrange(y, m)[1], "month"))
    for k, (b0, b1) in sorted(bridges.items()):
        windows.append((f"rl_campi_{ext}_bridge_{b0:%Y%m%d}", b0, (b1 - b0).days + 1, "bridge"))
    keep = {f"{w[1]:%Y%m%d}00" for w in windows}
    # 1) move aside Campi windows that would shadow the monthly ones (nothing is deleted)
    arch = campi_dir / "_archived_windows"
    for d in sorted(campi_dir.glob("[0-9]" * 10)):
        if d.is_dir() and d.name not in keep:
            print(f"  moving {d.name} -> {arch.name}/" + ("" if not args.dry_run else "  (dry run)"))
            if not args.dry_run:
                arch.mkdir(exist_ok=True)
                shutil.move(str(d), str(arch / d.name))
    # 2) bridge input folders (symlinks to the original daily files, +1 buffer day)
    env_root = REPO / "__data" / "envFields"
    env_dir = {"wave": "wave", "current": "current", "wind": "wind"}
    for name, b0, nd, kind in windows:
        if kind != "bridge":
            continue
        for flag in sorted(need):
            fdir = env_root / env_dir[flag] / f"{b0:%Y%m%d}"
            if (env_root / env_dir[flag] / f"{b0:%Y%m%d}").exists() and not (fdir / "README_rl_bridge.txt").exists():
                raise SystemExit(f"{fdir} exists and is not an rl bridge folder")
            links = []
            for i in range(nd + 1):
                day = b0 + dt.timedelta(days=i)
                src_dir = env_root / env_dir[flag] / f"{day:%Y%m}01"
                links += [f for f in sorted(src_dir.glob(f"{day:%Y%m%d}*.nc"))]
            if not args.dry_run:
                fdir.mkdir(exist_ok=True)
                for f in links:
                    if not (fdir / f.name).exists():
                        os.symlink(f, fdir / f.name)
                (fdir / "README_rl_bridge.txt").write_text(
                    "Symlinks to the original daily files, created by data/rl_adapted/build_edge_weights.py campi\n"
                    f"so that the Campi window {name} can read across the month boundary.\n")
            print(f"  bridge input {fdir.relative_to(REPO)}: {len(links)} files" + (" (dry run)" if args.dry_run else ""))
    # 3) Campi namelists + job list (skip windows whose folder already holds every day)
    jobs = []
    for name, start, nd, kind in windows:
        txt = re.sub(r"(?m)^startTime:.*$", f"startTime: {start:%Y-%m-%d}T00:00:00Z   # rl_adapted {kind} window", base_txt)
        txt = re.sub(r"(?m)^n_days:.*$", f"n_days: {nd}", txt)
        txt = f"# generated by data/rl_adapted/build_edge_weights.py from {base_name}.yaml\n" + txt
        if not args.dry_run:
            (NAMELIST_DIR / "_b_Campi" / f"{name}.yaml").write_text(txt, encoding="utf-8")
        folder = campi_dir / f"{start:%Y%m%d}00"
        days = [start + dt.timedelta(days=i) for i in range(nd)]
        missing = [(p, dd) for p in (FORCING_FILES[k] for k in need) for dd in days
                   if not glob.glob(str(folder / f"{p}_{dd:%Y%m%d}T*_Sint{base.get('Sint', 0)}_*.npz"))]
        if missing:
            jobs.append(name)
        print(f"  {name}: {nd} days, {'complete' if not missing else f'{len(missing)} daily files missing'}")
    if not jobs or args.dry_run:
        print(f"{len(jobs)} Campi jobs to run" + (" (dry run)" if args.dry_run else ""))
        return
    logdir = out_root(args.graph) / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    tsv = logdir / f"campi_jobs_{ext}_{dt.datetime.now():%Y%m%d_%H%M%S}.tsv"
    tsv.write_text("".join(f"Campi\t{j}\t\n" for j in jobs))
    free_gb = shutil.disk_usage(campi_dir).free / 1e9
    if free_gb < args.min_free_gb + 3 * len(jobs):     # a monthly Campi window is ~2.5-3 GB
        raise SystemExit(f"only {free_gb:.0f} GB free; {len(jobs)} monthly Campi jobs need ~{3 * len(jobs)} GB "
                         f"above --min-free-gb {args.min_free_gb}")
    print(f"running {len(jobs)} Campi jobs with {args.workers} workers (job list {tsv})", flush=True)
    subprocess.run([sys.executable, str(REPO / "paper_replication" / "run_jobs.py"), str(tsv), str(args.workers),
                    str(args.worker_offset)],
                   check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "weights", "campi"])
    ap.add_argument("--graph", required=True, help="Grafi namelist name used by the Tracce namelists")
    ap.add_argument("--jobs", help="comma-separated Tracce namelists (default: discover)")
    ap.add_argument("--pattern", default="paper_*", help="glob for Tracce namelist discovery")
    ap.add_argument("--dates")
    ap.add_argument("--date-range")
    ap.add_argument("--chi", help="subset of engine loads, e.g. 0.7,1.0")
    ap.add_argument("--fields", action="store_true", help="also store edge-level met-ocean fields")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-tasks-per-child", type=int, default=20)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--mode", default="direct", choices=["direct", "makepesi"],
                    help="direct: fields interpolated once per departure, no NetworkX graph (default); "
                         "makepesi: VISIR's makePesi per chi")
    ap.add_argument("--campi-base", help="Campi namelist to derive monthly windows from")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worker-offset", type=int, default=1,
                    help="campi: first run_jobs worker id (use distinct ranges for concurrent campi runs)")
    ap.add_argument("--stall-timeout-min", type=float, default=60,
                    help="weights: restart the worker pool when no result arrives for this long")
    ap.add_argument("--max-restarts", type=int, default=3)
    ap.add_argument("--min-free-gb", type=float, default=50, help="stop when the disk has less free space")
    args = ap.parse_args()
    dict(plan=cmd_plan, weights=cmd_weights, campi=cmd_campi)[args.command](args)


if __name__ == "__main__":
    main()
