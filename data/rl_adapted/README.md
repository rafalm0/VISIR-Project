# data/rl_adapted — VISIR-2 edge weights exported for RL

`build_edge_weights.py` computes, for every Tracce namelist of one graph, the
time-dependent edge weights that VISIR-2's Dijkstra uses (sailing time and CO2 per
edge, for every departure time step), and stores them as compact float32 arrays.
`verify_edge_weights.py` checks the export against VISIR's own products.

Run with the VISIR environment (`visir-venv`), from any directory:

```bash
PY=/home/rafael/.claude-science/conda/envs/visir-venv/bin/python
$PY data/rl_adapted/build_edge_weights.py plan    --graph paper_Tyrrhenian           # what would be computed, sizes
$PY data/rl_adapted/build_edge_weights.py campi   --graph paper_Tyrrhenian --workers 6   # monthly met-ocean fields (once)
$PY data/rl_adapted/build_edge_weights.py weights --graph paper_Tyrrhenian --workers 6   # resumable
$PY data/rl_adapted/verify_edge_weights.py --graph-dir data/rl_adapted/Tyrrhenian_nu04_inv012_T06
```

Selection options: `--jobs` (explicit Tracce namelists), `--dates 2022-01-09,2022-08-24`,
`--date-range 2022-01-01:2022-03-31`, `--chi 0.7,1.0`, `--limit N`, `--fields`
(also store the edge-level met-ocean fields), `--dtype float64`, `--mode makepesi`
(call VISIR's `makePesi` per chi instead of the default direct path).

## What is computed

* Discovery: all `__namelist/_d_Tracce/paper_*.yaml` whose `graph:` is the given
  Grafi namelist (without `*_sample`, `*_dYYYYMMDD`, `zz_*`, `template*`).
* Deduplication: edge weights do not depend on the route's end points, so namelists
  that differ only in `run / endpoints / coords / portCodes` (e.g. `paper_tyrr_cuwa` and
  `paper_tyrr_cuwaR`) form one configuration; departures are united. Paper graphs:
  * `paper_Tyrrhenian`: `unizd_Ferry` × {Fcu-wa, Fwa} × chi {0.7, 0.8, 0.9, 1.0} × 365 departures
  * `paper_Aegean`: `unige_First_367` × {Fcu-wi, Fcu-wi-le, Fwi, Fwi-le} × 365 departures (sailboat: chi = 1)
* Numerics: per departure the script does what `_d_Tracce/MAIN_Tracce.py` does
  (Plevel choice, `ATD = ETD + delay`) and then runs the `makePesi` pipeline
  `envFields_timeInterp → vessel_response → edge_weight`. In the default `direct` mode the
  fields are interpolated once per departure and reused for every chi, and the unused
  NetworkX graph is not built; `--mode makepesi` calls `makePesi` itself. Both agree with
  VISIR's native Pesi files to float32 rounding (see Verification).
* Campi coverage: Pesi reads the nearest Campi folder at or before the departure (searching
  back ≤ 744 h). Before each computation the script checks that those files cover
  `[ATD, ATD + Ntau·Dtau]` and fails the task otherwise; the computed array must also have
  `Ntau + 1` columns (Pesi clips the time grid when a forcing falls short).
  The `campi` sub-command writes monthly Campi namelists (`rl_campi_<graph>_<YYYYMM>`) and
  runs them with `paper_replication/run_jobs.py`. Campi reads all days of a window from ONE
  input folder (the latest `__data/envFields/<field>/<YYYYMMDD>/` at or before its start), and
  the archive is monthly, so a window cannot cross a month boundary. Voyages that run into
  the next month (sailboat, 60 h: departures on the last 2 days of a month) therefore get a
  **bridge** window `rl_campi_<graph>_bridge_<YYYYMMDD>` that starts on the first such
  departure day and reads a bridge input folder `__data/envFields/<field>/<YYYYMMDD>/` made of
  symlinks to the original daily files (marked by `README_rl_bridge.txt`). Pesi picks the
  nearest Campi folder at or before the departure, so those departures use the bridge window.
  The ferry (20 h, departing 03:00) never crosses a month. The command first **moves** other
  Campi windows of the graph (e.g. the per-departure ones of the paper re-runs) to
  `__product/_b_Campi/<graph>/_archived_windows/` because they would shadow the monthly
  folders; nothing is deleted. Rerunning it only redoes windows with missing days.

## Output layout — `data/rl_adapted/<extended graph name>/`

| path | content |
|---|---|
| `graph/edges.npy` | `(n_edges, 2)` int64, (tail, head) node ids. **Row i of every array below is edge i.** |
| `graph/node_location.npz` | `node, lat, lon, x, y` (node ids are VISIR grid ids, not 0..N-1) |
| `graph/*.npz, *.yaml` | copy of the `_a_Grafi` product (edge lengths, centres, orientation, graph namelist) |
| `graph/graph_meta.json` | node/edge counts, sha1 of `edges` |
| `configs.json` | merged configurations, source namelists, departures |
| `weights/<vessel>__P<chi·100>__<forcing>/<YYYYMMDD_HHMM>.npz` | `time_h`, `co2_t`, `times`, `meta` (+ `delta_deg` with `--fields`) |
| `fields/<vessel>__<forcing>/<YYYYMMDD_HHMM>.npz` | with `--fields`: `Hs, wave_psiTrue, gamma_a, curr_parall, curr_cross, wind_*` (chi independent) |
| `manifest.csv` | one row per weight file: status, seconds, size, Campi folder, error |
| `verify_report.csv` | output of `verify_edge_weights.py` |
| `logs/` | VISIR console output of the workers, Campi job lists |

Weight arrays (shape `(n_edges, Ntau+1)`):
* `time_h[e, j]` — hours needed to sail edge `e` when entering it at `ATD + j·Dtau`
  (VISIR `sh_delay`). NaN = edge not navigable at that time.
* `co2_t[e, j]` — tonnes of CO2 emitted on that edge (VISIR `sh_CO2t`). Omitted for the
  sailboat, where it is identically zero (`meta.co2_t_omitted`).
* Transition rule (= `_d_Tracce/get_trackMetrics.trackMetrics` and the time-dependent
  Dijkstra): with elapsed time `t` [h] at the tail node,
  `j = min(int(60·t // Dtau), Ntau)`, `t ← t + time_h[e, j]`, `CO2 ← CO2 + co2_t[e, j]`.
  Beyond the last column VISIR assumes persistence of the last state.
* File names follow VISIR's Tracce folder names (`unizd_Ferry__P070__Fcu-wa/20220109_0300`).

```python
import json, numpy as np
root = "data/rl_adapted/Tyrrhenian_nu04_inv012_T06/"
edges = np.load(root + "graph/edges.npy")
z = np.load(root + "weights/unizd_Ferry__P070__Fcu-wa/20220109_0300.npz")
time_h, co2_t, meta = z["time_h"], z["co2_t"], json.loads(str(z["meta"]))
eidx = {(int(a), int(b)): i for i, (a, b) in enumerate(edges)}      # (tail, head) -> row
```

## Verification

`verify_edge_weights.py` (i) compares every exported file that has a native VISIR Pesi file
(`__product/_c_Pesi/...`, float64) element-wise, and (ii) replays every VISIR voyage plan of
that departure (distance-, time- and CO2-optimal routes, both directions) through the exported
arrays with the rule above and compares the final time and CO2 with VISIR's `cumTime`/`cumCO2`.

## RL utilities (loader, oracle, baselines)

| file | purpose |
|---|---|
| `rl_data.py` | `VisirGraph` (nodes re-indexed 0..N-1, `out_edges[v]`, `tail/head`, edge lengths, `ports("ITPTO","FRTLN")` via VISIR's harbour DB + nearest node) and `WeightStore` (`sets()`, `departures(set)`, `load(set, atd)`, `load_fields(...)`). Plain `np.load`, no caching (speed-ups deferred). |
| `oracle.py` | `tdep_dijkstra` (re-implementation of VISIR `_dijkstra_tdep`, objectives `time`/`co2`), `replay` (trackMetrics rule), `initial_condition_route` (plan on column 0 = departure-time weights), `distance_route` (VISIR's NetworkX least-distance route). |
| `validate_oracle.py` | recomputes every VISIR re-run route (dist/time/CO2t, both directions, all chi) from the exported arrays: identical node sequences required. |
| `run_baselines.py` | all departures x chi x forcing x direction: `oracle_time`, `oracle_co2`, `ic_time`, `ic_co2`, `dist`, each evaluated by `replay` on the true weights -> `<graph>/baselines/routes.parquet` (resumable CSV first). |

```bash
PY=/home/rafael/.claude-science/conda/envs/visir-venv/bin/python
$PY data/rl_adapted/validate_oracle.py --graph-dir data/rl_adapted/Tyrrhenian_nu04_inv012_T06
nice -n 19 $PY data/rl_adapted/run_baselines.py --graph-dir data/rl_adapted/Tyrrhenian_nu04_inv012_T06 --workers 2
```
Note: VISIR's Dijkstra is exact only for FIFO edge costs; in 3 of 5,840 ferry cases the initial-condition
route is marginally faster (<= 0.063 %) than the "oracle", and in 1 case marginally lower in CO2 (0.068 %).
