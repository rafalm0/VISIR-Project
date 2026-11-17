# Replicating the VISIR-2 checks (baseline, paper data, re-runs, figures)

Everything below was run on 2026-11-11/12 on this machine (Linux, 8 cores, 31 GB RAM) with the
2026-09-30 VISIR-2 release in this repo. All commands run **from the repo root**.

## 1. Environments

| Name | Location | Used for |
|---|---|---|
| `visir-venv` | `/home/rafael/.claude-science/conda/envs/visir-venv` (Python 3.10.22) | every VISIR-2 run, all tests, **and** all scripts in this folder |
| `python` | `/home/rafael/.claude-science/conda/envs/python` (Python 3.11) | where the analysis was first done interactively; not needed to replicate |

Both were created by the Claude Science app with its own micromamba (`/home/rafael/.claude-science/conda/bin/micromamba`).
`visir-venv` was built as: Python 3.10 + pip, then `pip install` of the 45 pins in the `pip:` block of `visir-venv.yaml`
(the conda block of that file is only `python=3.10` and `pip`, so this is equivalent to `conda env create -f visir-venv.yaml`).
`pip check` was clean. Key versions: numpy 1.23.1, scipy 1.13.1, pandas 2.2.2, networkx 2.5.1, Shapely 1.8.4, pyarrow 17.0.0, pyshp 2.3.1, matplotlib 3.8.2.

You can either use that environment directly:

    /home/rafael/.claude-science/conda/envs/visir-venv/bin/python <script>
    # or
    /home/rafael/.claude-science/conda/bin/micromamba activate visir-venv   # after `micromamba shell init`

or (recommended, independent of the app) create your own from the repo file:

    conda env create -f visir-venv.yaml
    conda activate visir-venv

Then, in every shell:

    cd /home/rafael/Projects/VISIR-Project
    export PYTHONPATH=$(pwd)
    export MPLBACKEND=Agg          # only needed on a machine without a display

## 2. Baseline checks (first session)

    # unit tests: 793 passed, 1 skipped (Windows/macOS-only GEOS test), ~30 s
    python -m pytest -m "not integration and not slow" -p no:cacheprovider

    # benchmark jobs (paper Tables 5-7, short run) + slow tests: 22 passed, ~18.5 min.
    # Downloads Zenodo records 8322460, 8322466, 10645520 into zenodo_download/
    python -m pytest -m "integration or slow" -rA -p no:cacheprovider

    # quick-run (Bari <-> Patras ferry). Inputs: https://doi.org/10.5281/zenodo.23018319
    # (inputs_for_VISIR-2_quick_run.zip), unpacked into the repo root without overwriting:
    unzip -n inputs_for_VISIR-2_quick_run.zip -x "__MACOSX/*"
    python _a_Grafi/MAIN_Grafi.py --job adri_ionian_grafo
    python _b_Campi/MAIN_Campi.py --job adri_ionian_campi
    python _d_Tracce/MAIN_Tracce.py --job adri_ionian_tracce_ITBRI_GRGPA
    python _d_Tracce/MAIN_Tracce.py --job adri_ionian_tracce_GRGPA_ITBRI
    python _e_Visualizzazioni/MAIN_Visualizzazioni.py --job adri_ionian_vis
    # outputs: __product/_d_Tracce/adri_ionian_nu04_inv015_T10/ and __product/_e_Visualizzazioni/...

## 3. Paper data: stage, re-run, analyse

Prerequisite: the two paper archives unpacked as `data/indata/VISIR2_indata/VISIR2_indata/` (Zenodo 10674079) and
`data/intermediate/VISIR2_intermediate/VISIR2_intermediate/` (Zenodo 10674082). `data/` is only ever read.

| Step | Command | Time (here) | What it does |
|---|---|---|---|
| 1 | `python paper_replication/01_stage_inputs.py` | ~15 min | CRC-tests and extracts the forcing zips to `__data/envFields/<field>/<YYYYMM01>/` (41 GB); symlinks the EMODnet bathymetry. `--skip-crc` skips the CRC test. Existing files are never overwritten. |
| 2 | `python paper_replication/02_make_namelists.py` | seconds | Writes the adapted `paper_*` namelists into `__namelist/` and the job lists into `paper_replication/work/`. |
| 3 | `bash paper_replication/03_run_pipeline.sh` | ~4 h | 3a rebuilds both graphs (`MAIN_Grafi`), 3b runs 38 Campi windows, 3c runs 52 ferry + 54 sailboat Tracce jobs, in parallel via `run_jobs.py`. |
| A | `python paper_replication/10_published_tables.py` | ~2 min | Inventory, published-route parquet tables, Tables 9/10/11 + text statistics vs paper, Fig. 12b/14b reproduction. Needs only `data/intermediate`. |
| B | `python paper_replication/11_check_graphs.py` | seconds | Shipped 2024 graphs vs rebuilt graphs (after step 3a). |
| C | `python paper_replication/12_compare_reruns.py` | ~15 s | Re-runs vs published routes, calm-water diagnosis, comparison figure (after step 3c and A). |

Outputs of A-C go to `paper_replication/outputs/`:
`data_inventory.csv`, `paper_routes_{ferry,sailboat}.parquet`, `paper_vs_published_tables.csv`, `fig_reproduce_fig12b_fig14b.png`,
`graph_check.csv`, `rerun_routes.parquet`, `rerun_vs_published.csv`, `fig_rerun_vs_published.png`.
Run logs of step 3: `paper_replication/work/runlogs/` (one log per job with peak RSS, plus `_summary_*.jsonl`).

These scripts were tested in `visir-venv` on 2026-11-12 against the results reported in the chat: the 250 generated namelists are
byte-identical to the ones used, the job lists are the same sets, and all tables/parquet files match (largest difference 8e-7, in
the Table 10 fit parameters, from the older scipy in `visir-venv`).

### Running single pieces by hand

    # one graph / one Campi window / one departure
    python _a_Grafi/MAIN_Grafi.py  --job paper_Tyrrhenian
    python _b_Campi/MAIN_Campi.py  --job paper_campi_ferry_20220109
    python _d_Tracce/MAIN_Tracce.py --job paper_tyrr_cuwa_d20220109      # ITPTO->FRTLN, waves+currents, 4 engine loads
    # outputs: __product/_d_Tracce/Tyrrhenian_nu04_inv012_T06/ptorres_toulon_rerun2026/unizd_Ferry__P0xx__Fcu-wa/ITPTO_FRTLN/20220109_0300/

    # any job list, N workers, starting at worker id k (skips jobs whose outputs exist)
    python paper_replication/run_jobs.py paper_replication/work/jobs_tracce_ferry.tsv 2 4

    # The full 365-day experiment (namelists paper_tyrr_cuwa etc. with dep_delays = every day) was NOT run.
    # Caveat: Pesi looks for the Campi product folder at most 31 days (744 h) before each departure
    # (_c_Pesi/loadEnvFields.py, select_files), so a single Campi run starting 2022-01-01 is not found for
    # departures after 31 Jan. Prepare Campi windows of <= 31 days instead (e.g. one per month: copy
    # paper_campi_ferry_<date>.yaml, set startTime to the 1st of the month and n_days to the month length + 1 for the ferry or + 3 for the sailboat,
    so the last departure's voyage is covered),
    # at ~1 min per day per domain here, then run e.g.
    python _d_Tracce/MAIN_Tracce.py --job paper_tyrr_cuwa

## 4. Pitfalls found (read before changing anything)

1. **Do not use the graph files shipped in the paper data** (`data/indata/.../__product/<graph>`). They store projected x with
   lon_0 = 0; the current code uses lon_0 = lonMin, so Campi silently samples the fields lonMin degrees west of each edge.
   Step 3a rebuilds them; `11_check_graphs.py` shows the rebuilt graphs are otherwise identical.
2. **Calm water (Hs = 0)**: the current code returns the calm-water speed `Vmax` there
   (`_c_Pesi/velocity_balance_utils.py`, `if Hs == 0 and response_var == 'STW'`); the 2024 ferry runs used the neural-network
   prediction. This is the only source of ferry differences (up to 0.65 % per route; mean CO2 saving +0.014 pp).
3. **Parallel runs** from one directory overwrite each other's console logs (shared `<cwd>/_tmp_console_log.txt`, and the repo root
   is the current working directory). `run_jobs.py` gives each worker its own symlinked root under `paper_replication/work/workers/`.
4. **Memory**: one sailboat departure needs ~5.9 GB; more than 3-4 in parallel on 31 GB gets jobs OOM-killed (exit 137).
   Set `OMP_NUM_THREADS=1` per process (done in `03_run_pipeline.sh`); oversubscribed BLAS threads made jobs ~10x slower.
5. **Exit codes**: `MAIN_*` scripts can exit 0 after swallowing an error. Check `Solutions.csv` / `*_log.yaml` for finite
   durations (`12_compare_reruns.py` does this by matching every route).
6. The Aegean run names are swapped relative to the port order, as in the paper: GRMON->TRMRM writes to `Aegean__SP_rev`,
   TRMRM->GRMON to `Aegean__SP`.

## 5. Leftovers you can delete

`__namelist/_d_Tracce/paper_*_sample.yaml` (19-date variants superseded by the per-departure files),
`__namelist/_d_Tracce/zz_timing_tyrr_cuwa.yaml`, `__namelist/_d_Tracce/zz_memtest_aegean_cuwi.yaml` and their product folders
`__product/_d_Tracce/*/ptorres_toulon_timingtest/`, `__product/_d_Tracce/*/Aegean__SP_rev_memtest/` (timing and memory tests),
and `__product/_quarantine_lon0_mismatch_20261112/` (products built on the shipped graphs; wrong by construction).
