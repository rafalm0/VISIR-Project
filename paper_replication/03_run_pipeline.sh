#!/usr/bin/env bash
# Step 3 - rebuild the graphs, prepare the forcing-field windows, and re-run the
# sampled paper departures with the current VISIR-2 code.
#
# Run from the repo root, with the visir-venv environment active:
#     conda activate visir-venv        # or: micromamba activate visir-venv
#     bash paper_replication/03_run_pipeline.sh
#
# Measured on 8 cores / 31 GB RAM (2026-11-12):
#   Grafi    Tyrrhenian 102 s; Aegean 1,018 s and 5.5 GB peak RAM
#   Campi    38 windows, ~2.5 min each, 6 in parallel        -> ~20 min
#   Tracce   ferry 52 jobs (~105 s each, 1.4 GB)  on 2 workers -> ~50 min
#            sailboat 54 jobs (~7.5 min each, 5.9 GB) on 3 workers -> ~2.5 h
#            (do not run more than 3-4 sailboat jobs at once on 31 GB: jobs get OOM-killed, exit 137)
# Re-running is safe: Tracce jobs whose Solutions.csv already exist are skipped.
# Grafi and Campi have no skip check and recompute when re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)" MPLBACKEND=Agg
# one BLAS thread per process; parallelism comes from the worker pool
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=paper_replication/work

# 3a - rebuild both graphs with the current code (do NOT use the shipped graph files)
python paper_replication/run_jobs.py $W/jobs_grafi.tsv 2 1

# 3b - forcing fields on the graph edges, one window per sampled departure date
python paper_replication/run_jobs.py $W/jobs_campi.tsv 6 1

# 3c - routes: ferry on workers 4-5, sailboat on workers 1-3, in parallel
python paper_replication/run_jobs.py $W/jobs_tracce_ferry.tsv 2 4 > $W/tracce_ferry_driver.out 2>&1 &
python paper_replication/run_jobs.py $W/jobs_tracce_sailboat.tsv 3 1 > $W/tracce_sailboat_driver.out 2>&1
wait
tail -n 1 $W/tracce_ferry_driver.out $W/tracce_sailboat_driver.out
