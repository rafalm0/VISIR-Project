#!/usr/bin/env bash
# Full-year RL edge-weight export for the two paper graphs (see README.md).
#   bash data/rl_adapted/run_full_export.sh campi|ferry|sailboat|all
# Every stage is resumable: rerun the same command after an interruption.
set -euo pipefail
cd "$(dirname "$0")/../.."
#   FERRY_WORKERS=3 NICE=19 bash data/rl_adapted/run_full_export.sh ferry   # low priority
FERRY_WORKERS=${FERRY_WORKERS:-7}
SAIL_WORKERS=${SAIL_WORKERS:-3}
NICE=${NICE:-0}
PY0=${PY:-/home/rafael/.claude-science/conda/envs/visir-venv/bin/python}
PY="nice -n $NICE $PY0"
if [[ $NICE -gt 0 ]] && command -v ionice >/dev/null; then PY="ionice -c 3 $PY"; fi   # idle I/O class
B=data/rl_adapted/build_edge_weights.py
V=data/rl_adapted/verify_edge_weights.py
MINFREE=${MINFREE:-50}
stage=${1:-all}
ts() { date '+%F %T'; }

if [[ $stage == campi || $stage == all ]]; then
  echo "$(ts) campi: monthly windows, both graphs concurrently (4 + 4 workers)"
  $PY $B campi --graph paper_Tyrrhenian --workers 4 --worker-offset 101 --min-free-gb $MINFREE &
  p1=$!
  $PY $B campi --graph paper_Aegean --workers 4 --worker-offset 201 --min-free-gb $MINFREE &
  p2=$!
  wait $p1; wait $p2
  $PY $B campi --graph paper_Tyrrhenian --dry-run | tail -1
  $PY $B campi --graph paper_Aegean --dry-run | tail -1
fi
if [[ $stage == ferry || $stage == all ]]; then
  echo "$(ts) ferry: 2 forcings x 4 chi x 365 departures, with fields ($FERRY_WORKERS workers, nice $NICE)"
  $PY $B weights --graph paper_Tyrrhenian --fields --workers $FERRY_WORKERS --min-free-gb $MINFREE
  $PY $V --graph-dir data/rl_adapted/Tyrrhenian_nu04_inv012_T06
fi
if [[ $stage == sailboat || $stage == all ]]; then
  echo "$(ts) sailboat: 4 forcings x 365 departures, weights only ($SAIL_WORKERS workers, ~6.5 GB RAM each, nice $NICE)"
  $PY $B weights --graph paper_Aegean --workers $SAIL_WORKERS --min-free-gb $MINFREE
  $PY $V --graph-dir data/rl_adapted/Aegean_nu05_inv015_T06
fi
echo "$(ts) done: $stage"
