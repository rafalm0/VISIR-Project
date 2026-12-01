#!/usr/bin/env bash
# Sailboat edge-weight export at MAXIMUM safe load:
#   4 workers, normal priority (~25 GB RAM peak of 31 GB, 4 of 8 cores).
#   RAM, not CPU, is the limit: each worker peaks at ~5 GB, a 5th would exhaust memory.
# Memory guard: if available RAM falls below MIN_AVAIL_MB, the 4-worker run is interrupted
# and the export continues with 3 workers.
# Resumable: finished files are skipped, so after a crash or reboot simply rerun:
#   bash data/rl_adapted/run_sailboat_max.sh >> data/rl_adapted/full_export_weights.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/rafael/.claude-science/conda/envs/visir-venv/bin/python}
MIN_AVAIL_MB=${MIN_AVAIL_MB:-2500}
ts() { date '+%F %T'; }
avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }

run_export() {   # $1 = number of workers
  $PY data/rl_adapted/build_edge_weights.py weights --graph paper_Aegean --workers "$1" &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if (( $(avail_mb) < MIN_AVAIL_MB )); then
      echo "$(ts) memory guard: only $(avail_mb) MB available, stopping the $1-worker run"
      kill -INT "$pid"; wait "$pid"; return 99
    fi
    sleep 10
  done
  wait "$pid"
}

echo "$(ts) sailboat MAX export: 4 workers, normal priority, guard at ${MIN_AVAIL_MB} MB"
run_export 4; rc=$?
if (( rc == 99 )); then
  echo "$(ts) continuing with 3 workers"
  run_export 3; rc=$?
fi
echo "$(ts) sailboat export ended with rc=$rc"
$PY data/rl_adapted/verify_edge_weights.py --graph-dir data/rl_adapted/Aegean_nu05_inv015_T06
echo "$(ts) sailboat all done"
