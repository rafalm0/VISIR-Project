#!/usr/bin/env bash
# Sailboat edge-weight export at "medium" load, alternating by time of day until complete:
#   20:00-08:00  3 workers, nice 10                    (~20 GB RAM, 3 of 8 cores)
#   08:00-20:00  2 workers, nice 19 + idle I/O class   (~13 GB RAM, 2 of 8 cores)
# Resumable: finished files are skipped, so after a crash simply rerun:
#   bash data/rl_adapted/run_sailboat_medium.sh >> data/rl_adapted/full_export_weights.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/rafael/.claude-science/conda/envs/visir-venv/bin/python}
B=data/rl_adapted/build_edge_weights.py
V=data/rl_adapted/verify_edge_weights.py
ts() { date '+%F %T'; }

while true; do
  h=$(date +%-H)
  if (( h >= 20 || h < 8 )); then
    end=$(date -d '08:00' +%s); (( end <= $(date +%s) )) && end=$(date -d 'tomorrow 08:00' +%s)
    secs=$(( end - $(date +%s) ))
    echo "$(ts) sailboat night phase: 3 workers, nice 10, until $(date -d @$end '+%F %T')"
    timeout -s INT $secs nice -n 10 $PY $B weights --graph paper_Aegean --workers 3
  else
    end=$(date -d '20:00' +%s)
    secs=$(( end - $(date +%s) ))
    echo "$(ts) sailboat day phase: 2 workers, nice 19, idle I/O, until $(date -d @$end '+%F %T')"
    timeout -s INT $secs ionice -c 3 nice -n 19 $PY $B weights --graph paper_Aegean --workers 2
  fi
  rc=$?
  if (( rc != 124 )); then          # not stopped by the clock: finished (or failed)
    echo "$(ts) sailboat export ended with rc=$rc"
    break
  fi
done
nice -n 10 $PY $V --graph-dir data/rl_adapted/Aegean_nu05_inv015_T06
echo "$(ts) sailboat all done"
