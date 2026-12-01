#!/usr/bin/env bash
# Finish the ferry, then run the sailboat at "medium" load without stopping:
#   until the next 08:00 : 3 sailboat workers, nice 10   (~20 GB RAM, 3 of 8 cores)
#   afterwards           : 2 sailboat workers, nice 19 + idle I/O (~13 GB RAM), until done
# Everything is resumable (finished files are skipped), so this script can simply be rerun.
#   bash data/rl_adapted/run_overnight.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/rafael/.claude-science/conda/envs/visir-venv/bin/python}
B=data/rl_adapted/build_edge_weights.py
V=data/rl_adapted/verify_edge_weights.py
ts() { date '+%F %T'; }

echo "$(ts) ferry remainder (3 workers, nice 10)"
nice -n 10 $PY $B weights --graph paper_Tyrrhenian --fields --workers 3
nice -n 10 $PY $V --graph-dir data/rl_adapted/Tyrrhenian_nu04_inv012_T06

target=$(date -d '08:00' +%s); now=$(date +%s)
(( target <= now )) && target=$(date -d 'tomorrow 08:00' +%s)
secs=$(( target - $(date +%s) ))
echo "$(ts) sailboat phase 1: 3 workers, nice 10, for ${secs}s (until $(date -d @$target '+%F %T'))"
# SIGINT goes to the python main process; the multiprocessing pool is terminated on exit.
timeout -s INT $secs nice -n 10 $PY $B weights --graph paper_Aegean --workers 3
echo "$(ts) sailboat phase 2: 2 workers, nice 19, idle I/O, until done"
ionice -c 3 nice -n 19 $PY $B weights --graph paper_Aegean --workers 2
nice -n 10 $PY $V --graph-dir data/rl_adapted/Aegean_nu05_inv015_T06
echo "$(ts) all done"
