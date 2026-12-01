#!/usr/bin/env bash
# Sailboat edge-weight export at LOW priority, constant setting (no day/night switching):
#   2 workers, nice 19, idle I/O class  (~13 GB RAM, 2 of 8 cores; yields to anything else)
# Resumable: finished files are skipped, so after a crash or reboot simply rerun:
#   bash data/rl_adapted/run_sailboat_low.sh >> data/rl_adapted/full_export_weights.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/rafael/.claude-science/conda/envs/visir-venv/bin/python}
ts() { date '+%F %T'; }

echo "$(ts) sailboat low-priority export: 2 workers, nice 19, idle I/O"
ionice -c 3 nice -n 19 $PY data/rl_adapted/build_edge_weights.py weights --graph paper_Aegean --workers 2
echo "$(ts) sailboat export ended with rc=$?"
ionice -c 3 nice -n 19 $PY data/rl_adapted/verify_edge_weights.py --graph-dir data/rl_adapted/Aegean_nu05_inv015_T06
echo "$(ts) sailboat all done"
