#!/usr/bin/env bash
# Sailboat edge-weight export at MEDIUM-HIGH load, constant setting:
#   3 workers, nice 5, normal I/O  (~20 GB RAM peak, 3 of 8 cores)
# A 4th worker would need ~26 GB and is not safe on this 31 GB machine.
# Resumable: finished files are skipped, so after a crash or reboot simply rerun:
#   bash data/rl_adapted/run_sailboat_medhigh.sh >> data/rl_adapted/full_export_weights.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/rafael/.claude-science/conda/envs/visir-venv/bin/python}
ts() { date '+%F %T'; }

echo "$(ts) sailboat medium-high export: 3 workers, nice 5"
nice -n 5 $PY data/rl_adapted/build_edge_weights.py weights --graph paper_Aegean --workers 3
echo "$(ts) sailboat export ended with rc=$?"
nice -n 5 $PY data/rl_adapted/verify_edge_weights.py --graph-dir data/rl_adapted/Aegean_nu05_inv015_T06
echo "$(ts) sailboat all done"
