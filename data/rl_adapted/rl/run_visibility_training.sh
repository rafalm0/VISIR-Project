#!/bin/bash
# Train and test the learned routers at given visibilities (how far the ship sees the current weather).
#
#   data/rl_adapted/rl/run_visibility_training.sh <config file> <stage> <visibility> [<visibility> ...]
#   e.g.  data/rl_adapted/rl/run_visibility_training.sh config_sailboat.yaml ppo 0 0.05
#
# Needs run_visibility_sweep.py to have been run first (it writes visibility_<v>/controllers.parquet,
# which holds MPC and the baseline at that visibility). Stages, for every visibility, in
# <output_dir>/visibility_<v>/ :
#   ppo        tune_trust.py:      line search of the blend of MPC and the plan     -> blend.pt
#              train_ppo.py:       PPO starting from that blend                       -> ppo_lr1e-3.pt
#   imitation  train_bc.py:  imitation of the oracle (behaviour cloning + DAgger)   -> bc_dagger.pt
# Each stage ends with evaluate.py on the test weeks (-> test_results.parquet, test_summary.csv),
# which includes every network trained so far; the imitation stage is optional and can run last.
# A finished stage leaves a file <stage>.done and is skipped when the script is started again, so an
# interrupted series can simply be restarted with the same command.
# Settings (environment variables): WORKERS (3), PPO_ITERATIONS (30), PYTHON (python).
# The processes run at low priority (nice 10).
set -u
cd "$(dirname "$0")/../../.."                      # repository root
CONFIG=$1; STAGE=$2; shift 2
PYTHON=${PYTHON:-python}
WORKERS=${WORKERS:-3}
PPO_ITERATIONS=${PPO_ITERATIONS:-30}
RL=data/rl_adapted/rl
OUTPUT_DIR=$(grep '^output_dir:' $RL/$CONFIG | awk '{print $2}')
# PPO settings of the visibility experiment: 4 sampled voyages per direction of every loaded departure,
# validation every 5 iterations.
PPO_OPTIONS="--lr 1e-3 --rollouts-per-direction 4 --eval-every 5 --iterations $PPO_ITERATIONS --out ppo_lr1e-3.pt"

for VISIBILITY in "$@"; do
    RUN_DIR=$OUTPUT_DIR/visibility_$(printf '%.2f' "$VISIBILITY")
    COMMON="--config $CONFIG --visibility $VISIBILITY --workers $WORKERS"
    if [ -f $RUN_DIR/$STAGE.done ]; then echo "=== $CONFIG $STAGE visibility $VISIBILITY: already done"; continue; fi
    echo "=== $CONFIG $STAGE visibility $VISIBILITY -> $RUN_DIR  ($(date '+%F %T'))"
    case $STAGE in
        ppo)       nice -n 10 $PYTHON $RL/tune_trust.py $COMMON --trust plan > $RUN_DIR/tune_plan_trust.log 2>&1 || { echo "tune_trust failed"; continue; }
                   grep "chosen plan trust" $RUN_DIR/tune_plan_trust.log
                   nice -n 10 $PYTHON $RL/train_ppo.py $COMMON $PPO_OPTIONS --init $RUN_DIR/blend.pt > $RUN_DIR/train_ppo_lr1e-3.log 2>&1 || { echo "train_ppo failed"; continue; } ;;
        imitation) nice -n 10 $PYTHON $RL/train_bc.py $COMMON > $RUN_DIR/train_bc.log 2>&1 || { echo "train_bc failed"; continue; } ;;
        *)         echo "unknown stage $STAGE (use ppo or imitation)"; exit 1 ;;
    esac
    nice -n 10 $PYTHON $RL/evaluate.py $COMMON --ppo-checkpoint ppo_lr1e-3.pt > $RUN_DIR/evaluate.log 2>&1 || { echo "evaluate failed"; continue; }
    date '+%F %T' > $RUN_DIR/$STAGE.done
    grep -v Warning $RUN_DIR/evaluate.log | grep "gap closed vs MPC"
done
