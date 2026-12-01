#!/bin/bash
# Tune, train and test the learned routers when the ship has a forecast with a given error
# (visibility 1; forecast.py).
#
#   data/rl_adapted/rl/run_forecast_training.sh <config file> <stage> <noise> [<noise> ...]
#   e.g.  data/rl_adapted/rl/run_forecast_training.sh config_sailboat.yaml ppo 1 2 4
#
# Needs run_forecast_sweep.py to have been run first (it writes forecast_<noise>/controllers.parquet).
# Stages, for every noise level, in <output_dir>/forecast_<noise>/ :
#   blend  tune_trust.py --trust forecast: line search of the trust in the forecast    -> blend.pt
#   ppo    train_ppo.py: PPO starting from that blend (runs the blend stage first)      -> ppo_lr1e-3.pt
# Each stage ends with evaluate.py on the test weeks (-> test_results.parquet, test_summary.csv).
# A finished stage leaves a file <stage>.done and is skipped when the script is started again.
# Settings (environment variables): WORKERS (3), PPO_ITERATIONS (30), PYTHON (python). Low priority (nice 10).
set -u
cd "$(dirname "$0")/../../.."                      # repository root
CONFIG=$1; STAGE=$2; shift 2
PYTHON=${PYTHON:-python}
WORKERS=${WORKERS:-3}
PPO_ITERATIONS=${PPO_ITERATIONS:-30}
RL=data/rl_adapted/rl
OUTPUT_DIR=$(grep '^output_dir:' $RL/$CONFIG | awk '{print $2}')
PPO_OPTIONS="--lr 1e-3 --rollouts-per-direction 4 --eval-every 5 --iterations $PPO_ITERATIONS --out ppo_lr1e-3.pt"

for NOISE in "$@"; do
    RUN_DIR=$OUTPUT_DIR/forecast_$(printf '%.2f' "$NOISE")
    COMMON="--config $CONFIG --forecast-noise $NOISE --workers $WORKERS"
    if [ ! -f $RUN_DIR/blend.done ]; then
        echo "=== $CONFIG blend, forecast noise $NOISE -> $RUN_DIR  ($(date '+%F %T'))"
        nice -n 10 $PYTHON $RL/tune_trust.py $COMMON --trust forecast --alphas 0 0.1 0.25 0.5 0.75 0.9 1 > $RUN_DIR/tune_trust.log 2>&1 || { echo "tune_trust failed"; continue; }
        grep "chosen forecast trust" $RUN_DIR/tune_trust.log
        nice -n 10 $PYTHON $RL/evaluate.py $COMMON --ppo-checkpoint ppo_lr1e-3.pt > $RUN_DIR/evaluate.log 2>&1 || { echo "evaluate failed"; continue; }
        date '+%F %T' > $RUN_DIR/blend.done
        grep -v Warning $RUN_DIR/evaluate.log | grep "gap closed vs MPC"
    fi
    if [ "$STAGE" = "ppo" ] && [ ! -f $RUN_DIR/ppo.done ]; then
        echo "=== $CONFIG ppo, forecast noise $NOISE -> $RUN_DIR  ($(date '+%F %T'))"
        nice -n 10 $PYTHON $RL/train_ppo.py $COMMON $PPO_OPTIONS --init $RUN_DIR/blend.pt > $RUN_DIR/train_ppo_lr1e-3.log 2>&1 || { echo "train_ppo failed"; continue; }
        nice -n 10 $PYTHON $RL/evaluate.py $COMMON --ppo-checkpoint ppo_lr1e-3.pt > $RUN_DIR/evaluate.log 2>&1 || { echo "evaluate failed"; continue; }
        date '+%F %T' > $RUN_DIR/ppo.done
        grep -v Warning $RUN_DIR/evaluate.log | grep "gap closed vs MPC"
    fi
done
