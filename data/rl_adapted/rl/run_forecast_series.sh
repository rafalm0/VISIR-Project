#!/bin/bash
# The forecast experiment for both vessels: sweep of MPC on the forecast over the noise grid, then
# line search of the trust in the forecast, PPO and the test at every noise level.
# Restart-safe: finished parts are skipped (see run_forecast_sweep.py and run_forecast_training.sh).
#   PYTHON=<python of the RL environment> data/rl_adapted/rl/run_forecast_series.sh
cd "$(dirname "$0")/../../.."
PYTHON=${PYTHON:-python}
RL=data/rl_adapted/rl
for CONFIG in config.yaml config_sailboat.yaml; do
    OUTPUT_DIR=$(grep '^output_dir:' $RL/$CONFIG | awk '{print $2}')
    if [ ! -f $OUTPUT_DIR/forecast_sweep.parquet ]; then
        nice -n 10 $PYTHON $RL/run_forecast_sweep.py --config $CONFIG --workers 3 >> $OUTPUT_DIR/forecast_sweep.log 2>&1
    fi
    grep "^noise" $OUTPUT_DIR/forecast_sweep.log | tail -5
done
# line search and test at every noise level; PPO around the noise at which MPC on the forecast stops
# being better than MPC with persistence (between 1 and 2 for both vessels)
$RL/run_forecast_training.sh                   config.yaml          blend 0 0.25 0.5 1 2 4 8
$RL/run_forecast_training.sh                   config_sailboat.yaml blend 0 0.25 0.5 1 2 4 8
PPO_ITERATIONS=30 $RL/run_forecast_training.sh config.yaml          ppo   2 1 4 8
PPO_ITERATIONS=20 $RL/run_forecast_training.sh config_sailboat.yaml ppo   2 1 4
echo "=== series done ($(date '+%F %T'))"
