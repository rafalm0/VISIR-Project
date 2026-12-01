#!/bin/bash
# The PPO runs of the visibility experiment for both vessels, most informative settings first.
# Restart-safe: finished settings are skipped (see run_visibility_training.sh).
#   PYTHON=<python of the RL environment> data/rl_adapted/rl/run_visibility_ppo_series.sh
RUN="$(dirname "$0")/run_visibility_training.sh"
PPO_ITERATIONS=30 $RUN config.yaml          ppo 0 0.05 0.02
PPO_ITERATIONS=20 $RUN config_sailboat.yaml ppo 0 0.05
PPO_ITERATIONS=30 $RUN config.yaml          ppo 0.1
PPO_ITERATIONS=20 $RUN config_sailboat.yaml ppo 0.02
echo "=== series done ($(date '+%F %T'))"
