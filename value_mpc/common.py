"""Shared set-up: thread settings, paths and the configuration file.

Import this module FIRST in every script (before numpy / numba / torch):

    from common import CONFIG, REPO, RUNS
"""
import os

# One computational thread per process: several worker processes run side by side, and
# Intel OpenMP must not try to pin threads to cores (not permitted in every environment).
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"
os.environ["KMP_AFFINITY"] = "disabled"

from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent                   # value_mpc/
REPO = HERE.parent                                       # repository root

with open(HERE / os.environ.get("VALUE_MPC_CONFIG", "config.yaml"), encoding="utf-8") as _file:
    CONFIG = yaml.safe_load(_file)

RUNS = REPO / CONFIG["output_dir"]
RUNS.mkdir(parents=True, exist_ok=True)

OBJECTIVE = CONFIG["objective"]                          # "time" (sailboat) or "co2" (ferry)
COST_KEY = {"time": "time_h", "co2": "co2_t"}[OBJECTIVE]  # name of the weight array that is minimised
COST_UNIT = {"time": "h", "co2": "t"}[OBJECTIVE]
COST_LABEL = {"time": "sailing time", "co2": "CO$_2$"}[OBJECTIVE]
DIRECTIONS = [tuple(direction) for direction in CONFIG["directions"]]
