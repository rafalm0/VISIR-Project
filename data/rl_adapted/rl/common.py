"""Shared set-up for the RL scripts: thread settings, paths and the configuration file.

Import this module FIRST in every script (before numpy / torch):

    from common import CONFIG, REPO, RUNS, load_graph_and_weights

Which experiment: every script accepts `--config <file>` (a file in this directory; without it
the ferry configuration config.yaml is used), `--visibility <0..1>` (how far the ship sees the
current weather) and `--forecast-noise <sigma>` (the ship also gets a forecast with that error);
results of a limited visibility or of a forecast go to a sub-directory of the output directory.
"""
import os

# One computational thread per process: the machine is shared (see project notes), and
# Intel OpenMP must not try to pin threads to cores (not permitted in the sandbox).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["KMP_AFFINITY"] = "disabled"

import sys
from pathlib import Path

import yaml

RL_DIR = Path(__file__).resolve().parent                 # data/rl_adapted/rl
REPO = RL_DIR.parents[2]                                 # repository root
sys.path.insert(0, str(RL_DIR.parent))                   # data/rl_adapted (rl_data.py, oracle.py)


def _option(flag, variable, default):
    """Value of a command-line option, else of an environment variable, else `default`.
    The choice is stored in the environment so that worker processes use the same value."""
    if flag in sys.argv:
        os.environ[variable] = sys.argv[sys.argv.index(flag) + 1]
    return os.environ.get(variable, default)


with open(RL_DIR / _option("--config", "VISIR_RL_CONFIG", "config.yaml"), encoding="utf-8") as fh:
    CONFIG = yaml.safe_load(fh)

# How far the ship sees the CURRENT weather, as a fraction of the largest distance across the graph:
# 1 = everywhere (the default), 0 = only the edges leaving its current node (see features.py).
VISIBILITY = float(_option("--visibility", "VISIR_RL_VISIBILITY", CONFIG.get("visibility", 1.0)))


# Forecast (forecast.py). None: the ship has no forecast. A number sigma >= 0: it gets a forecast of the
# future weather with timing error sigma (0 = perfect), re-issued every FORECAST_REFRESH_H hours.
_noise = _option("--forecast-noise", "VISIR_RL_FORECAST_NOISE", CONFIG.get("forecast_noise"))
FORECAST_NOISE = None if _noise in (None, "", "None") else float(_noise)
FORECAST_REFRESH_H = float(CONFIG.get("forecast_refresh_h", 6.0))


def runs_dir(visibility, forecast_noise=None):
    """Output directory of one setting: <output_dir> for full visibility without a forecast, else a
    sub-directory visibility_<v> and / or forecast_<sigma>."""
    path = REPO / CONFIG["output_dir"]
    if visibility < 1.0:
        path = path / f"visibility_{visibility:.2f}"
    if forecast_noise is not None:
        path = path / f"forecast_{forecast_noise:.2f}"
    return path


BASE_RUNS = runs_dir(1.0)                # splits.csv and the visibility sweep live here
RUNS = runs_dir(VISIBILITY, FORECAST_NOISE)
RUNS.mkdir(parents=True, exist_ok=True)

# The quantity the router minimises. COST is both the key of the weight arrays and the name of
# the result column: "co2_t" (tonnes of CO2, ferry) or "time_h" (hours, sailboat).
OBJECTIVE = CONFIG.get("objective", "co2")
COST = {"co2": "co2_t", "time": "time_h"}[OBJECTIVE]
COST_LABEL = {"co2": "CO$_2$", "time": "sailing time"}[OBJECTIVE]
COST_UNIT = {"co2": "t", "time": "h"}[OBJECTIVE]
DIRECTIONS = [tuple(d) for d in CONFIG["directions"]]
BASELINE = CONFIG.get("baseline", "initial_condition")   # controller every method is compared with


def add_config_argument(parser):
    """Let a script's argument parser accept --config, --visibility and --forecast-noise (read above, at import time)."""
    parser.add_argument("--config", default="config.yaml",
                        help="experiment configuration file in data/rl_adapted/rl/ (default: ferry)")
    parser.add_argument("--visibility", type=float, default=1.0,
                        help="how far the ship sees the current weather: 1 = everywhere (default), "
                             "0 = only at its own position")
    parser.add_argument("--forecast-noise", type=float, default=None,
                        help="give the ship a forecast with this timing error (0 = perfect); omitted = no forecast")


def load_graph_and_weights():
    """Return (graph, weight store) for the configured graph directory."""
    from rl_data import VisirGraph, WeightStore
    graph_dir = REPO / CONFIG["data"]["graph_dir"]
    return VisirGraph(graph_dir), WeightStore(graph_dir)


def port_index(graph, port_code):
    """Node index (0..N-1) of a port code from the configuration file."""
    return graph.idx[int(CONFIG["ports"][port_code])]
