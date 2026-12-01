"""The compiled MPC rollout (used for training targets and for the rollout bound)."""
import numpy as np

import planner
from common import DIRECTIONS
from controllers import UNREACHABLE, MPCPersistence, RolloutBound, all_cost_to_go
from simulate import MAX_HOURS, MAX_LEGS, sail


def test_rollout_from_the_start_is_the_mpc_voyage(graph, departure):
    """planner.mpc_rollout must take exactly the decisions of controllers.MPCPersistence."""
    weather = departure.weather
    for direction in DIRECTIONS:
        voyage = departure.voyage(direction)
        sailed = sail(MPCPersistence(), voyage)
        tables = all_cost_to_go(graph, weather, voyage.target)
        rolled = planner.mpc_rollout(graph.first_out, graph.out_edge, graph.out_head, weather.time_h, weather.cost,
                                     tables, voyage.start, 0.0, voyage.target, weather.dtau_min, MAX_LEGS, MAX_HOURS,
                                     UNREACHABLE * voyage.reference_cost)
        if sailed["reached_port"]:
            assert abs(rolled - sailed["time_h"]) < 1e-9
        else:
            assert np.isinf(rolled)


def test_rollout_bound_is_not_worse_than_mpc(departure):
    """One step of policy improvement with exact values: at the first decision the bound can always
    fall back on MPC's own edge, and on these days it ends at most as late as MPC."""
    for direction in DIRECTIONS:
        mpc = sail(MPCPersistence(), departure.voyage(direction))
        bound = sail(RolloutBound(), departure.voyage(direction))
        if mpc["reached_port"]:
            assert bound["reached_port"] and bound["time_h"] <= mpc["time_h"] + 1e-9
