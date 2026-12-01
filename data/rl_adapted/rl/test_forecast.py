"""Consistency test of the forecast (forecast.py, features.py).

    python data/rl_adapted/rl/test_forecast.py [--config config_sailboat.yaml] [--cases 3]

For a few departures:
  * planner: with noise 0, the compiled planner (forecast.first_edge_of_route) must return the same
    first edge as VISIR's oracle routine (oracle.tdep_dijkstra) from every state of an MPC voyage;
  * perfect forecast: with noise 0, MPC on the forecast must sail exactly the oracle's cost;
  * present moment: the forecast is exact for the current column, so the edge it recommends can
    always be sailed now;
  * feature: forecast_excess_cost is 0 for the recommended edge and est_excess_cost + FORECAST_MARGIN
    for every other navigable candidate;
  * error field: over many issues its mean is near 0 and its variance near 1, and it does not
    depend on the noise level.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find common.py next to this file
from common import COST, DIRECTIONS, OBJECTIVE, add_config_argument

import argparse

import numpy as np

import oracle
from env import RoutingEnv
from features import FEATURE_NAMES, FORECAST_MARGIN
from policies import MPCForecastPolicy, MPCPersistencePolicy, PlannedRoutePolicy, oracle_route, run_episode
from splits import load_splits

EST_EXCESS = FEATURE_NAMES.index("est_excess_cost")
FORECAST_EXCESS = FEATURE_NAMES.index("forecast_excess_cost")


def check_planner_and_feature(env, atd, direction, noise):
    """Sail MPC with persistence with a forecast of the given noise in the observation.
    Returns (decisions, planner mismatches with the oracle routine [noise 0 only], wrong feature rows)."""
    env.forecast_noise = noise
    obs, info = env.reset(atd, direction)
    policy, w = MPCPersistencePolicy(), env.weights
    decisions = planner_wrong = feature_wrong = 0
    terminated = truncated = False
    while not (terminated or truncated) and obs["mask"].any():
        decisions += 1
        table, edges, mask = obs["features"], obs["edges"], obs["mask"]
        recommended = env.features.forecast.next_edge(env.node, env.elapsed_h, env.column())
        if noise == 0.0:
            path, _ = oracle.tdep_dijkstra(env.graph, w["time_h"], w["co2_t"], env.node, env.target, w["Dtau_h"],
                                           objective=OBJECTIVE, start_time_h=env.elapsed_h)
            expected = None if path is None else env.graph.edge_of[(path[0], path[1])]
            planner_wrong += recommended != expected
        if recommended is None:
            expected_feature = table[:, EST_EXCESS]
        else:
            feature_wrong += not mask[edges == recommended].all()          # must be navigable now
            expected_feature = np.where(edges == recommended, 0.0, table[:, EST_EXCESS] + FORECAST_MARGIN)
        feature_wrong += not np.allclose(table[mask, FORECAST_EXCESS], expected_feature[mask], atol=1e-6)
        obs, _, terminated, truncated, info = env.step(policy.act(obs, env))
    return decisions, planner_wrong, feature_wrong


def main():
    parser = argparse.ArgumentParser()
    add_config_argument(parser)
    parser.add_argument("--cases", type=int, default=3)
    n_cases = parser.parse_args().cases
    atds = load_splits().atd.sample(n_cases, random_state=3).tolist()
    env = RoutingEnv()
    failed = False

    for noise in (0.0, 0.5):
        decisions = planner_wrong = feature_wrong = 0
        for atd in atds:
            for direction in DIRECTIONS:
                d, p, f = check_planner_and_feature(env, atd, direction, noise)
                decisions, planner_wrong, feature_wrong = decisions + d, planner_wrong + p, feature_wrong + f
        failed |= planner_wrong > 0 or feature_wrong > 0
        print(f"noise {noise}: {decisions} decisions, {planner_wrong} where the planner differs from the oracle routine"
              f"{'' if noise == 0.0 else ' (not compared)'}, {feature_wrong} wrong feature rows")

    worst, n = 0.0, 0
    for atd in atds:
        for direction in DIRECTIONS:
            env.forecast_noise = None
            best = run_episode(env, PlannedRoutePolicy("oracle", oracle_route), atd, direction)
            env.forecast_noise = 0.0
            sailed = run_episode(env, MPCForecastPolicy(), atd, direction)
            if best["reached_port"]:
                n += 1
                worst = max(worst, abs(sailed[COST] - best[COST]) if sailed["reached_port"] else np.inf)
    failed |= worst > 1e-9
    print(f"perfect forecast: {n} voyages, largest |cost of MPC on the forecast - cost of the oracle| = {worst:.2e}")

    env.forecast_noise = 0.5
    env.reset(atds[0], DIRECTIONS[0])
    forecast = env.features.forecast
    fields = np.array([forecast.timing_error_field(issue) for issue in range(0, 4000, forecast.refresh_columns)])
    env.forecast_noise = 1.0
    env.reset(atds[0], DIRECTIONS[0])
    same = np.array_equal(env.features.forecast.timing_error_field(0), fields[0])
    failed |= abs(fields.mean()) > 0.1 or abs(fields.var() - 1.0) > 0.15 or not same
    print(f"error field over {len(fields)} issues: mean {fields.mean():+.3f}, variance {fields.var():.3f}; "
          f"mean spread within one field {fields.std(axis=1).mean():.2f}; independent of the noise level: {same}")
    print("TEST FAILED" if failed else "TEST PASSED")


if __name__ == "__main__":
    main()
