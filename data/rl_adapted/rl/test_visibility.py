"""Consistency test of the visibility parameter (features.py).

    python data/rl_adapted/rl/test_visibility.py [--config config_sailboat.yaml] [--cases 3]

For a few departures the MPC controller is sailed at several visibilities, and at every decision
the weather map the ship believes is compared with an independent reconstruction:

  * every edge that starts within the visibility range of the ship holds the CURRENT weather;
  * every other edge holds the weather of the last time it was in range, or the departure
    weather if it never was  (the reconstruction keeps a "last seen column" per edge and uses the
    haversine formula for distances, not the unit vectors of features.py);
  * with visibility 1 the believed map is the current weather everywhere;
  * with visibility 0 only the edges leaving nodes the ship has visited ever change.

The feature plan_excess_cost is checked in two ways:
  * on the departure-time plan: at every node of the plan (until it is blocked) the plan's own
    edge must have plan_excess_cost = 0 (it is the edge the plan prefers there);
  * against the baseline controller that re-plans when blocked: at every decision of its voyage
    the edge it takes must have plan_excess_cost = 0, i.e. the feature follows the same plan.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find common.py next to this file
from common import COST, DIRECTIONS, add_config_argument

import argparse

import numpy as np

from env import RoutingEnv
from features import EARTH_RADIUS_NM, FEATURE_NAMES
from policies import MPCPersistencePolicy, ReplanWhenBlockedPolicy, initial_condition_route
from splits import load_splits

PLAN_EXCESS = FEATURE_NAMES.index("plan_excess_cost")


def haversine_nm(lat, lon, lat0, lon0):
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * EARTH_RADIUS_NM * np.arcsin(np.sqrt(a))


def same(a, b):
    """Equal arrays, treating blocked entries (inf / NaN) as equal to each other."""
    return bool(np.all((a == b) | (~np.isfinite(a) & ~np.isfinite(b))))


def check_belief(env, atd, direction, visibility):
    """Sail MPC at `visibility`; returns (number of decisions, number of wrong belief maps, share of edges seen)."""
    graph, policy = env.graph, MPCPersistencePolicy()
    env.visibility = visibility
    obs, info = env.reset(atd, direction)
    true_cost = env.weights[COST]
    last_seen = np.zeros(graph.n_edges, dtype=int)             # column of the last look at every edge
    ever_seen = np.zeros(graph.n_edges, dtype=bool)
    range_nm = visibility * env._span_nm
    decisions = wrong = 0
    decision_nodes = []
    terminated = truncated = False
    while not (terminated or truncated):
        column = env.column()
        decision_nodes.append(env.node)
        distance = haversine_nm(graph.lat, graph.lon, graph.lat[env.node], graph.lon[env.node])
        in_range = (distance <= range_nm + 1e-6) | (np.arange(graph.n_nodes) == env.node)
        seen = in_range[graph.tail]
        last_seen[seen] = column
        ever_seen |= seen
        expected = true_cost[np.arange(graph.n_edges), last_seen].astype(float)
        believed = env.features.believed_cost()
        ok = same(believed, expected)
        if visibility >= 1.0:
            ok = ok and same(believed, true_cost[:, column].astype(float))
        decisions += 1
        wrong += not ok
        if not obs["mask"].any():
            break
        obs, _, terminated, truncated, info = env.step(policy.act(obs, env))
    if visibility == 0.0:                                       # only edges leaving decision nodes were seen
        visited = np.zeros(graph.n_nodes, dtype=bool)
        visited[decision_nodes] = True
        wrong += not np.array_equal(ever_seen, visited[graph.tail])
    return decisions, wrong, float(ever_seen.mean())


def check_plan_feature(env, atd, direction):
    """Follow the departure-time plan; returns (nodes checked, nodes where the plan's edge is not at 0)."""
    env.visibility = 0.0
    obs, info = env.reset(atd, direction)
    path = initial_condition_route(env)
    checked = wrong = 0
    if path is None:
        return checked, wrong
    for u, v in zip(path[:-1], path[1:]):
        action = int(np.flatnonzero(obs["edges"] == env.graph.edge_of[(u, v)])[0])
        if not obs["mask"][action]:
            break                                               # the plan is blocked here (sailboat)
        checked += 1
        wrong += abs(float(obs["features"][action, PLAN_EXCESS])) > 1e-6
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    return checked, wrong


def check_plan_follows_baseline(env, atd, direction, visibility):
    """Sail the re-planning baseline; returns (decisions, decisions where its edge is not at plan_excess_cost = 0)."""
    policy = ReplanWhenBlockedPolicy()
    env.visibility = visibility
    obs, info = env.reset(atd, direction)
    policy.start(env)
    decisions = wrong = 0
    terminated = truncated = False
    while not (terminated or truncated):
        action = policy.act(obs, env)
        if action is None or not obs["mask"][action]:
            break
        decisions += 1
        wrong += abs(float(obs["features"][action, PLAN_EXCESS])) > 1e-6
        obs, _, terminated, truncated, info = env.step(action)
    return decisions, wrong


def main():
    parser = argparse.ArgumentParser()
    add_config_argument(parser)
    parser.add_argument("--cases", type=int, default=3)
    n_cases = parser.parse_args().cases
    atds = load_splits().atd.sample(n_cases, random_state=2).tolist()
    env = RoutingEnv()
    failed = False
    for visibility in (0.0, 0.05, 0.3, 1.0):
        decisions = wrong = 0
        shares = []
        for atd in atds:
            for direction in DIRECTIONS:
                d, w, share = check_belief(env, atd, direction, visibility)
                decisions, wrong = decisions + d, wrong + w
                shares.append(share)
        failed |= wrong > 0
        print(f"visibility {visibility:4.2f} ({visibility * env._span_nm:5.0f} nm): {decisions} decisions, "
              f"{wrong} wrong belief maps; {100 * np.mean(shares):.1f} % of the edges were seen during a voyage")
    checked = wrong = 0
    for atd in atds:
        for direction in DIRECTIONS:
            c, w = check_plan_feature(env, atd, direction)
            checked, wrong = checked + c, wrong + w
    failed |= wrong > 0
    print(f"plan_excess_cost: {checked} nodes on departure-time plans, {wrong} where the plan's edge is not at 0")
    for visibility in (0.0, 0.05, 1.0):
        decisions = wrong = 0
        for atd in atds:
            for direction in DIRECTIONS:
                d, w = check_plan_follows_baseline(env, atd, direction, visibility)
                decisions, wrong = decisions + d, wrong + w
        failed |= wrong > 0.02 * decisions      # rare ties and the no-route fallback of the controller may differ
        print(f"plan_excess_cost vs the re-planning baseline, visibility {visibility:4.2f}: {decisions} decisions, "
              f"{wrong} where the baseline's edge is not at 0")
    print("TEST FAILED" if failed else "TEST PASSED")


if __name__ == "__main__":
    main()
