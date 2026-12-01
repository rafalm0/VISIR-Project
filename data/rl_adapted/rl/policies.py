"""Non-learning controllers that sail in RoutingEnv (DESIGN.md, Section 3).

Every controller has the same two methods:
    policy.start(env)          called after env.reset(), may plan a whole route
    policy.act(obs, env) -> i  index of the candidate edge to sail next (None = no plan)

* PlannedRoutePolicy  -- follows a precomputed node path (open loop):
      oracle_route(env)              time-dependent Dijkstra on the TRUE weights (perfect information)
      initial_condition_route(env)   Dijkstra on the departure-time snapshot only (planned once)
      distance_route(env, ...)       VISIR's least-distance route (weather independent)
  An open-loop plan can become impossible: the next planned edge may not be navigable when the
  vessel gets there (for the sailboat: the wind has turned). The episode then fails.
* ReplanWhenBlockedPolicy -- the departure-time plan made practical: follow the plan, and only
      when its next edge is not navigable re-plan from the current node on the current weather
      (event-triggered re-planning).
* MPCPersistencePolicy -- receding-horizon control (closed loop): at every node, plan to the
      port assuming the weather the ship currently believes (features.py) persists, take the first edge of that plan, re-plan at
      the next node. With the snapshot cost-to-go this is simply
          argmin over valid candidates of  cost_now(e) + ctg_cost(head(e)),
      i.e. the candidate whose `est_total_cost` feature is smallest.
"""
import numpy as np

import oracle                                  # data/rl_adapted/oracle.py (validated against VISIR)
from common import COST, OBJECTIVE
from features import FEATURE_NAMES

EST_TOTAL = FEATURE_NAMES.index("est_total_cost")
FORECAST_EXCESS = FEATURE_NAMES.index("forecast_excess_cost")


class PlannedRoutePolicy:
    """Follow a fixed node path; the plan is computed by `planner(env)` at the start."""

    def __init__(self, name, planner):
        self.name = name
        self.planner = planner

    def start(self, env):
        self.path = self.planner(env)          # None when the planner finds no route
        self.step_index = 0

    def act(self, obs, env):
        if self.path is None:
            return None
        u, v = self.path[self.step_index], self.path[self.step_index + 1]
        self.step_index += 1
        edge = env.graph.edge_of[(u, v)]
        return int(np.flatnonzero(obs["edges"] == edge)[0])


def oracle_route(env):
    """Least-cost route with perfect knowledge of the time-dependent weather."""
    w = env.weights
    path, _ = oracle.tdep_dijkstra(env.graph, w["time_h"], w["co2_t"], env.start, env.target,
                                   w["Dtau_h"], objective=OBJECTIVE)
    return path


def initial_condition_route(env):
    """Least-cost route planned once on the departure-time snapshot (column 0)."""
    w = env.weights
    path, _ = oracle.initial_condition_route(env.graph, w["time_h"], w["co2_t"], env.start, env.target,
                                             w["Dtau_h"], objective=OBJECTIVE)
    return path


class ReplanWhenBlockedPolicy:
    """Follow the plan made on the weather known at departure; re-plan only when the plan is blocked.

    A plan is the shortest-path tree to the port under one weather map m; its next edge at node v
    is  argmin_e  m[e] + ctg_m[head(e)].  The policy starts with the departure weather. When the
    planned edge cannot be sailed in the CURRENT weather, it adopts a new plan made on the weather
    the ship believes at that moment (the current weather within its visibility range, older
    knowledge beyond it) and follows that one.
    On voyages where the departure-time plan can be completed this is exactly that plan."""

    name = "replan_when_blocked"

    def start(self, env):
        self.n_replans = 0
        self._adopt_plan(env)                  # at departure the believed weather is the departure weather

    def _adopt_plan(self, env):
        self.plan_cost = env.features.believed_cost()
        self.plan_ctg = env.features.cost_to_go()[0]

    def _planned_action(self, obs, env):
        """Next edge of the current plan (index into the candidates), or None if the plan ends here."""
        edges = obs["edges"]
        estimate = self.plan_cost[edges] + self.plan_ctg[env.graph.head[edges]]
        estimate[~np.isfinite(estimate)] = np.inf
        best = int(np.argmin(estimate))
        return best if np.isfinite(estimate[best]) else None

    def act(self, obs, env):
        action = self._planned_action(obs, env)
        if action is None or not obs["mask"][action]:
            self._adopt_plan(env)              # the plan is blocked: plan again on what is known now
            self.n_replans += 1
            action = self._planned_action(obs, env)
        if action is None and obs["mask"].any():
            # No route to the port exists in the believed weather: take the edge MPC would take
            # (cheapest navigable edge) and plan again at the next node.
            action = MPCPersistencePolicy().act(obs, env)
        return action


class MPCPersistencePolicy:
    """Receding-horizon (MPC) control with a persistence forecast of the weather."""

    name = "mpc_persistence"

    def start(self, env):
        pass

    def act(self, obs, env):
        scores = np.where(obs["mask"], obs["features"][:, EST_TOTAL], np.inf)
        return int(np.argmin(scores))


class MPCForecastPolicy:
    """Receding-horizon (MPC) control that trusts the forecast: at every node, plan the least-cost
    route to the port on the forecast weather and take its first edge (the candidate whose
    forecast_excess_cost is 0). With a perfect forecast this is the oracle. Needs an env with
    forecast_noise set."""

    name = "mpc_forecast"

    def start(self, env):
        pass

    def act(self, obs, env):
        scores = np.where(obs["mask"], obs["features"][:, FORECAST_EXCESS], np.inf)
        return int(np.argmin(scores))


def run_episode(env, policy, atd, direction):
    """Sail one episode; returns a result dict (cost, time, path, how the episode ended).

    `failure` is "" when the port is reached, otherwise
        "no_plan"  the planner found no route at all,
        "blocked"  the next edge of the plan is not navigable now,
        "stuck"    no outgoing edge is navigable at the current node,
        "too_long" the leg or hour limit was reached.
    Failed voyages have no meaningful total, so their time and CO2 are stored as NaN."""
    obs, info = env.reset(atd, direction)
    policy.start(env)
    total_reward, terminated, truncated, failure = 0.0, False, False, ""
    while not (terminated or truncated):
        action = policy.act(obs, env)
        if action is None or not obs["mask"][action]:
            if not obs["mask"].any():
                failure = "stuck"
            else:
                failure = "no_plan" if (action is None and info["legs"] == 0) else "blocked"
            break
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
    if truncated:
        failure = "too_long" if obs["mask"].any() else "stuck"
    reached = bool(terminated)
    return dict(method=policy.name, atd=atd, start=direction[0], arrival=direction[1],
                co2_t=info["co2_t"] if reached else np.nan, time_h=info["elapsed_h"] if reached else np.nan,
                n_legs=info["legs"], reached_port=reached, failure=failure, total_reward=total_reward,
                cost_ref=info["refs"]["cost_ref"],
                path_visir_ids=" ".join(str(n) for n in env.graph.visir_path(info["path"])))
