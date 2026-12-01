"""The controllers that are compared. All but the oracle use only simulate.ShipKnowledge.

    controller.start(voyage)            called once at departure
    controller.choose(voyage) -> edge   the edge to sail next (None: no idea)

Myopic              Each decision in isolation: the edge with the best speed made good towards the
                    port (distance gained per unit of cost), no look beyond the edge.
DeparturePlan       The operators' baseline: the least-cost route planned in port on the departure
                    weather, followed edge by edge; planned again, on the weather of that moment,
                    only when its next edge cannot be sailed.
MPCPersistence      Receding-horizon control (MPC): at every node plan the rest of the voyage as if
                    the present weather persisted, sail the first edge, plan again at the next node.
                    With the cost-to-go table J_now of the present map this is one line:
                        argmin over open edges e = (v -> u) of   cost_now(e) + J_now(u)
TrendMPC            The same with a different guess of the weather ahead: the present map
                    extrapolated by its change over the last hours. No learning involved; it
                    shows what the remembered maps are worth when used in the simplest way.
ForecastMPC         MPC that plans on a statistical forecast learned from the training days: the
                    present weather fades, with the lead time, into the usual weather of that hour
                    (climatology.py). `memory_h` says how long the present is trusted; infinity is
                    MPCPersistence. It is chosen by the cost of the validation voyages.
LearnedValueMPC     The same with a learned correction of the cost-to-go:
                        argmin of   cost_now(e) + J_now(u) + lam * reference_cost * delta(features of e)
                    (features.py, model.py). lam = 0 is MPCPersistence.
Oracle              Knows the future weather: the time-dependent least-cost route. An upper bound on
                    what any controller can achieve, not a competitor.
RolloutBound        Also knows the future weather, but uses it for one thing only: the true cost of
                    sailing an edge and letting MPC with persistence finish the voyage. It takes
                    the edge for which that cost is smallest (one step of policy improvement over
                    MPC, the rollout algorithm). This is what a network trained on rollout targets
                    would do if its predictions were perfect: a bound for that network.
"""
import numpy as np

import planner
from common import RUNS
from features import feature_table, shortlist
from simulate import MAX_HOURS, MAX_LEGS

UNREACHABLE = 5.0     # cost-to-go, in reference costs, given to nodes that cannot reach the port in a map:
                      # finite, so that the estimates stay comparable, but never attractive


def lookahead_estimates(voyage, to_go):
    """cost_now(e) + to_go[head(e)] for every edge e leaving the ship's node (one-step lookahead).

    Returns (edges, can_sail, estimates). Nodes with to_go = inf get UNREACHABLE reference costs."""
    edges, can_sail, cost_now = voyage.options()
    head_to_go = to_go[voyage.graph.head[edges]]
    head_to_go = np.where(np.isfinite(head_to_go), head_to_go, UNREACHABLE * voyage.reference_cost)
    return edges, can_sail, cost_now + head_to_go


def best_open_edge(edges, can_sail, estimates):
    """The open edge with the smallest estimate (None if no edge is open)."""
    if not can_sail.any():
        return None
    return int(edges[np.argmin(np.where(can_sail, estimates, np.inf))])


class Myopic:
    name = "myopic"

    def start(self, voyage):
        pass

    def choose(self, voyage):
        edges, can_sail, cost_now = voyage.options()
        distance = voyage.knowledge.distance_to_go
        gained = distance[voyage.node] - distance[voyage.graph.head[edges]]      # nautical miles towards the port
        speed_made_good = np.where(can_sail, gained / cost_now, -np.inf)
        return int(edges[np.argmax(speed_made_good)]) if can_sail.any() else None


class MPCPersistence:
    name = "mpc_persistence"

    def start(self, voyage):
        pass

    def choose(self, voyage):
        return best_open_edge(*lookahead_estimates(voyage, voyage.knowledge.cost_to_go()))


class DeparturePlan:
    """A plan is a weather map m and its cost-to-go table J_m; its next edge at node v is
    argmin_e m[e] + J_m[head(e)]. On voyages where the departure plan is never blocked this is
    exactly the open-loop plan made in port."""

    name = "replan_when_blocked"

    def start(self, voyage):
        self.replans = 0
        self._adopt_plan(voyage)

    def _adopt_plan(self, voyage):
        self.plan_map = voyage.knowledge.weather_map()
        self.plan_to_go = voyage.knowledge.cost_to_go()

    def _planned_edge(self, voyage):
        edges = voyage.graph.edges_from(voyage.node)
        estimates = self.plan_map[edges] + self.plan_to_go[voyage.graph.head[edges]]
        estimates[~np.isfinite(estimates)] = np.inf
        best = int(np.argmin(estimates))
        return int(edges[best]) if np.isfinite(estimates[best]) else None

    def choose(self, voyage):
        edges, can_sail, _ = voyage.options()
        edge = self._planned_edge(voyage)
        if edge is None or not can_sail[edges == edge].any():
            self._adopt_plan(voyage)           # blocked: plan again on the weather of this moment
            self.replans += 1
            edge = self._planned_edge(voyage)
        if edge is None:
            # No route to the port exists in the present map: take the edge MPC would take and
            # plan again at the next node.
            edge = MPCPersistence().choose(voyage)
        return edge


class TrendMPC:
    """MPC on an extrapolated map:  guess = now + horizon_h * (now - map of lookback_h ago) / lookback_h,
    kept between half and twice the present cost. Edges closed now stay closed; edges that were
    closed `lookback_h` ago have no trend and keep their present cost."""

    def __init__(self, lookback_h, horizon_h):
        self.lookback_h, self.horizon_h = lookback_h, horizon_h
        self.name = f"trend_mpc_{lookback_h:g}h_{horizon_h:g}h"

    def start(self, voyage):
        pass

    def _extrapolated_map(self, knowledge):
        now = knowledge.weather_map()
        earlier_column = knowledge.column_before(self.lookback_h)
        hours = (knowledge.now - earlier_column) * knowledge.dtau_h
        if hours == 0:                         # at departure there is no earlier map
            return now
        earlier = knowledge.weather_map(earlier_column)
        guess = now + self.horizon_h * (now - earlier) / hours
        guess = np.clip(guess, 0.5 * now, 2.0 * now)
        no_trend = ~np.isfinite(earlier)
        guess[no_trend] = now[no_trend]
        return guess

    def choose(self, voyage):
        knowledge = voyage.knowledge
        to_go = knowledge.cost_to_go(recipe=self.name, make_map=lambda: self._extrapolated_map(knowledge))
        return best_open_edge(*lookahead_estimates(voyage, to_go))


_usual_speed = {}             # climatology file -> {season: usual_speed[e, slot]}, read once per process


def usual_speed_of(month, file="climatology.npz"):
    """usual_speed[e, slot] of the season of `month`, from a climatology file in runs/ (climatology.py)."""
    if file not in _usual_speed:
        with np.load(RUNS / file) as archive:
            _usual_speed[file] = dict(zip(archive["seasons"].tolist(), archive["usual_speed"]))
    return _usual_speed[file][{12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                               6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}[month]]


class ForecastMPC:
    """At every node: plan the rest of the voyage on the forecast (planner.forecast_first_edge), sail
    the first edge. Sailing time is the cost, so this controller is for the sailboat."""

    MIN_SPEED = 0.5           # knots: a forecast speed below this counts as "cannot be sailed"

    def __init__(self, memory_h, anomaly=False, climatology="climatology.npz"):
        self.memory_h, self.anomaly, self.climatology = float(memory_h), anomaly, climatology
        self.name = f"forecast_mpc_{memory_h:g}h" + ("_anomaly" if anomaly else "")

    def start(self, voyage):
        moment = voyage.knowledge.departure_time
        self.usual_speed = usual_speed_of(moment.month, self.climatology)
        self.first_slot = moment.hour * 2 + moment.minute // 30      # half-hour slot of the day of column 0

    def choose(self, voyage):
        graph, knowledge = voyage.graph, voyage.knowledge
        time_now = knowledge.weather_map()
        with np.errstate(invalid="ignore"):
            speed_now = np.where(np.isfinite(time_now), graph.length_nm / time_now, 0.0)
        slots = self.usual_speed.shape[1]
        edge = planner.forecast_first_edge(graph.first_out, graph.out_edge, graph.out_head, graph.length_nm,
                                           time_now, speed_now, self.usual_speed, (self.first_slot + knowledge.now) % slots,
                                           knowledge.now, voyage.node, voyage.target, voyage.elapsed_h,
                                           knowledge.dtau_h, self.memory_h, self.anomaly, self.MIN_SPEED)
        return int(edge) if edge >= 0 else MPCPersistence().choose(voyage)


class LearnedValueMPC:
    """MPC with persistence plus the learned advantage (model.py), weighted by lam.

    Chooses among the shortlisted edges (features.shortlist); if there is none, acts as MPCPersistence."""

    def __init__(self, model, lam, name=None):
        self.model, self.lam = model, lam
        self.name = name or f"learned_value_{lam:g}"

    def start(self, voyage):
        pass

    def choose(self, voyage):
        edges, estimates = shortlist(voyage)
        if len(edges) == 0:
            return MPCPersistence().choose(voyage)
        excess = 100.0 * (estimates - estimates[0]) / voyage.reference_cost        # per cent of the reference cost
        advantage = self.model.advantage(feature_table(voyage, edges, estimates))
        return int(edges[np.argmin(excess + self.lam * advantage)])


class Oracle:
    name = "oracle"

    def start(self, voyage):
        graph, weather = voyage.graph, voyage.weather
        cost, edges = planner.time_dependent_route(graph.first_out, graph.out_edge, graph.out_head,
                                                   weather.time_h, weather.cost, voyage.start, voyage.target,
                                                   0.0, weather.dtau_h)
        self.route = [int(e) for e in edges] if np.isfinite(cost) else None
        self.planned_cost = float(cost)

    def choose(self, voyage):
        return None if self.route is None else self.route[voyage.legs]


def all_cost_to_go(graph, weather, target):
    """Persistence cost-to-go of every node for EVERY weather column of the departure ([column, node]).
    It contains future columns: for the rollout bound and for training targets only."""
    return np.stack([planner.cost_to_go(graph.first_in, graph.in_edge, graph.in_tail,
                                        weather.cost[:, column].astype(np.float64), target)
                     for column in range(weather.last_column + 1)])


def mpc_totals(voyage, edges, tables):
    """Q_MPC(e) for the given candidate edges: cost now + what MPC with persistence really pays from
    the head of e to the port (planner.mpc_rollout on the TRUE weather; inf if it does not arrive)."""
    graph, weather = voyage.graph, voyage.weather
    cost_now = voyage.knowledge.cost_of(edges)
    arrival_h = voyage.elapsed_h + voyage.knowledge.time_of(edges)
    afterwards = np.array([planner.mpc_rollout(graph.first_out, graph.out_edge, graph.out_head, weather.time_h,
                                               weather.cost, tables, int(head), float(t), voyage.target,
                                               weather.dtau_min, MAX_LEGS - voyage.legs - 1, MAX_HOURS,
                                               UNREACHABLE * voyage.reference_cost)
                           for head, t in zip(graph.head[edges], arrival_h)])
    return cost_now + afterwards


class RolloutBound:
    name = "rollout_bound"

    def start(self, voyage):
        self.tables = all_cost_to_go(voyage.graph, voyage.weather, voyage.target)

    def choose(self, voyage):
        edges, can_sail, _ = voyage.options()
        if not can_sail.any():
            return None
        open_edges = edges[can_sail]
        totals = mpc_totals(voyage, open_edges, self.tables)
        if not np.isfinite(totals).any():      # MPC arrives from none of them: do what MPC does
            return MPCPersistence().choose(voyage)
        return int(open_edges[np.argmin(totals)])
