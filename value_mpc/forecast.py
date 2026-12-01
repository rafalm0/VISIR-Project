"""A weather forecast whose quality the ship does not know, and what the ship can learn about it.

The forecast (the error model of the first trial, DESIGN.md Section 13, written again here)
    At every decision the ship has a forecast of the weather from now on. A new forecast is issued
    every `refresh_h` hours; between issues the ship keeps the last one and lines it up with the
    weather it sees now. The error is a timing error, set by one number sigma >= 0:

        forecast[e, j] = truth[e, now + (j - now) * clock[e]],      clock[e] = 1 + sigma * eps(e)

    (rounded to a weather column and kept inside the record). eps is a smooth random field over the
    sea with mean 0 and variance 1, drawn anew for every issue: half of its variance is one number
    for the whole sea, half comes from a few long waves. sigma = 0 is the true future weather;
    sigma = 1 means that the typical timing error equals the lead time; for large sigma the
    forecast shows unrelated weather. For the present moment the forecast is always exact.
    The random field depends on the departure, the arrival port and the issue, not on sigma.

What is new here: THE SHIP IS NOT TOLD sigma
    It can only check the forecast against what happened: at every decision it compares the weather
    it sees now with what the forecast it held at an earlier decision said about this moment
    (Forecast.skill). That number, and nothing else about the forecast's quality, is given to the
    controllers (trust.py).

Planning on a forecast
    forecast_route is VISIR's time-dependent Dijkstra (as planner.time_dependent_route, which
    computes the oracle) with the weather looked up at the shifted time. The forecast is never
    stored as arrays.
"""
import zlib
from heapq import heappop, heappush

import numpy as np
from numba import njit

import planner
from common import CONFIG

EARTH_RADIUS_NM = 3440.065
REFRESH_H = float(CONFIG["forecast"]["refresh_h"])


@njit(cache=True)
def forecast_route(first_out, out_edge, out_head, time_h, cost, clock, now_column, source, target,
                   start_time_h, dtau_h, at_least):
    """Least-cost route source -> target on the forecast weather: (its cost, its edges);
    (inf, no edges) if the forecast shows no route.

    The forecast for edge e at column j is the truth at column  now_column + (j - now_column) * clock[e]
    (rounded, kept between column 0 and the last one). As in VISIR, the column used for the edges
    leaving a node is the one in which the ship reaches that node along the best route found to it.

    at_least[v] is a lower bound of the cost from v to the target under ANY weather of the record
    (Forecast.lower_bound). It only directs the search towards the port (A*): nodes are settled in
    the order of label + at_least, which gives the same labels as VISIR's order (tests/test_forecast.py)
    and visits far fewer nodes. Zeros give the plain search."""
    n_nodes, last = len(first_out) - 1, time_h.shape[1] - 1
    label = np.full(n_nodes, np.inf)           # least cost found so far from the source
    reached_at = np.full(n_nodes, np.inf)      # elapsed voyage time on that route
    via_edge = np.full(n_nodes, -1)            # last edge of that route ...
    via_node = np.full(n_nodes, -1)            # ... and the node it comes from
    settled = np.zeros(n_nodes, np.bool_)
    label[source], reached_at[source] = 0.0, start_time_h
    fringe = [(at_least[source], source)]
    while len(fringe) > 0:
        _, v = heappop(fringe)
        if settled[v]:
            continue
        settled[v] = True
        if v == target:                        # later pops cannot lower the target's label
            break
        d = label[v]
        column = min(last, int(reached_at[v] // dtau_h))
        lead = max(column - now_column, 0)
        for k in range(first_out[v], first_out[v + 1]):
            e = out_edge[k]
            shown = max(0, min(last, now_column + int(np.rint(clock[e] * lead))))
            c, t = cost[e, shown], time_h[e, shown]
            if np.isnan(c) or np.isnan(t):     # edge not navigable at that time
                continue
            u = out_head[k]
            if d + c < label[u] and at_least[u] < np.inf:
                label[u] = d + c
                reached_at[u] = reached_at[v] + t
                via_edge[u], via_node[u] = e, v
                heappush(fringe, (d + c + at_least[u], u))
    if not settled[target]:
        return np.inf, np.empty(0, np.int64)
    n_edges, v = 0, target
    while v != source:
        n_edges += 1
        v = via_node[v]
    edges = np.empty(n_edges, np.int64)
    v = target
    for i in range(n_edges - 1, -1, -1):
        edges[i] = via_edge[v]
        v = via_node[v]
    return label[target], edges


@njit(cache=True)
def forecast_costs(first_out, out_edge, out_head, time_h, cost, clock, now_column, nodes, start_times_h,
                   target, dtau_h, at_least):
    """Cost of the best route to `target` on the forecast from each (node, start time) pair."""
    out = np.empty(len(nodes))
    for i in range(len(nodes)):
        out[i] = forecast_route(first_out, out_edge, out_head, time_h, cost, clock, now_column, nodes[i],
                                target, start_times_h[i], dtau_h, at_least)[0]
    return out


@njit(cache=True)
def speed_errors(time_h, length_nm, clock, held_column, now_column):
    """How wrong two predictions of the present weather were, made at column `held_column`:
    (mean error of the forecast, mean error of "the weather stays as it is") in knots of boat speed
    over all edges. An edge that cannot be sailed counts as speed 0."""
    last = time_h.shape[1] - 1
    lead = now_column - held_column
    forecast_error, persistence_error = 0.0, 0.0
    for e in range(time_h.shape[0]):
        shown = max(0, min(last, held_column + int(np.rint(clock[e] * lead))))
        t_now, t_then, t_shown = time_h[e, now_column], time_h[e, held_column], time_h[e, shown]
        v_now = 0.0 if np.isnan(t_now) else length_nm[e] / t_now
        v_then = 0.0 if np.isnan(t_then) else length_nm[e] / t_then
        v_shown = 0.0 if np.isnan(t_shown) else length_nm[e] / t_shown
        forecast_error += abs(v_shown - v_now)
        persistence_error += abs(v_then - v_now)
    return forecast_error / time_h.shape[0], persistence_error / time_h.shape[0]


def lower_bound(graph, weather, target):
    """Per node, the cost to `target` if every edge had the lowest cost it has anywhere in the record:
    a lower bound of the cost under any forecast, because a forecast only shows weather of the record
    at another time. Used to direct the route search and for nothing else."""
    if not hasattr(weather, "_lower_bound"):
        weather._lower_bound = {}
    if target not in weather._lower_bound:
        lowest = np.fmin.reduce(weather.cost, axis=1).astype(np.float64)       # NaN only if never navigable
        weather._lower_bound[target] = planner.cost_to_go(graph.first_in, graph.in_edge, graph.in_tail,
                                                          lowest, target)
    return weather._lower_bound[target]


class Forecast:
    """The forecasts of one voyage (one departure, one arrival port, one error level sigma)."""

    def __init__(self, graph, weather, target, noise):
        self.graph, self.weather, self.target, self.noise = graph, weather, target, float(noise)
        self.refresh_columns = max(1, int(round(REFRESH_H / weather.dtau_h)))
        self.name = f"{weather.departure}/{target}"      # seeds the random fields
        # node positions on a plane [nautical miles] and the size of the sea, for the smooth random field
        lat, lon = np.radians(graph.lat), np.radians(graph.lon)
        self.x = EARTH_RADIUS_NM * lon * np.cos(lat.mean())
        self.y = EARTH_RADIUS_NM * lat
        if not hasattr(graph, "span_nm"):                # largest great-circle distance between two nodes
            unit = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
            graph.span_nm = float(EARTH_RADIUS_NM * np.arccos(np.clip((unit @ unit.T).min(), -1.0, 1.0)))
        self.at_least = lower_bound(graph, weather, target)
        self._clock = {}                                 # issue column -> clock per edge
        self._skill = {}                                 # (held column, now column) -> skill

    def issue_column(self, column):
        """Column at which the forecast in force at `column` was issued."""
        return (column // self.refresh_columns) * self.refresh_columns

    def timing_error_field(self, issue_column):
        """eps per node: mean 0, variance 1, smooth in space; the same for every sigma."""
        rng = np.random.default_rng(zlib.crc32(f"{self.name}/{issue_column}".encode()))
        whole_sea = rng.standard_normal()
        n_waves = 6
        wavelength = rng.uniform(0.5, 2.0, n_waves) * self.graph.span_nm
        direction = rng.uniform(0, 2 * np.pi, n_waves)
        phase = rng.uniform(0, 2 * np.pi, n_waves)
        k = 2 * np.pi / wavelength
        waves = np.cos(np.outer(self.x, k * np.cos(direction)) + np.outer(self.y, k * np.sin(direction)) + phase)
        regional = np.sqrt(2.0 / n_waves) * waves.sum(axis=1)
        return np.sqrt(0.5) * whole_sea + np.sqrt(0.5) * regional

    def clock(self, column):
        """Per edge, how fast the clock of the forecast in force at `column` runs: 1 = on time,
        1.2 = it shows the weather 20 % too early, 0 = no change, negative = past weather."""
        issue = self.issue_column(column)
        if issue not in self._clock:
            self._clock[issue] = 1.0 + self.noise * self.timing_error_field(issue)[self.graph.tail]
        return self._clock[issue]

    def route(self, node, elapsed_h, now_column):
        """(cost, edges) of the least-cost route from (node, elapsed time) to the port if the weather
        developed as the forecast seen at `now_column` says; (inf, []) if it shows none."""
        g, w = self.graph, self.weather
        cost, edges = forecast_route(g.first_out, g.out_edge, g.out_head, w.time_h, w.cost, self.clock(now_column),
                                     now_column, node, self.target, float(elapsed_h), w.dtau_h, self.at_least)
        return float(cost), [int(e) for e in edges]

    def costs_to_go(self, nodes, elapsed_h, now_column):
        """Forecast cost of the best route to the port from each (node, elapsed time) pair."""
        g, w = self.graph, self.weather
        return forecast_costs(g.first_out, g.out_edge, g.out_head, w.time_h, w.cost, self.clock(now_column),
                              now_column, np.asarray(nodes, np.int64), np.asarray(elapsed_h, np.float64),
                              self.target, w.dtau_h, self.at_least)

    def hindsight_costs(self, nodes, elapsed_h):
        """What the rest of the voyage costs from each (node, elapsed time) pair on the best route
        under the TRUE weather. For training targets only: a controller must not call this."""
        g, w = self.graph, self.weather
        return forecast_costs(g.first_out, g.out_edge, g.out_head, w.time_h, w.cost, np.ones(g.n_edges), 0,
                              np.asarray(nodes, np.int64), np.asarray(elapsed_h, np.float64),
                              self.target, w.dtau_h, self.at_least)

    def skill(self, held_column, now_column):
        """How much better than persistence the forecast held at `held_column` predicted the weather
        of `now_column`:  1 - (its error) / (error of "the weather stays as it is"), kept in [-1, 1].
        1 = it was exact, 0 = no better than persistence, negative = worse.
        It needs the weather maps of the two moments, which the ship has seen, and what the forecast
        held at the earlier moment said about the later one."""
        if not held_column < now_column:
            raise ValueError("a forecast can only be checked against a later moment")
        key = (held_column, now_column)
        if key not in self._skill:
            forecast_error, persistence_error = speed_errors(self.weather.time_h, self.graph.length_nm,
                                                             self.clock(held_column), held_column, now_column)
            self._skill[key] = float(np.clip(1.0 - forecast_error / max(persistence_error, 1e-6), -1.0, 1.0))
        return self._skill[key]
