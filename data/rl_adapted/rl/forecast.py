"""A weather forecast with a controllable error, and the route it recommends (DESIGN.md, Section 13).

What the ship gets
    At every decision the ship has a forecast of the weather from now on: for every edge e and
    every later weather column j, a predicted cost and sailing time. A new forecast is issued every
    `refresh_h` hours; between issues the ship keeps the last one and lines it up with the weather
    it sees now.

The error model: a timing error, set by one number `noise` (sigma >= 0)
    forecast[e, j] = truth[e, now + (j - now) * (1 + sigma * eps(e))]            (rounded, kept inside the record)
    `now` is the current column, and eps is a smooth random field over the sea with mean 0 and
    variance 1, drawn anew for every issue: half of its variance is one number for the whole sea
    (this forecast runs too fast or too slow everywhere), half comes from a few long waves (in
    some regions more than in others).
    sigma = 0     the forecast is the true future weather;
    sigma = 0.25  a 10-hour forecast is typically 2.5 hours early or late;
    sigma = 1     the typical timing error equals the lead time itself;
    sigma = 8     a 1-hour forecast is typically 8 hours off: where 1 + sigma * eps is negative the
                  forecast even shows past weather as the future.
    The forecast is always weather that really occurs on that edge, only at the wrong time, so it
    also moves the moments at which sailboat edges open and close. For the present moment it is
    exact (the ship sees the current weather everywhere). The random field depends on the
    departure, the arrival port and the issue only, not on sigma, so different sigmas scale the
    same error pattern.

What is computed from a forecast: the edge it recommends
    next_edge(node, elapsed time) plans the least-cost route from the ship's position and time to
    the port on the FORECAST weather and returns its first edge. The planner (first_edge_of_route)
    is VISIR's time-dependent Dijkstra with the same rules as oracle.tdep_dijkstra, which computes
    the oracle; with sigma = 0 it returns the oracle's own edge (checked by test_forecast.py).
    It is a separate, compiled copy (Numba) because it runs at every decision of every voyage:
    about 1 ms instead of 70 ms. The forecast weather is never stored as arrays; the planner looks
    each value up in the true weights at the shifted time.
"""
import zlib
from heapq import heappop, heappush

import numpy as np
from numba import njit

from features import EARTH_RADIUS_NM


@njit(cache=True)
def first_edge_of_route(first_out, out_edge, out_head, time_h, cost, speed, now_column, source, target,
                        start_time_h, dtau_h):
    """First edge of the least-cost route source -> target under forecast weather; -1 if there is none.

    Graph: the outgoing edges of node v are out_edge[first_out[v]:first_out[v + 1]], with head nodes out_head[...].
    Weather: the forecast for edge e at column j is the truth at column
             now_column + (j - now_column) * speed[e]   (rounded, kept between column 0 and the last one).
    Rule (VISIR): the column used for the edges leaving a node is the one in which the ship reaches
    that node along the best route found to it, min(last, int(elapsed time // dtau)).
    `cost` is the array being minimised (time_h itself for the sailboat, the CO2 array for the ferry)."""
    n_nodes, last = len(first_out) - 1, time_h.shape[1] - 1
    label = np.full(n_nodes, np.inf)           # least cost found so far from the source
    reached_at = np.full(n_nodes, np.inf)      # elapsed voyage time on that route
    first_edge = np.full(n_nodes, -1)          # first edge of that route
    settled = np.zeros(n_nodes, np.bool_)
    label[source], reached_at[source] = 0.0, start_time_h
    fringe = [(0.0, source)]
    while len(fringe) > 0:
        d, v = heappop(fringe)
        if settled[v]:
            continue
        settled[v] = True
        if v == target:                        # later pops cannot lower the target's label
            return first_edge[v]
        column = min(last, int(reached_at[v] // dtau_h))
        lead = max(column - now_column, 0)
        for k in range(first_out[v], first_out[v + 1]):
            e = out_edge[k]
            shown = max(0, min(last, now_column + int(np.rint(speed[e] * lead))))  # the column the forecast shows
            c, t = cost[e, shown], time_h[e, shown]
            if np.isnan(c) or np.isnan(t):     # edge not navigable at that time
                continue
            u = out_head[k]
            if d + c < label[u]:
                label[u] = d + c
                reached_at[u] = reached_at[v] + t
                first_edge[u] = e if v == source else first_edge[v]
                heappush(fringe, (d + c, u))
    return -1


class Forecast:
    """The forecasts of one voyage (one departure, one arrival port)."""

    def __init__(self, graph, weights, target, cost_key, noise, refresh_h, span_nm, name):
        self.graph, self.target, self.noise = graph, target, noise
        self.time_h, self.cost = weights["time_h"], weights[cost_key]
        self.dtau_h = weights["Dtau_h"]
        self.last_column = self.time_h.shape[1] - 1
        self.refresh_columns = max(1, int(round(refresh_h / self.dtau_h)))
        self.name = name                       # e.g. "20220109_0300/1841": seeds the random fields
        # the graph as flat arrays for the compiled planner
        self.first_out = np.concatenate([[0], np.cumsum([len(edges) for edges in graph.out_edges])])
        self.out_edge = np.concatenate(graph.out_edges)
        self.out_head = graph.head[self.out_edge]
        # node positions on a plane [nautical miles], for the smooth random field
        mean_latitude = np.radians(graph.lat.mean())
        self.x = EARTH_RADIUS_NM * np.radians(graph.lon) * np.cos(mean_latitude)
        self.y = EARTH_RADIUS_NM * np.radians(graph.lat)
        self.span_nm = span_nm
        self._speed = {}                       # issue column -> per edge, how fast the forecast's clock runs

    def issue_column(self, column):
        """Column at which the forecast in force at `column` was issued."""
        return (column // self.refresh_columns) * self.refresh_columns

    def timing_error_field(self, issue_column):
        """eps per node: mean 0, variance 1, smooth in space; the same for every noise level."""
        rng = np.random.default_rng(zlib.crc32(f"{self.name}/{issue_column}".encode()))
        whole_sea = rng.standard_normal()
        n_waves = 6
        wavelength = rng.uniform(0.5, 2.0, n_waves) * self.span_nm
        direction = rng.uniform(0, 2 * np.pi, n_waves)
        phase = rng.uniform(0, 2 * np.pi, n_waves)
        k = 2 * np.pi / wavelength
        waves = np.cos(np.outer(self.x, k * np.cos(direction)) + np.outer(self.y, k * np.sin(direction)) + phase)
        regional = np.sqrt(2.0 / n_waves) * waves.sum(axis=1)
        return np.sqrt(0.5) * whole_sea + np.sqrt(0.5) * regional

    def clock_speed(self, issue_column):
        """Per edge: 1 = the forecast is on time, 1.2 = it shows the weather 20 % too early, 0 = it shows no
        change, negative = it shows past weather."""
        if issue_column not in self._speed:
            eps = self.timing_error_field(issue_column)[self.graph.tail]
            self._speed[issue_column] = 1.0 + self.noise * eps
        return self._speed[issue_column]

    def next_edge(self, node, elapsed_h, column):
        """First edge of the least-cost route from (node, elapsed time) if the weather developed as
        forecast; None when the forecast shows no route to the port."""
        speed = self.clock_speed(self.issue_column(column))
        edge = first_edge_of_route(self.first_out, self.out_edge, self.out_head, self.time_h, self.cost,
                                   speed, column, node, self.target, float(elapsed_h), self.dtau_h)
        return None if edge < 0 else int(edge)
