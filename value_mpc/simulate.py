"""Sailing one voyage edge by edge, and what the ship is allowed to know while it does.

The control problem
    state        where the ship is (a graph node), the elapsed time, and the weather maps seen so far
    action       one of the edges leaving the node that can be sailed in the present weather
    dynamics     the ship moves to the head of the edge; the time advances by time_h[edge, column],
                 with the TRUE weather of the column in which the edge is entered,
                 column = min(last column, int(60 * elapsed hours // Dtau minutes))   (VISIR's rule)
    disturbance  the weather: every half hour a new map of edge costs, unknown in advance
    objective    the sum of the edge costs until the port is reached (sailing time for the sailboat)
    constraints  edges whose cost is NaN cannot be sailed; there is no "wait" action

Information (the same for every controller except the oracle)
    The ship sees the current weather map everywhere and remembers the earlier maps of this
    voyage. It never sees a later map. `ShipKnowledge` enforces this: every request for a map or
    for a cost-to-go table names a weather column, and a column later than the present raises
    FutureWeatherError.

    departure = Departure(graph, "20220610_0300")          # reads the weights of that day
    voyage = departure.voyage(("GRMON", "TRMRM"))
    result = sail(MPCPersistence(), voyage)                # controllers.py
"""
from datetime import datetime

import numpy as np

import planner
from common import CONFIG, COST_KEY
from data import Weather

MAX_LEGS = CONFIG["episode"]["max_legs"]
MAX_HOURS = CONFIG["episode"]["max_hours"]


class FutureWeatherError(Exception):
    """A controller asked for weather it cannot know yet."""


class ShipKnowledge:
    """The weather maps up to the present, and cost-to-go tables computed from them.

    Tables are kept for the whole departure: a table depends only on the weather column (and on
    the recipe that turns maps into a table), not on the voyage or the controller."""

    def __init__(self, graph, weather, target):
        self.graph, self.target = graph, target
        self._weather = weather
        self.dtau_h = weather.dtau_h
        self.now = 0                                       # the present weather column
        self.departure_time = datetime.strptime(weather.departure, "%Y%m%d_%H%M")      # UTC
        self._tables = {}                                  # (recipe, column) -> cost-to-go of every node
        # shortest sailing distance to the port along the graph [nautical miles]; no weather involved
        self.distance_to_go = planner.cost_to_go(graph.first_in, graph.in_edge, graph.in_tail,
                                                 graph.length_nm, target)

    def observe(self, column):
        """Time has advanced to weather column `column`."""
        self.now = column

    def _known(self, column):
        column = self.now if column is None else column
        if column > self.now:
            raise FutureWeatherError(f"weather column {column} asked for at column {self.now}")
        return column

    def column_before(self, hours):
        """The weather column `hours` ago (the departure column if the voyage is younger than that)."""
        return max(0, self.now - int(round(hours / self.dtau_h)))

    def weather_map(self, column=None):
        """Cost of every edge in the map of `column` (default: now); NaN = cannot be sailed."""
        return self._weather.cost[:, self._known(column)].astype(np.float64)

    def cost_of(self, edges, column=None):
        """Cost of a few edges in the map of `column` (default: now)."""
        return self._weather.cost[edges, self._known(column)].astype(np.float64)

    def time_of(self, edges, column=None):
        """Sailing time [h] of a few edges in the map of `column` (default: now)."""
        return self._weather.time_h[edges, self._known(column)].astype(np.float64)

    def cost_to_go(self, column=None, recipe="persistence", make_map=None):
        """Least cost from every node to the port if the weather stayed as in one map.

        Default: the map of `column` itself (persistence). Another `recipe` names a different guess
        of the weather ahead, built by `make_map()` from maps the ship knows (controllers.TrendMPC)."""
        column = self._known(column)
        key = (recipe, column)
        if key not in self._tables:
            edge_cost = self.weather_map(column) if make_map is None else make_map()
            self._tables[key] = planner.cost_to_go(self.graph.first_in, self.graph.in_edge, self.graph.in_tail,
                                                   edge_cost, self.target)
        return self._tables[key]

    def reference_cost(self, start):
        """A typical cost of the voyage, known at departure: the cost-to-go from the start port in the
        departure map. Costs are divided by it wherever they are compared across voyages.

        If the port cannot be reached in the departure map (the wind closes some headings), it is
        the distance to the port times the mean cost per nautical mile of the edges open at departure."""
        reference = float(self.cost_to_go(0)[start])
        if not np.isfinite(reference):
            departure_map = self.weather_map(0)
            is_open = np.isfinite(departure_map)
            reference = float(self.distance_to_go[start]
                              * np.mean(departure_map[is_open] / self.graph.length_nm[is_open]))
        return reference


class Voyage:
    """State of one voyage. Controllers read `node`, `elapsed_h`, `legs`, `options()` and `knowledge`."""

    def __init__(self, graph, weather, knowledge, direction):
        self.graph, self.knowledge = graph, knowledge
        self.weather = weather                             # the TRUE weather: only the oracle may read it
        self.direction = tuple(direction)
        self.start, self.target = graph.port(direction[0]), graph.port(direction[1])
        self.node, self.elapsed_h, self.cost, self.legs = self.start, 0.0, 0.0, 0
        self.edges_sailed = []
        self.columns = [0]                                 # weather column at every node visited so far
        self.forecast = None                               # forecast.Forecast, if the ship has one
        knowledge.observe(0)
        self.reference_cost = knowledge.reference_cost(self.start)
        self._options = None

    @property
    def column(self):
        """Weather column in which an edge entered now is sailed (VISIR's rule)."""
        return min(int((60.0 * self.elapsed_h) // self.weather.dtau_min), self.weather.last_column)

    @property
    def arrived(self):
        return self.node == self.target

    def options(self):
        """(edges leaving the node, which of them can be sailed now, their cost now)."""
        if self._options is None:
            edges = self.graph.edges_from(self.node)
            cost_now = self.knowledge.cost_of(edges)
            can_sail = np.isfinite(cost_now) & np.isfinite(self.knowledge.time_of(edges))
            self._options = (edges, can_sail, cost_now)
        return self._options

    def sail(self, edge):
        """Sail `edge` (it must leave the current node and be open now)."""
        column = self.column
        time_on_edge = float(self.weather.time_h[edge, column])
        cost_on_edge = float(self.weather.cost[edge, column])
        if self.graph.tail[edge] != self.node or not (np.isfinite(time_on_edge) and np.isfinite(cost_on_edge)):
            raise ValueError(f"edge {edge} cannot be sailed from node {self.node} now")
        self.elapsed_h += time_on_edge
        self.cost += cost_on_edge
        self.legs += 1
        self.node = int(self.graph.head[edge])
        self.edges_sailed.append(int(edge))
        self.knowledge.observe(self.column)
        self.columns.append(self.column)
        self._options = None


class Departure:
    """The weather of one departure day and the voyages that can be sailed in it."""

    def __init__(self, graph, atd):
        self.graph, self.atd = graph, atd
        self.weather = Weather(atd)
        self._knowledge = {}                               # arrival port -> ShipKnowledge (tables are reused)
        self._forecasts = {}                               # (arrival port, sigma) -> Forecast

    def voyage(self, direction, noise=None):
        """A new voyage; with `noise` (sigma) the ship also carries a forecast with that error level."""
        target = self.graph.port(direction[1])
        if target not in self._knowledge:
            self._knowledge[target] = ShipKnowledge(self.graph, self.weather, target)
        voyage = Voyage(self.graph, self.weather, self._knowledge[target], direction)
        if noise is not None:
            from forecast import Forecast
            key = (target, float(noise))
            if key not in self._forecasts:
                self._forecasts[key] = Forecast(self.graph, self.weather, target, noise)
            voyage.forecast = self._forecasts[key]
        return voyage


def sail(controller, voyage, on_decision=None):
    """Let `controller` sail `voyage` to the end; returns one result row (a dict).

    A controller has  start(voyage)  and  choose(voyage) -> edge to sail next, or None.
    `on_decision(voyage)`, if given, is called before every decision (used to record states).
    `failure` is "" when the port is reached, otherwise
        "no_plan"   the controller had no route at departure,
        "blocked"   the edge it chose cannot be sailed now,
        "stuck"     no edge can be sailed from the current node (becalmed; there is no "wait"),
        "too_long"  the limit of legs or hours was reached.
    A failed voyage has no meaningful total: its cost and time are NaN."""
    controller.start(voyage)
    failure = ""
    while not voyage.arrived:
        edges, can_sail, _ = voyage.options()
        if not can_sail.any():
            failure = "stuck"
            break
        if voyage.legs >= MAX_LEGS or voyage.elapsed_h >= MAX_HOURS:
            failure = "too_long"
            break
        if on_decision is not None:
            on_decision(voyage)
        edge = controller.choose(voyage)
        if edge is None or not can_sail[edges == edge].any():
            failure = "no_plan" if (edge is None and voyage.legs == 0) else "blocked"
            break
        voyage.sail(edge)
    reached = voyage.arrived
    nodes = [voyage.start] + [int(voyage.graph.head[e]) for e in voyage.edges_sailed]
    return {"method": controller.name, "atd": voyage.weather.departure,
            "start": voyage.direction[0], "arrival": voyage.direction[1],
            COST_KEY: voyage.cost if reached else np.nan, "time_h": voyage.elapsed_h if reached else np.nan,
            "n_legs": voyage.legs, "reached_port": reached, "failure": failure,
            "cost_ref": voyage.reference_cost,
            "path_visir_ids": " ".join(str(int(voyage.graph.node_id[v])) for v in nodes)}
