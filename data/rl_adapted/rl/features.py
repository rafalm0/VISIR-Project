"""Snapshot features for the routing agent and the MPC baseline (DESIGN.md, Sections 2-3).

The agent knows the weather *now* (one column j of the weight arrays) but not the future.
"Cost" is the quantity being minimised: CO2 for the ferry, sailing time for the sailboat
(common.COST).

How far it sees is the `visibility` parameter (0..1). The ship sees the current weather on every
edge that starts within  visibility x (largest distance across the graph)  of its position:
    visibility = 1   the current weather everywhere,
    visibility = 0   only the edges leaving its current node.
Outside that range it keeps the last weather it knew there: the departure-time weather (what a
plan made in port is based on), replaced by newer values wherever the ship has since been in
range. This "believed" weather map is what all features below are computed from.

From the believed map we compute, for every node u, the cost-to-go to the arrival port as if
that weather persisted:

    ctg_cost[u] = least cost from u to the port using cost[:, j]     (persistence assumption)
    ctg_time[u] = least time from u to the port using time_h[:, j]

Each is ONE backward Dijkstra: run Dijkstra from the port on the reversed graph (every edge
u->w becomes w->u), then the distance to u in the reversed graph is the cost from u to the
port in the original graph. We use scipy.sparse.csgraph.dijkstra (compiled, ~6-15 ms).
With full visibility the table depends only on the weather column and is cached per column;
with limited visibility it depends on where the ship has been and is recomputed at every node.

The features of a candidate edge e = (v -> u) then combine "cost of e now" with "cost from
u onwards", which is exactly what a receding-horizon (MPC) planner looks at.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# Names of the per-candidate feature columns, in order (used by the model and for plots).
FEATURE_NAMES = [
    "cost_now",         # cost of the candidate edge under the current weather      / cost_ref
    "time_now",         # sailing time of the edge under the current weather        / time_ref
    "ctg_cost",         # snapshot cost from the edge's head node to the port        / cost_ref
    "ctg_time",         # snapshot time from the head node to the port               / time_ref
    "est_total_cost",   # cost_now + ctg_cost : MPC's estimate if this edge is taken / cost_ref
    "est_excess_cost",  # est_total_cost minus the best est_total_cost among candidates (0 = MPC choice)
    "dist_to_go",       # geometric distance from the head node to the port          / dist_ref
    "edge_length",      # length of the candidate edge                               / dist_ref
    "head_reachable",   # 1 if the port is reachable from the head node under the current snapshot
    # global (same value for every candidate of a step):
    "elapsed_time",     # hours since departure                                       / time_ref
    "column",           # weather column j / last column (how far the snapshot is in time)
    "legs",             # edges sailed so far / max_legs
    "cost_so_far",      # cost accumulated so far                                     / cost_ref
    # what the ship's plan would do here (per candidate):
    "plan_excess_cost", # like est_excess_cost but with the weather of the PLAN: the departure weather,
                        # or the weather known when the plan was last made again because it was blocked
    # what the forecast says (per candidate; 0 when the ship has no forecast):
    "forecast_excess_cost",  # 0 for the edge the forecast recommends, est_excess_cost + FORECAST_MARGIN for the others
]
N_FEATURES = len(FEATURE_NAMES)
UNREACHABLE_CAP = 5.0          # cost-to-go used for heads that cannot reach the port in the snapshot
FORECAST_MARGIN = 0.02         # see _forecast_excess_cost (in units of the reference cost)


EARTH_RADIUS_NM = 3440.065


def node_unit_vectors(graph):
    """Unit vectors of the node positions (rows), for great-circle distances."""
    lat, lon = np.radians(graph.lat), np.radians(graph.lon)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def distances_nm(unit_vectors, node):
    """Great-circle distance [nautical miles] from `node` to every node."""
    return EARTH_RADIUS_NM * np.arccos(np.clip(unit_vectors @ unit_vectors[node], -1.0, 1.0))


def graph_span_nm(unit_vectors):
    """Largest great-circle distance between two nodes of the graph."""
    return float(EARTH_RADIUS_NM * np.arccos(np.clip((unit_vectors @ unit_vectors.T).min(), -1.0, 1.0)))


def backward_dijkstra(graph, edge_cost, target):
    """Cost from every node to `target` with fixed edge costs (NaN / inf = edge unusable).

    Returns an array of length n_nodes (inf where the target cannot be reached)."""
    usable = np.isfinite(edge_cost)
    # Reversed graph: an original edge tail -> head becomes head -> tail.
    reversed_graph = csr_matrix((edge_cost[usable], (graph.head[usable], graph.tail[usable])),
                                shape=(graph.n_nodes, graph.n_nodes))
    return dijkstra(reversed_graph, directed=True, indices=target)


class SnapshotFeatures:
    """What the ship believes about the weather during one voyage, and the features derived from it."""

    def __init__(self, graph, weights, target, max_legs, cost_key, visibility=1.0, unit_vectors=None, span_nm=None,
                 forecast=None):
        self.graph = graph
        self.forecast = forecast               # forecast.Forecast, or None when the ship has no forecast
        self.time_h = weights["time_h"]
        self.cost = weights[cost_key]          # co2_t or time_h
        self.cost_is_time = cost_key == "time_h"
        self.target = target
        self.max_legs = max_legs
        self.last_column = self.time_h.shape[1] - 1
        self.limited = visibility < 1.0        # False: the current weather is seen everywhere
        if self.limited:
            self.unit_vectors = node_unit_vectors(graph) if unit_vectors is None else unit_vectors
            self.range_nm = visibility * (graph_span_nm(self.unit_vectors) if span_nm is None else span_nm)
        self._cache = {}                       # full visibility: weather column j -> (ctg_cost, ctg_time)
        self._departure = None                 # cost-to-go tables of the departure weather
        self.column = 0
        # Geometry does not depend on the weather: compute once.
        self.dist_to_go = backward_dijkstra(graph, graph.length_nm.astype(float), target)

    # ------------------------------------------------------------------ the believed weather map
    def start_voyage(self):
        """At departure the ship knows the departure-time weather everywhere."""
        self.column = 0
        if self.limited:
            self.known_cost = self.cost[:, 0].astype(float)
            self.known_time = self.known_cost if self.cost_is_time else self.time_h[:, 0].astype(float)
            self._tables = None
        self._plan = None                      # (edge costs, cost-to-go) of the ship's plan; made at the first decision

    def observe(self, node, column):
        """The ship is at `node` at weather column `column`: update what it knows."""
        self.column = column
        if not self.limited:
            return
        in_range = distances_nm(self.unit_vectors, node) <= self.range_nm
        in_range[node] = True              # rounding can give a tiny positive distance from a node to itself
        seen = in_range[self.graph.tail]                                       # edges that start in range
        self.known_cost[seen] = self.cost[seen, column]
        if not self.cost_is_time:
            self.known_time[seen] = self.time_h[seen, column]
        self._tables = None

    def believed_cost(self):
        """The cost the ship currently believes for every edge (a copy)."""
        return self.known_cost.copy() if self.limited else self.cost[:, self.column].astype(float)

    def _tables_for(self, cost, time):
        ctg_time = backward_dijkstra(self.graph, time, self.target)
        ctg_cost = ctg_time if self.cost_is_time else backward_dijkstra(self.graph, cost, self.target)
        return ctg_cost, ctg_time

    def cost_to_go(self):
        """(ctg_cost, ctg_time) arrays over all nodes under the currently believed weather."""
        if self.limited:
            if self._tables is None:
                self._tables = self._tables_for(self.known_cost, self.known_time)
            return self._tables
        if self.column not in self._cache:
            self._cache[self.column] = self._tables_for(self.cost[:, self.column].astype(float),
                                                        self.time_h[:, self.column].astype(float))
        return self._cache[self.column]

    def cost_to_go_at_departure(self):
        if self._departure is None:
            self._departure = self._tables_for(self.cost[:, 0].astype(float), self.time_h[:, 0].astype(float))
        return self._departure

    def references(self, start):
        """Normalisation scales known AT DEPARTURE (no future information): snapshot cost / time /
        distance from the start port using the departure weather.

        If the port cannot be reached in the departure snapshot (possible for the sailboat: an
        edge is closed when the boat cannot sail that heading in the current wind), the scale is
        instead: distance to the port x the mean cost per nautical mile of the edges open now."""
        ctg_cost, ctg_time = self.cost_to_go_at_departure()
        dist_ref = float(self.dist_to_go[start])
        refs = dict(cost_ref=float(ctg_cost[start]), time_ref=float(ctg_time[start]), dist_ref=dist_ref)
        for key, array in (("cost_ref", self.cost), ("time_ref", self.time_h)):
            if not np.isfinite(refs[key]):
                now = array[:, 0].astype(float)
                is_open = np.isfinite(now)
                refs[key] = dist_ref * float(np.mean(now[is_open] / self.graph.length_nm[is_open]))
        return refs

    # ------------------------------------------------------------------ features of one decision
    def candidate_table(self, node, elapsed_h, column, legs, cost_so_far, refs):
        """Feature matrix (n_candidates x N_FEATURES), candidate edge ids and validity mask.

        The ship first observes the weather within its range (`observe`). Candidates are all
        outgoing edges of `node` in graph order; their own cost is always the true current one,
        because they start at the ship's position. The mask is physical: an edge is valid when it
        can be sailed now (finite time and cost in the current column). Whether the port is
        reachable from the edge's head under the believed weather is only a feature
        (head_reachable); unreachable cost-to-go values are capped at UNREACHABLE_CAP x the
        reference, so they are finite but never attractive."""
        self.observe(node, column)
        edges = self.graph.out_edges[node]
        heads = self.graph.head[edges]
        ctg_cost, ctg_time = self.cost_to_go()
        c_ref, t_ref, d_ref = refs["cost_ref"], refs["time_ref"], refs["dist_ref"]

        cost_now = self.cost[edges, column].astype(float)
        time_now = self.time_h[edges, column].astype(float)
        valid = np.isfinite(cost_now) & np.isfinite(time_now)
        reachable = np.isfinite(ctg_cost[heads]) & np.isfinite(ctg_time[heads])
        head_ctg_cost = np.where(reachable, ctg_cost[heads], UNREACHABLE_CAP * c_ref)
        head_ctg_time = np.where(reachable, ctg_time[heads], UNREACHABLE_CAP * t_ref)
        est_total = cost_now + head_ctg_cost
        best = np.min(est_total[valid]) if valid.any() else np.nan

        table = np.zeros((len(edges), N_FEATURES), dtype=np.float32)
        table[:, 0] = cost_now / c_ref
        table[:, 1] = time_now / t_ref
        table[:, 2] = head_ctg_cost / c_ref
        table[:, 3] = head_ctg_time / t_ref
        table[:, 4] = est_total / c_ref
        table[:, 5] = (est_total - best) / c_ref
        table[:, 6] = self.dist_to_go[heads] / d_ref
        table[:, 7] = self.graph.length_nm[edges] / d_ref
        table[:, 8] = reachable
        table[:, 9] = elapsed_h / t_ref
        table[:, 10] = column / self.last_column
        table[:, 11] = legs / self.max_legs
        table[:, 12] = cost_so_far / c_ref
        table[:, 13] = self._plan_excess_cost(edges, heads, valid, c_ref) / c_ref
        if self.forecast is not None:
            table[:, 14] = self._forecast_excess_cost(node, edges, elapsed_h, column, table[:, 5])
        table[~valid] = 0.0                    # invalid rows are masked out; keep them finite
        return table, edges, valid

    def _plan_excess_cost(self, edges, heads, valid, c_ref):
        """Estimated total cost of each candidate under the weather of the ship's PLAN, minus the best one.

        The plan is the one the baseline follows (policies.ReplanWhenBlockedPolicy): made in port
        on the departure weather, and made again on the weather the ship believes whenever the
        edge it prefers cannot be sailed now. For the ferry no edge is ever blocked, so its plan
        is always the departure plan. 0 marks the edge the plan would take from here, just as
        est_excess_cost = 0 marks MPC's choice. With both, the network can weigh "what I see now"
        against "what I planned", which matters when the ship sees only part of the sea."""
        def plan_totals():
            plan_cost, plan_ctg = self._plan
            total = plan_cost[edges] + plan_ctg[heads]
            return np.where(np.isfinite(total), total, np.inf)

        if self._plan is None:                 # the plan made in port
            self._plan = (self.cost[:, 0].astype(float), self.cost_to_go_at_departure()[0])
        total = plan_totals()
        preferred = int(np.argmin(total))
        if valid.any() and not (np.isfinite(total[preferred]) and valid[preferred]):
            self._plan = (self.believed_cost(), self.cost_to_go()[0])     # blocked: plan again on what is known now
            total = plan_totals()
        total = np.where(np.isfinite(total), total, UNREACHABLE_CAP * c_ref)
        return total - (np.min(total[valid]) if valid.any() else 0.0)

    def _forecast_excess_cost(self, node, edges, elapsed_h, column, est_excess_cost):
        """What the forecast recommends, on the scale of est_excess_cost (already divided by the reference).

            0                                       for the first edge of the least-cost route under the forecast
            est_excess_cost + FORECAST_MARGIN       for every other candidate

        A policy that minimises this feature is MPC on the forecast. A blend
        (1 - a) * est_excess_cost + a * forecast_excess_cost  takes the forecast's edge exactly when
        MPC with persistence rates it less than  a / (1 - a) * FORECAST_MARGIN  worse than its own
        favourite: the weight a sets how much the ship is prepared to pay, by today's weather, to
        follow the forecast. If the forecast shows no route, the feature equals est_excess_cost."""
        recommended = self.forecast.next_edge(node, elapsed_h, column)
        if recommended is None:
            return est_excess_cost
        return np.where(edges == recommended, 0.0, est_excess_cost + FORECAST_MARGIN)
