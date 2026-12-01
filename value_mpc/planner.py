"""Shortest-path searches on the routing graph, compiled with Numba.

Two searches are needed.

cost_to_go(...)             One weather map, held fixed: the least cost from EVERY node to the port.
                            This is a backward Dijkstra search (from the port, along incoming
                            edges). It is the cost-to-go a controller can compute from what it
                            knows: "if the weather stayed as in this map".

time_dependent_route(...)   The weather changes while the ship sails: the least-cost route from
                            ONE node, left at a given time, to the port. This is VISIR-2's
                            time-dependent Dijkstra (`_d_Tracce/weighted_tdep._dijkstra_tdep`):
                            the edges leaving a node are costed with the weather column in which
                            the ship reaches that node along the best route found to it,
                                column = min(last column, int(elapsed time // Dtau)).
                            With the TRUE future weather it gives the oracle route and the
                            hindsight costs used as training targets. Controllers never call it
                            with future weather.

Both take the graph as flat arrays (data.Graph): the edges leaving node v are
out_edge[first_out[v]:first_out[v + 1]] with head nodes out_head[...]; likewise in_edge / in_tail.
"""
from heapq import heappop, heappush

import numpy as np
from numba import njit


@njit(cache=True)
def cost_to_go(first_in, in_edge, in_tail, edge_cost, target):
    """Least cost from every node to `target` with fixed edge costs (NaN = edge unusable).

    Returns an array over the nodes; inf where the port cannot be reached."""
    n_nodes = len(first_in) - 1
    to_go = np.full(n_nodes, np.inf)
    settled = np.zeros(n_nodes, np.bool_)
    to_go[target] = 0.0
    fringe = [(0.0, target)]
    while len(fringe) > 0:
        d, v = heappop(fringe)
        if settled[v]:
            continue
        settled[v] = True
        for k in range(first_in[v], first_in[v + 1]):
            c = edge_cost[in_edge[k]]
            if np.isnan(c):
                continue
            u = in_tail[k]
            if d + c < to_go[u]:
                to_go[u] = d + c
                heappush(fringe, (d + c, u))
    return to_go


@njit(cache=True)
def time_dependent_route(first_out, out_edge, out_head, time_h, cost, source, target, start_time_h, dtau_h):
    """Least-cost route from `source`, left at elapsed time `start_time_h`, to `target`.

    time_h[e, j], cost[e, j]: the weather the search plans with (for the sailboat `cost` is
    `time_h` itself). Returns (cost of the route, its edges); (inf, no edges) if there is none.
    Ties are broken as in VISIR: the label found first wins."""
    n_nodes, last = len(first_out) - 1, time_h.shape[1] - 1
    label = np.full(n_nodes, np.inf)           # least cost found so far from the source
    reached_at = np.full(n_nodes, np.inf)      # elapsed voyage time on that route
    via_edge = np.full(n_nodes, -1)            # last edge of that route ...
    via_node = np.full(n_nodes, -1)            # ... and the node it comes from
    settled = np.zeros(n_nodes, np.bool_)
    label[source], reached_at[source] = 0.0, start_time_h
    fringe = [(0.0, 0, source)]
    pushed = 1
    while len(fringe) > 0:
        d, _, v = heappop(fringe)
        if settled[v]:
            continue
        settled[v] = True
        if v == target:                        # later pops cannot lower the target's label
            break
        column = min(last, int(reached_at[v] // dtau_h))
        for k in range(first_out[v], first_out[v + 1]):
            e = out_edge[k]
            c, t = cost[e, column], time_h[e, column]
            if np.isnan(c) or np.isnan(t):     # edge not navigable at that time
                continue
            u = out_head[k]
            if d + c < label[u]:
                label[u] = d + c
                reached_at[u] = reached_at[v] + t
                via_edge[u], via_node[u] = e, v
                heappush(fringe, (d + c, pushed, u))
                pushed += 1
    if not settled[target]:
        return np.inf, np.empty(0, np.int64)
    n_edges, v = 0, target                     # walk back from the port to count the edges ...
    while v != source:
        n_edges += 1
        v = via_node[v]
    edges = np.empty(n_edges, np.int64)
    v = target
    for i in range(n_edges - 1, -1, -1):       # ... and again to list them in sailing order
        edges[i] = via_edge[v]
        v = via_node[v]
    return label[target], edges


@njit(cache=True)
def hindsight_costs(first_out, out_edge, out_head, time_h, cost, nodes, start_times_h, target, dtau_h):
    """Cost of the best route to `target` from each (node, start time) pair, under the given weather.

    Used with the TRUE weather to label states for training (targets.py): what would the rest of
    the voyage cost from here with perfect foresight? inf where the port cannot be reached."""
    out = np.empty(len(nodes))
    for i in range(len(nodes)):
        out[i] = time_dependent_route(first_out, out_edge, out_head, time_h, cost, nodes[i], target,
                                      start_times_h[i], dtau_h)[0]
    return out


@njit(cache=True)
def mpc_rollout(first_out, out_edge, out_head, time_h, cost, to_go, node, start_time_h, target, dtau_min,
                legs_left, max_hours, unreachable_cost):
    """Cost of letting MPC with persistence finish the voyage from `node`, left at `start_time_h`.

    to_go[j, v]: persistence cost-to-go of node v in weather column j, for every column. With the
    TRUE weather this is the cost MPC will really pay from here; it is used to label states for
    training (make_dataset.py), never by a controller. The decisions are those of
    controllers.MPCPersistence: among the open edges, the smallest cost_now + to_go of the head
    (unreachable heads count `unreachable_cost`). inf if the port is not reached within the limits."""
    last = time_h.shape[1] - 1
    elapsed, total = start_time_h, 0.0
    while node != target:
        if legs_left <= 0 or elapsed >= max_hours:
            return np.inf
        column = min(int((60.0 * elapsed) // dtau_min), last)
        best, best_estimate = -1, np.inf
        for k in range(first_out[node], first_out[node + 1]):
            e = out_edge[k]
            c, t = cost[e, column], time_h[e, column]
            if np.isnan(c) or np.isnan(t):
                continue
            ahead = to_go[column, out_head[k]]
            estimate = c + (ahead if ahead < np.inf else unreachable_cost)
            if estimate < best_estimate:
                best, best_estimate = k, estimate
        if best < 0:                           # no edge can be sailed: becalmed
            return np.inf
        e = out_edge[best]
        elapsed += time_h[e, column]
        total += cost[e, column]
        node = out_head[best]
        legs_left -= 1
    return total


@njit(cache=True)
def forecast_first_edge(first_out, out_edge, out_head, length_nm, time_now, speed_now, usual_speed, slot_now,
                        now_column, source, target, start_time_h, dtau_h, memory_h, anomaly, min_speed):
    """First edge of the least-time route on a statistical FORECAST of the weather; -1 if there is none.

    The forecast for edge e, `lead` hours ahead, mixes what the ship sees now with the usual weather
    of that time of the day (climatology.py), with weight keep = exp(-lead / memory_h) on the present:
        anomaly = False   speed = keep * speed_now(e) + (1 - keep) * usual(e, slot then)
        anomaly = True    speed = usual(e, slot then) + keep * (speed_now(e) - usual(e, slot now))
    and the edge takes length / speed hours; below `min_speed` it counts as closed. In the present
    weather column the true present times are used, so memory_h = inf (without anomaly) plans on
    "the weather stays as it is", like MPC with persistence. Same search rule as time_dependent_route."""
    n_nodes, slots = len(first_out) - 1, usual_speed.shape[1]
    label = np.full(n_nodes, np.inf)
    first_edge = np.full(n_nodes, -1)
    settled = np.zeros(n_nodes, np.bool_)
    label[source] = start_time_h               # elapsed voyage time (the cost is time)
    fringe = [(start_time_h, 0, source)]
    pushed = 1
    while len(fringe) > 0:
        d, _, v = heappop(fringe)
        if settled[v]:
            continue
        settled[v] = True
        if v == target:
            return first_edge[v]
        lead_columns = max(int(d // dtau_h) - now_column, 0)
        keep = np.exp(-lead_columns * dtau_h / memory_h) if lead_columns > 0 else 1.0
        slot = (slot_now + lead_columns) % slots
        for k in range(first_out[v], first_out[v + 1]):
            e = out_edge[k]
            if keep == 1.0:
                t = time_now[e]
                if np.isnan(t):
                    continue
            else:
                if anomaly:
                    speed = usual_speed[e, slot] + keep * (speed_now[e] - usual_speed[e, slot_now])
                else:
                    speed = keep * speed_now[e] + (1.0 - keep) * usual_speed[e, slot]
                if speed < min_speed:
                    continue
                t = length_nm[e] / speed
            u = out_head[k]
            if d + t < label[u]:
                label[u] = d + t
                first_edge[u] = e if v == source else first_edge[v]
                heappush(fringe, (d + t, pushed, u))
                pushed += 1
    return -1
