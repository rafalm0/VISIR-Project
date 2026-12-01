"""Route solvers on the exported edge weights: VISIR's oracle and two simple baselines.

    from rl_data import VisirGraph, WeightStore
    from oracle import tdep_dijkstra, replay, initial_condition_route, distance_route
    path, cost = tdep_dijkstra(g, w["time_h"], w["co2_t"], s, t, w["Dtau_h"], objective="time")
    T, C = replay(g, path, w["time_h"], w["co2_t"], w["Dtau_h"])

* tdep_dijkstra  -- re-implementation of VISIR-2 `_d_Tracce/weighted_tdep._dijkstra_tdep`
  (the "oracle": perfect knowledge of the time-dependent weights, fixed chi).
  objective "time": time slot j = min(Ntau, int(d // Dtau)) from the node's label d [h].
  objective "co2" : the label is CO2; the time slot comes from re-sailing the stored path to
  the node with the time weights (VISIR's rule, identical to trackMetrics).
* replay         -- elapsed time / CO2 of a given path under the true weights
  (`_d_Tracce/get_trackMetrics.trackMetrics`; persistence of the last column beyond Ntau).
* initial_condition_route -- baseline: plan with the departure-time weights (column 0) held
  fixed for the whole voyage, then evaluate the route with `replay` on the true weights.
* distance_route -- baseline: VISIR's least-distance route (NetworkX Dijkstra on the graph's
  weighted edge list, exactly as `_d_Tracce/geodetic_computation.gdt_compute`).
Paths are lists of node indices (0..N-1, see rl_data.VisirGraph).
"""
from heapq import heappop, heappush

import numpy as np


def tdep_dijkstra(g, time_h, co2_t, source, target, Dtau_h, objective="time", start_time_h=0.0):
    """Returns (path, label at target); (None, nan) when the target is unreachable.

    start_time_h: elapsed voyage time at `source` (0 at departure). Used to re-plan from a
    mid-voyage state (DAgger labels): weather columns are then taken at start_time_h + t.
    The returned label is relative to the start (time still to sail, or CO2 still to emit)."""
    cost = time_h if objective == "time" else co2_t
    if cost is None:
        raise ValueError("no CO2 weights for this vessel")
    max_col = cost.shape[1] - 1
    settled = set()
    label0 = start_time_h if objective == "time" else 0.0
    seen = {source: label0}
    paths = {source: [source]}
    pedges = {source: []}                      # edges of paths[v], for the CO2 time rule
    fringe = [(label0, 0, source)]
    counter = 1
    while fringe:
        d, _, v = heappop(fringe)
        if v in settled:
            continue
        settled.add(v)
        if v == target:                        # later pops cannot lower the target's label
            return paths[v], d - label0
        if objective == "time":
            col = min(max_col, int(d // Dtau_h))
        else:
            t = start_time_h
            col = min(max_col, int(t // Dtau_h))
            for e in pedges[v]:
                t = t + float(time_h[e, col])
                col = min(max_col, int(t // Dtau_h))
        out = g.out_edges[v]
        for e, u, c in zip(out.tolist(), g.head[out].tolist(), cost[out, col].tolist()):
            vu = d + c
            if vu != vu:                       # NaN: edge not navigable at this time
                continue
            if u not in seen or vu < seen[u]:
                seen[u] = vu
                heappush(fringe, (vu, counter, u))
                counter += 1
                paths[u] = paths[v] + [u]
                pedges[u] = pedges[v] + [e]
    return None, float("nan")


def replay(g, path, time_h, co2_t, Dtau_h):
    """(elapsed time [h], CO2 [t]) of `path` under the given weights; NaN if not navigable."""
    if path is None:
        return float("nan"), float("nan")
    t = c = 0.0
    max_col = time_h.shape[1] - 1
    for e in g.path_edges(path):
        if not np.isfinite(t):
            return float("nan"), float("nan")
        col = min(int((60.0 * t) // (60.0 * Dtau_h)), max_col)
        t += float(time_h[e, col])
        c += float(co2_t[e, col]) if co2_t is not None else 0.0
    return (t, c) if np.isfinite(t) else (float("nan"), float("nan"))


def initial_condition_route(g, time_h, co2_t, source, target, Dtau_h, objective="time"):
    """Plan on the departure-time weights only (column 0, assumed persistent)."""
    return tdep_dijkstra(g, time_h[:, :1], None if co2_t is None else co2_t[:, :1],
                         source, target, Dtau_h, objective)


def distance_route(g, source, target, edgelist_path):
    """VISIR's least-distance route: nx.single_source_dijkstra on the .weighted_edgelist."""
    import networkx as nx
    G = nx.read_weighted_edgelist(edgelist_path)
    _, path_dic = nx.single_source_dijkstra(G, str(int(g.node_ids[source])), None, weight="weight")
    return [g.idx[int(x)] for x in path_dic[str(int(g.node_ids[target]))]]
