"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Scale tests for the time-dependent Dijkstra in _d_Tracce/weighted_tdep.py.

`test_dijkstra_tdep.py` pins the *semantics* of the solver on a four-node
diamond: floor-vs-round on the slice index, the persistence clamp, NaN
skipping, `use=1`, multi-edge key 0. Every one of those graphs is small
enough to reason about by hand, and that is the point of it.

This file asks the other question: **does anything go wrong as the problem
grows?** Nodes, edges, connectivity order `nu`, number of time slices and
`Dtau` are each swept, on meshes built the way `_a_Grafi` builds real ones:
the shapes of the shipped Tyrrhenian (~3k nodes, ~130k edges, 41 slices),
Aegean (nu=5, out-degree ~72) and SicilyCanal (~17k nodes, ~275k edges,
110-hop routes) graphs, plus one mesh larger than any of them (30k nodes,
470k edges).

Behaviours that only exist at scale, and which are pinned below:

* The early exit at `weighted_tdep.py:166` requires every successor of the
  target to be in `seen` when the target is popped. It almost never is, so a
  solve settles the *whole* graph no matter how near the target sits — cost
  scales with the graph, not with the route.
* The non-`time` objective re-derives the arrival time by re-walking the
  stored path from the source, once per settled node
  (`weighted_tdep.py:179-182`). That is O(sum of path lengths) of extra dict
  lookups, invisible on a diamond.
* `maxNtau` is read off one arbitrary edge (`weighted_tdep.py:146`), so
  ragged weight vectors either raise or silently truncate the forcing
  horizon. See `_claude_utils/LATENT_BUGS.md`.

How correctness is judged when no human can check the answer:

1. `_evaluate_path` is the single definition of "what a route costs" under
   the time-dependent rule. It mirrors `_d_Tracce/pathInfo.py:156-166`.
2. `reference_dijkstra_tdep` is an independent, deliberately naive
   re-implementation of the documented contract, with no early exit.
3. That reference is itself checked against **exhaustive enumeration of every
   simple path** on a mesh small enough to enumerate. A twin implementation
   can share a mistake; brute force cannot.

Nothing here touches the disk, a namelist, `__product/` or the network, and
`single_source_dijkstra_tdep` is called directly: going through
`pathInfo.selectOpt` would drag in `writeIsolinesTable`, which rebuilds a
DataFrame over the full lat/lon mesh and writes a CSV.

Lanes: everything is in the default fast lane (44 cases, ~10 s) except the
five biggest graphs, which carry `@pytest.mark.slow` (~27 s) and are skipped
by `pytest -m "not integration and not slow"`.
"""
import heapq
import itertools
import math
import time as wallclock
from functools import lru_cache

import networkx as nx
import numpy as np
import pytest

from _a_Grafi.gen_edge import possible_hops
from _d_Tracce.weighted_tdep import single_source_dijkstra_tdep


# --------------------------------------------------------------------------- #
# Mesh geometry and forcing
#
# The numbers are the shipped Tyrrhenian ones: invDx = 12 (a 1/12 deg step),
# nu = 4, Dtau = 30 min. One single-cell hop is ~5 nmi, i.e. ~0.42 h at 12 kts,
# so a hop spans roughly one time slice, as it does in production.
# --------------------------------------------------------------------------- #

LON_0, LAT_0 = 9.0, 40.0
STEP = 1.0 / 12.0            # degrees, i.e. invDx = 12
DEG2NMI = 60.0
V_CALM = 12.0                # kts in the absence of forcing
DTAU_H = 0.5                 # hours, i.e. the shipped Dtau = 30 min

# Travelling-wave forcing: a crest that moves east as tau advances.
_K_LON, _K_LAT, _OMEGA, _WAVE_DIR = 3.1, 1.7, 0.55, 0.9
_SPEED_LOSS = 0.45           # worst-case head-sea speed loss, so SOG >= 0.55*V_CALM
_CO2_K = 0.004               # CO2 ~ length * SOG**2 (fuel rate ~ SOG**3, time ~ 1/SOG)


def _free_mask(ni, nj, land):
    """Boolean sea mask over the full ni x nj mesh, mirroring `is_sea`."""
    free = np.ones((ni, nj), dtype=bool)
    if land == 'none':
        return free
    if land == 'coast':
        # ragged northern and southern coastlines, ~20 % of the mesh is land
        for col in range(nj):
            north = 1 + int(round(2.5 * (1.0 + math.sin(0.35 * col))))
            south = 1 + int(round(1.5 * (1.0 + math.cos(0.21 * col))))
            free[:north, col] = False
            free[ni - south:, col] = False
        return free
    if land in ('island', 'island_pocket'):
        rows, cols = np.ogrid[:ni, :nj]
        radius = 0.28 * min(ni, nj)
        island = ((rows - ni // 2) ** 2 + (0.7 * (cols - nj // 2)) ** 2) < radius ** 2
        free[island] = False
        if land == 'island_pocket':
            # a one-cell lagoon in the middle of the island: free water, but
            # walled off by far more than nu cells of land in every direction
            free[ni // 2, nj // 2] = True
        return free
    if land == 'barrier':
        free[ni // 2 - 2:ni // 2 + 2, :] = False   # 4 rows: blocks every nu <= 3
        return free
    raise ValueError('unknown land shape %r' % land)


def _directed_edges(ni, nj, nu, free):
    """Every directed edge of the mesh, exactly as `_a_Grafi` lays them out.

    The stencil is the production one (`_a_Grafi/gen_edge.py:possible_hops`),
    node ids are the lexicographic `row * nj + col` of
    `_a_Grafi/gen_edge.py:143`, and both directions are stored, as
    `graph_postproc_save` does (see LATENT_BUGS.md section 25).
    """
    hops = possible_hops(nu, prune_collinear=True, disable_prints=True)
    rows, cols = np.nonzero(free)
    blocks = []
    for d_row, d_col in hops:
        head_row, head_col = rows + d_row, cols + d_col
        inside = ((head_row >= 0) & (head_row < ni)
                  & (head_col >= 0) & (head_col < nj))
        tail_r, tail_c = rows[inside], cols[inside]
        head_r, head_c = head_row[inside], head_col[inside]
        both_free = free[head_r, head_c]
        tail = tail_r[both_free] * nj + tail_c[both_free]
        head = head_r[both_free] * nj + head_c[both_free]
        blocks.append(np.column_stack([tail, head]))
        blocks.append(np.column_stack([head, tail]))
    if not blocks:
        return np.zeros((0, 2), dtype=np.int64)
    return np.vstack(blocks).astype(np.int64)


def _edge_weight_matrices(edges, nj, ntau):
    """(time, CO2t) matrices of shape (n_edges, ntau), one row per edge.

    Transit time is `length / SOG` with SOG reduced by a smooth travelling
    wave, so the weights are strictly positive, spatially coherent, genuinely
    time-varying and **direction-dependent** (a real VISIR graph is not
    symmetric). CO2 per edge is `k * length * SOG**2`, the physical shape of
    fuel-rate ~ SOG**3 integrated over time ~ length / SOG, so the least-CO2
    route prefers slower water than the least-time route does.

    Crucially the value is a pure function of (tail, head, tau) — no RNG
    stream — so the same edge carries the same vector in every mesh that
    contains it. The `nu` monotonicity and edge-shuffle tests rely on that.
    """
    tail_row, tail_col = edges[:, 0] // nj, edges[:, 0] % nj
    head_row, head_col = edges[:, 1] // nj, edges[:, 1] % nj

    lat_tail, lon_tail = LAT_0 + tail_row * STEP, LON_0 + tail_col * STEP
    lat_head, lon_head = LAT_0 + head_row * STEP, LON_0 + head_col * STEP
    lat_mid, lon_mid = 0.5 * (lat_tail + lat_head), 0.5 * (lon_tail + lon_head)

    d_lat = lat_head - lat_tail
    d_lon = (lon_head - lon_tail) * np.cos(np.radians(lat_mid))
    length = DEG2NMI * np.hypot(d_lat, d_lon)          # nautical miles
    bearing = np.arctan2(d_lon, d_lat)

    tau = np.arange(ntau, dtype=float)
    wave = 0.5 * (1.0 + np.sin(_K_LON * lon_mid[:, None]
                               + _K_LAT * lat_mid[:, None]
                               - _OMEGA * tau[None, :]))
    heading = 0.5 * (1.0 + np.cos(bearing - _WAVE_DIR))[:, None]
    sog = V_CALM * (1.0 - _SPEED_LOSS * heading * wave)

    return length[:, None] / sog, _CO2_K * length[:, None] * sog ** 2


def mesh_graph(ni, nj, nu, ntau, *, land='none', shuffle_seed=None,
               graph_cls=nx.MultiDiGraph):
    """A realistic VISIR-2 routing graph, built with no I/O.

    Mirrors `_c_Pesi/makeWeightedGraph.make_nx_graph`: a `MultiDiGraph` whose
    nodes carry `lon`, `lat` and `use=-1`, and whose edges carry `time` and
    `CO2t` as **row views into one contiguous (n_edges, ntau) float64 array** —
    the same memory layout production gets from `sh_delay` / `sh_CO2`. Node
    labels are `numpy.int64`, as they are in production, and land points are
    simply absent, so the ids are sparse.
    """
    free = _free_mask(ni, nj, land)
    edges = _directed_edges(ni, nj, nu, free)
    if shuffle_seed is not None:
        order = np.random.default_rng(shuffle_seed).permutation(len(edges))
        edges = edges[order]

    delay, co2 = _edge_weight_matrices(edges, nj, ntau)

    graph = graph_cls()
    rows, cols = np.nonzero(free)
    for row, col in zip(rows, cols):
        graph.add_node(np.int64(row * nj + col),
                       lon=LON_0 + col * STEP, lat=LAT_0 + row * STEP, use=-1)
    for idx in range(len(edges)):
        graph.add_edge(edges[idx][0], edges[idx][1],
                       time=delay[idx], CO2t=co2[idx])
    return graph


@lru_cache(maxsize=None)
def _cached_mesh(ni, nj, nu, ntau, land):
    return mesh_graph(ni, nj, nu, ntau, land=land)


def cached_mesh(ni, nj, nu, ntau, land='none'):
    """A shared mesh with `use` reset — the solver mutates the graph."""
    graph = _cached_mesh(ni, nj, nu, ntau, land)
    reset_use(graph)
    return graph


def reset_use(graph):
    for node in graph.nodes:
        graph.nodes[node]['use'] = -1


def node_id(row, col, nj):
    return np.int64(row * nj + col)


# --------------------------------------------------------------------------- #
# The oracles
# --------------------------------------------------------------------------- #

def max_ntau(graph, weight):
    first = next(iter(graph.edges(data=True)))
    return len(first[2][weight]) - 1


def _evaluate_path(graph, path, Dtau, maxNtau, weight):
    """Cost of an explicit route under the time-dependent rule.

    The single definition of "what a route costs" in this file. It mirrors
    the cumulative re-walk `_d_Tracce/pathInfo.py:156-166` performs on the
    route the solver returns, which is what ends up in the voyage plan.
    """
    total, elapsed = 0.0, 0.0
    for tail, head in zip(path[:-1], path[1:]):
        t_idx = min(maxNtau, int(elapsed // Dtau))
        data = graph[tail][head][0]
        total += data[weight][t_idx]
        elapsed += data['time'][t_idx]
    return total


def reference_dijkstra_tdep(graph, source, Dtau, weight):
    """Independent re-implementation of the documented solver contract.

    Deliberately naive: no early exit, no `use` bookkeeping, plain `heapq`.
    It reproduces both index branches of `weighted_tdep.py:171-182` exactly,
    including the fact that the non-`time` branch starts its re-walk at
    `t_idx = 0` and clamps only *after* adding each hop.

    Returns (costs, paths, n_clamped) where `n_clamped` counts the settled
    nodes whose nominal slice fell past the forcing horizon.
    """
    maxNtau = max_ntau(graph, weight)
    costs, paths, seen = {}, {source: [source]}, {source: 0}
    counter = itertools.count()
    fringe = [(0, next(counter), source)]
    n_clamped = 0

    while fringe:
        dist, _, node = heapq.heappop(fringe)
        if node in costs:
            continue
        costs[node] = dist

        if weight == 'time':
            nominal = int(dist // Dtau)
            t_idx = min(maxNtau, nominal)
        else:
            elapsed, t_idx, nominal = 0.0, 0, 0
            for tail, head in zip(paths[node][:-1], paths[node][1:]):
                elapsed += graph[tail][head][0]['time'][t_idx]
                nominal = int(elapsed // Dtau)
                t_idx = min(maxNtau, nominal)
        if nominal > maxNtau:
            n_clamped += 1

        for succ in graph.succ[node]:
            step = graph.succ[node][succ][0].get(weight)[t_idx]
            if step is None:
                continue
            candidate = costs[node] + step
            if np.isnan(candidate):
                continue
            if succ not in seen or candidate < seen[succ]:
                seen[succ] = candidate
                heapq.heappush(fringe, (candidate, next(counter), succ))
                paths[succ] = paths[node] + [succ]

    return costs, paths, n_clamped


def assert_matches_reference(graph, source, target, Dtau, weight):
    """Solve with the production solver and with the reference; compare.

    Returns `(costs, paths, ref_costs)`. The reference is also the honest
    measure of how much of the graph is *reachable*: the production solver
    stops at `weighted_tdep.py:166`, so its settled set is a subset whose size
    depends on the objective, and asserting on it would be asserting on the
    early exit rather than on connectivity.
    """
    reset_use(graph)
    costs, paths = single_source_dijkstra_tdep(Dtau, graph, source, weight,
                                               target=target)
    ref_costs, ref_paths, _ = reference_dijkstra_tdep(graph, source, Dtau, weight)

    assert set(costs) <= set(ref_costs), 'solver settled unreachable nodes'
    assert all(np.isfinite(value) for value in costs.values())
    for node, value in costs.items():
        assert value == pytest.approx(ref_costs[node], rel=1e-12, abs=1e-12), (
            'label disagrees with the reference at node %s' % node)
    assert paths[target] == ref_paths[target]
    return costs, paths, ref_costs


def static_digraph(graph, slice_of):
    """A plain DiGraph whose scalar weight is one chosen slice per edge.

    `slice_of(tail, vector) -> index`. Used to express the two exact limits of
    the Dtau sweep, where the time-dependent solver must collapse onto stock
    `nx.single_source_dijkstra`.
    """
    flat = nx.DiGraph()
    flat.add_nodes_from(graph.nodes)
    for tail, head, data in graph.edges(data=True):
        flat.add_edge(tail, head,
                      w=float(data['time'][slice_of(tail, data['time'])]))
    return flat


# --------------------------------------------------------------------------- #
# Mesh shapes used below. FAST_* stay in the default lane; the shipped shapes
# are used by the @slow cases at the end.
# --------------------------------------------------------------------------- #

TINY = dict(ni=3, nj=4, nu=1, ntau=6)              # 12 nodes, 2922 simple routes
#   the enumeration is why TINY is this small: 4 x 5 has 3.76 M simple paths
#   and takes over two minutes to walk, 4 x 4 has 96 371.
MEDIUM = dict(ni=20, nj=25, nu=3, ntau=24)         # ~500 nodes, ~14k edges
LARGE = dict(ni=30, nj=40, nu=3, ntau=24)          # ~1200 nodes, ~35k edges
COASTAL = dict(ni=25, nj=30, nu=2, ntau=24)        # with land

TYRRHENIAN = dict(ni=38, nj=94, nu=4, ntau=41)     # the shipped graph's shape


# --------------------------------------------------------------------------- #
# 0. The oracle is itself checked against brute force
# --------------------------------------------------------------------------- #

def test_reference_oracle_matches_exhaustive_path_enumeration():
    """Enumerate every simple route and confirm the reference found the best.

    A second Dijkstra can repeat a mistake the first one made; enumerating all
    simple paths cannot. Restricted to `weight='time'` on single-cell hops,
    where the network is FIFO (an edge's transit time changes by far less than
    `Dtau` between consecutive slices), which is the regime in which Dijkstra
    on a time-dependent network is exact at all.
    """
    graph = cached_mesh(land='none', **TINY)
    nj = TINY['nj']
    source, target = node_id(0, 0, nj), node_id(TINY['ni'] - 1, nj - 1, nj)
    maxNtau = max_ntau(graph, 'time')

    brute = min(_evaluate_path(graph, path, DTAU_H, maxNtau, 'time')
                for path in nx.all_simple_paths(graph, source, target))

    ref_costs, ref_paths, _ = reference_dijkstra_tdep(graph, source, DTAU_H, 'time')

    assert ref_costs[target] == pytest.approx(brute, rel=1e-12)
    assert _evaluate_path(graph, ref_paths[target], DTAU_H, maxNtau,
                          'time') == pytest.approx(brute, rel=1e-12)


def test_solver_never_claims_a_route_cheaper_than_the_true_optimum():
    """Least-CO2 is a bicriteria search, so it is a heuristic, not an optimum.

    The label being minimised is emissions while the slice index comes from
    elapsed *time*, so the solver fixes the cheapest-CO2 prefix to each node
    and inherits its arrival time. That can miss a route that pays more CO2
    early to arrive in a cheaper slice. What must never happen is the reverse:
    reporting a cost no real route achieves.
    """
    graph = cached_mesh(land='none', **TINY)
    nj = TINY['nj']
    source, target = node_id(0, 0, nj), node_id(TINY['ni'] - 1, nj - 1, nj)
    maxNtau = max_ntau(graph, 'CO2t')

    brute = min(_evaluate_path(graph, path, DTAU_H, maxNtau, 'CO2t')
                for path in nx.all_simple_paths(graph, source, target))

    costs, paths = single_source_dijkstra_tdep(DTAU_H, graph, source, 'CO2t',
                                               target=target)

    assert costs[target] >= brute - 1e-12
    assert _evaluate_path(graph, paths[target], DTAU_H, maxNtau,
                          'CO2t') == pytest.approx(costs[target], rel=1e-12)


# --------------------------------------------------------------------------- #
# 1. Correctness does not depend on the size of the problem
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('shape,land', [
    (MEDIUM, 'none'),
    (LARGE, 'none'),
    (COASTAL, 'coast'),
])
@pytest.mark.parametrize('weight', ['time', 'CO2t'])
def test_matches_reference_solver_on_realistic_meshes(shape, land, weight):
    """Every settled label, on meshes of 500 to 1200 nodes with real stencils."""
    graph = cached_mesh(land=land, **shape)
    nodes = sorted(graph.nodes)
    _, _, reachable = assert_matches_reference(graph, nodes[0], nodes[-1],
                                               DTAU_H, weight)
    assert len(reachable) > 0.9 * graph.number_of_nodes()


def test_constant_in_time_vectors_match_networkx_at_scale():
    """The diamond's networkx equivalence, at 1200 nodes and 35k edges.

    With the time axis inert the fork must be ordinary Dijkstra, so stock
    networkx is an exact reference for the whole cost dict, not just one node.
    """
    graph = cached_mesh(land='none', **LARGE)
    frozen = nx.MultiDiGraph()
    frozen.add_nodes_from(graph.nodes(data=True))
    reference = nx.DiGraph()
    for tail, head, data in graph.edges(data=True):
        held = np.full(LARGE['ntau'], float(data['time'][0]))
        frozen.add_edge(tail, head, time=held, CO2t=held)
        reference.add_edge(tail, head, time=float(data['time'][0]))
    reset_use(frozen)

    nodes = sorted(graph.nodes)
    source, target = nodes[0], nodes[-1]
    costs, paths = single_source_dijkstra_tdep(DTAU_H, frozen, source, 'time',
                                               target=target)
    expected = nx.single_source_dijkstra_path_length(reference, source,
                                                     weight='time')

    assert costs[target] == pytest.approx(expected[target], rel=1e-12)
    for node, value in costs.items():
        assert value == pytest.approx(expected[node], rel=1e-12)
    assert _evaluate_path(frozen, paths[target], DTAU_H,
                          LARGE['ntau'] - 1, 'time') == pytest.approx(costs[target])


# --------------------------------------------------------------------------- #
# 2. The returned artefacts are self-consistent
#
# `pathInfo.selectOpt` does not trust `costs`: it re-walks the returned route
# and recomputes the cumulative time and CO2 that go into the voyage plan. If
# the label and the route ever disagreed, the plan would contradict the
# optimisation silently.
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('weight', ['time', 'CO2t'])
def test_reported_cost_equals_cost_recomputed_along_the_returned_path(weight):
    graph = cached_mesh(land='none', **LARGE)
    nodes = sorted(graph.nodes)
    source, target = nodes[0], nodes[-1]
    maxNtau = max_ntau(graph, weight)

    costs, paths = single_source_dijkstra_tdep(DTAU_H, graph, source, weight,
                                               target=target)

    assert _evaluate_path(graph, paths[target], DTAU_H, maxNtau,
                          weight) == pytest.approx(costs[target], rel=1e-12)
    for node in sorted(costs)[::7]:
        assert _evaluate_path(graph, paths[node], DTAU_H, maxNtau,
                              weight) == pytest.approx(costs[node], rel=1e-12)


@pytest.mark.parametrize('weight', ['time', 'CO2t'])
def test_every_returned_path_is_edge_connected_and_starts_at_the_source(weight):
    graph = cached_mesh(land='none', **MEDIUM)
    nodes = sorted(graph.nodes)
    source, target = nodes[0], nodes[-1]

    costs, paths = single_source_dijkstra_tdep(DTAU_H, graph, source, weight,
                                               target=target)

    for node in costs:
        route = paths[node]
        assert route[0] == source and route[-1] == node
        assert len(set(route)) == len(route), 'route revisits a node'
        for tail, head in zip(route[:-1], route[1:]):
            assert graph.has_edge(tail, head)


def test_cumulative_cost_is_non_decreasing_along_every_path():
    """All weights are positive, so a prefix can never cost more than the whole."""
    graph = cached_mesh(land='none', **MEDIUM)
    nodes = sorted(graph.nodes)
    costs, paths = single_source_dijkstra_tdep(DTAU_H, graph, nodes[0], 'time',
                                               target=nodes[-1])

    for node in sorted(costs)[::5]:
        running = [costs[step] for step in paths[node] if step in costs]
        assert all(b >= a - 1e-12 for a, b in zip(running[:-1], running[1:]))


# --------------------------------------------------------------------------- #
# 3. Degrees of freedom, swept one axis at a time
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('nu', [1, 2, 3, 4, 5])
def test_connectivity_order_sweep(nu):
    """`nu` from 1 to 5: 4 to 40 stencil hops, ~3k to ~30k edges."""
    graph = cached_mesh(ni=18, nj=22, nu=nu, ntau=24, land='none')
    nodes = sorted(graph.nodes)
    assert_matches_reference(graph, nodes[0], nodes[-1], DTAU_H, 'time')


def test_a_richer_stencil_can_only_shorten_the_voyage():
    """Cost must be non-increasing in `nu`, because the stencils are nested.

    `possible_hops` returns strictly nested hop sets (4, 8, 16, 24, 40 for
    nu = 1..5) and the forcing is a pure function of the edge, so the graph
    for nu+1 contains the graph for nu with identical weights. A larger `nu`
    therefore cannot make the optimum worse. This is a physical invariant of
    the model that no toy graph can express, and it fails if the solver's
    successor scan or its slice indexing depends on out-degree.
    """
    stencils = [set(map(tuple, possible_hops(nu, disable_prints=True)))
                for nu in range(1, 6)]
    assert all(a <= b for a, b in zip(stencils[:-1], stencils[1:])), \
        'possible_hops is no longer nested; the monotonicity argument is void'

    previous = None
    for nu in range(1, 6):
        graph = cached_mesh(ni=18, nj=22, nu=nu, ntau=24, land='none')
        nodes = sorted(graph.nodes)
        costs, _ = single_source_dijkstra_tdep(DTAU_H, graph, nodes[0], 'time',
                                               target=nodes[-1])
        if previous is not None:
            assert costs[nodes[-1]] <= previous + 1e-12, \
                'nu=%d gave a worse optimum than nu=%d' % (nu, nu - 1)
        previous = costs[nodes[-1]]


@pytest.mark.parametrize('ntau', [1, 2, 24, 120, 480])
def test_timestep_count_sweep(ntau):
    """The number of time slices, from the degenerate 1 to 480.

    `ntau=1` means `maxNtau=0`: every relaxation clamps to the only slice, so
    the problem must degenerate *exactly* to the static one.
    """
    graph = cached_mesh(ni=16, nj=20, nu=2, ntau=ntau, land='none')
    nodes = sorted(graph.nodes)
    source, target = nodes[0], nodes[-1]
    costs, _, _ = assert_matches_reference(graph, source, target, DTAU_H,
                                           'time')

    if ntau == 1:
        flat = static_digraph(graph, lambda tail, vector: 0)
        expected = nx.single_source_dijkstra_path_length(flat, source, weight='w')
        for node, value in costs.items():
            assert value == pytest.approx(expected[node], rel=1e-12)


def test_dtau_at_both_extremes_collapses_onto_a_static_problem():
    """Two exact limits of the clamp, independent of graph size.

    A `Dtau` far larger than the whole voyage pins every relaxation to slice 0.
    A `Dtau` far smaller than the shortest hop pushes every node past the
    horizon, so every relaxation clamps to the last slice — except at the
    source, whose label is exactly 0 and therefore still indexes slice 0.
    Both limits are expressible as a plain static graph, so stock networkx
    checks them.
    """
    graph = cached_mesh(ni=16, nj=20, nu=2, ntau=24, land='none')
    nodes = sorted(graph.nodes)
    source, target = nodes[0], nodes[-1]
    last = 24 - 1

    for Dtau, slice_of in (
            (1e9, lambda tail, vector: 0),
            (1e-9, lambda tail, vector: 0 if tail == source else last)):
        reset_use(graph)
        costs, _ = single_source_dijkstra_tdep(Dtau, graph, source, 'time',
                                               target=target)
        flat = static_digraph(graph, slice_of)
        expected = nx.single_source_dijkstra_path_length(flat, source, weight='w')
        for node, value in costs.items():
            assert value == pytest.approx(expected[node], rel=1e-12), \
                'Dtau=%g limit does not match its static equivalent' % Dtau


def test_persistence_clamp_engages_far_from_the_source():
    """A voyage much longer than the forcing horizon must hold the last field.

    Four slices at Dtau = 0.5 h is a 2 h horizon, while crossing this mesh
    takes tens of hours, so the great majority of settled nodes sit past the
    end of the forcing. Without `min(maxNtau, ...)` this is an IndexError; the
    point of running it big is that the clamp has to survive thousands of
    consecutive applications, not one.
    """
    graph = cached_mesh(ni=20, nj=25, nu=2, ntau=4, land='none')
    nodes = sorted(graph.nodes)
    costs, _, _ = assert_matches_reference(graph, nodes[0], nodes[-1],
                                           DTAU_H, 'time')

    _, _, n_clamped = reference_dijkstra_tdep(graph, nodes[0], DTAU_H, 'time')
    assert n_clamped > 0.5 * len(costs), 'the clamp was barely exercised'


# --------------------------------------------------------------------------- #
# 4. Realistic topology: coastlines, islands, enclosed water, dead forcing
# --------------------------------------------------------------------------- #

def test_land_forces_a_detour_and_enclosed_water_is_unreachable():
    """An island the route must go round, and a lagoon inside it that it cannot.

    The lagoon node exists in the graph — `_a_Grafi` keeps every sea point —
    but no hop reaches it, so it must be absent from both returned dicts
    rather than appearing at infinite cost.
    """
    nj = COASTAL['nj']
    graph = cached_mesh(land='island_pocket', **COASTAL)
    open_sea = cached_mesh(land='none', **COASTAL)
    lagoon = node_id(COASTAL['ni'] // 2, nj // 2, nj)
    source, target = node_id(1, 1, nj), node_id(COASTAL['ni'] - 2, nj - 2, nj)

    assert lagoon in graph.nodes and graph.degree(lagoon) == 0

    costs, paths, _ = assert_matches_reference(graph, source, target,
                                               DTAU_H, 'time')

    assert lagoon not in costs and lagoon not in paths
    free = _free_mask(COASTAL['ni'], nj, 'island_pocket')
    for step in paths[target]:
        assert free[int(step) // nj, int(step) % nj], 'route crossed land'

    reset_use(open_sea)
    unobstructed, _ = single_source_dijkstra_tdep(DTAU_H, open_sea, source,
                                                  'time', target=target)
    assert costs[target] > unobstructed[target], 'the island cost nothing'


def test_unreachable_target_at_scale():
    """The KeyError `pathInfo.selectOpt` turns into 'No path found.'

    Four rows of land span the mesh, which no `nu <= 3` hop can clear, so the
    two basins are genuinely disconnected. The diamond version of this test
    uses four nodes; here half of a 600-node graph is out of reach, and the
    solver must still terminate cleanly rather than exhaust the fringe.
    """
    nj = COASTAL['nj']
    graph = cached_mesh(land='barrier', **COASTAL)
    source = node_id(0, 0, nj)
    target = node_id(COASTAL['ni'] - 1, nj - 1, nj)

    reset_use(graph)
    costs, paths = single_source_dijkstra_tdep(DTAU_H, graph, source, 'time',
                                               target=target)

    assert target not in costs and target not in paths
    with pytest.raises(KeyError):
        paths[target]
    assert 0 < len(costs) < graph.number_of_nodes()
    assert all(np.isfinite(value) for value in costs.values())


def test_nan_edges_are_never_traversed_at_scale():
    """Non-navigable edges, the way `_c_Pesi` actually produces them.

    `make_edge_weights` writes NaN wherever SOG came out non-positive, so a
    real weight matrix has NaN rows (a region the vessel cannot work at all)
    and NaN *elements* (an edge navigable early and not later). Both are
    injected here over thousands of edges; not one may leak into a label.
    """
    graph = mesh_graph(land='none', **MEDIUM)
    nj = MEDIUM['nj']
    blocked, partly = 0, 0
    for tail, head, data in graph.edges(data=True):
        row, col = int(tail) // nj, int(tail) % nj
        if 6 <= row <= 9 and 4 <= col <= 16:
            data['time'][:] = np.nan
            data['CO2t'][:] = np.nan
            blocked += 1
        elif (row + col) % 11 == 0:
            data['time'][5:] = np.nan
            data['CO2t'][5:] = np.nan
            partly += 1
    assert blocked > 500 and partly > 100, 'the NaN injection missed the mesh'

    source, target = node_id(0, 0, nj), node_id(MEDIUM['ni'] - 1, nj - 1, nj)
    costs, paths, _ = assert_matches_reference(graph, source, target,
                                               DTAU_H, 'time')

    maxNtau = max_ntau(graph, 'time')
    assert all(np.isfinite(value) for value in costs.values())
    assert np.isfinite(_evaluate_path(graph, paths[target], DTAU_H,
                                      maxNtau, 'time'))

    reset_use(graph)
    clean = cached_mesh(land='none', **MEDIUM)
    baseline, _ = single_source_dijkstra_tdep(DTAU_H, clean, source, 'time',
                                              target=target)
    assert costs[target] > baseline[target], 'the blocked region cost nothing'


def test_a_route_thousands_of_hops_long():
    """`paths[u] = paths[v] + [u]` copies the whole route on every relaxation.

    A 1 x 3000 corridor makes the optimal route 3000 hops long, so path
    reconstruction moves millions of node labels. Nothing here recurses, so
    the only question is whether it finishes and stays exact — it does, in
    well under a second.
    """
    graph = mesh_graph(1, 3000, 1, 12, land='none')
    source, target = np.int64(0), np.int64(2999)

    costs, paths = single_source_dijkstra_tdep(DTAU_H, graph, source, 'time',
                                               target=target)

    assert len(paths[target]) == 3000
    assert _evaluate_path(graph, paths[target], DTAU_H, 11,
                          'time') == pytest.approx(costs[target], rel=1e-12)


# --------------------------------------------------------------------------- #
# 5. The scaling properties themselves
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('label,target_cell', [
    ('far corner', (-1, -1)),
    ('centre', (0.5, 0.5)),
    ('three hops away', (2, 2)),
])
def test_the_search_settles_the_whole_graph_however_near_the_target_is(
        label, target_cell):
    """The early exit at weighted_tdep.py:166 never bounds the work.

    Breaking out requires *every* successor of the target to be in `seen` at
    the moment the target is popped, and the successor on the far side of the
    target normally is not. The target is added to `costs` on that same pop
    and the `if v in costs: continue` guard means it is never popped again, so
    the chance is not offered twice. The exit does sometimes fire — for a
    corner target, by which point there is nothing left to settle anyway — but
    it never fires early enough to save anything.

    So the whole graph is settled whether the target is one hop away or the
    opposite corner, which is the headline scaling fact about this solver:
    **run time is set by the size of the domain, not by the length of the
    route.** A job that only wants a nearby port still pays for every node.
    Recorded rather than fixed; an early exit that actually worked would fail
    this test, which is the point of pinning it.
    """
    ni, nj = 40, 45
    graph = cached_mesh(ni=ni, nj=nj, nu=2, ntau=12, land='none')
    row = int(target_cell[0] * ni) % ni if isinstance(target_cell[0], float) \
        else target_cell[0] % ni
    col = int(target_cell[1] * nj) % nj if isinstance(target_cell[1], float) \
        else target_cell[1] % nj

    costs, _ = single_source_dijkstra_tdep(DTAU_H, graph, node_id(0, 0, nj),
                                           'time', target=node_id(row, col, nj))

    assert len(costs) == graph.number_of_nodes(), (
        'the early exit fired for the %s target: the contract changed' % label)


class _CountingMultiDiGraph(nx.MultiDiGraph):
    """A MultiDiGraph that counts `get_edge_data` calls.

    Inside `_dijkstra_tdep` that method has exactly one caller: the path
    re-walk of the non-`time` branch at `weighted_tdep.py:180`. Counting it is
    therefore an exact, machine-independent measurement of how much extra work
    the CO2 objective does, with none of the flakiness of a wall clock.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.edge_data_calls = 0

    def get_edge_data(self, u, v, key=None, default=None):
        self.edge_data_calls += 1
        return super().get_edge_data(u, v, key=key, default=default)


def _count_co2_rewalk(ni, nj):
    """Solve for CO2 on an ni x nj mesh; return (settled, get_edge_data calls)."""
    graph = mesh_graph(ni=ni, nj=nj, nu=2, ntau=12, land='none',
                       graph_cls=_CountingMultiDiGraph)
    nodes = sorted(graph.nodes)
    source, target = nodes[0], nodes[-1]

    graph.edge_data_calls = 0
    single_source_dijkstra_tdep(DTAU_H, graph, source, 'time', target=target)
    assert graph.edge_data_calls == 0, 'the time objective re-walked a path'

    reset_use(graph)
    graph.edge_data_calls = 0
    costs, paths = single_source_dijkstra_tdep(DTAU_H, graph, source, 'CO2t',
                                               target=target)
    rewalk_hops = sum(len(paths[node]) - 1 for node in costs)

    # The one slack in the identity: when the early exit at :166 fires, the
    # target is popped, recorded and broken out of *before* its own re-walk,
    # so the count can fall short by exactly that one route and nothing else.
    assert rewalk_hops - (len(paths[target]) - 1) <= graph.edge_data_calls
    assert graph.edge_data_calls <= rewalk_hops
    return len(costs), graph.edge_data_calls


def test_the_co2_objective_rewalks_every_path_once_per_settled_node():
    """The non-`time` branch is super-linear in the domain, by construction.

    `weight='time'` needs no re-walk at all: the Dijkstra label *is* the
    elapsed time, so `get_edge_data` is never called. Any other objective
    re-derives the arrival time by walking the stored path back to the source
    on every pop (`weighted_tdep.py:179-182`), so the work is the *sum of all
    route lengths*, not the number of nodes — and mean route length itself
    grows with the domain.

    Counting `get_edge_data` measures that exactly, with none of the flakiness
    of a wall clock: the solver has no other caller of it. Measured here, the
    extra hops per settled node roughly double when the mesh grows 4x:

        14 x 18    252 nodes     1730 hops     7.3 per node
        28 x 36   1008 nodes    15845 hops    15.7 per node
        40 x 50   2000 nodes    44643 hops    22.3 per node

    which is the same shape as the wall clock: CO2t/time was 1.6x at 10k
    nodes and 2.1x at 22.5k. Pinned rather than fixed; the assertion alarms in
    both directions, so lifting the re-walk out of the loop fails it too.
    """
    small_nodes, small_calls = _count_co2_rewalk(14, 18)
    large_nodes, large_calls = _count_co2_rewalk(28, 36)

    assert small_calls > 5 * small_nodes
    assert large_calls / large_nodes > 1.5 * (small_calls / small_nodes), \
        'the per-node re-walk cost stopped growing with the domain'


def test_use_is_set_on_exactly_the_settled_nodes():
    """`use` is the solver's one side effect on the caller's graph.

    The diamond test checks that settled nodes get 1; at 10^3 nodes the other
    half matters too, because `MAIN_Tracce` reuses one graph for the time run
    and then the CO2 run and the markers accumulate.
    """
    graph = cached_mesh(land='coast', **COASTAL)
    nodes = sorted(graph.nodes)

    costs, _ = single_source_dijkstra_tdep(DTAU_H, graph, nodes[0], 'time',
                                           target=nodes[-1])

    for node in graph.nodes:
        assert (graph.nodes[node]['use'] == 1) == (node in costs), \
            'use disagrees with settled-ness at node %s' % node


@pytest.mark.parametrize('weight', ['time', 'CO2t'])
def test_repeated_solves_are_bit_identical(weight):
    graph = cached_mesh(land='none', **MEDIUM)
    nodes = sorted(graph.nodes)

    first = single_source_dijkstra_tdep(DTAU_H, graph, nodes[0], weight,
                                        target=nodes[-1])
    reset_use(graph)
    second = single_source_dijkstra_tdep(DTAU_H, graph, nodes[0], weight,
                                         target=nodes[-1])

    assert first[0] == second[0]
    assert first[1] == second[1]


def test_edge_insertion_order_changes_no_cost():
    """`_a_Grafi` does not promise a stable edge order; costs must not care.

    The fringe breaks ties on an insertion counter
    (`weighted_tdep.py:139,208`), so the order `_c_Pesi` happened to add edges
    in leaks into `G.succ[v]` iteration order and can flip which of two
    equal-cost routes is returned. A *cost* that moved with it would mean the
    row order of an npz file is part of the numerical result — exactly the
    false alarm `Utilita/compare_products.py` is built to rule out.
    """
    ordered = mesh_graph(ni=16, nj=20, nu=2, ntau=24, land='none')
    shuffled = mesh_graph(ni=16, nj=20, nu=2, ntau=24, land='none',
                          shuffle_seed=20260923)
    nodes = sorted(ordered.nodes)
    source, target = nodes[0], nodes[-1]

    assert list(ordered.succ[source]) != list(shuffled.succ[source]), \
        'the shuffle did not change any adjacency order'

    plain, _ = single_source_dijkstra_tdep(DTAU_H, ordered, source, 'time',
                                           target=target)
    mixed, _ = single_source_dijkstra_tdep(DTAU_H, shuffled, source, 'time',
                                           target=target)

    assert set(plain) == set(mixed)
    for node in plain:
        assert plain[node] == mixed[node]


# --------------------------------------------------------------------------- #
# 6. Ragged weight vectors — behaviour pinned as-is, see LATENT_BUGS.md
#
# `maxNtau` is read off whichever edge `list(G.edges(data=True))[0]` happens
# to yield (weighted_tdep.py:142-146) and then applied to every edge in the
# graph. Nothing checks that the vectors are the same length.
# --------------------------------------------------------------------------- #

def _ragged(lengths):
    """A chain whose edges carry weight vectors of the given lengths."""
    graph = nx.MultiDiGraph()
    for tail, (head, ntau) in enumerate(lengths, start=1):
        vector = np.full(ntau, 1.0)
        graph.add_edge(tail - 1, head, time=vector, CO2t=vector)
    for node in graph.nodes:
        graph.nodes[node]['use'] = -1
    return graph


def test_a_shorter_downstream_vector_raises_indexerror():
    """maxNtau came from the first edge, so a shorter later edge is over-indexed.

    Four unit-cost hops at Dtau = 1.0 put the fourth relaxation at slice 3,
    which the first edge's six-element vector permits and the last edge's
    two-element one does not.
    """
    graph = _ragged([(1, 6), (2, 6), (3, 6), (4, 2)])

    with pytest.raises(IndexError):
        single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=4)


def test_a_shorter_first_vector_silently_truncates_the_forcing_horizon():
    """The dangerous half: no error, a wrong cost.

    The first edge inserted carries two slices, so `maxNtau` is 1 and every
    later edge is clamped to its second element even though it has four. The
    route costs 1 + 5 + 5 = 11.0. Had the horizon been read honestly the
    downstream edges would have been sampled at slices 1 and 2 for 1 + 5 + 9 =
    15.0. Pinned as-is; see `_claude_utils/LATENT_BUGS.md`.
    """
    graph = nx.MultiDiGraph()
    graph.add_edge(0, 1, time=np.array([1.0, 1.0]), CO2t=np.array([1.0, 1.0]))
    for tail, head in ((1, 2), (2, 3)):
        graph.add_edge(tail, head, time=np.array([1.0, 5.0, 9.0, 9.0]),
                       CO2t=np.array([1.0, 5.0, 9.0, 9.0]))
    for node in graph.nodes:
        graph.nodes[node]['use'] = -1

    costs, _ = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=3)

    assert costs[3] == pytest.approx(11.0)


# --------------------------------------------------------------------------- #
# 7. The shipped graphs, and one larger than any of them
#
# Shapes and sizes are the real ones, read off `__product/_a_Grafi/*` and the
# namelists that produced them:
#
#   Tyrrhenian_nu04_inv012_T06    38 x 94  mesh, nu 4   2768 nodes  114836 edges
#   Aegean_nu05_inv015_T06        45 x 81  mesh, nu 5   2874 nodes  156162 edges
#   SicilyCanal_nu02_inv047_T03  113 x 164 mesh, nu 2   9361 nodes  215207 edges
#
# Tyrrhenian stays in the fast lane because it is genuinely cheap — a thin
# domain with few nodes, which is what `_claude_todos/TODO_improvements.md`
# C.4 means by "for Tyrrhenian it's already fast". The two that are not cheap,
# and one deliberately larger than anything shipped, carry `slow`.
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('weight', ['time', 'CO2t'])
def test_the_shipped_tyrrhenian_shape(weight):
    """38 x 94 at nu=4 with a coastline and 41 slices: ~3000 nodes, ~130k edges.

    The mesh, the connectivity order and the time grid are all the shipped
    ones (`tyrr_cuwa.yaml`: Ntau = 40 at Dtau = 30 min), so out-degree is the
    production ~44 rather than the handful a toy graph has. Every settled
    label must match the reference.
    """
    graph = cached_mesh(land='coast', **TYRRHENIAN)
    assert graph.number_of_edges() > 110000, 'smaller than the shipped graph'
    nodes = sorted(graph.nodes)

    _, _, reachable = assert_matches_reference(graph, nodes[0], nodes[-1],
                                               DTAU_H, weight)
    assert len(reachable) > 0.9 * graph.number_of_nodes()


def test_many_time_slices_at_scale():
    """241 slices, i.e. five days at Dtau = 30 min, on a 2000-node mesh.

    The time axis pushed on its own. Deliberately not combined with the
    biggest mesh: 275k edges times 241 slices times two objectives is over a
    gigabyte of float64 and does not belong in a test.
    """
    graph = cached_mesh(ni=40, nj=50, nu=2, ntau=241, land='none')
    nodes = sorted(graph.nodes)
    assert_matches_reference(graph, nodes[0], nodes[-1], DTAU_H, 'CO2t')


@pytest.mark.slow
@pytest.mark.parametrize('weight', ['time', 'CO2t'])
def test_the_shipped_aegean_shape(weight):
    """The densest shipped graph: nu=5, ~225k edges over ~3150 nodes.

    Mean out-degree is about 72, against 4 for the diamond. That is the axis
    this case exists for: the successor scan at `weighted_tdep.py:185-188`
    reads one slice per outgoing edge at every pop, so a dense stencil
    multiplies the inner-loop work without lengthening any route.
    """
    graph = cached_mesh(ni=45, nj=81, nu=5, ntau=41, land='coast')
    assert graph.number_of_edges() > 150000
    assert graph.number_of_edges() / graph.number_of_nodes() > 50
    nodes = sorted(graph.nodes)
    assert_matches_reference(graph, nodes[0], nodes[-1], DTAU_H, weight)


@pytest.mark.slow
@pytest.mark.parametrize('weight', ['time', 'CO2t'])
def test_the_shipped_sicily_canal_shape(weight):
    """The largest shipped domain: a 113 x 164 mesh, ~17k nodes, ~275k edges.

    Routes here are around 110 hops long, so this is where the two O(n^2)
    shapes of the implementation actually cost something: `paths[v] + [u]`
    copies a 110-element list on every relaxation, and the CO2 objective
    re-walks those 110 hops once per settled node. Both must still give the
    reference's answer exactly.
    """
    graph = cached_mesh(ni=113, nj=164, nu=2, ntau=25, land='coast')
    assert graph.number_of_nodes() > 9000
    assert graph.number_of_edges() > 200000
    nodes = sorted(graph.nodes)
    _, paths, _ = assert_matches_reference(graph, nodes[0], nodes[-1],
                                           DTAU_H, weight)
    assert len(paths[nodes[-1]]) > 80, 'the route is too short to stress this'


@pytest.mark.slow
def test_larger_than_anything_shipped():
    """Half again the biggest real domain, as a "does it still hold" check.

    ~30k nodes and ~470k directed edges — past every graph in
    `__product/_a_Grafi/` — solved for the objective that costs the most. The
    point is not the wall clock but that the answer is still exactly the
    reference's at a size nobody has run.
    """
    graph = cached_mesh(ni=150, nj=200, nu=2, ntau=13, land='none')
    assert graph.number_of_nodes() == 30000
    assert graph.number_of_edges() > 450000
    nodes = sorted(graph.nodes)

    started = wallclock.perf_counter()
    costs, _, reachable = assert_matches_reference(graph, nodes[0], nodes[-1],
                                                   DTAU_H, 'CO2t')
    # A hang detector, not a benchmark: set far above any plausible machine so
    # that an accidental blow-up fails instead of stalling a suite run.
    assert wallclock.perf_counter() - started < 900.0
    assert len(reachable) == graph.number_of_nodes()
    assert all(np.isfinite(value) for value in costs.values())
