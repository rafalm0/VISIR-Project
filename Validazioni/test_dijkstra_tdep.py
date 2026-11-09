"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for the time-dependent Dijkstra in _d_Tracce/weighted_tdep.py.

This is the core of the route optimisation: `_dijkstra_tdep` differs from a
textbook Dijkstra in that each edge carries a *vector* of weights, one per
time slice, and the element used when relaxing an edge is chosen from the
cumulative travel time already accumulated at the edge's tail node:

    weight == 'time'  ->  t_idx = min(maxNtau, int(d // Dtau))
    weight != 'time'  ->  the label is not a time, so the path back to the
                          source is re-walked to recover the cumulative time

`min(maxNtau, ...)` is the persistence-of-environmental-conditions hypothesis:
past the last available forcing field, the last one keeps being used.

The module imports nothing but stdlib + networkx + numpy, so every test here
builds its own MultiDiGraph and touches no namelist, no product directory and
no file on disk.
"""
import networkx as nx
import numpy as np
import pytest

from _d_Tracce.weighted_tdep import _dijkstra_tdep, single_source_dijkstra_tdep


# Constant vectors: whichever slice is picked, the answer is the same.
def _flat(value, ntau=3):
    return [float(value)] * ntau


# --------------------------------------------------------------------------- #
# 1. Equivalence with a trusted implementation when time-dependence is inert
# --------------------------------------------------------------------------- #

def test_constant_weights_match_networkx(tdep_graph):
    """With constant weight vectors the fork must agree with networkx."""
    scalar_edges = {
        (0, 1): 1.0, (0, 2): 4.0, (1, 2): 2.0,
        (1, 3): 7.0, (2, 4): 3.0, (3, 4): 1.0,
    }
    graph = tdep_graph({edge: {'time': _flat(w), 'CO2t': _flat(w)}
                        for edge, w in scalar_edges.items()})

    reference = nx.DiGraph()
    for (tail, head), w in scalar_edges.items():
        reference.add_edge(tail, head, time=w)
    expected_cost, expected_path = nx.single_source_dijkstra(
        reference, 0, target=4, weight='time')

    costs, paths = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=4)

    assert costs[4] == pytest.approx(expected_cost)
    assert paths[4] == expected_path


# --------------------------------------------------------------------------- #
# 2. Time-dependence actually changes the chosen route
# --------------------------------------------------------------------------- #

def test_time_dependence_changes_the_optimal_path(diamond_graph):
    """The branch that is cheapest at t_idx=0 must lose once time advances.

    Upper (0-1-3) is cheaper on the first slice, but by the time node 1 is
    reached the solver has advanced into slice 1, where edge 1->3 is
    expensive. A solver that ignored the cumulative time and always read
    element 0 would return the upper branch at cost 2.0.
    """
    graph = diamond_graph(
        edge_0_1={'time': [1.0, 1.0, 1.0], 'CO2t': _flat(1.0)},
        edge_1_3={'time': [1.0, 100.0, 1.0], 'CO2t': _flat(1.0)},
        edge_0_2={'time': [2.0, 2.0, 2.0], 'CO2t': _flat(1.0)},
        edge_2_3={'time': [1.0, 1.0, 1.0], 'CO2t': _flat(1.0)},
    )

    costs, paths = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=3)

    assert paths[3] == [0, 2, 3], 'time-dependent indexing was not applied'
    assert costs[3] == pytest.approx(3.0)


# --------------------------------------------------------------------------- #
# 3. The t_idx map is a floor division, not a rounding
# --------------------------------------------------------------------------- #

def test_t_idx_floors_rather_than_rounds(diamond_graph):
    """d/Dtau = 0.6 must select slice 0; round() would select slice 1."""
    graph = diamond_graph(
        edge_0_1={'time': [0.6, 0.6, 0.6], 'CO2t': _flat(1.0)},
        edge_1_3={'time': [10.0, 20.0, 30.0], 'CO2t': _flat(1.0)},
        edge_0_2={'time': _flat(500.0), 'CO2t': _flat(1.0)},
        edge_2_3={'time': _flat(500.0), 'CO2t': _flat(1.0)},
    )

    costs, _ = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=3)

    assert costs[3] == pytest.approx(0.6 + 10.0)


def test_t_idx_boundary_is_inclusive_of_the_next_slice(diamond_graph):
    """d exactly equal to Dtau belongs to slice 1, not slice 0."""
    graph = diamond_graph(
        edge_0_1={'time': [1.0, 1.0, 1.0], 'CO2t': _flat(1.0)},
        edge_1_3={'time': [10.0, 20.0, 30.0], 'CO2t': _flat(1.0)},
        edge_0_2={'time': _flat(500.0), 'CO2t': _flat(1.0)},
        edge_2_3={'time': _flat(500.0), 'CO2t': _flat(1.0)},
    )

    costs, _ = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=3)

    assert costs[3] == pytest.approx(1.0 + 20.0)


# --------------------------------------------------------------------------- #
# 4. Persistence hypothesis: clamp at the last available slice
# --------------------------------------------------------------------------- #

def test_persistence_clamps_at_the_last_slice(diamond_graph):
    """Cumulative time past the forcing horizon reuses the final field.

    Node 1 is reached at d=5.0 with Dtau=1.0, i.e. nominal slice 5, while
    only slices 0 and 1 exist. Without min(maxNtau, ...) this would raise
    IndexError instead of holding the last field.
    """
    graph = diamond_graph(
        edge_0_1={'time': [5.0, 5.0], 'CO2t': _flat(1.0, 2)},
        edge_1_3={'time': [10.0, 7.0], 'CO2t': _flat(1.0, 2)},
        edge_0_2={'time': [500.0, 500.0], 'CO2t': _flat(1.0, 2)},
        edge_2_3={'time': [500.0, 500.0], 'CO2t': _flat(1.0, 2)},
    )

    costs, paths = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=3)

    assert paths[3] == [0, 1, 3]
    assert costs[3] == pytest.approx(5.0 + 7.0)


# --------------------------------------------------------------------------- #
# 5. A non-time objective still indexes by cumulative TIME
# --------------------------------------------------------------------------- #

def test_co2_objective_indexes_by_cumulative_time_not_by_its_own_label(
        diamond_graph):
    """weight='CO2t': the label is emissions, the index must come from time.

    Upper reaches node 1 with 1.0 t of CO2 but 2.0 h elapsed -> slice 2.
    Lower reaches node 2 with 2.0 t but only 0.5 h elapsed -> slice 0.
    Indexing by the CO2 label instead would make the upper branch win
    (51.0 vs 302.0); indexing by time makes the lower branch win.
    """
    graph = diamond_graph(
        edge_0_1={'time': [2.0, 2.0, 2.0], 'CO2t': [1.0, 1.0, 1.0]},
        edge_1_3={'time': [1.0, 1.0, 1.0], 'CO2t': [5.0, 50.0, 500.0]},
        edge_0_2={'time': [0.5, 0.5, 0.5], 'CO2t': [2.0, 2.0, 2.0]},
        edge_2_3={'time': [1.0, 1.0, 1.0], 'CO2t': [3.0, 30.0, 300.0]},
    )

    costs, paths = single_source_dijkstra_tdep(1.0, graph, 0, 'CO2t', target=3)

    assert paths[3] == [0, 2, 3], 'CO2 search indexed by its own label'
    assert costs[3] == pytest.approx(2.0 + 3.0)


# --------------------------------------------------------------------------- #
# 6-7. Degenerate targets
# --------------------------------------------------------------------------- #

def test_source_equal_to_target_short_circuits(diamond_graph):
    graph = diamond_graph(
        edge_0_1={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_1_3={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_0_2={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_2_3={'time': _flat(1.0), 'CO2t': _flat(1.0)},
    )

    costs, paths = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=0)

    assert costs == {0: 0}
    assert paths == {0: [0]}


def test_unreachable_target_is_absent_from_paths(tdep_graph):
    """This KeyError is what pathInfo.selectOpt turns into 'No path found.'"""
    graph = tdep_graph({
        (0, 1): {'time': _flat(1.0), 'CO2t': _flat(1.0)},
        (2, 3): {'time': _flat(1.0), 'CO2t': _flat(1.0)},
    })

    costs, paths = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=3)

    assert 3 not in paths
    assert 3 not in costs
    with pytest.raises(KeyError):
        paths[3]


# --------------------------------------------------------------------------- #
# 8. Non-finite / missing edge weights are skipped, never propagated
# --------------------------------------------------------------------------- #

def test_nan_weighted_edge_is_not_traversed(diamond_graph):
    """A NaN edge delay must not become a NaN route cost."""
    graph = diamond_graph(
        edge_0_1={'time': [np.nan, np.nan, np.nan], 'CO2t': _flat(1.0)},
        edge_1_3={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_0_2={'time': _flat(2.0), 'CO2t': _flat(1.0)},
        edge_2_3={'time': _flat(2.0), 'CO2t': _flat(1.0)},
    )

    costs, paths = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=3)

    assert paths[3] == [0, 2, 3]
    assert costs[3] == pytest.approx(4.0)
    assert 1 not in costs


def test_none_weight_element_is_skipped(tdep_graph):
    """`cost is None` guards a None *element* inside an object-dtype vector."""
    graph = tdep_graph({
        (0, 2): {'time': _flat(5.0), 'CO2t': _flat(1.0)},
        (2, 3): {'time': _flat(1.0), 'CO2t': _flat(1.0)},
    })
    graph.add_edge(0, 1, time=np.array([None, None, None], dtype=object),
                   CO2t=np.asarray(_flat(1.0)))
    graph.add_edge(1, 3, time=np.asarray(_flat(0.001)),
                   CO2t=np.asarray(_flat(1.0)))

    costs, paths = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=3)

    assert paths[3] == [0, 2, 3]
    assert costs[3] == pytest.approx(6.0)
    assert 1 not in costs


def test_edge_missing_the_objective_attribute_raises(tdep_graph):
    """An edge with no vector for this objective crashes, it is not skipped.

    `cost[0].get(weight)[t_idx]` subscripts before the `if cost is None`
    guard is reached, so the guard never fires for a *missing* attribute.
    Pinned as-is; see LATENT_BUGS.md (weighted_tdep.py:188).
    """
    graph = tdep_graph({
        (0, 1): {'time': _flat(1.0), 'CO2t': _flat(1.0)},
        (0, 2): {'time': _flat(5.0), 'CO2t': _flat(1.0)},
        (2, 3): {'time': _flat(1.0), 'CO2t': _flat(1.0)},
    })
    graph.add_edge(1, 3, CO2t=np.asarray(_flat(1.0)))

    with pytest.raises(TypeError):
        single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=3)


# --------------------------------------------------------------------------- #
# 9. Documented side effect on the input graph
# --------------------------------------------------------------------------- #

def test_visited_nodes_are_marked_use_1(diamond_graph):
    """_e_Visualizzazioni relies on 'use' being set on every settled node."""
    graph = diamond_graph(
        edge_0_1={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_1_3={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_0_2={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_2_3={'time': _flat(1.0), 'CO2t': _flat(1.0)},
    )
    assert all(graph.nodes[n]['use'] == -1 for n in graph.nodes)

    costs, _ = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=3)

    for node in costs:
        assert graph.nodes[node]['use'] == 1


# --------------------------------------------------------------------------- #
# 10. Only multi-edge key 0 is ever read
# --------------------------------------------------------------------------- #

def test_only_multiedge_key_zero_is_used(diamond_graph):
    """A cheaper parallel edge at key 1 is invisible to the solver.

    Documented limitation, not a wish: `_dijkstra_tdep` hard-codes
    `cost[0].get(weight)`, so production graphs must keep one edge per
    ordered node pair.
    """
    graph = diamond_graph(
        edge_0_1={'time': _flat(10.0), 'CO2t': _flat(1.0)},
        edge_1_3={'time': _flat(10.0), 'CO2t': _flat(1.0)},
        edge_0_2={'time': _flat(50.0), 'CO2t': _flat(1.0)},
        edge_2_3={'time': _flat(50.0), 'CO2t': _flat(1.0)},
    )
    graph.add_edge(0, 1, key=1, time=np.asarray(_flat(0.001)),
                   CO2t=np.asarray(_flat(0.001)))

    costs, _ = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=3)

    assert costs[3] == pytest.approx(20.0)


# --------------------------------------------------------------------------- #
# 11. Termination requires the target's successors to have been seen
# --------------------------------------------------------------------------- #

def test_search_continues_past_target_until_its_successors_are_seen(tdep_graph):
    """Popping the target is not sufficient to stop (weighted_tdep.py:166)."""
    graph = tdep_graph({
        (0, 3): {'time': _flat(1.0), 'CO2t': _flat(1.0)},
        (3, 4): {'time': _flat(1.0), 'CO2t': _flat(1.0)},
    })

    costs, paths = single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=3)

    assert costs[3] == pytest.approx(1.0)
    # 4 is a successor of the target, so it was relaxed before the break
    assert 4 in costs
    assert paths[4] == [0, 3, 4]


# --------------------------------------------------------------------------- #
# 12. Predecessor mode
# --------------------------------------------------------------------------- #

def test_predecessor_mode_returns_pred_and_costs(diamond_graph):
    """_dijkstra_tdep(pred=...) returns (pred, costs) instead of (costs, paths)."""
    graph = diamond_graph(
        edge_0_1={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_1_3={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_0_2={'time': _flat(5.0), 'CO2t': _flat(1.0)},
        edge_2_3={'time': _flat(5.0), 'CO2t': _flat(1.0)},
    )

    pred, costs = _dijkstra_tdep(1.0, graph, 0, None, 'time',
                                 pred={0: []}, target=3)

    assert costs[3] == pytest.approx(2.0)
    assert pred[3] == [1]
    assert pred[1] == [0]


def test_equal_cost_predecessors_are_accumulated(tdep_graph):
    """Ties append to pred rather than replacing it."""
    graph = tdep_graph({
        (0, 1): {'time': _flat(1.0), 'CO2t': _flat(1.0)},
        (0, 2): {'time': _flat(1.0), 'CO2t': _flat(1.0)},
        (1, 3): {'time': _flat(1.0), 'CO2t': _flat(1.0)},
        (2, 3): {'time': _flat(1.0), 'CO2t': _flat(1.0)},
    })

    pred, costs = _dijkstra_tdep(1.0, graph, 0, None, 'time',
                                 pred={0: []}, target=3)

    assert costs[3] == pytest.approx(2.0)
    assert sorted(pred[3]) == [1, 2]


# --------------------------------------------------------------------------- #
# Behaviour pinned as-is; see LATENT_BUGS.md
# --------------------------------------------------------------------------- #

def test_target_none_raises_despite_the_signature_allowing_it(diamond_graph):
    """`target=None` is accepted by the signature but fails at G.neighbors.

    Pinned so the day someone fixes it, this test tells them the contract
    changed. See LATENT_BUGS.md (weighted_tdep.py:144).
    """
    graph = diamond_graph(
        edge_0_1={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_1_3={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_0_2={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_2_3={'time': _flat(1.0), 'CO2t': _flat(1.0)},
    )

    with pytest.raises(nx.NetworkXError):
        single_source_dijkstra_tdep(1.0, graph, 0, 'time', target=None)


def test_cutoff_is_accepted_and_ignored(diamond_graph):
    """`cutoff` is part of the signature but never consulted."""
    graph = diamond_graph(
        edge_0_1={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_1_3={'time': _flat(1.0), 'CO2t': _flat(1.0)},
        edge_0_2={'time': _flat(5.0), 'CO2t': _flat(1.0)},
        edge_2_3={'time': _flat(5.0), 'CO2t': _flat(1.0)},
    )

    costs, _ = single_source_dijkstra_tdep(1.0, graph, 0, 'time',
                                           target=3, cutoff=0.5)

    assert costs[3] == pytest.approx(2.0)
