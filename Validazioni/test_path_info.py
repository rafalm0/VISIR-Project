"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for _d_Tracce/pathInfo.py.

`selectOpt` is the wrapper the pipeline actually calls: it dispatches on
`namelist.opt_routine`, runs the solver, and then walks the returned path a
second time to accumulate transit time and a secondary variable (CO2).

Only `opt_routine == 0` with `Tdep == 1` is exercised here, because that is the
only branch the shipped configuration reaches -- `opt_routine` is hard-coded to
0 in every namelist. Branches 1-7 are dead and carry known defects; they are
recorded in LATENT_BUGS.md rather than tested.

`writeIsolinesTable` is stubbed out: it reads the graph .npz and writes
IsolinesTable.csv, neither of which exists in a unit-test context.
"""
import networkx as nx
import numpy as np
import pytest
from munch import munchify

from _d_Tracce import pathInfo
from _d_Tracce.pathInfo import findCost, pathLabel, selectOpt
from _d_Tracce.weighted_tdep import single_source_dijkstra_tdep


DTAU_MIN = 60.0
DTAU_HOURS = DTAU_MIN / 60.0


@pytest.fixture
def no_isolines(monkeypatch):
    """Capture writeIsolinesTable calls instead of touching the filesystem."""
    calls = []
    monkeypatch.setattr(pathInfo, 'writeIsolinesTable',
                        lambda *args: calls.append(args))
    return calls


def _namelist(Dtau=DTAU_MIN, opt_routine=0, Tdep=1):
    return munchify({
        'opt_routine': opt_routine,
        'Tdep': Tdep,
        'timeGrid': {'Dtau': Dtau},
    })


def _graph(edge_attrs):
    graph = nx.MultiDiGraph()
    for (tail, head), attrs in edge_attrs.items():
        graph.add_edge(tail, head,
                       **{k: np.asarray(v, dtype=float)
                          for k, v in attrs.items()})
    for node in graph.nodes:
        graph.nodes[node]['use'] = -1
    return graph


# --------------------------------------------------------------------------- #
# findCost / pathLabel
# --------------------------------------------------------------------------- #

def test_find_cost_sums_the_weight_attribute_along_a_path():
    graph = nx.DiGraph()
    graph.add_edge(0, 1, weight=2.0)
    graph.add_edge(1, 2, weight=3.5)

    assert findCost(graph, [0, 1, 2]) == pytest.approx(5.5)


def test_find_cost_of_a_single_node_path_is_zero():
    graph = nx.DiGraph()
    graph.add_edge(0, 1, weight=2.0)

    assert findCost(graph, [0]) == 0


def test_path_label_marks_every_node_on_the_route():
    graph = _graph({(0, 1): {'time': [1.0]}, (1, 2): {'time': [1.0]}})

    pathLabel(graph, [0, 1, 2])

    assert [graph.nodes[n]['use'] for n in (0, 1, 2)] == [0, 0, 0]


# --------------------------------------------------------------------------- #
# selectOpt on the live branch
# --------------------------------------------------------------------------- #

def test_select_opt_returns_the_time_dependent_optimum(no_isolines):
    graph = _graph({
        (0, 1): {'time': [1.0, 1.0, 1.0], 'CO2t': [1.0, 1.0, 1.0]},
        (1, 3): {'time': [1.0, 100.0, 1.0], 'CO2t': [1.0, 1.0, 1.0]},
        (0, 2): {'time': [2.0, 2.0, 2.0], 'CO2t': [2.0, 2.0, 2.0]},
        (2, 3): {'time': [1.0, 1.0, 1.0], 'CO2t': [3.0, 3.0, 3.0]},
    })

    cumTimes, cumVar2, path, elapsed = selectOpt(
        _namelist(), graph, 'time', 0, 3, Var2='CO2t', disable_prints=True)

    assert path == [0, 2, 3]
    assert cumTimes == pytest.approx([0.0, 2.0, 3.0])
    assert cumVar2 == pytest.approx([0.0, 2.0, 5.0])
    assert elapsed >= 0.0


def test_select_opt_writes_the_isolines_table(no_isolines):
    graph = _graph({
        (0, 1): {'time': [1.0, 1.0], 'CO2t': [1.0, 1.0]},
        (1, 3): {'time': [1.0, 1.0], 'CO2t': [1.0, 1.0]},
        (0, 2): {'time': [9.0, 9.0], 'CO2t': [1.0, 1.0]},
        (2, 3): {'time': [9.0, 9.0], 'CO2t': [1.0, 1.0]},
    })

    selectOpt(_namelist(), graph, 'time', 0, 3, disable_prints=True)

    assert len(no_isolines) == 1
    namelist_arg, cost_dict, optim_obj = no_isolines[0]
    assert optim_obj == 'time'
    assert cost_dict[3] == pytest.approx(2.0)


def test_select_opt_labels_the_chosen_route(no_isolines):
    graph = _graph({
        (0, 1): {'time': [1.0, 1.0], 'CO2t': [1.0, 1.0]},
        (1, 3): {'time': [1.0, 1.0], 'CO2t': [1.0, 1.0]},
        (0, 2): {'time': [9.0, 9.0], 'CO2t': [1.0, 1.0]},
        (2, 3): {'time': [9.0, 9.0], 'CO2t': [1.0, 1.0]},
    })

    _, _, path, _ = selectOpt(_namelist(), graph, 'time', 0, 3,
                              disable_prints=True)

    assert [graph.nodes[n]['use'] for n in path] == [0, 0, 0]


def test_select_opt_without_var2_returns_nan_column(no_isolines):
    graph = _graph({
        (0, 1): {'time': [1.0, 1.0], 'CO2t': [1.0, 1.0]},
        (1, 3): {'time': [1.0, 1.0], 'CO2t': [1.0, 1.0]},
        (0, 2): {'time': [9.0, 9.0], 'CO2t': [1.0, 1.0]},
        (2, 3): {'time': [9.0, 9.0], 'CO2t': [1.0, 1.0]},
    })

    _, cumVar2, _, _ = selectOpt(_namelist(), graph, 'time', 0, 3,
                                 Var2=None, disable_prints=True)

    assert all(np.isnan(value) for value in cumVar2)


def test_select_opt_reports_no_path_found(no_isolines):
    """An unreachable target degrades to NaN rather than raising."""
    graph = _graph({
        (0, 1): {'time': [1.0, 1.0], 'CO2t': [1.0, 1.0]},
        (2, 3): {'time': [1.0, 1.0], 'CO2t': [1.0, 1.0]},
    })

    cumTimes, cumVar2, path, _ = selectOpt(
        _namelist(), graph, 'time', 0, 3, disable_prints=True)

    assert np.isnan(cumTimes[0])
    assert np.isnan(cumVar2[0])
    assert np.isnan(path[0])


def test_select_opt_clamps_the_column_past_the_forcing_horizon(no_isolines):
    """maxIdx clamping mirrors the solver's persistence hypothesis."""
    graph = _graph({
        (0, 1): {'time': [5.0, 5.0], 'CO2t': [1.0, 2.0]},
        (1, 3): {'time': [100.0, 7.0], 'CO2t': [1.0, 3.0]},
        (0, 2): {'time': [500.0, 500.0], 'CO2t': [1.0, 1.0]},
        (2, 3): {'time': [500.0, 500.0], 'CO2t': [1.0, 1.0]},
    })

    cumTimes, cumVar2, path, _ = selectOpt(
        _namelist(), graph, 'time', 0, 3, Var2='CO2t', disable_prints=True)

    assert path == [0, 1, 3]
    assert cumTimes == pytest.approx([0.0, 5.0, 12.0])
    # second hop read at the clamped column 1, not at a non-existent column 5
    assert cumVar2 == pytest.approx([0.0, 1.0, 4.0])


# --------------------------------------------------------------------------- #
# The invariant: the re-walk must reproduce the solver's own label
# --------------------------------------------------------------------------- #

# any value > 2 makes the upper branch lose and reads the same slices,
# so the three original values drove one identical code path
@pytest.mark.parametrize('slow_slice', [1000.0])
def test_cumulative_time_matches_the_solver_cost(no_isolines, slow_slice):
    """selectOpt re-derives timeIdx independently of _dijkstra_tdep.

    Nothing in the production code forces these two to agree, yet a mismatch
    would mean the duration written to the voyage plan is not the duration the
    route was optimised for.
    """
    graph = _graph({
        (0, 1): {'time': [1.0, 1.0, 1.0], 'CO2t': [1.0, 1.0, 1.0]},
        (1, 3): {'time': [1.0, slow_slice, 1.0], 'CO2t': [1.0, 1.0, 1.0]},
        (0, 2): {'time': [2.0, 2.0, 2.0], 'CO2t': [1.0, 1.0, 1.0]},
        (2, 3): {'time': [1.0, 1.0, 1.0], 'CO2t': [1.0, 1.0, 1.0]},
    })

    costs, paths = single_source_dijkstra_tdep(
        DTAU_HOURS, graph, 0, 'time', target=3)

    cumTimes, _, path, _ = selectOpt(
        _namelist(), graph, 'time', 0, 3, disable_prints=True)

    assert path == paths[3]
    assert cumTimes[-1] == pytest.approx(costs[3])
