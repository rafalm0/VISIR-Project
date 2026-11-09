"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for _d_Tracce/get_trackMetrics.py.

`trackMetrics` walks an already-chosen route and accumulates transit time and
CO2 along it. To do that it re-derives the same cumulative-time -> column-index
map that `_dijkstra_tdep` used when it *picked* that route:

    col_idx = int((hrs2min * cumtimes[i]) // namelist.timeGrid.Dtau)

Note the units differ from the solver's: here `timeGrid.Dtau` is in minutes and
`cumtimes` in hours, whereas `_dijkstra_tdep` receives Dtau already converted to
hours (pathInfo.selectOpt divides by hrs2min). The two must agree all the same —
the last test in this file is the one that forces them to.
"""
import numpy as np
import pytest
from munch import munchify

from _d_Tracce.get_trackMetrics import inf2nan, trackMetrics
from _d_Tracce.weighted_tdep import single_source_dijkstra_tdep


DTAU_MIN = 60.0          # one-hour slices, expressed in minutes
DTAU_HOURS = DTAU_MIN / 60.0


def _namelist(tmp_path, Tdep=1, Dtau=DTAU_MIN):
    """Minimal stub carrying only what trackMetrics reads."""
    return munchify({
        'Tdep': Tdep,
        'timeGrid': {'Dtau': Dtau},
        'outDir': str(tmp_path) + '/',
    })


# --------------------------------------------------------------------------- #
# inf2nan
# --------------------------------------------------------------------------- #

def test_inf2nan_replaces_both_infinities():
    out = inf2nan([1.0, np.inf, -np.inf, 0.0])
    assert out[0] == 1.0
    assert np.isnan(out[1])
    assert np.isnan(out[2])
    assert out[3] == 0.0


def test_inf2nan_leaves_nan_untouched():
    out = inf2nan([np.nan, 2.0])
    assert np.isnan(out[0])
    assert out[1] == 2.0


# --------------------------------------------------------------------------- #
# Tdep == 0: the first column is used for every hop
# --------------------------------------------------------------------------- #

def test_static_mode_reads_only_column_zero(tmp_path):
    sh_delay = np.array([[1.0, 99.0, 99.0],
                         [2.0, 99.0, 99.0]])
    sh_CO2 = np.array([[10.0, 0.0, 0.0],
                       [20.0, 0.0, 0.0]])

    cumtimes, cumCO2, taus = trackMetrics(
        _namelist(tmp_path, Tdep=0), [0, 1], sh_delay, sh_CO2, 'time')

    assert list(cumtimes) == pytest.approx([0.0, 1.0, 3.0])
    assert list(cumCO2) == pytest.approx([0.0, 10.0, 30.0])
    assert list(taus) == pytest.approx([0.0, 0.0, 0.0])


# --------------------------------------------------------------------------- #
# Tdep == 1: the column advances with the accumulated time
# --------------------------------------------------------------------------- #

def test_time_dependent_mode_advances_the_column(tmp_path):
    """Hop 0 is read at column 0; it costs 1 h, so hop 1 is read at column 1."""
    sh_delay = np.array([[1.0, 500.0, 500.0],
                         [500.0, 2.0, 500.0]])
    sh_CO2 = np.array([[10.0, 0.0, 0.0],
                       [0.0, 20.0, 0.0]])

    cumtimes, cumCO2, taus = trackMetrics(
        _namelist(tmp_path), [0, 1], sh_delay, sh_CO2, 'time')

    assert list(cumtimes) == pytest.approx([0.0, 1.0, 3.0])
    assert list(cumCO2) == pytest.approx([0.0, 10.0, 30.0])
    # taus report the slice start in minutes
    assert list(taus) == pytest.approx([0.0, DTAU_MIN, 3 * DTAU_MIN])


def test_taus_step_only_once_the_cumulative_time_crosses_dtau(tmp_path):
    """A hop shorter than Dtau stays in slice 0; the tau column steps only when
    the accumulated time crosses Dtau.

    A single 0.5 h hop makes every tau 0.0, so that case on its own cannot
    distinguish "follows the cumulative time" from "always zero" — the second
    hop, which lands at 1.3 h, is what makes the assertion bite.
    """
    sh_delay = np.array([[0.5, 0.5, 0.5],
                         [0.8, 0.8, 0.8]])
    sh_CO2 = np.array([[1.0, 1.0, 1.0],
                       [2.0, 2.0, 2.0]])

    cumtimes, _, taus = trackMetrics(
        _namelist(tmp_path), [0, 1], sh_delay, sh_CO2, 'time')

    assert list(cumtimes) == pytest.approx([0.0, 0.5, 1.3])
    assert list(taus) == pytest.approx([0.0, 0.0, DTAU_MIN])


# --------------------------------------------------------------------------- #
# Persistence of the environmental state past the forcing horizon
# --------------------------------------------------------------------------- #

def test_persistence_clamps_and_writes_a_warning(tmp_path):
    """Running past the last column holds it and records a warning file."""
    sh_delay = np.array([[3.0, 3.0],
                         [100.0, 7.0]])
    sh_CO2 = np.array([[1.0, 1.0],
                       [0.0, 5.0]])

    cumtimes, cumCO2, taus = trackMetrics(
        _namelist(tmp_path), [0, 1], sh_delay, sh_CO2, 'time')

    # hop 0 at column 0 costs 3 h -> nominal column 3, clamped to 1
    assert list(cumtimes) == pytest.approx([0.0, 3.0, 10.0])
    assert list(cumCO2) == pytest.approx([0.0, 1.0, 6.0])
    # the clamped branch repeats the last tau instead of recomputing it
    assert taus[-1] == taus[-2]

    warning = tmp_path / 'warning.txt'
    assert warning.exists()
    assert 'persisting conditions' in warning.read_text(encoding='utf-8')


def test_no_warning_file_when_inside_the_forcing_horizon(tmp_path):
    sh_delay = np.array([[0.25, 0.25, 0.25]])
    sh_CO2 = np.array([[1.0, 1.0, 1.0]])

    trackMetrics(_namelist(tmp_path), [0], sh_delay, sh_CO2, 'time')

    assert not (tmp_path / 'warning.txt').exists()


# --------------------------------------------------------------------------- #
# A route that cannot be sailed
# --------------------------------------------------------------------------- #

def test_nan_delay_collapses_the_whole_track_to_nan(tmp_path):
    """This is what 'Least dist route not possible' looks like downstream."""
    sh_delay = np.array([[np.nan, np.nan, np.nan],
                         [1.0, 1.0, 1.0]])
    sh_CO2 = np.array([[1.0, 1.0, 1.0],
                       [1.0, 1.0, 1.0]])

    cumtimes, cumCO2, _ = trackMetrics(
        _namelist(tmp_path), [0, 1], sh_delay, sh_CO2, 'dist')

    assert all(np.isnan(value) for value in cumtimes)
    assert all(np.isnan(value) for value in cumCO2)


def test_infinite_delay_is_reported_as_nan(tmp_path):
    sh_delay = np.array([[np.inf, np.inf]])
    sh_CO2 = np.array([[1.0, 1.0]])

    cumtimes, _, _ = trackMetrics(
        _namelist(tmp_path), [0], sh_delay, sh_CO2, 'time')

    assert np.isnan(cumtimes[-1])


# --------------------------------------------------------------------------- #
# The invariant that matters: metrics must agree with the solver
# --------------------------------------------------------------------------- #

def test_track_metrics_reproduces_the_solver_cost(tmp_path):
    """trackMetrics and _dijkstra_tdep must index the same slices.

    Both walk the same route over the same sh_delay matrix, but they derive
    the column independently and in different units. A divergence here would
    mean the reported voyage duration does not match the duration the route
    was optimised for -- a silently wrong voyage plan.
    """
    # rows of sh_delay <-> graph edges
    edge_rows = [(0, 1), (1, 3), (0, 2), (2, 3)]
    sh_delay = np.array([
        [1.0, 1.0, 1.0],       # 0 -> 1
        [1.0, 100.0, 1.0],     # 1 -> 3, expensive once time has advanced
        [2.0, 2.0, 2.0],       # 0 -> 2
        [1.0, 1.0, 1.0],       # 2 -> 3
    ])
    sh_CO2 = np.ones_like(sh_delay)

    graph_edges = {edge: {'time': sh_delay[row], 'CO2t': sh_CO2[row]}
                   for row, edge in enumerate(edge_rows)}
    import networkx as nx
    graph = nx.MultiDiGraph()
    for (tail, head), attrs in graph_edges.items():
        graph.add_edge(tail, head, **attrs)
    for node in graph.nodes:
        graph.nodes[node]['use'] = -1

    costs, paths = single_source_dijkstra_tdep(
        DTAU_HOURS, graph, 0, 'time', target=3)
    path = paths[3]
    edge_idx = [edge_rows.index(hop) for hop in zip(path[:-1], path[1:])]

    cumtimes, _, _ = trackMetrics(
        _namelist(tmp_path), edge_idx, sh_delay, sh_CO2, 'time')

    assert cumtimes[-1] == pytest.approx(costs[3])
