"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for _d_Tracce/geodetic_computation.py and _d_Tracce/get_envField.py.

`gdt_compute` produces the least-distance (GDT) reference route that every
saving is measured against; it is a plain static Dijkstra over a scalar
'weight' attribute, unlike the time-dependent search used for OPT routes.

`trackEnvFields` samples the environmental fields along an already-chosen
route. It converts the per-node `taus` (slice start, in minutes) back into a
column index and then applies the same meteo/nautical convention chain as the
voyage plan. Both are pure given their inputs.
"""
import networkx as nx
import numpy as np
import pytest
from munch import munchify

from Utilita.angular_utils import angleShift180, angleSwapToFrom, planarGridDirections
from _d_Tracce import geodetic_computation
from _d_Tracce.geodetic_computation import gdt_compute
from _d_Tracce.get_envField import trackEnvFields


DTAU_MIN = 60.0


def _dist_graph(edges):
    graph = nx.MultiDiGraph()
    for (tail, head), weight in edges.items():
        graph.add_edge(tail, head, weight=weight)
    for node in graph.nodes:
        graph.nodes[node]['use'] = -1
    return graph


# --------------------------------------------------------------------------- #
# gdt_compute
# --------------------------------------------------------------------------- #

def test_gdt_compute_returns_cumulative_distance_along_the_shortest_path():
    graph = _dist_graph({
        (0, 1): 1.0, (1, 3): 1.0,
        (0, 2): 5.0, (2, 3): 5.0,
    })

    path, distance = gdt_compute(None, graph, 0, 3, write_iso_table=False)

    assert path == [0, 1, 3]
    assert distance == pytest.approx([0.0, 1.0, 2.0])


def test_gdt_compute_casts_string_node_ids_to_int():
    """Production feeds `gdt_compute` *string* node ids — `gdt_plot` wraps
    `get_node_ID` in `str(...)` — and the path must come back as `int`, since
    downstream code indexes arrays with it.

    The graph is deliberately built with string labels: with int labels the
    `[int(x) for x in ...]` cast in `gdt_compute` is unobservable, and the
    assertion holds whether or not the cast is there.
    """
    graph = _dist_graph({('0', '1'): 1.0, ('1', '2'): 1.0})

    path, distance = gdt_compute(None, graph, '0', '2', write_iso_table=False)

    assert path == [0, 1, 2]
    assert all(isinstance(node, int) for node in path)
    # the distances stay keyed by the original labels, so they must still align
    assert distance == pytest.approx([0.0, 1.0, 2.0])


def test_gdt_compute_raises_when_the_arrival_is_unreachable():
    graph = _dist_graph({(0, 1): 1.0, (2, 3): 1.0})

    with pytest.raises(Exception, match="couldn't reach arrival node"):
        gdt_compute(None, graph, 0, 3, write_iso_table=False)


def test_gdt_compute_writes_the_isolines_table_when_asked(monkeypatch):
    calls = []
    monkeypatch.setattr(geodetic_computation, 'writeIsolinesTable',
                        lambda *args: calls.append(args))
    graph = _dist_graph({(0, 1): 2.0})

    gdt_compute('namelist-stub', graph, 0, 1, write_iso_table=True)

    assert len(calls) == 1
    assert calls[0][0] == 'namelist-stub'
    assert calls[0][2] == 'dist'


# --------------------------------------------------------------------------- #
# trackEnvFields
# --------------------------------------------------------------------------- #

def _forcing(wave=0, current=0, wind=0):
    return munchify({
        'forcing': {'wave': wave, 'current': current, 'wind': wind},
        'timeGrid': {'Dtau': DTAU_MIN},
    })


def test_all_forcings_off_returns_nan_placeholders():
    taus = [0.0, DTAU_MIN, 2 * DTAU_MIN]

    out = trackEnvFields(_forcing(), [0, 1], taus, None, None, None,
                         [10.0, 20.0, 'NaN'])

    for column in out:
        assert list(column) == ['NaN'] * len(taus)


def test_wave_fields_are_sampled_at_the_column_implied_by_tau():
    """tau is a slice start in minutes; the column is tau / Dtau."""
    hs_in = {
        'Hs': np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]),
        'Th_w': np.array([[100.0, 200.0, 300.0], [110.0, 210.0, 310.0]]),
        'gamma_a': np.array([[5.0, 6.0, 7.0], [15.0, 16.0, 17.0]]),
    }
    taus = [0.0, 2 * DTAU_MIN, 2 * DTAU_MIN]

    hs, th_wave, gamma_a, *_ = trackEnvFields(
        _forcing(wave=1), [0, 1], taus, hs_in, None, None,
        [10.0, 20.0, 'NaN'])

    # edge 0 at column 0, edge 1 at column 2
    assert hs[:2] == pytest.approx([1.0, 30.0])
    assert th_wave[:2] == pytest.approx([100.0, 310.0])
    assert gamma_a[:2] == pytest.approx([5.0, 17.0])
    assert hs[-1] == 'NaN'


def test_true_wave_direction_takes_precedence_over_th_w():
    hs_in = {
        'Hs': np.array([[1.0, 1.0]]),
        'Th_w': np.array([[100.0, 100.0]]),
        'psiTrue': np.array([[42.0, 42.0]]),
        'gamma_a': np.array([[5.0, 5.0]]),
    }

    _, th_wave, *_ = trackEnvFields(
        _forcing(wave=1), [0], [0.0, 0.0], hs_in, None, None, [10.0, 'NaN'])

    assert th_wave[0] == pytest.approx(42.0)


def test_string_sentinel_forcing_is_treated_as_absent():
    """A stage that produced nothing passes a string, not an array."""
    out = trackEnvFields(_forcing(wave=1, current=1, wind=1), [0],
                         [0.0, 0.0], 'NaN', 'NaN', 'NaN', [10.0, 'NaN'])

    for column in out:
        assert list(column) == ['NaN', 'NaN']


def test_current_components_drive_magnitude_and_relative_angle():
    crt = {
        'curr_parall': np.array([[3.0, 0.0]]),
        'curr_cross': np.array([[4.0, 0.0]]),
    }
    COG = [90.0, 'NaN']

    (_, _, _, wCro, wPar, crtMagn, psi_w, gamma_w,
     _, _, _) = trackEnvFields(_forcing(current=1), [0], [0.0, 0.0],
                               None, crt, None, COG)

    assert wPar[0] == pytest.approx(3.0)
    assert wCro[0] == pytest.approx(4.0)
    assert crtMagn[0] == pytest.approx(5.0)

    expected_psi = planarGridDirections(np.array([3.0]), np.array([4.0]))
    assert psi_w[0] == pytest.approx(expected_psi[0])
    expected_gamma = angleShift180(
        angleSwapToFrom((expected_psi - np.array([90.0])) % 360))
    assert gamma_w[0] == pytest.approx(expected_gamma[0])
    assert crtMagn[-1] == 'NaN'


def test_wind_fields_are_sampled_per_edge_and_column():
    wind = {
        'wind_dir': np.array([[270.0, 280.0], [90.0, 100.0]]),
        'wind_magn': np.array([[12.0, 13.0], [5.0, 6.0]]),
        'psi_rel': np.array([[30.0, 40.0], [50.0, 60.0]]),
    }
    taus = [0.0, DTAU_MIN, DTAU_MIN]

    (*_, windDir, gamma_i, windMagn) = trackEnvFields(
        _forcing(wind=1), [0, 1], taus, None, None, wind,
        [10.0, 20.0, 'NaN'])

    assert windDir[:2] == pytest.approx([270.0, 100.0])
    assert windMagn[:2] == pytest.approx([12.0, 6.0])
    assert gamma_i[:2] == pytest.approx([30.0, 60.0])


def test_every_column_has_one_entry_per_node():
    """len(taus) entries: one per node, the last being the arrival sentinel."""
    hs_in = {
        'Hs': np.ones((3, 2)),
        'Th_w': np.ones((3, 2)),
        'gamma_a': np.ones((3, 2)),
    }
    taus = [0.0, 0.0, 0.0, 0.0]

    out = trackEnvFields(_forcing(wave=1), [0, 1, 2], taus, hs_in, None, None,
                         [10.0, 20.0, 30.0, 'NaN'])

    for column in out:
        assert len(column) == len(taus)
