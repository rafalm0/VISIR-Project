"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


`_e_Visualizzazioni/plot_graph_utils.py:least_distance_voyageplan`, the layer
`graph_show` draws when asked for `plot_least_distance`.

Two things here are load-bearing and neither is obvious from reading the call:

  * the glob is RECURSIVE, because the track tree has two shapes. `MAIN_Tracce.py:157-160`
    writes `<run>/<vessel>__P<NNN>__F<forcing>/<port_str>/<YYYYMMDD_HHMM>/`, four levels
    down, but the analytic benchmarks write straight into `<run>/`. A non-recursive
    `*/dist*voyageplan.json` -- the form `bundles.py:48` uses -- silently sees only the
    shallow half, which on the shipped products means Alboran and SicilyCanal vanish.
  * the glob is SORTED, because bare glob order is filesystem order. "The first route
    found" has to mean the same thing twice running, or the figure is not reproducible.

The shipped products are never touched: `get_path` is redirected at `tmp_path` the way
`test_plot_graph_forbidden.py` does it, so the suite stays off the developer's disk.
"""
import json
import logging
import os

import pytest

pytest.importorskip('geopandas')  # plot_graph_utils imports it at module scope

from _e_Visualizzazioni.plot_graph_utils import least_distance_voyageplan

# The two real layouts, from `__product/_d_Tracce/` as shipped.
SHALLOW = 'Techy_curr'
DEEP = os.path.join('alboran_benchmark', 'unige_First_367__P000__Fcu-wi',
                    '36.09905N-0.1E_35.95565N-5.43658E', '20230608_1800')


def _tracks_root(tmp_path, monkeypatch):
    """Point `get_path('tracce', ...)` at `tmp_path`.

    The real one appends the graph name; the helper only ever joins onto what it is
    handed, so a lambda that ignores its arguments is a faithful enough stand-in.
    """
    from _e_Visualizzazioni import plot_graph_utils

    monkeypatch.setattr(plot_graph_utils, 'get_path',
                        lambda *a, **k: str(tmp_path) + os.sep)
    return tmp_path


def _write_voyageplan(tmp_path, rel_dir, coords, name='dist_voyageplan.json'):
    """A voyageplan carrying only what `read_voyageplan` needs to yield lon/lat."""
    keys = ('waypoint_ID', 'ISO_date', 'SOG', 'HDG', 'COG', 'Load', 'cumDist', 'cumTime',
            'cumCO2', 'CO2rate', 'delta', 'Hs', 'Th_wave', 'psi_a', 'gamma_a', 'delta_a',
            'wind_dir', 'psi_i', 'gamma_i', 'delta_i', 'wind_magn', 'w_parallel',
            'w_cross', 'crtMagn', 'psi_w', 'gamma_w', 'delta_w')
    waypoints = [dict({k: None for k in keys}, waypoint_ID=i, lon=lon, lat=lat)
                 for i, (lon, lat) in enumerate(coords)]
    path = tmp_path / rel_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(waypoints), encoding='utf-8')
    return path


def test_a_route_one_level_down_is_found(tmp_path, monkeypatch):
    """The analytic-benchmark layout: straight into the run folder."""
    _tracks_root(tmp_path, monkeypatch)
    _write_voyageplan(tmp_path, SHALLOW, [(-44.99, 5.02), (-43.79, 3.02)])

    route = least_distance_voyageplan('ignored')

    assert route is not None
    assert list(route['lon']) == [-44.99, -43.79]
    assert list(route['lat']) == [5.02, 3.02]


def test_a_route_four_levels_down_is_found(tmp_path, monkeypatch):
    """The `MAIN_Tracce` layout. This is the case a non-recursive glob loses, and
    it is the majority of the shipped products, not an exotic corner."""
    _tracks_root(tmp_path, monkeypatch)
    _write_voyageplan(tmp_path, DEEP, [(-0.08, 36.08), (-5.42, 35.92)])

    route = least_distance_voyageplan('ignored')

    assert route is not None
    assert list(route['lat']) == [36.08, 35.92]


def test_the_first_of_several_is_chosen_and_the_choice_is_stable(tmp_path, monkeypatch):
    """Alboran ships four `dist_` plans across two runs and two forcings, so "the
    first one" is a real choice. Sorted, it is the lexicographically first path --
    reproducible, and something the reader of the figure can check against the console."""
    _tracks_root(tmp_path, monkeypatch)
    _write_voyageplan(tmp_path, os.path.join('bbb_run', 'x'), [(2.0, 2.0)])
    _write_voyageplan(tmp_path, os.path.join('aaa_run', 'x'), [(1.0, 1.0)])
    _write_voyageplan(tmp_path, 'ccc_run', [(3.0, 3.0)])

    first = least_distance_voyageplan('ignored')
    again = least_distance_voyageplan('ignored')

    assert first['file'].endswith(os.path.join('aaa_run', 'x', 'dist_voyageplan.json'))
    assert first['file'] == again['file']


def test_a_least_time_route_is_not_mistaken_for_a_least_distance_one(tmp_path, monkeypatch):
    """`time_`/`CO2t_` plans sit in the same folder. Only `dist_` is this layer."""
    _tracks_root(tmp_path, monkeypatch)
    _write_voyageplan(tmp_path, SHALLOW, [(1.0, 1.0)], name='time_voyageplan.json')
    _write_voyageplan(tmp_path, SHALLOW, [(2.0, 2.0)], name='CO2t_voyageplan.json')

    assert least_distance_voyageplan('ignored') is None


def test_a_graph_that_was_never_routed_warns_and_draws_nothing(tmp_path, monkeypatch, caplog):
    """The case the user asked to be told about: no route is an ordinary outcome for a
    graph nobody has run Tracce on, so it must degrade to a warning and a missing layer,
    never an exception -- and the warning has to name the folder that was searched, or it
    tells the reader nothing they can act on."""
    _tracks_root(tmp_path, monkeypatch)

    with caplog.at_level(logging.WARNING, logger='visir'):
        assert least_distance_voyageplan('ignored') is None

    assert len(caplog.records) == 1
    assert str(tmp_path) in caplog.records[0].getMessage()


def test_a_malformed_voyageplan_warns_instead_of_raising(tmp_path, monkeypatch, caplog):
    """A truncated JSON must not take the whole figure down with it."""
    _tracks_root(tmp_path, monkeypatch)
    path = tmp_path / SHALLOW / 'dist_voyageplan.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[{"lon": 1.0, "lat":', encoding='utf-8')

    with caplog.at_level(logging.WARNING, logger='visir'):
        assert least_distance_voyageplan('ignored') is None

    assert caplog.records


def test_an_empty_voyageplan_draws_nothing(tmp_path, monkeypatch, caplog):
    """`graph_show` indexes the first waypoint for the departure star, so an empty
    route would raise IndexError there rather than here."""
    _tracks_root(tmp_path, monkeypatch)
    _write_voyageplan(tmp_path, SHALLOW, [])

    with caplog.at_level(logging.WARNING, logger='visir'):
        assert least_distance_voyageplan('ignored') is None

    assert caplog.records


def test_a_route_of_nothing_but_nulls_draws_nothing(tmp_path, monkeypatch, caplog):
    """`read_voyageplan` maps a JSON null to np.nan. A route with no finite waypoint
    left would scatter its star at (nan, nan), which vanishes without raising -- so it
    is rejected here, where it can still say why."""
    _tracks_root(tmp_path, monkeypatch)
    _write_voyageplan(tmp_path, SHALLOW, [(None, None), (None, None)])

    with caplog.at_level(logging.WARNING, logger='visir'):
        assert least_distance_voyageplan('ignored') is None

    assert caplog.records
