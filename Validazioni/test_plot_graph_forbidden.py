"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


`_e_Visualizzazioni/mapBase.py:forbidden_area_geometries`, the layer `graph_show` draws by
default whenever the Grafi namelist declares one -- and, since the loader moved to `mapBase`,
the layer the four product maps of `MAIN_Visualizzazioni` draw as well.

The polygons are why a graph has holes in it, so a plot drawn without them
invites the reader to call the hole a bug -- and a path that is declared in the
namelist but missing from disk has to SAY so, because `_a_Grafi/gen_edge.py:187`
skips the filter in exactly that case and a graph built then carries no pruning
at all. A warning nobody can make fire is not a warning, which is what the
`caplog` assertions below are for.

The shapefiles are written into `tmp_path` rather than read from `__data/`:
the 2026-09-09 audit took the suite off the developer's disk and it stays off.
"""
import logging
import os

import pytest

geopandas = pytest.importorskip('geopandas')

import munch
from shapely.geometry import Polygon

from _e_Visualizzazioni.mapBase import forbidden_area_geometries

# A square in the Ligurian Sea, in the +/-180 / degrees-north convention every
# shipped forbidden-area file uses.
SQUARE = Polygon([(9.5, 42.5), (10.5, 42.5), (10.5, 43.5), (9.5, 43.5)])


def _data_root(tmp_path, monkeypatch):
    """Point `get_path('data')` at `tmp_path`, trailing separator included.

    `forbidden_area_geometries` spells the path as `get_path('data') + '/' +
    rel_path`, character for character the way `_a_Grafi/gen_edge.py:164` does.
    """
    from _e_Visualizzazioni import mapBase

    monkeypatch.setattr(mapBase, 'get_path',
                        lambda *a, **k: str(tmp_path) + os.sep)
    return tmp_path


def _write_shapefile(tmp_path, rel_path, geometries, crs='EPSG:4326'):
    path = tmp_path / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    geopandas.GeoDataFrame({'id': list(range(len(geometries)))},
                           geometry=list(geometries), crs=crs).to_file(path)
    return path


def _namelist(rel_path):
    return munch.munchify({'forbidden_area_polygon': rel_path})


def test_a_declared_polygon_is_read_in_lon_lat(tmp_path, monkeypatch):
    _data_root(tmp_path, monkeypatch)
    _write_shapefile(tmp_path, 'forbidden_area/one.shp', [SQUARE])

    geometries = forbidden_area_geometries(_namelist('forbidden_area/one.shp'))

    assert len(geometries) == 1
    assert geometries[0].bounds == pytest.approx((9.5, 42.5, 10.5, 43.5))


def test_a_projected_file_comes_back_in_degrees(tmp_path, monkeypatch):
    """cartopy is handed `crs=PlateCarree()`, so anything else must be converted
    first or the polygon lands in the Gulf of Guinea."""
    _data_root(tmp_path, monkeypatch)
    projected = geopandas.GeoSeries([SQUARE], crs='EPSG:4326').to_crs('EPSG:3857')
    _write_shapefile(tmp_path, 'forbidden_area/merc.shp', list(projected),
                     crs='EPSG:3857')

    geometries = forbidden_area_geometries(_namelist('forbidden_area/merc.shp'))

    assert len(geometries) == 1
    assert geometries[0].bounds == pytest.approx((9.5, 42.5, 10.5, 43.5), abs=1e-6)


@pytest.mark.parametrize('declared', ['', '   ', None])
def test_a_namelist_without_a_polygon_draws_nothing_and_says_nothing(
        declared, tmp_path, monkeypatch, caplog):
    """The common case: no layer, and above all no warning. `template_Grafi.yaml`
    leaves the key blank, which `yaml.BaseLoader` reads as `''`."""
    _data_root(tmp_path, monkeypatch)

    with caplog.at_level(logging.WARNING, logger='visir'):
        assert forbidden_area_geometries(_namelist(declared)) == []

    assert not caplog.records


def test_a_key_the_namelist_omits_entirely_is_not_an_error(tmp_path, monkeypatch):
    """A logged or hand-written namelist need not carry the key at all."""
    _data_root(tmp_path, monkeypatch)

    assert forbidden_area_geometries(munch.munchify({})) == []


def test_a_polygon_declared_but_missing_from_disk_warns(tmp_path, monkeypatch, caplog):
    """The case the user asked to be told about. `_a_Grafi` skips the filter
    here too, so the graph being plotted may carry no pruning whatsoever."""
    _data_root(tmp_path, monkeypatch)

    with caplog.at_level(logging.WARNING, logger='visir'):
        assert forbidden_area_geometries(_namelist('forbidden_area/gone.shp')) == []

    message = '\n'.join(record.message for record in caplog.records)
    assert 'gone.shp' in message
    assert 'not on disk' in message


def test_an_unreadable_file_warns_instead_of_raising(tmp_path, monkeypatch, caplog):
    """`graph_show` must still produce its figure: the layer is optional."""
    _data_root(tmp_path, monkeypatch)
    junk = tmp_path / 'forbidden_area' / 'junk.shp'
    junk.parent.mkdir(parents=True, exist_ok=True)
    junk.write_text('not a shapefile')

    with caplog.at_level(logging.WARNING, logger='visir'):
        assert forbidden_area_geometries(_namelist('forbidden_area/junk.shp')) == []

    assert 'could not be read' in '\n'.join(r.message for r in caplog.records)


def test_a_feature_row_whose_geometry_was_deleted_is_skipped(tmp_path, monkeypatch,
                                                             caplog):
    """`gen_edge.py:171` -- deleting a geometry in QGIS leaves the row behind.
    The plot skips it exactly as the pipeline does, rather than drawing a void."""
    _data_root(tmp_path, monkeypatch)
    _write_shapefile(tmp_path, 'forbidden_area/holed.shp', [SQUARE, None])

    with caplog.at_level(logging.WARNING, logger='visir'):
        geometries = forbidden_area_geometries(_namelist('forbidden_area/holed.shp'))

    assert len(geometries) == 1
    assert 'Skipping 1 empty polygon' in '\n'.join(r.message for r in caplog.records)


def test_a_file_with_no_usable_geometry_at_all_draws_nothing(tmp_path, monkeypatch,
                                                             caplog):
    _data_root(tmp_path, monkeypatch)
    _write_shapefile(tmp_path, 'forbidden_area/empty.shp', [None, None])

    with caplog.at_level(logging.WARNING, logger='visir'):
        assert forbidden_area_geometries(_namelist('forbidden_area/empty.shp')) == []

    assert 'No valid polygon left' in '\n'.join(r.message for r in caplog.records)


def test_plot_graph_utils_still_exposes_the_loader():
    """`graph_show` and its module are the loader's original home; the name is kept there as
    a re-export so a caller (or a reader following the git history) is not sent hunting."""
    from _e_Visualizzazioni import mapBase, plot_graph_utils

    assert plot_graph_utils.forbidden_area_geometries is mapBase.forbidden_area_geometries


# --------------------------------------------------------------------------- #
# through the real `read_namelist`, on the tracked fixture namelists
#
# Everything above hands the loader a hand-built Munch. That skips the merge in
# `Utilita/read_namelists.py:170-184`, which is what turns a key the job namelist never
# mentions into the `''` the loader tests for -- the production shape of the user's third
# clause. `in_fixture_repo` chdirs into a root built only from tracked fixtures, so this one
# reads a real YAML file without reading the developer's disk.
#
# The declared-but-MISSING branch had a second case here, reading the DFDS
# `adri_mCd_TKIT_lowres` graph fixture. That fixture was withdrawn along with the
# rest of the DFDS material; the branch itself is still pinned by
# `test_a_polygon_declared_but_missing_from_disk_warns` above, which builds the
# namelist directly, and no other tracked fixture declares a polygon.
# --------------------------------------------------------------------------- #

def test_a_grafi_namelist_that_omits_the_key_stays_silent(in_fixture_repo, caplog):
    """`fixtures/namelists/_a_Grafi/Tyrrhenian.yaml` has no `forbidden_area_polygon` line at
    all; the template merge supplies `''`. This is the shipped tyrr job, and the figure it
    produces must carry no layer AND no warning."""
    from Utilita.read_namelists import read_namelist

    with caplog.at_level(logging.WARNING, logger='visir'):
        assert forbidden_area_geometries(read_namelist('Tyrrhenian', 'Grafi')) == []

    assert not caplog.records
