"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Pin the offline basemap and the style file.

`GUI/core/basemap.py` and `GUI/core/style.py` are the two modules the harbour
app reaches (`GUI/core/utils.py:48,134`), and between them they decide what
land the map draws and what it looks like. A regression here leaves the map with no
coastline or with the wrong one -- which the app reports as a caption rather
than as a failure, so this file is the only place it is caught.

**The window is padded, and the padding is not slack.** A map is asked for a
bounding box but always draws a little beyond it, so clipping the coastline at
exactly the box strokes the cut edge as a shoreline straight across the land.
`test_the_window_is_padded_so_a_short_pan_still_shows_land` is the guard.

**A dateline domain is two windows, not one.** No shapefile polygon exceeds
180, so a single box spanning the meridian keeps only the eastern half.
`test_a_dateline_domain_is_cut_into_two_windows` pins the split.

The coastline fixtures are GeoJSON written into `tmp_path`, never the real
`__data/` files: `__data` holds only READMEs in a fresh clone, so a test
reading them would pass here and fail there -- and the suite may not skip.
"""

import json
import os

import pytest

from GUI.core import basemap as B
from GUI.core import style as S


# --------------------------------------------------------------------------- #
# The style file
# --------------------------------------------------------------------------- #

def test_the_shipped_style_file_parses_and_matches_the_defaults():
    """`GUI/core/map_style.yaml` is the documentation of the defaults; drift is a bug."""
    assert os.path.exists(S.STYLE_FILE)
    assert S.load_style() == S.merge(S.DEFAULTS, S.load_style())


def test_a_partial_style_file_keeps_every_other_default(tmp_path):
    path = tmp_path / 'only_one.yaml'
    path.write_text('editor:\n  own_box: "#ff0000"\n', encoding='utf-8')
    style = S.load_style(str(path))
    assert style['editor']['own_box'] == '#ff0000'
    assert style['editor']['graph_box'] == S.DEFAULTS['editor']['graph_box']
    assert style['basemap']['tiles'] == S.DEFAULTS['basemap']['tiles']


def test_a_broken_style_file_falls_back_rather_than_stopping_the_app(tmp_path):
    path = tmp_path / 'broken.yaml'
    path.write_text('editor: [this is not: a mapping\n', encoding='utf-8')
    assert S.load_style(str(path)) == S.DEFAULTS


def test_a_missing_style_file_is_the_defaults(tmp_path):
    assert S.load_style(str(tmp_path / 'absent.yaml')) == S.DEFAULTS


def test_an_unknown_objective_gets_a_grey_fallback():
    look = S.route_style(S.DEFAULTS, 'nope')
    assert look['colour'] == '#888888' and look['label'] == 'nope'


# --------------------------------------------------------------------------- #
# The offline coastline
# --------------------------------------------------------------------------- #

def test_the_tolerance_grows_with_the_domain():
    """A fixed tolerance is too fine across an ocean and too coarse in a bay."""
    narrow = B.adaptive_tolerance((35, 37, -6, 0), 0.02)
    wide = B.adaptive_tolerance((14, 62, 110, 260), 0.02)
    assert narrow == 0.02 and wide > narrow * 5
    assert B.adaptive_tolerance((0, 1, 0, 1), 0) == 0.0, 'zero keeps every vertex'


def test_the_window_is_padded_so_a_short_pan_still_shows_land():
    lat_min, lat_max, lon_min, lon_max = B.padded_box((34, 46, 12, 30), pad=5)
    assert (lat_min, lat_max, lon_min, lon_max) == (29.0, 51.0, 7.0, 35.0)


@pytest.mark.parametrize('lon_min,lon_max,expected', [
    (170.0, -170.0, (162.0, 198.0)),      # the dateline pair, widened
    (110.0, 260.0, (102.0, 268.0)),       # 0-360, already ascending
    (182.0, 200.0, (174.0, 208.0)),       # east of the dateline
])
def test_a_reversed_longitude_pair_is_widened_never_swapped(lon_min, lon_max, expected):
    """Swapping asks for the complement: 340 degrees instead of 20.

    That is how the Pacific domain came back with the Atlantic's coastline,
    and how `170 -> -170` came back with the whole world's.
    """
    assert B.padded_box((0, 10, lon_min, lon_max), pad=8)[2:] == expected


def test_the_padded_window_cannot_leave_the_poles():
    assert B.padded_box((-88, 89, 0, 1), pad=10)[:2] == (-90.0, 90.0)


@pytest.mark.parametrize('lon_min,lon_max,windows', [
    (12, 30, 1),        # ordinary
    (110, 260, 2),      # 0-360, crosses the antimeridian
    (-74, -3, 1),
])
def test_a_dateline_domain_is_cut_into_two_windows(lon_min, lon_max, windows):
    """No shapefile polygon exceeds 180, so one wide box would miss half."""
    assert len(B._windows(lon_min, lon_max)) == windows


def test_shift_to_frame_moves_the_whole_collection_by_one_turn():
    """One turn for the collection, never `unwrap_near` per vertex.

    A coastline piece can be wider than 180 degrees; unwrapping its vertices
    one at a time would fold the far end back on itself and tear the polygon.
    """
    wide = {'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'properties': {},
         'geometry': {'type': 'LineString',
                      'coordinates': [[-170.0, 0.0], [0.0, 0.0], [170.0, 0.0]]}}]}
    moved = B.shift_to_frame(wide, 200.0)
    assert moved['features'][0]['geometry']['coordinates'] == [
        [190.0, 0.0], [360.0, 0.0], [530.0, 0.0]]
    # Already in the anchor's frame: returned untouched, no copy churn.
    assert B.shift_to_frame(wide, 0.0) is wide
    # And nothing it is handed can make it raise.
    assert B.shift_to_frame(None, 10.0) is None
    assert B.shift_to_frame({'type': 'FeatureCollection', 'features': []}, 10.0)


def test_the_land_layer_degrades_to_a_note_rather_than_raising(tmp_path,
                                                               monkeypatch):
    """`__data/shoreline/` is a download: a fresh clone has only its README.

    A note on the map, never a traceback.
    """
    monkeypatch.setattr('Utilita.pathDefinition.get_path',
                        lambda key, *a, **k: str(tmp_path))
    missing = B.land_geojson('nowhere/x.shp', (34, 46, 12, 30))
    assert not missing and 'does not exist' in missing.note
    assert 'Natural Earth' in missing.note, 'the note must say what to download'
    assert not B.land_geojson('', (34, 46, 12, 30)), 'no shoreline configured'


def test_the_coastline_is_clipped_and_counted(tmp_path, monkeypatch):
    monkeypatch.setattr('Utilita.pathDefinition.get_path',
                        lambda key, *a, **k: str(tmp_path))
    inside = square(13, 35, size=2)
    outside = square(150, 60, size=2)
    write_geojson(tmp_path, 'land.geojson', [inside, outside])
    land = B.land_geojson('land.geojson', (34, 46, 12, 30), simplify=0)
    assert land and land.vertices > 0
    lons = [point[0]
            for feature in land.geojson['features']
            for ring in feature['geometry']['coordinates']
            for point in ring]
    assert max(lons) < 100, 'the far polygon should have been cut away'


# --------------------------------------------------------------------------- #
# Shared helpers -- a GeoJSON stand-in for the shapefile
# --------------------------------------------------------------------------- #

def write_geojson(directory, name, polygons):
    """A GeoJSON `__data/` stand-in -- geopandas reads it without a shapefile driver."""
    features = [{'type': 'Feature', 'properties': {'id': index},
                 'geometry': geometry}
                for index, geometry in enumerate(polygons)]
    path = os.path.join(directory, name)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump({'type': 'FeatureCollection', 'features': features}, handle)
    return path


def square(lon, lat, size=1.0):
    return {'type': 'Polygon',
            'coordinates': [[[lon, lat], [lon + size, lat], [lon + size, lat + size],
                             [lon, lat + size], [lon, lat]]]}


# --------------------------------------------------------------------------- #
# Saying the shoreline is missing, rather than drawing an empty rectangle
# --------------------------------------------------------------------------- #

def test_a_present_shoreline_is_no_complaint():
    """The shipped configuration, on a checkout that has the download."""
    if not os.path.exists(B.shoreline_path('shoreline/ne_10m_land/ne_10m_land.shp')):
        # A fresh clone has only the README; then the status must say so and
        # name Natural Earth, which is what the other cases here check.
        assert B.shoreline_status('shoreline/ne_10m_land/ne_10m_land.shp')
        return
    assert B.shoreline_status('shoreline/ne_10m_land/ne_10m_land.shp') == ''


@pytest.mark.parametrize('relative,expected', [
    ('', 'basemap.shoreline'),                       # not configured
    ('shoreline/absent/absent.shp', 'does not exist'),
])
def test_a_missing_shoreline_says_what_is_wrong(relative, expected):
    status = B.shoreline_status(relative)
    assert expected in status
    assert status.endswith('.')


def test_the_note_on_the_map_names_natural_earth_and_the_folder():
    """`no coastline drawn` alone told nobody what to do about it."""
    note = B.land_geojson('shoreline/absent/absent.shp', (39, 46, 12, 20)).note
    assert 'Natural Earth' in note
    assert '__data/shoreline/ne_10m_land/' in note
    assert B.SHORELINE_URL in note
    assert 'GUI/core/map_style.yaml' in note


def test_the_status_and_the_land_layer_agree():
    """One source of truth: `land_geojson` refuses exactly when status does."""
    for relative in ('', 'shoreline/absent/absent.shp',
                     'shoreline/ne_10m_land/ne_10m_land.shp'):
        problem = B.shoreline_status(relative)
        land = B.land_geojson(relative, (39.0, 46.0, 12.0, 20.0))
        assert bool(problem) == (not land), relative


# --------------------------------------------------------------------------- #
# The vertex budget, and why islands have to go with the detail
# --------------------------------------------------------------------------- #

def _speckled_world(directory):
    """One continent and 1500 specks -- Natural Earth's shape, in miniature.

    The specks are the point. `shape.simplify(preserve_topology=True)` will
    not collapse a ring below four points, so a coastline of many tiny parts
    has a vertex FLOOR that no tolerance can get under: the real
    `ne_10m_land` sits near 38000 vertices at every tolerance from 0.02 to
    4.6 degrees. Turning the tolerance up alone therefore costs detail and
    saves nothing, which is why the budget drops parts as well as vertices.
    """
    write_geojson(directory, 'land.geojson',
                  [square(-40.0, -20.0, size=40.0)]
                  + [square(-170.0 + 0.2 * n, 10.0 + 0.05 * (n % 7), size=0.05)
                     for n in range(1500)])


def test_the_budget_drops_the_parts_too_small_to_draw_at_its_tolerance(
        tmp_path, monkeypatch):
    monkeypatch.setattr('Utilita.pathDefinition.get_path',
                        lambda key, *a, **k: str(tmp_path))
    _speckled_world(tmp_path)

    land = B.land_geojson('land.geojson', (-60.0, 60.0, -175.0, 25.0),
                          simplify=0.02, pad=0.0)
    assert land, land.note
    assert land.vertices <= B.MAX_VERTICES, land.vertices
    # The continent is still there: the filter drops what cannot be drawn at
    # the tolerance in use, not whatever is convenient.
    lons = B._lons(land.geojson)
    assert min(lons) <= -39.0 and max(lons) >= -1.0


def test_a_part_bigger_than_the_tolerance_square_is_always_kept(tmp_path,
                                                               monkeypatch):
    """The filter is scaled to the tolerance, so it never outruns it.

    At a tight tolerance almost nothing qualifies -- which is what keeps a
    small domain, i.e. every real one, looking as it did: the Adriatic loses
    5% of its vertices and not one of its islands.
    """
    monkeypatch.setattr('Utilita.pathDefinition.get_path',
                        lambda key, *a, **k: str(tmp_path))
    write_geojson(tmp_path, 'land.geojson',
                  [square(13.0, 35.0, size=0.05), square(13.5, 35.5, size=2.0)])

    land = B.land_geojson('land.geojson', (34.0, 40.0, 12.0, 18.0), simplify=0.02)
    assert land.vertices <= B.MAX_VERTICES
    assert len(land.geojson['features']) == 2, 'the speck was dropped anyway'


def test_the_shapefile_is_parsed_once_however_many_windows_are_cut(tmp_path,
                                                                  monkeypatch):
    """`webapp/server/cache.memoize` keys on the DOMAIN, enough while there was one.

    The `_a_Grafi` page asks for two windows -- its own and the whole world --
    and `gpd.read_file` on `ne_10m_land` is ~4 s, so the page used to open in
    eight. The parse belongs one level in from the clip.
    """
    monkeypatch.setattr('Utilita.pathDefinition.get_path',
                        lambda key, *a, **k: str(tmp_path))
    write_geojson(tmp_path, 'land.geojson', [square(13, 35, size=2)])
    B._read_shapes.cache_clear()

    B.land_geojson('land.geojson', (34, 40, 12, 18), simplify=0)
    B.land_geojson('land.geojson', B.WORLD, simplify=0, pad=0.0)
    assert B._read_shapes.cache_info().misses == 1
    assert B._read_shapes.cache_info().hits == 1

    # A replaced shapefile is still picked up: the stat is in the key.
    write_geojson(tmp_path, 'land.geojson',
                  [square(13, 35, size=2), square(15, 36, size=1)])
    B.land_geojson('land.geojson', (34, 40, 12, 18), simplify=0)
    assert B._read_shapes.cache_info().misses == 2


def test_dropping_small_parts_keeps_the_shape_it_is_given():
    from shapely.geometry import MultiPolygon, box

    big, speck = box(0.0, 0.0, 10.0, 10.0), box(20.0, 20.0, 20.1, 20.1)
    both = MultiPolygon([big, speck])
    assert B._drop_small_parts(both, 1.0).equals(big)
    assert B._drop_small_parts(both, 0.0001).equals(both)
    assert B._drop_small_parts(speck, 1.0) is None
    # A single polygon big enough is returned untouched, not rewrapped.
    assert B._drop_small_parts(big, 1.0) is big
