"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Land for a map that asks no tile server for anything.

No `{z}/{x}/{y}` request is made anywhere, which is the whole point: a tile CDN
that answers with a "missing or expired token" page, or simply answers slowly,
makes every pan wait on the network. Panning and zooming are client-side and
stay fluid however heavy the page is, so once the tiles are gone the map is
fast -- and it works with the cable out.

What replaces them is one GeoJSON land layer, cut from the shoreline shapefile
`_a_Grafi` and `_e_Visualizzazioni` already use.

Three properties this module has to have, each learned the hard way:

  * **Clip once, to a padded box, and never again.** Re-cutting the coastline
    as the user pans costs a round trip per frame, and a front end that keys a
    component on the rendered map remounts it and throws the view back to where
    it started. The padding is what lets the user pan a little way out of the
    domain and still see land.
  * **Simplify.** The whole outline crosses the browser socket on every
    redraw. Around the Adriatic that is 12603 vertices raw and 4057 at
    a tolerance of 0.01 degrees -- 519 kB against 168 kB -- for a difference
    invisible at these zoom levels.
  * **Survive the file being absent.** `__data/shoreline/` is a download: the
    repository tracks its README and not the 6.8 MB shapefile, so a fresh
    checkout has no land at all. That is a map without a coastline, never a
    traceback.
"""

from __future__ import annotations

import functools
import os

__all__ = ['Land', 'land_geojson', 'shoreline_path', 'shoreline_status',
           'adaptive_tolerance', 'padded_box', 'shift_to_frame', 'translate',
           'WORLD', 'PAD', 'TARGET_SPAN', 'SHORELINE_URL', 'SHORELINE_HELP']

#: Where the shapefile comes from. `__data/` is gitignored, so a fresh clone
#: has the README and not the 6.8 MB of Natural Earth behind it.
SHORELINE_URL = ('https://www.naturalearthdata.com/downloads/'
                 '10m-physical-vectors/10m-land/')

#: Said in full wherever the coastline is found to be missing, because "no
#: coastline drawn" on its own tells nobody what to do about it.
SHORELINE_HELP = (
    'Download the **Natural Earth 10 m land** vectors from '
    f'<{SHORELINE_URL}> and unzip them into `__data/shoreline/ne_10m_land/`, '
    'so that `ne_10m_land.shp` sits there beside its `.dbf`, `.shx` and '
    '`.prj`. The path is the `basemap.shoreline` key of `GUI/core/map_style.yaml`, '
    'if you keep the files somewhere else under `__data/`.')

#: The whole planet, for the context layer the `_a_Grafi` page draws under its
#: domain: a coastline cut to the domain leaves nothing to navigate by, and
#: drawing the bounding box by hand is exactly when navigating matters.
WORLD = (-90.0, 90.0, -180.0, 180.0)

#: Degrees of slack around the domain, so a short pan still shows coastline.
PAD = 8.0

#: The domain width, in degrees, at which the configured tolerance is used
#: unchanged. Wider domains are simplified proportionally harder.
TARGET_SPAN = 25.0

#: Hard ceiling on the vertices the browser is asked to hold. Scaling the
#: tolerance with the domain is not enough on its own: an intricate coastline
#: resists simplification, and the Pacific domain still lands near 10000
#: vertices. The budget bounds the worst case instead of hoping for it.
#:
#: The default suits a map drawn once at a domain's own scale. A map the user
#: ZOOMS INTO -- the harbour picker is the whole world and is zoomed to a
#: single port -- has to pass a bigger one, because a static layer cannot gain
#: detail on the way in: `land_geojson(..., max_vertices=)`.
MAX_VERTICES = 6000

#: Decimal places a coastline vertex is written to. Eleven metres, against a
#: simplification tolerance that is two kilometres at its finest and thirty at
#: its coarsest -- so this rounds away nothing that was being drawn, and a
#: full-precision float costs twice the characters on a payload that crosses
#: the websocket on every rerun.
COORD_PRECISION = 4


def adaptive_tolerance(window, simplify: float) -> float:
    """Scale the vertex tolerance with how much of the world is on screen.

    A fixed tolerance is wrong at both ends. `0.01` degrees around the Alboran
    Sea is 1259 vertices and looks sharp; the same tolerance across the Pacific
    is 34163 vertices and 1.4 MB, which the browser has to receive on every
    rerun -- for detail nobody can see at that zoom. So the tolerance grows
    with the domain: coarse when the view is wide, fine when it is tight.
    """
    if not simplify or simplify <= 0:
        return 0.0
    lat_min, lat_max, lon_min, lon_max = window
    span = max(abs(lon_max - lon_min), abs(lat_max - lat_min), 1.0)
    return float(simplify) * max(span / TARGET_SPAN, 1.0)


class Land(tuple):
    """`(geojson, vertices)` plus a `note` saying why it may be empty."""

    def __new__(cls, geojson=None, vertices=0, note=''):
        self = super().__new__(cls, (geojson, int(vertices)))
        self.note = note
        return self

    def __reduce__(self):
        """Survive being pickled, which any caching layer may do.

        The default for a tuple subclass rebuilds it by passing the whole
        tuple as the FIRST constructor argument, so `Land((geojson, n))`
        comes back with `geojson=(geojson, n)` and `vertices=0` -- and the
        map is then handed a tuple where a FeatureCollection belongs. A cache
        that returns the live object on the call that fills it and a copy on
        every call after is why this stayed hidden for so long.
        """
        return (self.__class__, (self[0], self[1], self.note))

    @property
    def geojson(self):
        return self[0]

    @property
    def vertices(self) -> int:
        return self[1]

    def __bool__(self) -> bool:
        return self[0] is not None


def shoreline_path(relative: str) -> str:
    """`__data/<relative>`, the spelling `_e_Visualizzazioni` uses."""
    from Utilita.pathDefinition import get_path

    return os.path.join(get_path('data'), str(relative).strip())


def shoreline_status(relative: str) -> str:
    """`''` when the shapefile can be read, otherwise why it cannot.

    Separate from `land_geojson` so that a page can warn ONCE, up front, about
    a map it has not tried to draw yet -- the file being absent is a property
    of the installation, not of the domain being previewed.
    """
    if not str(relative or '').strip():
        return ('No shoreline is configured: `basemap.shoreline` is empty in '
                '`GUI/core/map_style.yaml`.')
    try:
        path = shoreline_path(relative)
    except Exception as exc:
        return f'The shoreline path could not be resolved ({exc}).'
    if not os.path.exists(path):
        return (f'The shoreline shapefile is missing: `__data/{relative}` '
                'does not exist.')
    try:
        import geopandas  # noqa: F401
    except Exception:
        return ('`geopandas` is not installed, so the shapefile cannot be '
                'read. `conda env update -f visir-venv.yaml` restores it.')
    return ''


def padded_box(bbox, pad: float = PAD):
    """`(lat_min, lat_max, lon_min, lon_max)` grown by `pad`, latitudes clamped.

    Longitudes are NOT clamped: a 0-360 domain keeps its frame, and the caller
    folds only where it draws.

    **A reversed longitude pair is widened, never swapped.** `lonMin: 170,
    lonMax: -170` is a 20-degree dateline domain, so the east edge gains a turn
    and the pair becomes 170 -> 190. Swapping it -- which is what this did until
    the coast went missing on every Pacific domain -- asks for the *complement*,
    the 340 degrees the user did not type, and `_windows` then cuts the whole
    world's coastline. `_e_Visualizzazioni/envFieldCore.py:91-92` adds the turn
    for the same reason. Latitudes keep the swap: there is no wrap-around in
    latitude, so a reversed pair there is simply a typo to repair.
    """
    lat_min, lat_max, lon_min, lon_max = (float(value) for value in bbox)
    if lat_min > lat_max:
        lat_min, lat_max = lat_max, lat_min
    if lon_max < lon_min:
        lon_max += 360.0
    return (max(lat_min - pad, -90.0), min(lat_max + pad, 90.0),
            lon_min - pad, lon_max + pad)


def land_geojson(relative: str, bbox, simplify: float = 0.01,
                 pad: float = PAD, max_vertices: int = MAX_VERTICES) -> Land:
    """Land inside `bbox`, as one GeoJSON FeatureCollection. Never raises.

    `bbox` is `(lat_min, lat_max, lon_min, lon_max)`. A domain that crosses the
    antimeridian is cut in two windows and re-joined, because no polygon in a
    shapefile ever exceeds 180 -- the same split
    `_e_Visualizzazioni/envFieldCore._lon_spans` makes for the same reason.

    `max_vertices` raises or lowers the budget for this one call. Raising it
    alone buys nothing: the loop below only ever COARSENS, starting from
    `adaptive_tolerance(window, simplify)`, so a caller that wants a finer
    coastline has to lower `simplify` as well and lift the budget out of the
    way of the result.
    """
    problem = shoreline_status(relative)
    if problem:
        return Land(note=f'No coastline drawn. {problem} {SHORELINE_HELP}')

    path = shoreline_path(relative)
    try:
        import geopandas  # noqa: F401  - availability, not use: see `_read_shapes`
    except Exception:                      # pragma: no cover - ruled out above
        return Land(note=f'No coastline drawn. {SHORELINE_HELP}')

    try:
        shapes_all = _read_shapes(path, _stat(path))
        window = padded_box(bbox, pad)
        shapes = _cut(shapes_all, window)
        tolerance = adaptive_tolerance(window, simplify)
        features = _to_features(shapes, tolerance, min_area=tolerance ** 2)
        # Coarsen until the budget is met. Four doublings is enough for every
        # domain in the repository and bounds the work either way.
        for _ in range(4):
            if _count(features) <= max_vertices or tolerance <= 0:
                break
            tolerance *= 2.0
            features = _to_features(shapes, tolerance, min_area=tolerance ** 2)
        if not features:
            return Land(note='')
        return Land({'type': 'FeatureCollection', 'features': features},
                    _count(features))
    except Exception as exc:
        return Land(note=f'no coastline drawn ({exc})')


def _stat(path: str) -> tuple:
    """`(mtime, size)`, so replacing the shapefile is picked up without a restart."""
    try:
        info = os.stat(path)
    except OSError:
        return (0.0, 0)
    return (info.st_mtime_ns, info.st_size)


@functools.lru_cache(maxsize=2)
def _read_shapes(path: str, stat: tuple) -> tuple:
    """Every land geometry in the shapefile, in WGS84, read once per process.

    The caller already caches per DOMAIN, which was enough while there was one
    window per session. The `_a_Grafi` editor asks for two -- its domain and
    the whole world -- and `gpd.read_file` on `ne_10m_land` is ~4 s, so the
    page opened in eight. The parse belongs one level further in than the
    clip; `stat` is in the key rather than ignored so a replaced shapefile is
    still picked up.

    Cached here rather than by the caller: pickling a GeoDataFrame round trip
    would cost most of what is saved.
    """
    import geopandas as gpd

    frame = gpd.read_file(path)
    if frame.crs is not None and frame.crs.to_epsg() != 4326:
        frame = frame.to_crs('EPSG:4326')
    return tuple(frame.geometry)


def _to_features(shapes, tolerance: float, min_area: float = 0.0) -> list:
    """Simplify at `tolerance`, drop parts under `min_area`, wrap as GeoJSON.

    Dropping the small parts is not a separate concession to size; it is what
    makes turning the tolerance up do anything at all. `shape.simplify(
    preserve_topology=True)` will not collapse a ring below four points, so a
    coastline of many tiny parts has a vertex FLOOR no tolerance can get
    under: Natural Earth's `ne_10m_land` sits near 38000 vertices at every
    tolerance from 0.02 to 4.6 degrees, which is 1.4 MB across the websocket
    on every rerun. A part smaller than a tolerance-square cannot be drawn
    faithfully at that tolerance anyway, so `min_area = tolerance ** 2` loses
    nothing that was being shown -- the Adriatic goes 3246 -> 3072 vertices,
    the whole world 38719 -> 7239.
    """
    out = []
    for shape in shapes:
        trimmed = _drop_small_parts(shape, min_area) if min_area > 0 else shape
        if trimmed is None or trimmed.is_empty:
            continue
        cut = (trimmed.simplify(tolerance, preserve_topology=True)
               if tolerance > 0 else trimmed)
        if cut is None or cut.is_empty:
            continue
        out.append({'type': 'Feature', 'properties': {},
                    'geometry': _round_coords(cut.__geo_interface__)})
    return out


def _round_coords(node, places: int = COORD_PRECISION):
    """A copy of a GeoJSON geometry with every ordinate rounded."""
    if isinstance(node, dict):
        return {key: (_round_coords(value, places) if key == 'coordinates' else value)
                for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        if node and isinstance(node[0], (int, float)):
            return [round(float(value), places) for value in node]
        return [_round_coords(item, places) for item in node]
    return node


def _drop_small_parts(shape, min_area: float):
    """`shape` without the parts whose bounding area is below `min_area`.

    Areas are in square degrees, which is not a real area anywhere but is the
    right measure here: it is the units the tolerance is in, and the question
    being asked is whether a part is big enough to survive being drawn at that
    tolerance.
    """
    parts = list(getattr(shape, 'geoms', [])) or [shape]
    kept = [part for part in parts if part.area >= min_area]
    if not kept:
        return None
    if len(kept) == len(parts) and len(parts) == 1:
        return shape
    from shapely.geometry import MultiPolygon

    return kept[0] if len(kept) == 1 else MultiPolygon(
        [geom for part in kept
         for geom in (part.geoms if hasattr(part, 'geoms') else [part])])


def translate(geojson, delta: float):
    """A copy of `geojson` with `delta` degrees added to every longitude.

    Public because the `_a_Grafi` world layer is drawn twice, one turn apart,
    so that a domain reaching past the antimeridian still has land under it --
    Leaflet repeats tile layers across world copies and vector layers not at
    all.
    """
    return _translate_geojson(geojson, float(delta))


def _cut(shapes, window):
    """Intersect `shapes` with the window, splitting it at the antimeridian.

    Plain shapely, geometry by geometry: `GeoDataFrame.cx` and `geopandas.clip`
    both want a spatial index, which raises `Spatial indexes require either
    rtree or pygeos` in `visir-venv`. With eleven land features an index would
    save nothing anyway.
    """
    from shapely.geometry import box

    lat_min, lat_max, lon_min, lon_max = window
    kept = []
    for west, east, shift in _windows(lon_min, lon_max):
        frame = box(west, lat_min, east, lat_max)
        for shape in shapes:
            if not shape.intersects(frame):
                continue
            piece = shape.intersection(frame)
            if piece.is_empty:
                continue
            kept.append(_shift(piece, shift) if shift else piece)
    return kept


def _windows(lon_min: float, lon_max: float):
    """`(west, east, shift)` windows in [-180, 180] covering the lon range.

    A domain written 110 -> 260 covers 110..180 and -180..-100; the second
    piece has to be drawn at +180..+260, so it carries a shift of +360. No
    shapefile polygon ever exceeds 180, which is why this split is needed at
    all rather than one wide box.
    """
    if lon_max - lon_min >= 360.0:
        return [(-180.0, 180.0, 0.0)]
    west = ((lon_min + 180.0) % 360.0) - 180.0
    east = west + (lon_max - lon_min)
    if east <= 180.0:
        return [(west, east, 0.0)]
    return [(west, 180.0, 0.0), (-180.0, east - 360.0, 360.0)]


def _shift(shape, delta: float):
    from shapely import affinity

    return affinity.translate(shape, xoff=float(delta))


def shift_to_frame(geojson, anchor):
    """`geojson` moved by whole turns into the continuous frame `anchor` sits in.

    `land_geojson` returns one continuous frame, but which one is decided by
    `_windows`, which re-anchors on `fold(lon_min)`. The artists around it are
    unwrapped against `editor_map.frame_anchor` instead. When the two frames
    differ -- a domain at 182..200, or any domain whose padded west edge falls
    below -180 -- Leaflet draws the land a full world width away from the box,
    and since it repeats only TILE layers, not vector ones, the coast is simply
    off screen.

    The correction is one turn applied to the WHOLE collection, chosen from its
    mid-longitude. Per-vertex unwrapping (`editor_map.shift_geojson`) is right
    for a compact polygon and wrong here: a coastline piece can be wider than
    180 degrees, and unwrapping its vertices one by one would tear it in half.
    """
    if not isinstance(geojson, dict) or anchor is None:
        return geojson
    lons = _lons(geojson)
    if not lons:
        return geojson
    middle = (min(lons) + max(lons)) / 2.0
    turns = round((float(anchor) - middle) / 360.0)
    if turns == 0:
        return geojson
    return _translate_geojson(geojson, turns * 360.0)


def _lons(node, out=None):
    """Every longitude in a GeoJSON mapping or coordinate nest."""
    out = [] if out is None else out
    if isinstance(node, dict):
        for key in ('features', 'geometries'):
            for item in node.get(key, ()):
                _lons(item, out)
        if 'geometry' in node:
            _lons(node['geometry'], out)
        if 'coordinates' in node:
            _lons(node['coordinates'], out)
    elif isinstance(node, (list, tuple)):
        if node and isinstance(node[0], (int, float)):
            out.append(float(node[0]))
        else:
            for item in node:
                _lons(item, out)
    return out


def _translate_geojson(node, delta: float):
    """A copy of `node` with `delta` added to every longitude."""
    if isinstance(node, dict):
        out = dict(node)
        for key in ('features', 'geometries'):
            if key in out:
                out[key] = [_translate_geojson(item, delta) for item in out[key]]
        if 'geometry' in out:
            out['geometry'] = _translate_geojson(out['geometry'], delta)
        if 'coordinates' in out:
            out['coordinates'] = _translate_geojson(out['coordinates'], delta)
        return out
    if isinstance(node, (list, tuple)):
        if node and isinstance(node[0], (int, float)):
            return [float(node[0]) + delta] + [float(v) for v in node[1:]]
        return [_translate_geojson(item, delta) for item in node]
    return node


def _count(features) -> int:
    total = 0

    def walk(node):
        nonlocal total
        if isinstance(node, (list, tuple)):
            if node and isinstance(node[0], (int, float)):
                total += 1
            else:
                for item in node:
                    walk(item)

    for feature in features:
        walk(feature['geometry'].get('coordinates', []))
    return total
