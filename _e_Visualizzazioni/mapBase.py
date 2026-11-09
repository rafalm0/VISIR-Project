"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Composable, cartopy-native base for the map plots of the _e_Visualizzazioni module.

Usage pattern (see TODO_map_plots.md):

    bbox = (lon_min, lon_max, lat_min, lat_max)
    fig, ax, gl = init_Mercator_ax(*bbox, figsize=(12, 8))
    plot_map(bbox, shp_path, ax=ax)
    plot_env_field_shells(...)  # or plot_bundle(...) or plot_isolines(...)

Everything is drawn in lon/lat with `transform=ccrs.PlateCarree()`; cartopy handles
the reprojection onto the Mercator axis. No manual wgs2mercator step is needed.
"""

import os

import cartopy.crs as ccrs
import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import shapely.geometry as sgeom
from shapely.ops import unary_union
from cartopy.feature import ShapelyFeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

from Utilita.console_logger import eprint, myWprint
from Utilita.pathDefinition import get_path
# existing shoreline loaders are reused so we honour namelist.mapOptions.shoreline_path
# and the repo's shoreline files (Natural Earth / GSHHS) instead of hardcoding a path
from _e_Visualizzazioni.mapPlot import load_shoreline_shapefile, load_shoreline
# _lon_spans normalises a possibly dateline-crossing lon range into [-180, 180] spans, the
# convention every shapefile geometry uses. envFieldCore imports nothing from mapPlot or from
# here, so this direction cannot cycle.
from _e_Visualizzazioni.envFieldCore import _lon_spans


# `GUI/core/map_style.yaml:73-74`, kept in step so every map of the same polygons -- the graph
# plot, the four product maps, the namelist editor's preview -- is recognisably one layer.
forbidden_color = '#e74c3c'
forbidden_alpha = 0.30
# Between the shell env field (`mapPlot._SHELL_FIELD_ZORDER` = 3, and its isochrones at 3.5)
# and the land / routes (5): the area is a property of the SEA, so it has to cover the field
# it excludes, but it must never wash over the route that is the subject of the figure.
FORBIDDEN_ZORDER = 4


def forbidden_area_geometries(namelist):
    """Polygons of `namelist.forbidden_area_polygon`, in lon/lat. Never raises.

    `namelist` is a **Grafi** namelist: that is the only stage that declares the key, and
    the only stage that acts on it.

    Path resolution and the empty-geometry skip mirror `_a_Grafi/gen_edge.py:159-186`, which
    is the code that actually prunes the edges: a map has to show the rule the graph was
    built with, not a second reading of it. Two deliberate differences --

      * geometries are returned UNPROJECTED. `gen_edge` projects them to mercator for the
        intersection test; cartopy wants lon/lat plus `crs=PlateCarree()` and does the
        transform itself.
      * no clipping to the domain. `ax.set_extent` has already been called, so cartopy draws
        only what falls inside.

    A path declared in the namelist but absent from disk is a warning, not an error -- the
    same choice `gen_edge.py:183` makes, and the graph on disk may well have been built
    while the file was still there.

    Call this ONCE per run and pass the result to every figure (as `MAIN_Visualizzazioni`
    does): that is what makes the warning fire once instead of once per figure and once per
    gif worker.
    """
    rel_path = str(getattr(namelist, 'forbidden_area_polygon', '') or '').strip()
    if not rel_path:
        return []

    poly_path = get_path('data') + '/' + rel_path
    if not os.path.exists(poly_path):
        myWprint(f'forbidden_area_polygon {rel_path!r} is declared in the Grafi '
                 f'namelist but is not on disk ({poly_path}); nothing to draw. '
                 f'Note _a_Grafi skips the filter too when the file is missing.')
        return []

    try:
        frame = gpd.read_file(poly_path)
    except Exception as exc:
        myWprint(f'forbidden_area_polygon {rel_path!r} could not be read ({exc}); '
                 f'nothing to draw.')
        return []

    # `gen_edge.py:167` -- a geometry deleted in QGIS leaves its feature row
    # behind, and the pipeline skips it rather than failing.
    void = frame.geometry.isna() | frame.geometry.is_empty
    if void.any():
        myWprint(f'Skipping {int(void.sum())} empty polygon(s) in {rel_path}')
        frame = frame[~void]
    if frame.empty:
        myWprint(f'No valid polygon left in {rel_path}; nothing to draw.')
        return []

    if frame.crs is not None and frame.crs.to_epsg() != 4326:
        frame = frame.to_crs('EPSG:4326')

    return list(frame.geometry)


def plot_forbidden_area(geoms, ax, zorder=FORBIDDEN_ZORDER, crs=None, linewidth=0.8):
    """Draw `geoms` (from `forbidden_area_geometries`) on `ax`. Returns whether it drew.

    The return value is the point of the function: the caller legends what it DREW, not what
    it was asked to draw. A namelist can declare a forbidden area whose shapefile is missing,
    and a legend naming a layer that is not on the map is worse than no legend.

    `zorder`/`crs` are parameters only because `plot_graph_utils.graph_show` runs its own
    layer stack (`zorder_min + 5`) and its own projector; the four product maps take the
    defaults.
    """
    if not geoms:
        return False

    # Deliberately SILENT. This is called once per gif frame, inside the worker pool, and a
    # print from there interleaves with the tqdm bar `run_and_collect` is writing to stdout.
    # Whoever owns a console announces the layer once instead (MAIN_Visualizzazioni after it
    # resolves the polygons, `graph_show` around its own call).
    ax.add_geometries(geoms, crs=ccrs.PlateCarree() if crs is None else crs,
                      facecolor=forbidden_color, edgecolor=forbidden_color,
                      alpha=forbidden_alpha, linewidth=linewidth, zorder=zorder)
    return True


def forbidden_legend_handle(label='forbidden area'):
    """The legend proxy for the layer above, defined once for every figure that draws it.

    A proxy is not a convenience here: `add_geometries` returns a `FeatureArtist`, which
    lands in `ax.artists` and is therefore invisible to `ax.legend()` -- the forbidden area
    could never label itself.
    """
    return mpatches.Patch(facecolor=forbidden_color, edgecolor=forbidden_color,
                          alpha=forbidden_alpha, label=label)


def plot_domain_hatch(bbox, ax, hatch='///', edgecolor='k', facecolor='none',
                      linewidth=0.0, alpha=1.0, zorder=6):
    """Overlay a hatch pattern across the whole visualised domain (bbox).

    facecolor='none' -> only the hatch is drawn (hatch colour == edgecolor).
    linewidth=0.0    -> no rectangle border, hatch still shows.
    """
    lon_min, lon_max, lat_min, lat_max = bbox

    # dateline-aware, same convention as plot_coast
    if lon_min > lon_max:
        spans = [(lon_min, 180.0), (-180.0, lon_max)]
    else:
        spans = [(lon_min, lon_max)]

    for x0, x1 in spans:
        rect = mpatches.Rectangle(
            (x0, lat_min), x1 - x0, lat_max - lat_min,
            transform=ccrs.PlateCarree(),
            facecolor=facecolor, edgecolor=edgecolor, hatch=hatch,
            linewidth=linewidth, alpha=alpha, zorder=zorder,
        )
        ax.add_patch(rect)
    return ax


def init_Mercator_ax(lon_min, lon_max, lat_min, lat_max, figsize=(8, 6)):
    """Create a Mercator GeoAxes covering the bbox, with dashed lon/lat gridlines.

    Returns (fig, ax, gl). Data is meant to be plotted in lon/lat with
    `transform=ccrs.PlateCarree()`.
    """
    proj = ccrs.Mercator(central_longitude=lon_min)

    fig = plt.figure(figsize=figsize)
    ax = plt.axes(projection=proj)

    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    cardinal_labels = {"east": "", "west": "", "north": "", "south": ""}
    latitude_formatter = LatitudeFormatter(cardinal_labels=cardinal_labels, degree_symbol='')
    longitude_formatter = LongitudeFormatter(cardinal_labels=cardinal_labels, degree_symbol='')
    gl = ax.gridlines(
        draw_labels=["left", "bottom"],
        linestyle="--",
        xformatter=longitude_formatter,
        yformatter=latitude_formatter,
    )
    gl.xlabel_style = {'size': 16}
    gl.ylabel_style = {'size': 16}

    # axis labels (cartopy's gridliner owns the tick labels, so place these in axes coords)
    ax.text(-0.10, 0.5, r'Latitude [$\degree$N]', va='bottom', ha='center', rotation='vertical',
            rotation_mode='anchor', fontsize=18, transform=ax.transAxes)
    ax.text(0.5, -0.12, r'Longitude [$\degree$E]', va='bottom', ha='center', rotation='horizontal',
            rotation_mode='anchor', fontsize=18, transform=ax.transAxes)
    return fig, ax, gl


def bbox_pad(bbox):
    """Default clip margin, in degrees, for `clip_geoms_to_bbox`.

    The clip box must be LARGER than the requested bbox. `init_Mercator_ax` sets the extent
    to exactly the bbox, but a cartopy GeoAxes has a fixed aspect, so matplotlib then expands
    the extent in whichever direction is needed to fill the axes box -- land is visible
    beyond the bbox. Clipping at exactly the bbox therefore draws the cut edge (a straight
    coastline along the bbox border) inside the picture. Padding moves every cut off-screen:
    with this margin the rendered PNG is byte-identical to the unclipped one on all four
    shipped domains, while still discarding the continental-scale geometry that made the
    first figure cost ~35 s.
    """
    lon_min, lon_max, lat_min, lat_max = bbox
    span = max(abs(lon_max - lon_min), abs(lat_max - lat_min))
    return min(20.0, max(2.0, 0.5 * span))


def clip_geoms_to_bbox(geoms, bbox, pad=None):
    """Clip shoreline geometries to `bbox` grown by `pad` degrees. Returns a list.

    This is the whole reason the map plots are fast: cartopy projects a feature's geometry
    in full at first draw, so handing it the global 10m shoreline costs ~35 s once per run
    (the result is then cached, which is why only the FIRST figure of a job was slow).
    Clipping first leaves a handful of local polygons and the same cost drops below a second.

    `pad` defaults to `bbox_pad(bbox)`; pass 0 only if you know the axes extent is exactly
    the bbox. Geometries that fail to clip are skipped rather than aborting the map.
    """
    lon_min, lon_max, lat_min, lat_max = bbox
    pad = bbox_pad(bbox) if pad is None else float(pad)

    # Dateline-aware clip box. A raw sgeom.box(lon_min, ..., lon_max) is wrong for any
    # Pacific domain: the graph gives (110, 260), the box then covers 110..260, and since no
    # Natural Earth polygon has a longitude above 180 the entire American side is clipped
    # away (Asia only). _lon_spans splits the range into [-180, 180] spans instead.
    bbox_geom = unary_union([sgeom.box(x0, lat_min - pad, x1, lat_max + pad)
                             for x0, x1 in _lon_spans(lon_min - pad, lon_max + pad)])

    clipped = []
    for geom in geoms or []:
        if geom is None or geom.is_empty or not geom.intersects(bbox_geom):
            continue
        try:
            local = geom.intersection(bbox_geom)
            if not local.is_empty:
                clipped.append(local)
        except Exception:
            continue
    return clipped


def local_shoreline(shoreline, bbox, pad=None):
    """`shoreline` as a ShapelyFeature carrying only the geometry near `bbox`.

    Call this ONCE, right after loading the shoreline, and pass the result to every
    `plot_map` of the run: the clip costs ~0.05 s and saves the ~35 s that the first figure
    of the job would otherwise spend projecting the global shoreline.

    The feature's crs and draw kwargs (fc/ec/zorder) are preserved. Anything unexpected --
    not a feature, no geometries, a clip that removes everything -- returns the input
    unchanged: a slow map beats no map.
    """
    if shoreline is None or not hasattr(shoreline, 'geometries'):
        return shoreline
    try:
        clipped = clip_geoms_to_bbox(list(shoreline.geometries()), bbox, pad=pad)
        if not clipped:
            return shoreline
        return ShapelyFeature(clipped, shoreline.crs, **shoreline.kwargs)
    except Exception as e:
        eprint(f'Could not clip the shoreline to the map extent, using it whole '
               f'(the first map figure will be slow). {str(e)}')
        return shoreline


def plot_map(bbox, shp_path=None, ax=None, shoreline=None,
             facecolor='antiquewhite', edgecolor='k', linewidth=.8, zorder=5):
    """Draw the base map (coastline) on `ax` for the given bbox.

    bbox: (lon_min, lon_max, lat_min, lat_max)
    shp_path: optional shoreline shapefile path (relative to __data/shoreline)
    shoreline: optional pre-loaded shoreline (cartopy ShapelyFeature or GeoDataFrame);
               takes precedence over shp_path when provided.
    """
    lon_min, lon_max, lat_min, lat_max = bbox

    if ax is None:
        _, ax, _ = init_Mercator_ax(lon_min, lon_max, lat_min, lat_max, figsize=(8, 6))

    plot_coast(lon_min, lon_max, lat_min, lat_max, shp_path=shp_path, ax=ax,
               shoreline=shoreline, facecolor=facecolor, edgecolor=edgecolor,
               linewidth=linewidth, zorder=zorder)
    
    return ax


def plot_coast(lon_min, lon_max, lat_min, lat_max, shp_path=None, ax=None, shoreline=None,
               facecolor='antiquewhite', edgecolor='k', linewidth=.8, zorder=5):
    """Render the coastline, clipped to the bbox (dateline-aware).

    Shoreline resolution order:
      1. a pre-loaded cartopy ShapelyFeature passed as `shoreline`;
      2. a pre-loaded GeoDataFrame passed as `shoreline` (clipped here);
      3. the existing loaders `load_shoreline_shapefile(shp_path)` / `load_shoreline()`.

    Route 1 hands the feature to cartopy as-is, so it is only fast if the CALLER already
    clipped it with `local_shoreline`. Given the global 10m shapefile unclipped, cartopy
    projects the whole world at first draw and that figure costs ~35 s. Routes 2/3 clip
    here, so they are fast either way.
    """
    if ax is None:
        _, ax, _ = init_Mercator_ax(lon_min, lon_max, lat_min, lat_max)

    # 1) a cartopy ShapelyFeature already carries its CRS; drawn as given
    if isinstance(shoreline, ShapelyFeature):
        try:
            ax.add_feature(shoreline)
            return
        except Exception as e:
            eprint(f'Problem plotting the shoreline feature, falling back to geometries. {str(e)}')

    # 2/3) resolve a GeoDataFrame of land geometries
    gdf = shoreline if (shoreline is not None and hasattr(shoreline, 'geometry')) else None
    if gdf is None:
        gdf = load_shoreline_shapefile(shp_path or '', as_shape=False)
    if gdf is None:
        gdf = load_shoreline(resolution=3, as_shape=False)
    if gdf is None:
        eprint('No shoreline available to plot. Skipping coastline.')
        return

    clipped_geoms = clip_geoms_to_bbox(gdf.geometry, (lon_min, lon_max, lat_min, lat_max))

    ax.add_geometries(clipped_geoms, crs=ccrs.PlateCarree(),
                      facecolor=facecolor, edgecolor=edgecolor, linewidth=linewidth, zorder=zorder)
    return
