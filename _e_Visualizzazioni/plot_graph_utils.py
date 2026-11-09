"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import glob
import os

from tqdm import tqdm

from Utilita.PlotProjectorClass import PlotProjectorClass
from _a_Grafi.utils_Grafi import get_extended_graph_name
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib import collections as mc

from _a_Grafi.proc_bathy import resample_bathy
from Utilita.read_namelists import read_namelist
from Utilita.console_logger import myWprint
from Utilita.pathDefinition import get_path
from _d_Tracce.voyageplan import read_voyageplan
from _e_Visualizzazioni.mapPlot import (load_shoreline_shapefile, plot_land, add_graticule,
                                        add_map_colorbar, LAND_FACE_COLOR, LAND_EDGE_COLOR,
                                        ROUTE_LEGEND_LABELS)
# `mapBase` imports from `mapPlot`, never the other way round, so this direction cannot cycle.
# The forbidden-area layer lives there because it is shared with the four product maps of
# `MAIN_Visualizzazioni`; re-exported here so this module's own callers are unaffected.
from _e_Visualizzazioni.mapBase import (local_shoreline, forbidden_area_geometries,
                                        plot_forbidden_area, forbidden_legend_handle)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Nodes and edges share one colour: they are two views of the same object, and colouring
# them apart only invites the reader to look for a meaning that is not there.
# Earlier choices, kept so they can be swapped back: '#ffc20A', 'lightcoral', 'darkorange'.
graph_color = 'thistle'
# Marker area of a graph node, in points^2. Halved from 2.5: at the old size a graph of any
# real density read as one solid blob rather than as a mesh.
node_size = 1.25
# The same node in the LEGEND, in points (markersize, not area): a 1.25pt^2 dot is invisible
# in a legend box, so the proxy is sized for legibility instead of for the map.
legend_marker_size = 6
# The canonical least-distance route style: the 'dist' entry of
# `mapPlot.route_legend_handles`, which is also what `MAIN_Visualizzazioni.py:182-183` and
# `GUI/core/map_style.yaml:113` draw. Kept as constants because that function hardcodes its
# defaults inline and exports no dict to import.
least_distance_color = 'DodgerBlue'
least_distance_linestyle = 'solid'
least_distance_linewidth = 2
# The departure waypoint, as `MAIN_Visualizzazioni.py:216-217` marks it.
departure_marker_size = 500


def least_distance_voyageplan(extended_graph_name):
    """The first least-distance route on disk for this graph, or None.

    Looks only under this graph's own track folder, `get_path('tracce',
    extended_graph_name)`: that folder name IS the extended graph name, so a route found
    there is a route computed on the very graph being drawn, and cannot land off the map.

    Never raises, the same bargain `forbidden_area_geometries` strikes: a graph that has
    never been routed is an ordinary thing to want to look at, so a missing route warns and
    the layer disappears rather than taking the whole figure down with it.

    RECURSIVE, because the track tree has two shapes. `_d_Tracce/MAIN_Tracce.py:157-160`
    writes `<run>/<vessel>__P<NNN>__F<forcing>/<port_str>/<YYYYMMDD_HHMM>/`, four levels
    down, but the analytic benchmarks write straight into `<run>/`, one level down. The
    non-recursive `*/dist*voyageplan.json` of `bundles.py:48` sees only the shallow ones.
    `**` with `recursive=True` matches zero OR more directories, so one pattern covers both
    -- and `recursive=True` is not optional, without it `**` degrades to a plain `*`.

    SORTED, because bare glob order is filesystem order: arbitrary, and not stable across
    machines or re-runs. Sorting makes "the first route found" mean "lexicographically first
    path", which is reproducible and something the reader can check.

    The pattern is `dist*_voyageplan.json` rather than `dist*voyageplan.json` so that
    `read_voyageplan`'s suffix-appending branch stays unreachable by construction: handed a
    `dist-voyageplan.json` it would ask for `dist-voyageplan.json_voyageplan.json`.

    Returns a dict with 'lon', 'lat' (float arrays) and 'file' (the path chosen), or None.
    """
    tracks_dir = get_path('tracce', extended_graph_name)
    matches = sorted(glob.glob(os.path.join(tracks_dir, '**', 'dist*_voyageplan.json'),
                               recursive=True))
    if not matches:
        myWprint(f'no least-distance voyageplan under {tracks_dir} -- '
                 f'skipping the least-distance layer')
        return None

    voyage_file = matches[0]
    # Which one got picked is not guessable from the figure, and with several runs under one
    # graph the choice is a real one rather than a technicality, so say it out loud.
    if len(matches) > 1:
        print(f'{len(matches)} least-distance voyageplans found, using the first:')
    print(f'loading least-distance route {voyage_file}...')

    try:
        infos = read_voyageplan(voyage_file)
    except Exception as e:
        myWprint(f'could not read least-distance voyageplan {voyage_file}: {str(e)}')
        return None

    lon = np.asarray(infos['lon'], dtype=float)
    lat = np.asarray(infos['lat'], dtype=float)
    if lon.size == 0 or not (np.isfinite(lon) & np.isfinite(lat)).any():
        myWprint(f'least-distance voyageplan {voyage_file} carries no usable waypoint')
        return None

    return dict(lon=lon, lat=lat, file=voyage_file)


def graph_legend_handles(show_nodes=False, show_edges=False, show_forbidden=False,
                         show_land=False, show_least_distance=False, extra=()):
    """Proxy legend handles, in a fixed order, for the layers `graph_show` actually drew.

    Same shape as `mapPlot.route_legend_handles`: a factory of proxies rather than labels on
    the artists themselves. Three reasons it has to be proxies here --

      * `add_geometries` returns a FeatureArtist, which lands in `ax.artists` and is
        therefore invisible to `ax.legend()`; the forbidden area could never label itself.
      * the land is drawn by `add_feature`, with the same problem.
      * the nodes are drawn at `node_size` = 1.25pt^2, which is a dot too small to see in a
        legend box. The proxy uses `legend_marker_size` instead.

    The caller passes what it DREW, not what it was asked to draw: a namelist can declare a
    forbidden area whose shapefile is missing, and a legend naming a layer that is not on
    the map is worse than no legend. `extra` (handles for `points_to_plot`) goes last.
    """
    handles = []
    if show_least_distance:
        # First: when a route is asked for it is the SUBJECT of the figure and the graph is
        # the substrate it was computed on, so the legend reads top-down the same way the
        # map reads front-to-back. `mapPlot.route_legend_handles` cannot be reused -- it
        # always emits all three of dist/time/CO2t, and legending two routes that are not on
        # the map is exactly the failure this factory's docstring warns about. The label is
        # imported rather than retyped so it cannot drift from the route plots.
        handles.append(Line2D([0], [0], color=least_distance_color,
                              linestyle=least_distance_linestyle,
                              linewidth=least_distance_linewidth,
                              label=ROUTE_LEGEND_LABELS['dist']))
    if show_nodes:
        handles.append(Line2D([0], [0], marker='o', linestyle='',
                              markerfacecolor=graph_color, markeredgecolor='none',
                              markersize=legend_marker_size, label='graph nodes'))
    if show_edges:
        handles.append(Line2D([0], [0], color=graph_color, linewidth=1.5, label='edges'))
    if show_forbidden:
        handles.append(forbidden_legend_handle())
    if show_land:
        handles.append(Patch(facecolor=LAND_FACE_COLOR, edgecolor=LAND_EDGE_COLOR,
                             label='land'))
    handles.extend(extra)
    return handles


def graph_show(graph_name,
               plot_bathy=False, plot_coast=True,
               plot_nodes=True, plot_edges=False,
               plot_forbidden=True,
               plot_least_distance=False,
               xlim=None, ylim=None,
               save_plot=False,
               file_suffix='',
               legend=True,
               edge_linewidth=0.4,
               dpi=200,
               points_to_plot=[]):
    # Edges
    graphDir = get_path('graph')
    namelist = read_namelist(graph_name, 'Grafi')




    extended_graph_name, [lom, loM, lam, laM], _ = get_extended_graph_name(graph_name, return_graph_limits=True)
    print(f'loading graph {extended_graph_name}...')
    off = .5
    xlim = (lom-off, loM+off) if xlim is None else xlim
    ylim = (lam-off, laM+off) if ylim is None else ylim
    graph = np.load(graphDir + '%s/%s.npz' % (extended_graph_name, extended_graph_name))
    print('loading graph DONE.')
    print('loading nodes...')
    nodes = np.load(graphDir + '%s/node_location.npz' % extended_graph_name)
    print('loading nodes DONE.')

    nj = len(graph['lon']) if 'lon' in graph.keys() else len(graph['x'])
    edges_lat = graph['lat'][graph['edges'] // nj]  # assuming regular grid
    edges_lon = graph['lon'][graph['edges'] % nj]

    print('reading and resampling bathy...')

    if plot_bathy:
        z, lat_bathy, lon_bathy, z_t = resample_bathy(namelist, nodes.f.lat, nodes.f.lon, return_ztarget=False)
        z = -z  # depth -> elevation tranform to display correctly depth cbar: up to down, lowest to highest
        print('reading and resampling bathy DONE.')

        del z_t

    linewidth = 1.1
    linewidth_bg = .8

    print('lom =',lom)
    # plot_proj = PlotProjectorClass(clon=(np.min(edges_lon)+np.max(edges_lon))/2)
    plot_proj = PlotProjectorClass(clon=lom)

    proj_in = plot_proj.get_projection_in()
    proj_out = plot_proj.get_projection_out()
    proj_param = dict(transform=proj_in)

    fig, ax = plt.subplots(figsize=(10, 7), subplot_kw={'projection': proj_out})
    zorder_min = 15  # zorder of everything but wave arrows (+5)


    clrs = ['whitesmoke', 'gainsboro', 'lightgray', 'silver', 'darkgray', 'dimgray']
    clrs = [(c, c, c) for c in [1.0, 0.8, 0.7, 0.6, 0.425, 0.33]]
    clrs = clrs[::-1]  # if z = elevation
    maxD = namelist.bathymetry.maxDraught

    boundaries = [-60, -50, -40, -30, -maxD, -.5, 0]  # if z = elevation

    labels = [60, 50, 40, 30, r'%d $= T$' % maxD, 0.5, 0]  # always same labels

    cmap = colors.ListedColormap(clrs)
    norm = colors.BoundaryNorm(boundaries, cmap.N, clip=True)



    # add bathy
    if plot_bathy:
        print('plot bathy...')
        cm = ax.pcolormesh(lon_bathy.data, lat_bathy.data, z.data, cmap=cmap, norm=norm, **proj_param)
        # The divider-based helper keeps the bar locked to the map's aspect-constrained
        # height; a bare `fig.colorbar` sizes it to the whole axes box and overflows.
        cbar = add_map_colorbar(ax, cm, 'Depth [m]', size=20, labelsize=18)
        cbar.ax.set_yticklabels(labels)  # `boundaries` are elevations, the labels are depths

        print('plot bathy DONE.')


    print('plot coast DONE.')

    if plot_nodes or plot_edges:
        enhance_bbox = False
        print('plot nodes/edges...')
        if plot_edges:
            print('plotting edges...')
            # One LineCollection of segments rather than a quiver. The quiver it replaces
            # was fed pyproj-projected metres with degree-valued (u, v) and a hand-tuned
            # `scale`, which drew every arrow about 11x short of the edge it stood for --
            # and cartopy cannot fix that, because with a transform it rotates (u, v) for
            # the local projection but leaves the magnitude in degrees while the axes are
            # in metres. Segments are exact at every latitude, and the whole graph becomes
            # a single artist.
            #
            # The endpoints are projected here, in ONE vectorised cartopy call, instead of
            # being handed to the axes as lon/lat the way the rest of the module does it.
            # `add_collection` is plain matplotlib, so lon/lat would need
            # `proj_in._as_mpl_transform(ax)`, and that projects and re-interpolates every
            # path separately: 20.6 s against 0.5 s for this 50k-edge graph, for a PNG that
            # is byte-identical (measured). Identical because a graph edge spans a grid cell
            # or two, far too short for the geodesic interpolation to bend.
            segments = np.stack([edges_lon, edges_lat], axis=-1)  # (n_edges, 2, 2)
            flat = segments.reshape(-1, 2)
            projected = proj_out.transform_points(proj_in, flat[:, 0], flat[:, 1])[:, :2]
            ax.add_collection(mc.LineCollection(projected.reshape(segments.shape),
                                                colors=graph_color,
                                                linewidths=edge_linewidth,
                                                zorder=zorder_min + 10),
                              autolim=False)

        # graph nodes
        if plot_nodes:
            ax.scatter(nodes.f.lon, nodes.f.lat, s=node_size, zorder=zorder_min+15,
                       fc=graph_color, #ec='dimgrey',
                       alpha=1, **proj_param)

        print('plot nodes/edges DONE.')

    # `xlim`/`ylim` are filled from the graph limits above when the caller leaves them out,
    # so they are never None here and one `set_extent` does the whole job.
    xlim = list(xlim)
    if xlim[0] > xlim[1] and np.prod(xlim) < 0:  # dateline-crossing domain
        xlim[1] = xlim[1] % 180 + 180
    ax.set_extent(list(xlim) + list(ylim), proj_in)

    # plot extra points if present. A PathCollection IS a valid legend handle, so a caller
    # that passed `label=` in `params` gets its entry for free and one that did not is
    # skipped (matplotlib marks an unlabelled artist '_child<n>').
    extra_handles = []
    for lon, lat, params in points_to_plot:
        point_artist = ax.scatter(lon, lat, **params, **proj_param)
        point_label = point_artist.get_label()
        if point_label and not point_label.startswith('_'):
            extra_handles.append(point_artist)


    # After the extent is final (the gridline labels follow it) and before the coastline is
    # added, so the one render `add_graticule` needs to measure its labels is a cheap one.
    add_graticule(ax)

    shoreline_i = None
    if plot_coast:
        shoreline_i = load_shoreline_shapefile(as_shape=True, projection_in=proj_in,
                                               other_params=dict(fc=LAND_FACE_COLOR, ec=LAND_EDGE_COLOR,
                                                                 linewidth=linewidth_bg, linestyle='solid'))
        # The loader hands back the GLOBAL 10m shoreline, and cartopy projects a feature's
        # geometry in full at first draw -- ~35s, measured in mapBase.py:119-122. Clipping
        # to the domain first costs ~0.05s and preserves the feature's crs and draw kwargs.
        shoreline_i = local_shoreline(shoreline_i, (xlim[0], xlim[1], ylim[0], ylim[1]))
        plot_land(shoreline_i, ax=ax, plot_limits=list(xlim)+list(ylim))

    # Drawn by default whenever the Grafi namelist declares one: the polygons
    # are why some nodes and edges are missing, so a graph plotted without them
    # invites the reader to call the hole a bug. Over the land (which
    # `add_feature` puts at cartopy's default zorder) and under the graph, so a
    # node on the boundary stays visible.
    forbidden_drawn = False
    if plot_forbidden:
        forbidden = forbidden_area_geometries(namelist)
        if forbidden:
            print(f'plot {len(forbidden)} forbidden area polygon(s)...')
        forbidden_drawn = plot_forbidden_area(forbidden, ax, zorder=zorder_min + 5,
                                              crs=proj_in, linewidth=linewidth)

    # The second instance of the forbidden area's pattern -- the data may simply not be
    # there, so draw what was found and hand the legend a flag saying whether anything was.
    # After `set_extent` (which is never revisited), so the route cannot widen the view past
    # the graph domain: the graph is the subject and the route is an overlay on it.
    least_distance_drawn = False
    if plot_least_distance:
        route = least_distance_voyageplan(extended_graph_name)
        if route is not None:
            # Above the nodes (zorder_min+15): the point of the overlay is to read the route
            # AGAINST the mesh, and a lattice of 1.25pt^2 dots drawn over a 2pt line stipples
            # it. Below the legend (+20). The star one step above the line so the departure
            # marker is never bisected by the route's own stroke. Not the literal `zorder=10`
            # of MAIN_Visualizzazioni.py:216 -- in this figure's stack that is under the land.
            ax.plot(route['lon'], route['lat'],
                    color=least_distance_color, linestyle=least_distance_linestyle,
                    linewidth=least_distance_linewidth, zorder=zorder_min + 18,
                    **proj_param)
            # The FIRST FINITE waypoint, not index 0. `read_voyageplan` maps a JSON null to
            # np.nan, and a star scattered at (nan, nan) vanishes without raising -- which
            # would read as "no departure" rather than as "missing datum".
            finite = np.flatnonzero(np.isfinite(route['lon']) & np.isfinite(route['lat']))
            dep = int(finite[0])
            ax.scatter(route['lon'][dep], route['lat'][dep],
                       color='yellow', edgecolor='k', marker='*',
                       s=departure_marker_size, zorder=zorder_min + 19, **proj_param)
            least_distance_drawn = True

            # A route clipped entirely away by `set_extent` leaves a figure identical to
            # `plot_least_distance=False` with nothing to say why -- realistic as soon as a
            # caller passes an explicit xlim/ylim zoom. Cheap to make loud instead of silent.
            # On a dateline-crossing domain `xlim` has been rewritten into [lon, lon+360)
            # above while the waypoints are still in [-180, 180), so this test is only
            # approximate there. It can then warn about a route that is in fact visible,
            # which is the harmless direction: the route is drawn either way.
            inside = ((route['lon'][finite] >= min(xlim)) & (route['lon'][finite] <= max(xlim)) &
                      (route['lat'][finite] >= min(ylim)) & (route['lat'][finite] <= max(ylim)))
            if not inside.any():
                myWprint(f"least-distance route {route['file']} lies entirely outside the "
                         f'plotted extent, so nothing of it is visible')

    if legend:
        handles = graph_legend_handles(show_nodes=plot_nodes, show_edges=plot_edges,
                                       show_forbidden=forbidden_drawn,
                                       show_land=shoreline_i is not None,
                                       show_least_distance=least_distance_drawn,
                                       extra=extra_handles)
        if handles:
            leg = ax.legend(handles=handles, fontsize=14, loc='upper right', framealpha=0.9)
            # An explicit `loc` because the default 'best' re-tests every scatter vertex
            # (see envFieldGif.py:314-316), and an explicit zorder because the graph is at
            # zorder_min+15 and would otherwise be painted over the legend box.
            leg.set_zorder(zorder_min + 20)
    # plt.axis('off')
    plt.tight_layout()
    if save_plot:
        # The product tree, as MAIN_Visualizzazioni.py:241 does, rather than whatever the
        # CWD happens to be. dpi is a parameter because the old hardcoded 1000 meant a
        # 10000x7000px PNG for every casual look at a graph.
        outDir = get_path('visualizzazioni', extended_graph_name)
        os.makedirs(outDir, exist_ok=True)
        out_file = f'{outDir}{extended_graph_name}{file_suffix}.png'
        plt.savefig(out_file, dpi=dpi)
        print(f'saved {out_file}')

    plt.show()

    return

