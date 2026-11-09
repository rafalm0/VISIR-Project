"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.console_logger import eprint, myWprint
# get_isoline_step is re-exported from here: netCDF_generator imports it off mapPlot, so do
# not drop it as unused (mapPlot itself reaches it only indirectly, through
# get_isochrones_step(..., for_plotting=True) in envFieldPlot).
from _e_Visualizzazioni.isolines import (get_isoline_step, get_isochrones_step, plot_isolines,
                                         ISOCHRONE_STEP_ATTR)
# The env-field renderers and their style registry are shared with the gif-like plots
# (envFieldGif), so a shell map and a gif frame of the same field look identical. The import
# direction is one-way -- envStreamlines/envParticles/envFieldStyle/envFieldCore import
# nothing from here -- so this cannot cycle.
from _e_Visualizzazioni.envFieldCore import _prep_uv
from _e_Visualizzazioni.envFieldStyle import (resolve_stream_kw, resolve_quiver_kw,
                                              quiver_step, quiver_ref, quiver_draw_kw)
from _e_Visualizzazioni.envStreamlines import draw_streamlines
from _e_Visualizzazioni.envParticles import advect_particles, draw_particles, _UVStatic
import numpy as np
import pandas as pd
import xarray as xr
from Utilita.pathDefinition import get_path
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
from cartopy.io.shapereader import Reader
from cartopy.feature import ShapelyFeature
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy
from mpl_toolkits.axes_grid1 import make_axes_locatable


# One layer for the shell env field: the magnitude raster and the streamline/particle/quiver
# overlay share it. It sits ABOVE the domain hatch (zorder 2, which must stay visible only
# where the field is NaN) and STRICTLY BELOW the forbidden areas (mapBase.FORBIDDEN_ZORDER =
# 4), the land polygons (5, drawn by plot_map after the field) and the routes (5) / departure
# star (10) -- so no overlay can paint over land.
# The raster is added first, so insertion order keeps the overlay on top of it in the layer.
#
# The full stack of the four product maps, which every drawing call here and in mapBase /
# MAIN_Visualizzazioni is written against:
#
#   domain hatch 2  <  shell field 3  <  its isochrones 3.5  <  forbidden area 4
#                   <  land 5 = routes 5  <  departure star 10
#
# (the gif frames draw their field at envFieldGif._FIELD_ZORDER = 1 and their routes at 6,
# so 4 keeps the same meaning there: over the field, under the routes)
_SHELL_FIELD_ZORDER = 3

# Wording of the two axis titles, in one place. Same as `mapBase.init_Mercator_ax`, so a map
# built either way is labelled identically.
LON_AXIS_LABEL = r'Longitude [$\degree$E]'
LAT_AXIS_LABEL = r'Latitude [$\degree$N]'

# Land fill/outline, the same pair `mapBase.plot_map` defaults to. Named so that a legend
# swatch for the land layer cannot drift away from the polygons it stands for.
LAND_FACE_COLOR = 'antiquewhite'
LAND_EDGE_COLOR = 'k'


def add_graticule(ax, label_size=15, title_size=19, pad=8,
                  draw_labels=('left', 'bottom'),
                  xlabel=LON_AXIS_LABEL, ylabel=LAT_AXIS_LABEL):
    """Dotted lon/lat graticule, plus axis titles placed just outside its labels.

    Returns the Gridliner, like `mapBase.init_Mercator_ax` does.

    Two things make this more than a wrapper around `ax.gridlines`:

      * The titles are `ax.text` artists, not `set_xlabel`/`set_ylabel`. A cartopy GeoAxes
        hides its matplotlib xaxis/yaxis -- the Gridliner owns the tick labels -- so
        `set_xlabel` draws nothing at all. (This is what the commented-out attempt that used
        to sit in `plot_land` was about.)
      * They are offset from `ax.transAxes` in POINTS, not in axes fractions. An axes
        fraction is a fraction of the ASPECT-CONSTRAINED map box, which changes with the
        domain: on a 10x7in figure over a Tyrrhenian-sized extent the box is 0.41 of the
        figure width, so the old -0.19 threw the longitude title ~74pt clear of the axes
        while -0.10 left the latitude title almost touching the ~43pt-wide latitude labels --
        and a wider domain swaps which of the two collides. Points are the units the
        gridline labels are themselves sized in, so the gap holds across figsize, extent and
        `tight_layout`.

    The overhang of the gridline labels is measured rather than assumed, because its width
    depends on how many characters the formatter produced. A backend that cannot give us a
    renderer falls back to an estimate from `label_size`: a slightly-off title beats none.

    `draw_labels` is left+bottom, as in `mapBase.init_Mercator_ax`: those are the two sides
    that carry a title, and a right-hand column of them runs straight into a colorbar. Pass
    True for all four.
    """
    fig = ax.figure

    sides = draw_labels if isinstance(draw_labels, bool) else list(draw_labels)
    gl = ax.gridlines(draw_labels=sides, linewidth=.8, color='gray', alpha=0.8,
                      linestyle=':', zorder=30)
    gl.xlabel_style = {'size': label_size, 'color': 'k'}
    gl.ylabel_style = {'size': label_size, 'color': 'k'}

    # The Gridliner creates its label artists during a draw, so there is nothing to measure
    # before one has happened.
    x_overhang, y_overhang = 1.4 * label_size, 3.0 * label_size
    try:
        fig.canvas.draw()
        to_points = 72.0 / fig.dpi
        axes_box = ax.get_window_extent()
        bottom = [t.get_window_extent() for t in gl.bottom_label_artists if t.get_visible()]
        left = [t.get_window_extent() for t in gl.left_label_artists if t.get_visible()]
        if bottom:
            x_overhang = (axes_box.y0 - min(b.y0 for b in bottom)) * to_points
        if left:
            y_overhang = (axes_box.x0 - min(b.x0 for b in left)) * to_points
    except Exception as e:
        myWprint(f'Could not measure the gridline labels, placing the axis titles from the '
                 f'label size instead. {str(e)}')

    x_tr = offset_copy(ax.transAxes, fig=fig, y=-(x_overhang + pad), units='points')
    y_tr = offset_copy(ax.transAxes, fig=fig, x=-(y_overhang + pad), units='points')

    ax.text(0.5, 0, xlabel, va='top', ha='center', fontsize=title_size, transform=x_tr)
    ax.text(0, 0.5, ylabel, va='bottom', ha='center', rotation='vertical',
            rotation_mode='anchor', fontsize=title_size, transform=y_tr)

    return gl


def add_map_colorbar(ax, mappable, label, size=24, labelsize=20):
    """Attach a colorbar whose height matches the drawn map (not the full axes box).

    Uses an axes-divider cax (axes_class=plt.Axes so it works with cartopy GeoAxes),
    which keeps the colorbar locked to the map's aspect-constrained height instead of
    overflowing vertically.
    """
    fig = ax.figure
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='4%', pad=0.15, axes_class=plt.Axes)
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label(label, size=size, labelpad=24, rotation=270)
    cbar.ax.tick_params(labelsize=labelsize)
    return cbar

# Canonical route legend, ordered: least distance, least time, least CO2
ROUTE_LEGEND_ORDER = ['dist', 'time', 'CO2t']
ROUTE_LEGEND_LABELS = {'dist': r'least distance', 'time': r'least time', 'CO2t': r'least CO$_2$'}


def route_legend_handles(colors=None, linestyle_dict=None):
    """Proxy legend handles for the three optimal routes in the canonical order
    (least distance, least time, least CO2). Using proxies guarantees the order and
    avoids duplicate entries when many routes share the same optimisation objective.
    """
    colors = {'CO2t': 'g', 'time': 'r', 'dist': 'DodgerBlue'} if colors is None else colors
    linestyle_dict = {'CO2t': 'solid', 'time': 'dashed', 'dist': 'dotted'} if linestyle_dict is None else linestyle_dict
    return [Line2D([0], [0], color=colors[o], linestyle=linestyle_dict[o], linewidth=2,
                   label=ROUTE_LEGEND_LABELS[o]) for o in ROUTE_LEGEND_ORDER]


def read_envField_nc(folder, field):
    """Canonical reader for the *produced* env-field shell files (wave.nc / curr.nc /
    wind.nc) written by netCDF_generator.makeNetCDF. Returns an xarray.Dataset.

    All plotting routines go through this one reader so env fields are fetched the
    same way across the whole visualizzazioni pipeline. `field` accepts
    'wave' | 'curr'/'current' | 'wind'. `folder` is the _e_Visualizzazioni run folder.
    """
    fname = {'wave': 'wave.nc',
             'curr': 'curr.nc', 'current': 'curr.nc',
             'wind': 'wind.nc'}[field.lower()]
    return xr.open_dataset(os.path.join(folder, fname))


def plot_env_field_shells(ax, ds, field, quiverSpacing=None, transform=None,
                          shell_style=None):
    """Cartopy-native env-field overlay, composable on an init_Mercator_ax() axis.

    Draws the produced shell field (already corridor-clipped, single-frame, in knots
    for currents/wind and metres for waves) in lon/lat with transform=PlateCarree.
    `field`: 'wave' | 'curr'/'current' | 'wind'.

    The CURRENT field goes through exactly the same renderer seam as the gif-like frames
    (envFieldGif.plot_crt_at_time): the magnitude raster is drawn here, then `spec['mode']`
    picks envStreamlines.draw_streamlines or envParticles.draw_particles. A shell is a single
    composite field, but it is NOT timeless -- each isochrone band carries the forcing at
    that band's own time, one isochrone step (typically 1 h) apart -- so advecting a particle
    cloud through it is a legitimate picture of the flow met along the corridor. With one
    frame there is no motion, so the particles read as a static flow texture; streak length
    is a relative speed, never a distance.

    shell_style   : renderer/style for the current field -- a preset name
                    ('particles-long', 'speed-fade', ...) or a partial override dict merged
                    over STREAM_DEFAULTS. See envFieldStyle.
    quiverSpacing : legacy explicit source-grid stride for the wind/wave arrows. None (the
                    default) derives the stride from a target arrow count instead, which is
                    what makes one setting work across domains and forcing resolutions.
    """
    transform = ccrs.PlateCarree() if transform is None else transform

    lat_var = 'lat' if 'lat' in ds.variables else 'latitude'
    lon_var = 'lon' if 'lon' in ds.variables else 'longitude'
    lon = ds[lon_var].to_numpy()
    lat = ds[lat_var].to_numpy()
    LON, LAT = np.meshgrid(lon, lat)

    field = field.lower()

    cmap_ = 'Greys'
    cmap_dict = {
        'curr': cmap_, # 'cividis'
        'wave': cmap_, # 'plasma'
        'wind': cmap_, # 'viridis'

    }

    if 'wave' in field:
        vmax_wave = 6                      # Hs raster cap [m]; also the arrow-length reference
        SWH = ds['wave_height'].to_numpy().astype(float)
        Hs_u = ds['Hs_u'].to_numpy().astype(float)
        Hs_v = ds['Hs_v'].to_numpy().astype(float)
        mask = (SWH > 50) | (~np.isfinite(SWH))  # 9999 fill -> land / no-data
        SWH[mask] = np.nan
        Hs_u[mask] = np.nan
        Hs_v[mask] = np.nan

        im = ax.pcolormesh(LON, LAT, SWH, cmap=cmap_dict['wave'], vmin=0, vmax=vmax_wave,
                           transform=transform, zorder=_SHELL_FIELD_ZORDER, shading='auto')
        add_map_colorbar(ax, im, 'Hs [m]')

        # Hs_u/Hs_v as stored are UNIT direction vectors (Cartesian_decomposition of the wave
        # direction), so multiply by SWH to make the arrow LENGTH proportional to Hs -- same
        # treatment the wind arrows get from their own velocity components.
        qspec = quiver_ref(
            resolve_quiver_kw('wave', {'step': quiverSpacing} if quiverSpacing else None),
            vmax_wave)
        s = quiver_step(qspec, len(lon))
        ax.quiver(LON[::s, ::s], LAT[::s, ::s], Hs_u[::s, ::s] * SWH[::s, ::s],
                  Hs_v[::s, ::s] * SWH[::s, ::s],
                  transform=transform, zorder=_SHELL_FIELD_ZORDER,
                  **quiver_draw_kw(ax, qspec))

    elif 'curr' in field:
        magn = ds['curr_magn'].to_numpy().astype(float)
        uo = ds['uo'].to_numpy().astype(float)
        vo = ds['vo'].to_numpy().astype(float)
        mask = (magn > 50) | (~np.isfinite(magn))
        magn[mask] = np.nan
        # NaN, not 0: it is what marks 'outside the isochrone corridor' for the renderers'
        # water mask, so streamline seeds and particle spawns stay inside the corridor.
        uo[mask] = np.nan
        vo[mask] = np.nan

        spec = resolve_stream_kw(shell_style)
        if spec['raster_smooth']:
            _, _, magn_s = _prep_uv(uo, vo, spec['raster_smooth'], 0)
            magn = np.where(np.isfinite(uo), magn_s, np.nan)
        im = ax.pcolormesh(LON, LAT, magn, cmap=cmap_dict['curr'], vmin=0, vmax=spec['vmax'],
                           transform=transform, zorder=_SHELL_FIELD_ZORDER, shading='auto')
        add_map_colorbar(ax, im, 'crt [kts]')

        # shell uo/vo are already in knots (make_crt_nc), unlike the gif's m/s source
        if spec['mode'] == 'particles':
            uvs = _UVStatic(uo, vo, lon, lat, spec['p_smooth'])
            bbox_ds = (float(np.min(lon)), float(np.max(lon)),
                       float(np.min(lat)), float(np.max(lat)))
            parts = advect_particles(None, [0], shell_style, bbox_ds, uv=uvs)[0][0]
            draw_particles(ax, parts, spec, transform, zorder=_SHELL_FIELD_ZORDER)
        else:
            d_kn = xr.Dataset({'uo': (('lat', 'lon'), uo), 'vo': (('lat', 'lon'), vo)},
                              coords={'lat': lat, 'lon': lon})
            draw_streamlines(ax, d_kn, lon, lat, np.isfinite(uo), spec, spec['vmax'],
                             zorder=_SHELL_FIELD_ZORDER)

    elif 'wind' in field:
        magn = ds['wind_magn'].to_numpy().astype(float)
        U10M = ds['U10M'].to_numpy().astype(float)
        V10M = ds['V10M'].to_numpy().astype(float)
        mask = (magn > 50) | (~np.isfinite(magn))
        magn[mask] = np.nan
        U10M[mask] = np.nan
        V10M[mask] = np.nan

        im = ax.pcolormesh(LON, LAT, magn, cmap=cmap_dict['wind'], vmin=0, vmax=30,
                           transform=transform, zorder=_SHELL_FIELD_ZORDER, shading='auto')
        add_map_colorbar(ax, im, 'Wind [kts]')

        # U10M/V10M are a real velocity, so the arrows are magnitude-PROPORTIONAL (same as
        # the gif frames); their length at 30 kn is a fixed fraction of the map width.
        qspec = resolve_quiver_kw('wind', {'step': quiverSpacing} if quiverSpacing else None)
        s = quiver_step(qspec, len(lon))
        ax.quiver(LON[::s, ::s], LAT[::s, ::s], U10M[::s, ::s], V10M[::s, ::s],
                  transform=transform, zorder=_SHELL_FIELD_ZORDER,
                  **quiver_draw_kw(ax, qspec))
    return


def envFieldPlot(folder, ax=None, wave=False, curr=False, wind=False, alpha_dep=True,
                 isoPlot=1, transform=None, proj_param_dict=None, coord_converter=None,
                 shell_style=None):
    """Compatibility dispatcher: reads the produced shell files via the canonical
    reader and draws them cartopy-native via plot_env_field_shells, then overlays the
    time isolines (goldenrod). `proj_param_dict`/`coord_converter` are accepted for
    backward compatibility but no longer used for drawing (cartopy handles projection).
    """
    outDir = folder.replace('/_d_Tracce/', '/_e_Visualizzazioni/')

    band_step = None
    for flag, field in [(wave, 'wave'), (curr, 'curr'), (wind, 'wind')]:
        if not flag:
            continue
        try:
            ds = read_envField_nc(outDir, field)
            # the isochrone step this shell was actually sampled with (netCDF_generator
            # stamps it); it is what makes the isolines below mark real colour transitions
            band_step = ds.attrs.get(ISOCHRONE_STEP_ATTR, band_step)
            plot_env_field_shells(ax, ds, field, transform=transform,
                                  shell_style=shell_style)
        except Exception as e:
            eprint(f'Could not produce {field} plot')
            eprint(str(e))

    if isoPlot:
        try:
            isoTable = pd.read_csv(folder.replace('/_e_Visualizzazioni/', '/_d_Tracce/') + '/IsolinesTable.csv')
            # Draw the isochrones ON the boundaries of the colour bands, so a line means "the
            # forcing changes forecast hour here" rather than an unrelated round number. The
            # band step read off the .nc is not what sets the drawn spacing (see below) -- it is
            # kept to VERIFY that the two still agree, which the skip-if-exists guard can break.
            if band_step is None:
                band_step = get_isochrones_step(isoTable)
                myWprint('Shell .nc carries no %s (built before this was recorded): assuming '
                         'the step it would get today (%g h). Delete the .nc to regenerate.'
                         % (ISOCHRONE_STEP_ATTR, band_step))
            # The drawn step is the ~5-isolines heuristic (get_isoline_step). With the current
            # rule it is always a MULTIPLE of the band step -- the band step is 3 h only when
            # the heuristic returns 12/24/48 h, and everything is a multiple of 1 h -- so every
            # drawn line falls exactly on a colour-band boundary. A .nc kept by the
            # skip-if-exists guard can have been built under a different rule, though (a 12 h
            # file against a 6 h heuristic is not a multiple), so check rather than assume.
            iso_step = get_isochrones_step(isoTable, for_plotting=True)
            if band_step and float(iso_step) % float(band_step):
                myWprint('Isoline step %g h is not a multiple of this shell\'s band step %g h: '
                         'the contours will NOT sit on the colour-band boundaries. The .nc was '
                         'built under a different rule -- delete it to regenerate.'
                         % (iso_step, band_step))
            # label EVERY drawn contour: `label_every` is an index stride into the levels, not
            # an interval in hours. Passing the step (e.g. 12) selects levels[::12] == [0], and
            # cost 0 has no contour, so clabel silently drew nothing.
            # above the field raster: at the historical zorder 1.5 the lines are hidden
            # wherever the shell is drawn, which is exactly where they are worth reading
            plot_isolines(ax, isoTable, 'time', color='#DAA520', step=iso_step,
                          transform=transform, label_every=1,
                          zorder=_SHELL_FIELD_ZORDER + 0.5)
        except Exception as e:
            eprint('Could not overlay isolines on env-field map')
            eprint(str(e))

    return


def load_shoreline_shapefile(shoreline_path='',  as_shape=False, projection_in=None, other_params=None):
    shoreline_path = shoreline_path.strip()
    shoreline_path = '/ne_10m_land/ne_10m_land.shp' if len(shoreline_path) == 0 else shoreline_path
    file_path = f'{get_path("data")}/shoreline/{shoreline_path}'

    if not os.path.exists(file_path):
        # raise Exception(f'[ERROR] Shoreline shapefile do not exist. Please provide a valid path. ')
        eprint(f'Shoreline shapefile do not exist. Please provide a valid path. No shoreline will be displayed. Provided path:\n{file_path}')
        return None

    return ShapelyFeature(Reader(file_path).geometries(), projection_in, **other_params) \
        if as_shape \
        else gpd.read_file(file_path)


def load_shoreline(resolution=3, as_shape=False, projection_in=None, other_params=None):
    res = [None, 'c', 'l', 'i', 'h', 'f'][resolution]
    other_params = dict(ec='k', fc='wheat') if other_params is None else other_params
    if res is not None:
        shoreline_dir = get_path('__data') + 'shoreline/GSHHS_shp'
        file_path = f'{shoreline_dir}/{res}/GSHHS_{res}_L1.shx'
        return ShapelyFeature(Reader(file_path).geometries(), projection_in, **other_params) \
                if as_shape \
                else gpd.read_file(file_path)
    else:
        myWprint('Skipping land plot - resolution level too low')
        return None


def plot_land(shoreline, graphName=None, ax=None, use_pseudocoast=False, plot_limits=[42, 82, -5, 30], projection=None):
    if use_pseudocoast:
        extended_graph_name, graph_limits = get_extended_graph_name(graphName, return_graph_limits=True)
        graph_dir = get_path('graph') + extended_graph_name
        coast = np.load(graph_dir + '/coastline.npz', allow_pickle=True)
        mask = coast['z'] < 0
        mask = np.ma.array(mask, mask=coast['z'] >= 0)
        ax.contourf(coast['lon'], coast['lat'], mask, colors=['blanchedalmond'], zorder=3)
        ax.contour(coast['lon'], coast['lat'], coast['z'], levels=0, colors='black', linewidths=0.5, zorder=4)
    else:
        # shoreline.plot(color='wheat', edgecolor='k', zorder=5, ax=ax)
        try:
            ax.add_feature(shoreline)
        except Exception:
            eprint(f'Problem plotting the shoreline. Skip.')
            pass


    plt.minorticks_on()
    plt.tick_params(which='minor', direction='out')

    # projection should be the same as plot_limits
    ax.set_extent(plot_limits, projection)

    # ax.grid(linestyle=':', linewidth=0.4)

    # The graticule and the axis titles used to be drawn here. They are `add_graticule`'s
    # now: they are not about land, and hanging them off this function meant a map drawn
    # with plot_coast=False carried no lon/lat annotation at all.

    # plt.tight_layout()

    return
