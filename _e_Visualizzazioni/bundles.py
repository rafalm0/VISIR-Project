"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
from Utilita.console_logger import subblock_print
from _d_Tracce.voyageplan import read_voyageplan
from _e_Visualizzazioni.mapBase import (init_Mercator_ax, plot_map, plot_forbidden_area,
                                        forbidden_legend_handle)
import glob
import cartopy.crs as ccrs
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.pyplot as plt
import numpy as np


def plot_bundle(ax, runDirs, month0=11, opt_obj='CO2t', transform=None):
    """Cartopy-native monthly route bundle, composable on an init_Mercator_ax() axis.

    Draws each route in lon/lat (transform=Geodetic), colour-coded by departure month
    with a plasma colormap, and attaches the month colorbar. Reuses read_voyageplan,
    the month-colour logic and add_colorbar.
    month0: calendar month number (1=January .. 12=December) that anchors the colormap.
    """
    transform = ccrs.Geodetic() if transform is None else transform
    month0 = 1 if month0 < 1 else (12 if month0 > 12 else month0)

    cmap_in = plt.cm.get_cmap('plasma')
    norm_vals = np.linspace(0, 1, 12)
    colors = cmap_in(norm_vals)[::-1]
    idx_0 = 11 - month0 + 2
    colors = colors[idx_0:].tolist() + colors[:idx_0].tolist()
    colors = colors[::-1]
    months = ['12', '11', '10', '09', '08', '07', '06', '05', '04', '03', '02', '01']
    cMap_label = ['December', 'November', 'October', 'September', 'August', 'July', 'June', 'May', 'April', 'March', 'February', 'January']

    # plot least dist as a black dotted reference
    try:
        voyage_file = [fileName for fileName in glob.glob(runDirs[0] + '/dist*voyageplan.json')][0]
        voyageplan = read_voyageplan(voyage_file)
        ax.plot(voyageplan['lon'], voyageplan['lat'], ':k', zorder=5, transform=transform)
    except Exception:
        pass

    for runDir in runDirs:
        try:
            try:
                # look for least-dist voyageplan
                voyage_file = [fileName for fileName in glob.glob(runDir + '/dist*voyageplan.json')][0]
                voyageplan = read_voyageplan(voyage_file)
                month = voyageplan['ISO_date'][0].split('-')[1]
            except Exception:
                # look for least-CO2t|time voyageplan
                voyage_file = [fileName for fileName in glob.glob(runDir + f'/{opt_obj}*voyageplan.json')][0]
                voyageplan = read_voyageplan(voyage_file)
                month = voyageplan['ISO_date'][0].split('-')[1]

            c_idx = months.index(month)

            add_track(runDir, ax, colors[c_idx], opt_obj=opt_obj, transform=transform)
        except Exception:
            # subblock_print(f'Error adding route to Bundle plot with months:\n\t\terror for route in\n{runDir}')
            pass

    add_colorbar(colors, [lbl_[:3] for lbl_ in cMap_label], 'Month', ax)
    return


def MAIN(runDirs, plot_title, shoreline, plot_limits=[-180, 180, -90, 90], month0=11, outDir=None, opt_obj='CO2t',
         proj_param_dict=None, projection=None, projector=None, forbidden=None):
    """
    Function that plots monthly bundle with plasma colorbar.
    Composes init_Mercator_ax -> plot_bundle -> plot_map. `proj_param_dict`,
    `projection`, `projector` are kept for backward compatibility but unused.
    month0: Calendar month number (1 for January, 12 for December) serving as the origin of the colormap
    forbidden: the Grafi namelist's forbidden-area polygons, already resolved by
        `MAIN_Visualizzazioni` (mapBase.forbidden_area_geometries). Passed in rather than
        read here so the missing-file warning is printed once per run, not once per figure.
    """
    xmin, xmax, ymin, ymax = plot_limits
    bbox = (xmin, xmax, ymin, ymax)

    fig, ax, gl = init_Mercator_ax(*bbox, figsize=(7, 9))

    plot_bundle(ax, runDirs, month0=month0, opt_obj=opt_obj)

    plot_map(bbox, ax=ax, shoreline=shoreline)

    # The polygons are why the bundle has a hole in it; without them the reader has no way
    # to tell a routing constraint from a routing failure. This figure carries only a month
    # colorbar, so the swatch legend is the sole thing that names the red area.
    if plot_forbidden_area(forbidden, ax):
        ax.legend(handles=[forbidden_legend_handle()], fontsize=16, loc='upper right')

    plt.title(plot_title, fontsize=26)
    plt.tight_layout()

    if outDir != None:
        [plt.savefig('%s/bundle_months_%s.%s' % (outDir, opt_obj, fmt), format=fmt) for fmt in ['png']]
    plt.close()

    return


def add_track(simulationDir, ax, color, lstyle='solid', opt_obj='CO2t', transform=None, **compat):
    transform = ccrs.Geodetic() if transform is None else transform
    voyage_file = [fileName for fileName in glob.glob(simulationDir + '/%s*voyageplan.json' % opt_obj)][0]
    voyageplan = read_voyageplan(voyage_file)

    ax.plot(voyageplan['lon'], voyageplan['lat'], c=color, linestyle=lstyle, zorder=5, transform=transform)
    ax.scatter(voyageplan['lon'][0], voyageplan['lat'][0], marker='*', s=150,
               facecolor='gold', edgecolor='black', linewidths=1.0, zorder=10,
               transform=ccrs.PlateCarree())
    return


def add_colorbar(colors, labels, map_label, ax):
    cm = LinearSegmentedColormap.from_list('test', colors, N=len(colors))
    sm = plt.cm.ScalarMappable(cmap=cm)
    sm._A = []
    # divider cax (axes_class=plt.Axes for cartopy GeoAxes) keeps the colorbar
    # locked to the map's aspect-constrained height instead of overflowing
    fig = ax.figure
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='4%', pad=0.15, axes_class=plt.Axes)
    cbar = fig.colorbar(sm, cax=cax, ticks=list(np.linspace(1 / (2 * len(labels)), 1 - 1 / (2 * len(labels)), len(labels))))
    cbar.ax.set_yticklabels([tick for tick in labels])
    cbar.ax.tick_params(labelsize=18)
    cbar.set_label(map_label, rotation=270, labelpad=26, size=24)
    return
