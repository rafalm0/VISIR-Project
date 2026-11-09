"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import os

from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.pathDefinition import get_path
from Utilita.ProjectorClass import ProjectorClass

# Name of the global attribute with which netCDF_generator stamps every shell .nc with the
# isochrone step [h] it was sampled at. It lives here -- next to get_isochrones_step, which
# decides that step -- because both the writer (netCDF_generator) and the reader
# (mapPlot.envFieldPlot) need it and those two cannot import each other.
ISOCHRONE_STEP_ATTR = 'isochrone_step_hours'


def get_isoline_step(isolines_df, optim_var, nisolines=5):
    ref_vector_dict = {
        'time': [1, 3, 6, 12, 24, 48],  # [h]
        'CO2t': [1, 2, 10, 20, 50, 100, 500, 1000, 5000, 10000, 50000, 100000],  # [t]
        'dist': [1, 2, 10, 20, 50, 100, 500, 1000]   # [nm]
    }
    ref_vect = np.array(ref_vector_dict[optim_var])
    max_value = isolines_df[optim_var].max()
    return ref_vect[np.argmin(np.abs((ref_vect - max_value / nisolines)))]


def get_isochrones_step(IsolinesTable, for_plotting=False):
    time_step = get_isoline_step(IsolinesTable, 'time')
    if for_plotting:
        return time_step
    return 1 if time_step <= 6 else 3


def writeIsolinesTable(file, costDict, optim_obj):

    table_name = file.outDir + 'IsolinesTable.csv'

    extended_graph_name = get_extended_graph_name(file.graph)

    graph = np.load(get_path('graph') + '%s/%s.npz' % (extended_graph_name, extended_graph_name))
    lons, lats = np.meshgrid(graph['lon'], graph['lat'])
    lat = np.ravel(lats)
    lon = np.ravel(lons)

    costDict = {int(k): v for k, v in costDict.items()}
    costTable = pd.DataFrame([(node, costDict[node]) if node in costDict.keys()
                                 else (node, ) for node in range(len(lat))], columns=['nodeID', optim_obj])

    if os.path.exists(table_name):
        # todo: overwriting existent isotable
        # todo: problem when extended_graph_name is the same but bbox changed
        # todo: maye just overwrite table with warning print (save old one with different name?)
        IsolineTable = pd.read_csv(table_name)
        IsolineTable = IsolineTable.drop([optim_obj], axis=1, errors='ignore')
        IsolineTable = IsolineTable.merge(costTable, on='nodeID', how='outer')
        IsolineTable.to_csv(table_name, index=False)
    else:
        costTable.insert(loc=1, column='lat', value=lat)
        costTable.insert(loc=2, column='lon', value=lon)
        costTable.to_csv(table_name, index=False)
    return


def isolinesContour(Table, optim_var, plot_limits=[-180, 180, -90, 90], ax=None,
                    graphName='',  color=None, step=None,
                    output=1, rotate=0, outname=None, proj_param_dict=None, coord_converter=None):  # goldColor = '#DAA520'

    lstyle = ['dotted', 'dashed', 'solid'][['dist', 'time', 'CO2t'].index(optim_var)]
    if color is None:
        color = ['blue', 'red', 'green'][['dist', 'time', 'CO2t'].index(optim_var)]
        lstyle = ['dotted', 'dashed', 'solid'][['dist', 'time', 'CO2t'].index(optim_var)]
    if rotate:
        Table = Table.loc[(Table['lon'] >= plot_limits[2]) & (Table['lon'] <= plot_limits[3])]
        Table = Table.loc[(Table['lat'] >= plot_limits[0]) & (Table['lat'] <= plot_limits[1])]

    lons = Table['lon'].unique()
    lats = Table['lat'].unique()
    field2d = np.reshape(Table[optim_var].to_numpy(), (len(lats), len(lons)))
    n_fields = np.ceil(np.nanmax(Table[optim_var]))

    if step is None:
        step = get_isoline_step(Table, optim_var)

    step = max(step, 1)
    levels = np.arange(0, n_fields, step)
    widths = [0.5 + 1 * ((level % 3) == 0) for level in levels]

    plot_params = dict(colors=color, linewidths=widths,
                        zorder=1.5, linestyles=lstyle, cmap=None)
    clabel_params = dict(inline_spacing=0, fontsize=10, fmt='%d')

    if not ax:
        # not projected axes
        ax = plt
    else:
        # plot_params.update(proj_param_dict)
        # print('Proj ok', plot_params)
        # print(len(lons), len(lats))
        pass
        # print(len(lons), len(lats))
        # print(lats)
        # print(lons)
        # print('==========')

    lats, lons = coord_converter(lats, lons) if coord_converter != None else (lats, lons)

    if rotate:
        ax.contour(lats, lons, field2d.T, levels, **plot_params).clabel(**clabel_params)
    else:
        ax.contour(lons, lats, field2d, levels, **plot_params).clabel(**clabel_params)

    if output:
        cs = plt.contourf(lons, lats, field2d, levels)
        if outname:
            save_isolines(cs.collections, levels, outname)
            # countour2shp(cs, outname)
        return cs.collections

    else:
        return


def plot_isolines(ax, Table, optim_var, step=None, color=None, transform=None,
                  label_every=1, zorder=1.5, **compat):
    """Cartopy-native isoline (cost-contour) plot, composable on a Mercator `ax`.

    Reuses get_isoline_step() and the same field2d reshape / level logic as
    isolinesContour(), but draws in lon/lat with transform=PlateCarree so it
    registers on an init_Mercator_ax() axis. `isolinesContour` is intentionally
    left untouched (it is still used by makeNetCDF for isochrone-polygon extraction).
    Extra kwargs (e.g. proj_param_dict, coord_converter, plot_limits) are accepted
    and ignored for drop-in compatibility with call sites.

    label_every : label only every Nth level (1 = all, the historical behaviour). Needed
        when a fine `step` is used -- a 1 h isochrone step over a day's voyage draws 24
        contours, and labelling all of them buries the map. At step=1 h, label_every=3
        lands the labels on 0, 3, 6 ... i.e. exactly the levels the `widths` rule below
        (level % 3 == 0) already draws thicker.
    zorder : 1.5 keeps the historical layer, BELOW the env-field raster of a shell map
        (mapPlot._SHELL_FIELD_ZORDER = 3) -- there the lines are hidden wherever the field
        is drawn and only their labels (Text, zorder 3) show through. Pass a value above the
        raster when the contours are meant to be read against the field.
    """
    transform = ccrs.PlateCarree() if transform is None else transform

    lstyle = ['dotted', 'dashed', 'solid'][['dist', 'time', 'CO2t'].index(optim_var)]
    if color is None:
        color = ['blue', 'red', 'green'][['dist', 'time', 'CO2t'].index(optim_var)]

    lons = Table['lon'].unique()
    lats = Table['lat'].unique()
    field2d = np.reshape(Table[optim_var].to_numpy(), (len(lats), len(lons)))
    n_fields = np.ceil(np.nanmax(Table[optim_var]))

    if step is None:
        step = get_isoline_step(Table, optim_var)
    step = max(step, 1)
    levels = np.arange(0, n_fields, step)
    widths = [0.5 + 1 * ((level % 3) == 0) for level in levels]

    cs = ax.contour(lons, lats, field2d, levels, colors=color, linewidths=widths,
                    zorder=zorder, linestyles=lstyle, transform=transform)
    cs.clabel(levels=cs.levels[::max(int(label_every), 1)],
              inline_spacing=0, fontsize=14, fmt='%d')
    return


def save_isolines(cs, levels, outname):
    from Utilita.utils import save_json
    isolines = {}
    for i, level in enumerate(levels[:-1]):
        isolines[str(level)] = [list(zip(cs[i].get_paths()[k].vertices.tolist())) for k in range(len(cs[i].get_paths()))]
    save_json(isolines, outname+'.json')
    return

