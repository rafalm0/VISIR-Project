"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
import numpy as np
import scipy.interpolate as interp
import networkx as nx

from Utilita.read_namelists import read_namelist
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.console_logger import subblock_print
from Utilita.readConstatsFile import readConstants
from Utilita.pathDefinition import get_path


def edge_weights_computation(graph_name, y_zero, disable_prints=False):
    extended_graph_name = get_extended_graph_name(graph_name)
    graphDir = get_path('graph') + extended_graph_name + '/'
    b_date = '2000010100'
    outDir = get_path('campi', extended_graph_name) + b_date + '/'
    os.makedirs(outDir, exist_ok=True)

    subblock_print('Data loading...', disable_prints=disable_prints)
    myGraph = np.load(graphDir + '%s.npz' % extended_graph_name)
    edge_lengths = np.load(graphDir + 'edgeLengths.npz')
    e_len = edge_lengths['edges_lengths'][:]
    t_grid = np.load(graphDir + 'edgeCenters.npz')

    subblock_print('Speed computation...', disable_prints=disable_prints)

    lon = myGraph['lon']
    lat = myGraph['lat']
    nj = len(lon)
    ni = len(lat)

    linX = np.linspace(min(lon), max(lon), nj)
    linY = np.linspace(min(lat), max(lat), ni)

    const = readConstants()
    deg2NM = const['conversion']['deg2NM']
    NM2m = const['conversion']['NM2m']
    ms2kts = const['conversion']['ms2kts']
    g0 = const['physics']['g0']

    linXplaid, linYplaid = np.meshgrid(linX, linY)
    Y0plaid = y_zero * np.ones_like(linYplaid)
    DeY = deg2NM * NM2m
    Yout = (linYplaid - Y0plaid) * DeY

    Yout[Yout > 0] = 0
    Yout = abs(Yout)

    cycloid_vessel_namelist = read_namelist('Cycloid', 'Navi')
    # Vmax = 21.1
    Vmax = cycloid_vessel_namelist.engine.Vmax_kts
    field = ms2kts * np.sqrt(2 * g0 * Yout)
    field_end = ms2kts * np.sqrt(2 * g0 * (abs(y_zero - 40.47) * DeY))
    field = field * Vmax / field_end

    # following is used if Sint=0:
    speed_lin = [(field[i[0] // nj, i[0] % nj] + field[i[1] // nj, i[1] % nj])/2 for i in myGraph['edges']]  # average of node values for each edge: mean --> OK
    np.savetxt(outDir + 'field.csv', field, delimiter=',')

    # following is used if Sint=1:
    f_field = interp.interp2d(myGraph['lon'], myGraph['lat'], field)  # interpolating function on graph nodes
    speed = np.squeeze([f_field(i, j) for i, j in zip(t_grid['lon'], t_grid['lat'])])  # evaluation on edge baricenters

    subblock_print('Edge delay computation...', disable_prints=disable_prints)
    edgeDelay_lin = e_len/speed_lin  # Sint=0
    edgeDelay     = e_len/speed      # Sint=1

    subblock_print('Saving...', disable_prints=disable_prints)
    np.savetxt(outDir + 'edgeDelay_lin.csv', edgeDelay_lin, delimiter=',')
    np.savetxt(outDir + 'edgeDelay.csv', edgeDelay, delimiter=',')

    np.savez(outDir + 'weight_lin.npz', speed=speed_lin, edgeDelay_lin=edgeDelay_lin)
    np.savez(outDir + 'weight.npz', speed=speed, edgeDelay=edgeDelay)

    graph = nx.DiGraph()
    graph.add_weighted_edges_from(zip(myGraph['edges'][:, 0], myGraph['edges'][:, 1], edgeDelay_lin))
    nx.write_weighted_edgelist(graph, outDir + '%s_lin.weighted_edgelist' % extended_graph_name)

    graph = nx.DiGraph()
    graph.add_weighted_edges_from(zip(myGraph['edges'][:, 0], myGraph['edges'][:, 1], edgeDelay))
    nx.write_weighted_edgelist(graph, outDir + '%s.weighted_edgelist' % extended_graph_name)

    return outDir

if __name__ == "__main__":

    graph_name = 'analytic_nu05_inv060_T0.0'
    y_zero = 41.0
    edge_weights_computation(graph_name, y_zero)
