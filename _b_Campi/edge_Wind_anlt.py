"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
import datetime
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.console_logger import subblock_print
from Utilita.pathDefinition import get_path
from Utilita.angular_utils import *


def edge_wind_analytic(Sint, outFolder, disable_prints=False):

    subblock_print('Data loading...', disable_prints=disable_prints)
    extended_graph_name = get_extended_graph_name('wind_analytic')
    graphDir = get_path('graph') + extended_graph_name + '/'
    targetXY = np.load(graphDir + extended_graph_name + '.npz')

    psi_e = np.load(graphDir + 'edge_orientation.npz')['orientation']

    n_edges = len(psi_e)

    S_method = 'Sint%s' % Sint

    winds, timeStamps, folder, b_date = makeFakeWind(n_edges)

    psi_e_rep = np.tile(np.array(psi_e), (np.shape(winds['dir'])[1], 1)).T

    sin = np.sin(np.deg2rad(psi_e_rep))
    cos = np.cos(np.deg2rad(psi_e_rep))

    timeStamps_iso = [timeStamp.isoformat() + 'Z' for timeStamp in timeStamps]

    wind_magn = winds['magn']
    gamma_i = angleSwapToFrom(winds['dir'])
    # gamma_i = winds['dir'] - psi_e_rep
    gamma_i = (gamma_i - psi_e_rep) % 360
    gamma_i = angleSwapToFrom(gamma_i)
    # done in wind_analytic_response
    gamma_i = angleShift180(gamma_i)

    """
    DEBUG PLOT
    def f1(x, psi_e_rep):
            gamma_i = angleSwapToFrom(x)
            gamma_i = (gamma_i - psi_e_rep) % 360
            gamma_i = angleSwapToFrom(gamma_i)
        return angleShift180(gamma_i)
    
    def f2(x, psi_e_rep):
        return winds['dir'] - psi_e_rep
    
    x_plt = range(0, 361)
    
    for psi_e_rep in range(0, 8):
        color = 'C'+str(psi_e_rep)
        psi_e_rep *= 360/8
        plt.scatter(
            x_plt, 
            [f1(i, psi_e_rep) for i in x_plt], 
            marker='s', color=color, s=100, label=psi_e_rep
        )
        plt.scatter(
            x_plt, 
            [angleShift180(f2(i, psi_e_rep)) for i in x_plt],
            marker='o', color=color, edgecolor='k', s=50)
    plt.legend()
    """

    wind_parall = np.add(np.multiply(winds['uo'], sin),  np.multiply(winds['vo'], cos))
    wind_cross  = np.add(np.multiply(winds['vo'], sin), -np.multiply(winds['uo'], cos))

    dateStr_start = timeStamps_iso[0][:-1].replace('-', '').replace(':', '')
    dateStr_end = timeStamps_iso[-1][:-1].replace('-', '').replace(':', '')
    filename = '_'.join(('wind', dateStr_start, dateStr_end, S_method, 'b' + b_date))
    subblock_print('Saving %s...' % filename, disable_prints=disable_prints)
    os.makedirs(outFolder + b_date + '/', exist_ok=True)

    np.savez(outFolder + b_date + '/' + filename, wind_parall=wind_parall, wind_cross=wind_cross, psi_rel=gamma_i,
             wind_magn=wind_magn, edges=targetXY['edges'], times=timeStamps_iso)

    return outFolder + b_date + '/'


def makeFakeWind(n_edges):
    b_date = '2000010100'
    folder = '2000010100'
    timeStamps = [datetime.datetime(2000, 1, 1) + datetime.timedelta(minutes=x) for x in [0, 84.8, 84.9, 180]]

    dir_sample = [0, 0, 180, 180]  # deg dueN (from)

    winds = {}

    winds['magn'] = np.ones([n_edges, len(timeStamps)])
    winds['dir'] = np.multiply(np.ones([n_edges, len(timeStamps)]), dir_sample)

    winds['uo'], winds['vo'] = Cartesian_decomposition(winds['dir'])

    return winds, timeStamps, folder, b_date


if __name__ == "__main__":
    pass
