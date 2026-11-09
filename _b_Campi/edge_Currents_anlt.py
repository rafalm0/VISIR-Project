"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import sys

import numpy as np
from tqdm import tqdm

from Utilita.read_namelists import read_namelist
from _a_Grafi.utils_Grafi import get_extended_graph_name, load_edge_orientation
from Utilita.console_logger import subblock_print, get_now_time
from Utilita.utils import geo_dist as hor_distance
import datetime
import os
import scipy.interpolate as interp
from Utilita.readConstatsFile import readConstants
from Utilita.pathDefinition import get_path


def analytic_currents(Techy_example, MIT_rankine=0):
    # parameters
    techy_vessel_namelist = read_namelist('Techy_example_3', 'Navi')
    # Vmax = 21.1
    Vmax = techy_vessel_namelist.engine.Vmax_kts
    # Nx = 371
    # Ny = 501
    Nx = 77
    Ny = 82
    Ntau = 12

    const = readConstants()
    deg2NM = const['conversion']['deg2NM']

    # BBOX_UL = [2.7, -45.299999999999997]  # BBOX lat, lon
    # BBOX_DR = [5.2, -43.450000000000003]  # BBOX lat, lon

    BBOX_UL = [2.16, -46.399999999999999]  # BBOX lat, lon
    BBOX_DR = [5.4, -43.359999999999999]  # BBOX lat, lon

    start = [5, -45]  # PATH lat, lon
    end = [3, -43.8]  # PATH lat, lon
    sing_coords = [3, -46.2]  # lat, lon

    linX = np.linspace(BBOX_UL[1], BBOX_DR[1], Nx)
    linY = np.linspace(BBOX_UL[0], BBOX_DR[0], Ny)

    [linXplaid, linYplaid] = np.meshgrid(linX, linY)

    Yout_re = (linXplaid - sing_coords[1]) * deg2NM
    Xout_re = (linYplaid - sing_coords[0]) * deg2NM * np.cos(np.deg2rad(sing_coords[0]))

    # length pars (scaleLengths_analyticCurrent)
    Rscale1 = hor_distance(sing_coords, start)
    Rscale2 = hor_distance(sing_coords, end)

    ratio21 = Rscale2 / Rscale1
    if ratio21 >= 3:
        print('WARNING: Start and End point not equally distant from flow singularity!')

    Rscale = hor_distance(start, end)

    Tscale = Rscale / Vmax

    # singularity pars (flowSing_pars)

    if Techy_example == 1:  # static
        gamma = 0
        if MIT_rankine:
            GG = 20
            sigma = 1.5  # sigma expressed in R (i.e., endpoint distance) units
            omega = [-GG / (2 * np.pi * sigma ** 2)]  # counter-clockwise
        else:
            omega = [-.9]
    else:  # dynamic (Techy's Example 3)
        gamma = -.3 / Tscale
        par_omega = -.5
        omega = [par_omega + t / Tscale for t in range(Ntau)]  # adim

    omega = np.array(omega) / Tscale  # % hrs^-1 %this introduces a scaling of the flow field with Vmax

    zo_crt = np.array([gamma * Xout_re - omega_i * Yout_re for omega_i in omega])  # kts
    me_crt = np.array([omega_i * Xout_re + gamma * Yout_re for omega_i in omega])  # kts
    # --- Tmp 2019 - 11 - 12 LC
    # zo_crt = np.ones_like(zo_crt)
    # me_crt = np.zeros_like(me_crt)
    # ---------------------------
    # crtMAGN_b = np.sqrt(np.add(np.power(zo_crt, 2), np.power(me_crt, 2)))
    #
    # a = munchify(scipy.io.loadmat('/DATA/AtlantOS/out/currentDyn_z23N_5_200_testPython/current.mat'))
    #
    # for t in range(Ntau):
    #     plt.imshow(crtMAGN_b[t], origin='bottom', extent=(min(linX), max(linX), min(linY), max(linY)))
    #     plt.colorbar()
    #     plt.show()

    # return zo_crt, me_crt, linX, linY
    return me_crt, zo_crt, linX, linY


def edge_crt_analytic(graph_name, Techy_example, Sint, disable_prints=False):
    subblock_print('Data loading...', disable_prints=disable_prints)
    extended_graph_name = get_extended_graph_name(graph_name)
    graphDir = get_path('graph') + extended_graph_name + '/'
    edges = np.load(graphDir + extended_graph_name + '.npz')
    nodes = np.load(graphDir + 'node_location.npz')
    psi_e = load_edge_orientation(extended_graph_name)
    sin = np.sin(np.deg2rad(psi_e))
    cos = np.cos(np.deg2rad(psi_e))
    if Sint == 0:
        S_method = 'Sint0'

    if Sint == 1:
        spatial_grid = np.load(graphDir + 'edgeCenters.npz')
        S_method = 'Sint1'

    subblock_print('Data processing...', disable_prints=disable_prints)

    uo_crt, vo_crt, linX, linY = analytic_currents(Techy_example)
    Ntau = np.shape(uo_crt)[0]

    t = range(Ntau)

    subblock_print('Generating field... (may take some time)', disable_prints=disable_prints)
    # for time in t:
    time_list = t if disable_prints else tqdm(t, desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout)
    for time in time_list:

        # subblock_print('     Iteration %s out of %s' % (1 + time - t[0], Ntau))
        uo = uo_crt[time, :, :]
        vo = vo_crt[time, :, :]

        # subblock_print('Generating field interpolating function...')
        f_uo = interp.interp2d(linX, linY, uo)
        f_vo = interp.interp2d(linX, linY, vo)

        # subblock_print('Evaluating interpolating function...')

        if Sint == 0:  # Spatial evaluation as mean between head and tail:
            uo_onNodes = np.empty(max(edges['edges'][:, 1]) + 1)
            vo_onNodes = np.empty(max(edges['edges'][:, 1]) + 1)

            for i in range(np.shape(nodes['node'])[0]):
                uo_onNodes[nodes['node'][i]] = f_uo(nodes['lon'][i], nodes['lat'][i])
                vo_onNodes[nodes['node'][i]] = f_vo(nodes['lon'][i], nodes['lat'][i])

            # subblock_print('Evaluating field as mean...')
            curr_x = np.squeeze([(uo_onNodes[head] + uo_onNodes[tail]) / 2 for head, tail in edges['edges']])
            curr_y = np.squeeze([(vo_onNodes[head] + vo_onNodes[tail]) / 2 for head, tail in edges['edges']])

        if Sint == 1:  # Spatial evaluation as linear interpolation in edge center:
            curr_x = np.squeeze([f_uo(i, j) for i, j in zip(spatial_grid['lon'], spatial_grid['lat'])])
            curr_y = np.squeeze([f_vo(i, j) for i, j in zip(spatial_grid['lon'], spatial_grid['lat'])])

        # subblock_print('Edge delay computation...')
        tmp_parall = np.add(np.multiply(curr_x, sin), np.multiply(curr_y, cos))
        tmp_cross = np.add(np.multiply(curr_y, sin), -np.multiply(curr_x, cos))

        if time == t[0]:
            w_parall = tmp_parall
            w_cross = tmp_cross
        else:
            w_parall = np.vstack((w_parall, tmp_parall))
            w_cross = np.vstack((w_cross, tmp_cross))

    subblock_print('Saving...', disable_prints=disable_prints)
    outDir = get_path('campi', extended_graph_name)
    os.makedirs(outDir, exist_ok=True)

    dateStr_start = '20000101H000000'
    dateStr_end = '20000101H110000'
    b_date = '2000010100'
    filename = '_'.join(('curr', dateStr_start, dateStr_end, S_method, f'b{b_date}'))

    if Techy_example == 1:
        timeStamps = ['2000-01-01T00:00:00Z']
    else:
        tFmt = "%Y-%m-%dT%H:%M:%SZ"
        timeStamps = [(datetime.datetime(2000, 1, 1) + datetime.timedelta(hours=t)).strftime(tFmt) for t in range(Ntau)]

    os.makedirs(outDir + b_date + '/', exist_ok=True)
    np.savez(outDir + b_date +'/' + filename, w_parall=w_parall.T, w_cross=w_cross.T,
             edges=edges['edges'], times=timeStamps)

    return outDir + b_date +'/'


if __name__ == "__main__":
    # graph_name = 'crt_analytic_nu05_inv025_T00'
    graph_name = 'crt_analytic'
    Techy_example = 3  # 1 = static  3 = dynamic
    vesselName = 'Techy_example_' + str(Techy_example)
    Sint = 1
    # zo_crt, me_crt, linX, linY = analytic_currents(Techy_example)
    edge_crt_analytic(graph_name, Techy_example, Sint)
