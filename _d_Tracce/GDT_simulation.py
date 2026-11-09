"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import time

from Utilita.envField_utils import get_envFieldStats
from Utilita.console_logger import subblock_print
from Utilita.profiling import peak_rss_MB
from Utilita.utils import relative_delta, get_node_ID
from _a_Grafi.utils_Grafi import get_extended_graph_name, load_edge_orientation
from _d_Tracce.geodetic_computation import gdt_compute
import numpy as np
from _d_Tracce.voyageplan import write_voyageplan, compute_delta_and_delta_a
from _d_Tracce.log import write_log
from Utilita.utils import geo_dist as hor_distance
from _d_Tracce.log import write_solutionsTable
from _d_Tracce.get_envField import trackEnvFields
from _d_Tracce.log_analitiche import write_anlt_log
from Utilita.read_namelists import read_namelist
from _d_Tracce.get_trackMetrics import trackMetrics


def gdt_simulation(namelist, dist_graph, sh_delay, sh_CO2t, edges, hs, crt, wind, delta, wave_b_date, crt_b_date, wind_b_date, EngLoad=0, disable_prints=False):
    gdt_t0 = time.time()
    extended_graph_name = get_extended_graph_name(namelist.graph)
    if namelist.profiling == 1:
        time_start = time.perf_counter()

    # Topological part of the path:
    startID = str(get_node_ID(namelist.graph, namelist.start_coords))
    arrivalID = str(get_node_ID(namelist.graph, namelist.arrival_coords))

    gdt_path, gdt_dist = gdt_compute(namelist, dist_graph, startID, arrivalID)

    gdt_t_path = time.time() - gdt_t0

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start)
        namelist.CPUtimes = namelist.CPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("least dist path: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB))

    # Dynamical part of the path:
    # print('Gathering geodetic voyageplan information...')
    # print('')
    gdt_edge_idx = [np.where((edges.T[0] == head) & (edges.T[1] == tail))[0][0] for head, tail in
                    zip(gdt_path[:-1], gdt_path[1:])]

    gdt_times, gdt_CO2t, taus = trackMetrics(namelist, gdt_edge_idx, sh_delay, sh_CO2t, 'dist')

    gdt_t_duration = time.time() - gdt_t_path - gdt_t0

    gdt_dt = np.diff(gdt_times)
    gdt_dx = np.diff(gdt_dist)
    gdt_SOG = list(gdt_dx / gdt_dt) + ['NaN']
    psi_e = load_edge_orientation(extended_graph_name)
    gdt_COG = psi_e[gdt_edge_idx]

    if namelist.forcing.current:  # or namelist.forcing.wind:
        angleAttack = [delta[gdt_edge_idx[i]][int(tau / namelist.timeGrid.Dtau)] for i, tau in enumerate(taus[:-1])]
        # wrapped: see the same line in OPT_simulation.py -- the two must stay in step
        gdt_HDG = list((np.array(gdt_COG) + np.array(angleAttack)) % 360) + ['NaN']
        gdt_COG = list(gdt_COG) + ['NaN']
    else:
        gdt_COG = list(gdt_COG) + ['NaN']
        gdt_HDG = gdt_COG

    gdt_hs, gdt_th_wave, gdt_gamma_a, gdt_wCro, gdt_wPar, gdt_crtMagn, gdt_psi_w, gdt_gamma_w, gdt_windDir, gdt_gamma_i, gdt_windMagn = trackEnvFields(namelist, gdt_edge_idx, taus, hs, crt, wind, gdt_COG)

    gdt_delta, gdt_delta_a, gdt_delta_i, gdt_delta_w = compute_delta_and_delta_a(gdt_HDG, gdt_COG, gdt_th_wave, gdt_windDir, gdt_psi_w)

    gdt_t_env = time.time() - gdt_t_path - gdt_t_duration - gdt_t0

    # Part relative to synthetic fields (use of reduced units):
    if namelist.anlt_flag == 1:
        L0 = hor_distance(namelist.start_coords, namelist.arrival_coords)
        vessel_namelist = read_namelist(namelist.vessel, 'Navi')
        Vmax = vessel_namelist.engine.Vmax_kts
        T0 = L0 / Vmax
        # print(L0)
        # print(Vmax)
        # print(gdt_dist[-1])
        # print(gdt_times[-1])
        gdt_times = np.array(gdt_times) / T0
        gdt_dist = np.array(gdt_dist) / L0

    # Writing output files:
    write_voyageplan(namelist, namelist.outDir + 'dist', gdt_path, gdt_times, gdt_dist, gdt_hs, gdt_th_wave, gdt_gamma_a,
                     gdt_delta, gdt_delta_a, gdt_delta_i, gdt_delta_w, gdt_SOG,
                     #gdt_wPar, gdt_wCro, gdt_windDir, gdt_windMagn, HDG, COG, gdt_CO2t, wind_parall, wind_cross)
                     gdt_wPar, gdt_wCro, gdt_crtMagn, gdt_psi_w, gdt_gamma_w, gdt_windDir, gdt_gamma_i, gdt_windMagn, gdt_HDG, gdt_COG, gdt_CO2t, EngLoad=EngLoad)

    gdt_t_voyage = time.time() - gdt_t_path - gdt_t_duration - gdt_t_env - gdt_t0

    gdt_t_tot = time.time() - gdt_t0

    try:
        EEOI = (gdt_CO2t[-1] * 1e6) / gdt_dist[-1]
    except Exception:
        EEOI = np.nan

    metrics = {'Duration': gdt_times[-1], 'Distance': gdt_dist[-1],  'CO2': gdt_CO2t[-1], 'EEOI': EEOI,
               'EESH': gdt_CO2t[-1]/gdt_times[-1]}
    metrics_deltas = relative_delta(metrics, metrics)

    if not namelist.anlt_flag and not disable_prints:
        subblock_print('Least distance metrics:')
        subblock_print('    - navigation distance: %.3f  [nmi]' % metrics['Distance'])
        subblock_print('    - navigation duration: %.3f  [hrs]' % metrics['Duration'])
        if (not np.isnan(metrics['CO2'])) and (metrics['CO2'] != 0):
            subblock_print('    - navigation CO2     : %.3f  [t]' % metrics['CO2'])
        # if (not np.isnan(EEOI)) and (EEOI != 0):
        #     subblock_print('    - EEOI               : %.3f  [gCO2/tCargo*nmi]' % metrics['EEOI'])
    if namelist.profiling == 1 and not disable_prints:
        subblock_print('Elapsed time:')
        subblock_print('     Path:       %4.2f [s]' % gdt_t_path)
        # subblock_print('     Duration:   %4.2f [s]' % gdt_t_duration)
        # subblock_print('     EnvField:   %4.2f [s]' % gdt_t_env)
        # subblock_print('     Voyageplan: %4.2f [s]' % gdt_t_voyage)
        # subblock_print('    ------------------------')
        subblock_print('     Tot         %4.2f [s]' % gdt_t_tot)

    if namelist.anlt_flag == 1:
        write_anlt_log(namelist.outDir + 'dist', namelist, dist_graph, int(startID), int(arrivalID), gdt_t_path,
                       gdt_t_duration + gdt_t_env, gdt_t_tot)
    else:
        write_log(namelist.outDir + 'dist', namelist, dist_graph, int(startID), int(arrivalID), gdt_t_path,
                  gdt_t_duration + gdt_t_env, gdt_t_tot, metrics, metrics_deltas, wave_b_date, crt_b_date, wind_b_date)

    # sol_fileName = namelist.outDir.replace(namelist.subDir, 'Solutions.csv')
    # sol_fileName = namelist.outDir + 'Solutions.csv'
    # sol_fileName = namelist.outDir.replace(namelist.subDir, namelist.start+'_'+namelist.arrival) + '/Solutions.csv'

    sol_fileName = namelist.outDir + '/Solutions.csv'

    if 'coord' in namelist.endpoints.lower():
        departure = [namelist.coords.start_lat, namelist.coords.start_lon]
        arrival = [namelist.coords.end_lat, namelist.coords.end_lon]
    else:
        departure = str(namelist.portCodes.start)
        arrival = str(namelist.portCodes.arrival)

    env_fields_info = {
        'cumTime':   gdt_times,
        'cumDist':   gdt_dist,
        'SOG':       gdt_SOG,
        'COG':       gdt_COG,
        'HDG':       gdt_HDG,
        'w_cross':   gdt_wCro,
        'w_parall':  gdt_wPar,
        'crtMagn' :  gdt_crtMagn,
        'psi_w'   :  gdt_psi_w,
        'gamma_w' :  gdt_gamma_w,
        'delta_w' :  gdt_delta_w,
        'Hs':        gdt_hs,
        'delta':     gdt_delta,
        'psi_a':     gdt_th_wave,
        'gamma_a':   gdt_gamma_a,
        'delta_a':   gdt_delta_a,
        'wind_magn': gdt_windMagn,
        'wind_dir':  gdt_windDir,
        'psi_i':     gdt_windDir,
        'gamma_i':   gdt_gamma_i,
        'delta_i':   gdt_delta_i
    }

    envFieldStats = get_envFieldStats(env_fields_info)

    write_solutionsTable(sol_fileName, namelist, namelist.subDir + 'dist_',
                         departure, arrival, namelist.graph, 'dist', namelist.forcing.string, metrics,
                         metrics_deltas, len(gdt_path), wave_b_date, crt_b_date, wind_b_date, envFieldStats, envFieldStats)

    return metrics, envFieldStats
