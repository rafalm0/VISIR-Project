"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import time
import networkx as nx
from Validazioni.analytic_results import show_analytic_results
from Validazioni.benchmark_results import show_benchmark_results
from _a_Grafi.utils_Grafi import get_extended_graph_name, load_edge_orientation
from Utilita.console_logger import subblock_print, myWprint, eprint
from Utilita.profiling import peak_rss_MB
from Utilita.utils import get_node_ID
import numpy as np
from _d_Tracce.voyageplan import write_voyageplan, compute_delta_and_delta_a
from _d_Tracce.log import write_log
from _d_Tracce import pathInfo as pinfo
from Utilita.utils import geo_dist as hor_distance
from _d_Tracce.log import write_solutionsTable
from _d_Tracce.get_envField import trackEnvFields
from _d_Tracce.log_analitiche import write_anlt_log
from Utilita.read_namelists import read_namelist
from Utilita.utils import relative_delta
from Utilita.readConstatsFile import readConstants
from Utilita.pathDefinition import get_path
from Utilita.envField_utils import get_envFieldStats


def opt_simulation(namelist, weight_graph, dist_graph, sh_delay, sh_CO2t, edges, hs, crt, wind, delta, optim_obj,
                   gdt_metrics, gdt_envFieldStats, wave_b_date, crt_b_date, wind_b_date, EngLoad=0, disable_prints=False, is_benchmark=False):
    opt_t0 = time.time()
    extended_graph_name = get_extended_graph_name(namelist.graph)

    if namelist.profiling == 1:
        time_start = time.perf_counter()

    startID = int(get_node_ID(namelist.graph, namelist.start_coords))
    arrivalID = int(get_node_ID(namelist.graph, namelist.arrival_coords))

    # `np.any(... > 0)` rather than `np.nanmax(...) > 0`: an all-NaN sh_CO2t
    # (vessel without a CO2 model) makes nanmax emit 'All-NaN slice encountered'
    # on the way to the same answer. Identical result, no warning.
    Var2 = 'CO2t' if np.any(sh_CO2t > 0) else None

    opt_times, opt_CO2t, opt_path, opt_t_path = pinfo.selectOpt(namelist, weight_graph, optim_obj, startID, arrivalID, Var2=Var2, disable_prints=disable_prints)

    if np.isnan(opt_times[-1]):
        raise Exception('No path available')

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start)
        namelist.CPUtimes = namelist.CPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("least %s path: %5.1f secs %5.1f MB peak RAM" % (optim_obj, time_elapsed, memMB),
                       disable_prints=disable_prints)


    # if False and 'sail' in read_namelist(namelist.vessel, 'Navi').model.type.casefold():
        # no more dyn gdt
        # extended_graph_name = get_extended_graph_name(namelist.graph)
        # dist_graph = nx.read_weighted_edgelist(
        #     get_path('graph') + '%s/%s.weighted_edgelist' % (extended_graph_name, extended_graph_name))

    opt_edge_idx = [np.where((edges.T[0] == head) & (edges.T[1] == tail))[0][0] for head, tail in
                    zip(opt_path[:-1], opt_path[1:])]

    opt_dx = [dist_graph.get_edge_data(str(edge[0]), str(edge[1]))["weight"] for edge in
              zip(opt_path[:-1], opt_path[1:])]

    opt_dist = np.cumsum([0] + opt_dx)

    opt_dt = np.diff(opt_times)
    opt_SOG = list(opt_dx / opt_dt) + ['NaN']

    opt_t_length = time.time() - opt_t_path - opt_t0

    if namelist.Tdep == 0:
        taus = np.zeros_like(opt_times)
    if namelist.Tdep == 1:
        const = readConstants()
        hrs2min = const['conversion']['hrs2min']
        taus = np.floor(np.multiply(hrs2min / namelist.timeGrid.Dtau, opt_times)) * namelist.timeGrid.Dtau

        # if namelist.forcing.current:
            # max_Dtau = (np.shape(delta)[1] - 1) * namelist.timeGrid.Dtau
        # else:
            # max_Dtau = namelist.timeGrid.Dtau * namelist.timeGrid.Ntau  # emodpace test

        max_Dtau = (np.shape(sh_delay)[1] - 1) * namelist.timeGrid.Dtau

        # print('CHECK HERE FOR ENV FIELDS')

        if any(taus > max_Dtau):  # Persistent condition:
            taus[taus > max_Dtau] = max_Dtau
            myWprint("Navigation time exceed available environmental fields - assuming persisting conditions", disable_prints=disable_prints)
            with open(namelist.outDir + 'warning.txt', 'a+', encoding='utf-8') as f:
                f.write('Assuming persisting conditions during %s optimal simulation\n' % optim_obj)

    psi_e = load_edge_orientation(extended_graph_name)
    opt_COG = psi_e[opt_edge_idx]

    if namelist.forcing.current == 1:
        angleAttack = [delta[opt_edge_idx[i]][int(tau/namelist.timeGrid.Dtau)] for i, tau in enumerate(taus[:-1])]
        # wrapped: COG is already in [0, 360) but the drift correction is signed, so the bare
        # sum leaves the range on a due-north edge (COG == 0, angleAttack < 0) -- see HDGAvg
        opt_HDG = list((np.array(opt_COG) + np.array(angleAttack)) % 360) + ['NaN']
        opt_COG = list(opt_COG) + ['NaN']
    else:
        opt_COG = list(opt_COG) + ['NaN']
        opt_HDG = opt_COG

    opt_hs, opt_th_wave, opt_gamma_a, opt_wCro, opt_wPar, opt_crtMagn, opt_psi_w, opt_gamma_w, opt_windDir, opt_gamma_i, opt_windMagn = trackEnvFields(namelist, opt_edge_idx, taus, hs, crt, wind, opt_COG)

    opt_delta, opt_delta_a, opt_delta_i, opt_delta_w = compute_delta_and_delta_a(opt_HDG, opt_COG, opt_th_wave, opt_windDir, opt_psi_w)

    opt_t_env = time.time() - opt_t_path - opt_t_length - opt_t0

    # Part relative to synthetic fields (use of reduced units):
    if namelist.anlt_flag == 1:
        L0 = hor_distance(namelist.start_coords, namelist.arrival_coords)
        vessel_namelist = read_namelist(namelist.vessel, 'Navi')
        Vmax = vessel_namelist.engine.Vmax_kts
        T0 = L0 / Vmax
        opt_times = np.array(opt_times) / T0
        opt_dist = np.array(opt_dist) / L0

    # Writing output files:
    if np.nan in opt_path:
        eprint('Cannot write voyageplan')
        pass
    else:
        write_voyageplan(namelist, namelist.outDir + optim_obj, opt_path, opt_times,
                         opt_dist, opt_hs, opt_th_wave, opt_gamma_a, opt_delta, opt_delta_a, opt_delta_i, opt_delta_w, opt_SOG, opt_wPar, opt_wCro, opt_crtMagn, opt_psi_w, opt_gamma_w, opt_windDir, opt_gamma_i, opt_windMagn, opt_HDG, opt_COG,
                         opt_CO2t, EngLoad=EngLoad) #, wind_parall, wind_corss)

    opt_t_voyage = time.time() - opt_t_path - opt_t_length - opt_t_env - opt_t0

    opt_t_tot = time.time() - opt_t0

    try:
        EEOI = (opt_CO2t[-1] * 1e6) / opt_dist[-1]
    except Exception:
        EEOI = np.nan

    metrics = {'Duration': opt_times[-1], 'Distance': opt_dist[-1],  'CO2': opt_CO2t[-1], 'EEOI': EEOI,
               'EESH': opt_CO2t[-1]/opt_times[-1]}
    metrics_deltas = relative_delta(metrics, gdt_metrics)

    if not namelist.anlt_flag and not disable_prints:
        subblock_print('Least %s metrics:' % optim_obj)
        subblock_print('    - navigation distance: %.3f [nmi] (%+.1f%%)' % (metrics['Distance'], metrics_deltas['dDistance']))
        subblock_print('    - navigation duration: %.3f [hrs] (%+.1f%%)' % (metrics['Duration'], metrics_deltas['dDuration']))
        if (not np.isnan(metrics['CO2'])) and (metrics['CO2'] != 0):
            subblock_print('    - navigation CO2     : %.3f [t] (%+.1f%%)' % (metrics['CO2'], metrics_deltas['dCO2']))
        # if (not np.isnan(EEOI)) and (EEOI != 0):
        #     subblock_print('    - EEOI               : %.3f [gCO2/tCargo*nmi] (%+.1f%%)' % (metrics['EEOI'], metrics_deltas['dEEOI']))

    if namelist.profiling == 1 and not disable_prints:
        subblock_print('Elapsed time:')
        subblock_print('     Path:       %4.2f [s]' % opt_t_path)
        # subblock_print('     Length:     %4.2f [s]' % opt_t_length)
        # subblock_print('     EnvField:   %4.2f [s]' % opt_t_env)
        # subblock_print('     Voyageplan: %4.2f [s]' % opt_t_voyage)
        # subblock_print('    ------------------------')
        subblock_print('     Tot         %4.2f [s]' % opt_t_tot)

    envFieldStats = None

    if namelist.anlt_flag == 1:
        write_anlt_log(namelist.outDir + 'OPT', namelist, dist_graph, startID, arrivalID, opt_t_path, opt_t_env,
                       opt_t_tot)
        # todo add solutions also here
        show_analytic_results(namelist, metrics)

    else:
        if is_benchmark:
            show_benchmark_results(namelist, metrics)
        write_log(namelist.outDir + optim_obj, namelist, dist_graph, startID, arrivalID, opt_t_path,
                  opt_t_env, opt_t_tot, metrics, metrics_deltas, wave_b_date, crt_b_date, wind_b_date)

        # sol_fileName = namelist.outDir + 'Solutions.csv' # namelist.outDir.replace(namelist.subDir, 'Solutions.csv')
        # sol_fileName = namelist.outDir.replace(namelist.subDir, namelist.start+'_'+namelist.arrival) + '/Solutions.csv'
        sol_fileName = namelist.outDir + '/Solutions.csv'

        if 'coord' in namelist.endpoints.lower():
            departure = [namelist.coords.start_lat, namelist.coords.start_lon]
            arrival = [namelist.coords.end_lat, namelist.coords.end_lon]
        else:
            departure = str(namelist.portCodes.start)
            arrival = str(namelist.portCodes.arrival)

        env_fields_info = {
            'cumTime':   opt_times,
            'cumDist':   opt_dist,
            'SOG':       opt_SOG,
            'COG':       opt_COG,
            'HDG':       opt_HDG,
            'w_cross':   opt_wCro,
            'w_parall':  opt_wPar,
            'crtMagn'  : opt_crtMagn,
            'psi_w'    : opt_psi_w,
            'gamma_w'  : opt_gamma_w,
            'delta_w'  : opt_delta_w,
            'Hs':        opt_hs,
            'delta':     opt_delta,
            'psi_a':     opt_th_wave,
            'gamma_a':   opt_gamma_a,
            'delta_a':   opt_delta_a,
            'wind_magn': opt_windMagn,
            'wind_dir':  opt_windDir,
            'psi_i':     opt_windDir,
            'gamma_i':   opt_gamma_i,
            'delta_i':   opt_delta_i
        }

        envFieldStats = get_envFieldStats(env_fields_info)

        write_solutionsTable(sol_fileName, namelist, namelist.subDir + optim_obj + '_',
                             departure, arrival, namelist.graph, optim_obj, namelist.forcing.string, metrics,
                             metrics_deltas, len(opt_path), wave_b_date, crt_b_date, wind_b_date, envFieldStats, gdt_envFieldStats)

    return metrics, envFieldStats
