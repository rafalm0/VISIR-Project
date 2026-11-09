"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
import sys
import shutil

if os.getenv('PYTHONPATH') is None:
    print(f'[ERROR] PYTHONPATH variable is not set. See Docs/Manual/VISIR-2_userManual.html for further details.')
    exit(-1)


from Navi.MAIN_vesselModels_use import is_sailboat
from _a_Grafi.utils_Grafi import get_extended_graph_name, check_tracce_coords
from _c_Pesi.getEdgeWeight import get_edge_weight as edgeWeight
import time

from _c_Pesi.loadEnvFields import load_env_field
from Utilita.console_logger import (subblock_print, block_print, myprint, eprint, myWprint,
                                    log_time_budget)
from Utilita.profiling import peak_rss_MB, save_performance_row
from Utilita.logging_utils import save_namelist, save_console_out, initialize_logging
from Utilita.product_log import job_epilogue, log_job_start, record_product_dir
from Utilita.exceptions import NamelistParseError
from Utilita.read_namelists import check_ISO8601, read_namelist, get_vessel_suff, report_namelist_error
import networkx as nx
from _d_Tracce.GDT_simulation import gdt_simulation
from _d_Tracce.OPT_simulation import opt_simulation
import numpy as np
import datetime
from Utilita.pathDefinition import get_path
import pandas as pd

from Utilita.readConstatsFile import readConstants, read_const_speed
from Utilita.utils import prompt_jobNames, parse_job_arg


@job_epilogue
def Main(jobName='', disable_prints=False, is_benchmark=False, date=None, vessel=None):
    initialize_logging()
    try:
        if jobName == '':
            user_choice, sorted_namelists = prompt_jobNames('Tracce')

            if user_choice == -1:
                return

            jobName = sorted_namelists[user_choice]


        log_job_start('Tracce', jobName, disable_prints=disable_prints)
        namelist = read_namelist(jobName, 'Tracce')
    except Exception as e:
        return report_namelist_error(e, jobName, 'Tracce')

    if date is not None:
        # Same as in _b_Campi/MAIN_Campi.py: the CLI override lands after
        # read_namelist has already validated the namelist's own value.
        try:
            check_ISO8601(date, '--date')
        except NamelistParseError as e:
            return report_namelist_error(e, jobName, 'Tracce')
        namelist.ETD = date

    const_speed = read_const_speed()

    if const_speed > 0:
        myWprint(f'=============================================')
        myWprint(f'Using constant speed = {const_speed} kn')
        myWprint(f'=============================================')

    codes = []
    extended_graph_name, graph_limits, _ = get_extended_graph_name(namelist.graph, return_graph_limits=True)

    # The job-level folder, recorded here rather than from `namelist.outDir`:
    # that one is rebound per departure below and would leave the closing row
    # naming only the LAST iteration's leaf.
    record_product_dir(get_path('tracce', extended_graph_name))

    glonMin, glonMax, glatMin, glatMax = graph_limits
    sla, slo = namelist.start_coords
    ala, alo = namelist.arrival_coords

    # check route's extremes are inside the graph bounding box
    check_tracce_coords(sla, ala, slo, alo, glatMin, glatMax, glonMin, glonMax)

    # print("departure: %s" % namelist.start_coords)
    # print("arrival: %s" % namelist.arrival_coords)

    if vessel is not None:
        namelist.vessel = vessel

    ETD = datetime.datetime.fromisoformat(namelist.ETD.replace('Z', ''))

    delays = list(namelist.dep_delays)

    if namelist.power_levels.iterate == 1:
        try:
            Plevels = np.load(get_path('navi') + 'LUT/%s.npz' % namelist.vessel)['Plevels']
        except Exception:
            Plevels = [.7, .85, 1]
    else:
        if namelist.anlt_flag:
            Plevels = [1]
        else:
            # nave = naviNamelist(namelist.vessel)
            try:
                nave = read_namelist(namelist.vessel, 'Navi')
                if const_speed > 0 and len(nave.symbolic_model.g_given_STW) == 0:
                    raise Exception(f'[ERROR] Constant speed not available for {namelist.vessel}. Change vessel or set const_speed = 0')
                if const_speed <= 0 and 'swopp' in namelist.vessel.lower():
                    raise Exception(
                        f'[ERROR] SWOPP3 models only work with constant speed. Change vessel or set const_speed > 0')
            except (FileNotFoundError, NamelistParseError) as e:
                return report_namelist_error(e, namelist.vessel, 'Navi',
                                             referenced_by=f'Tracce job {jobName!r}')
            except Exception as e:
                # The two `raise Exception('[ERROR] ...')` above land here and
                # must keep printing exactly as before.
                eprint(f'Error reading vessel namelist:\n{str(e)}')
                return 2
            if nave.model.method.casefold() == 'lut':
                try:
                    ship_npz = np.load(get_path('navi_models') + 'LUT/%s.npz' % namelist.vessel)
                    plevels_var = 'Plevels' if 'Plevels' in list(ship_npz) else 'Plevel'
                    Plevels = ship_npz[plevels_var]
                    Plevels = [Plevels[(np.abs(Plevels - [namelist.power_levels.chi_values])).argmin()]]
                except Exception:
                    Plevels = [1]
                namelist.power_levels.chi_values = Plevels[0]
            else:
                Plevels = [namelist.power_levels.chi_values] if not isinstance(namelist.power_levels.chi_values, tuple) else namelist.power_levels.chi_values

    for idxPlevel, Plevel in enumerate(Plevels):
        block_print('** Plevel = %s **' % Plevel, disable_prints=disable_prints)
        namelist.power_levels.chi_values = Plevel

        if 'sail' in nave.model.type.casefold():
            namelist.power_levels.chi_values = 1
            Plevel_str = 'P000'
            vessel_str = '__'.join((namelist.vessel, Plevel_str, namelist.forcing.string))
        else:
            Plevel_str = 'P' + str(int(namelist.power_levels.chi_values * 100)).zfill(3)
            vessel_str = '__'.join((namelist.vessel, Plevel_str, namelist.forcing.string))

        for delay in delays:
            delay = int(delay)
            block_print('* Departure delay of %s hours *' % delay, disable_prints=disable_prints)
            namelist.delay = delay

            namelist.ATD = ETD + datetime.timedelta(hours=delay)
            ATD = datetime.datetime.strftime(namelist.ATD, '%Y%m%d_%H%M')
            ATD_print = datetime.datetime.strftime(namelist.ATD, '%Y-%m-%d %H:%M')
            block_print('* Departure date: %s' % ATD_print, disable_prints=disable_prints)

            suff = f'_const_speed{const_speed}kn' if const_speed > 0 else ''

            # Hull-condition suffix, withheld while no shipped vessel model reads
            # draft/trim/days_since_cleaning. Uncomment TOGETHER with the two
            # _c_Pesi path builders (saveEdgeWeight.py, readEdgeWeight.py) --
            # Pesi writes that directory name and Tracce reads it back.
            # vc_suff = '_' + get_vessel_suff(namelist)
            vc_suff = ''
            namelist.run += suff
            namelist.subDir = '/'.join((namelist.run, vessel_str + vc_suff, namelist.port_str, ATD, ''))

            namelist.outDir = get_path('tracce', extended_graph_name) + namelist.subDir
            os.makedirs(namelist.outDir, exist_ok=True)


            try:
                # hs is now None to reduce ram occupation
                weight_graph, sh_delay, sh_CO2t, refEdges, pesi_times, hs, crt, wind, stokes, delta, wave_b_date, crt_b_date, wind_b_date, stokes_b_date, campi_namelist, pesi_namelist = edgeWeight(namelist, disable_prints=disable_prints)
            except Exception as e:
                eprint(f'Error during edgeWeight:\n{str(e)}')
                namelist.profiling = 0
                continue

            # What this departure asked of the time grid, against the horizon the
            # Pesi product actually carries for it. Per delay, because each ATD
            # slices the product at its own offset and so gets its own horizon.
            # Read from `sh_delay.shape[1]`, not `len(pesi_times)`: the saved
            # `times` array is built from the un-clipped tauGrid and over-promises
            # precisely when the forcing ran short (LATENT_BUGS.md section 29).
            try:
                log_time_budget('routing', namelist.ATD,
                                namelist.timeGrid.Ntau * namelist.timeGrid.Dtau / 60.0,
                                got_start=pesi_times[0] if len(pesi_times) else None,
                                got_h=(np.shape(sh_delay)[1] - 1) * namelist.timeGrid.Dtau / 60.0,
                                got_steps=np.shape(sh_delay)[1],
                                req_steps=int(namelist.timeGrid.Ntau) + 1,
                                disable_prints=disable_prints)
            except Exception as e:
                myWprint(f'Could not report the time budget: {str(e)}')

            # Logged BEFORE the route is computed: a folder whose track
            # computation fails still records what it was asked to do.
            # NOTE under `profiling: 1` the dumped _namelist_Pesi.yaml differs
            # slightly from what the end-of-iteration dump used to write:
            # `edgeWeight` hands back the SAME object as `namelist` whenever the
            # weights are computed rather than read, so the old dump had picked
            # up this iteration's `CPUtimes` and any `profiling = 0` that
            # track_computation set on an internal error. Dumping here records
            # the configuration as given, which is what a logged namelist is
            # for; nothing reads `CPUtimes` back out of it.
            try:
                save_namelist({'Grafi': namelist.graph, 'Tracce': jobName}, extended_graph_name,
                              tracce_outdir=namelist.outDir, campi_namelist=campi_namelist,
                              pesi_namelist=pesi_namelist)
            except Exception as e:
                myWprint(f'Error saving namelist:\n{str(e)}')

            if namelist.profiling == 1:
                time_start = time.perf_counter()
                namelist.CPUtimes = []

            # maybe not needed anymore
            if weight_graph is None:
                eprint(namelist.subDir + ' simulation failed: missing EnvFields')
            else:
                try:
                    if is_sailboat(namelist.vessel) and False:
                        # no more dyn gdt
                        e_len = np.load(get_path('graph') + get_extended_graph_name(namelist.graph) + '/edgeLengths.npz')[
                            'edges_lengths']
                        e_len = np.tile(np.array(e_len), (np.shape(sh_delay)[1], 1)).T
                        mask = sh_delay / sh_delay
                        len_matrix = e_len * mask

                        from _c_Pesi.makeWeightedGraph import make_dist_graph

                        _, dist_graph = make_dist_graph(namelist.graph, sh_delay, len_matrix, disable_prints=disable_prints)

                    else:
                        dist_graph = nx.read_weighted_edgelist(
                            get_path('graph') + '%s/%s.weighted_edgelist' % (extended_graph_name, extended_graph_name))
                except Exception as e:
                    eprint(f'Error forming distance graph:\n{str(e)}')
                    namelist.profiling = 0
                    continue

                if namelist.profiling == 1:
                    time_elapsed = (time.perf_counter() - time_start)
                    namelist.CPUtimes = namelist.CPUtimes + [time_elapsed]
                    # print('dist_graph into CPUtimes')
                    memMB = peak_rss_MB()
                    # subblock_print("dist_graph: %5.1f secs %5.1f MByte" % (time_elapsed, memMB))
                try:
                    code = track_computation(namelist, weight_graph, dist_graph, sh_delay, sh_CO2t, refEdges, hs, crt, wind,
                                             delta, wave_b_date, crt_b_date, wind_b_date, EngLoad=namelist.power_levels.chi_values,
                                             disable_prints=disable_prints, is_benchmark=is_benchmark)
                    codes = codes + [code]
                except Exception as e:
                    eprint(f'Error during track computation:\n{str(e)}')
                    namelist.profiling = 0
                    codes += [301]
                    continue

                # Read off what the profiling row needs while the graph is still alive:
                # the `del` below is deliberate (it frees a large graph) but the writer
                # further down used to call weight_graph.size() after it, which always
                # raised UnboundLocalError and left Tracce with no Performance.csv.
                if namelist.profiling == 1:
                    prof_n_edges = weight_graph.size()
                    prof_Ntau = len(list(weight_graph.edges.values())[0]['time'])

                del weight_graph, dist_graph, sh_delay, sh_CO2t, hs, crt, wind, delta, wave_b_date, crt_b_date, wind_b_date

                block_print('* Completed run for departure date: %s' % ATD_print, disable_prints=disable_prints)
                block_print('* Completed run for a departure delay of %s hours *' % delay, disable_prints=disable_prints)
                if idxPlevel == len(Plevels) - 1:
                    block_print('** Completed run with Plevel = %s **' % Plevel, disable_prints=disable_prints)

                try:
                    save_console_out({'Grafi': namelist.graph, 'Tracce': jobName}, extended_graph_name, tracce_outdir=namelist.outDir)
                except Exception as e:
                    myWprint(f'Error during logging:\n{str(e)}')

                if namelist.profiling == 1:
                    if len(namelist.CPUtimes) == 5:
                        # sailboat has no least CO2 route
                        namelist.CPUtimes = namelist.CPUtimes + [np.nan, np.nan]

                    col_names = ['n_edges', 'Ntau', 'sh_delay_compute', 'nxGraphPop', 'sh_delay_tot',
                                 'dist_dijkstra', 'dist_tot', 'time_dijkstra', 'time_tot', 'CO2t_dijkstra', 'CO2t_tot']
                    if len(namelist.CPUtimes) == 7:
                        col_names = ['n_edges', 'Ntau', 'dist_graph', 'dist_dijkstra', 'dist_tot', 'time_dijkstra', 'time_tot', 'CO2t_dijkstra', 'CO2t_tot']
                    col_names = col_names + ['peak_RSS_MB']

                    perf_data = [prof_n_edges, prof_Ntau] + namelist.CPUtimes + [peak_rss_MB()]
                    save_performance_row('Tracce', namelist.outDir + '/Performance.csv',
                                         col_names, perf_data, disable_prints=disable_prints)

                # rerouting routine
                # if 'depDate' not in namelist.run and False:
                #     new_jobName = generate_rerouting_namelist_from_example(namelist, jobName=jobName,
                #                                                            tracce_outdir=namelist.outDir)
                #
                #     if len(new_jobName) > 0:
                #         shutil.copy(namelist.outDir + new_jobName,
                #                     get_path('namelist') + '/_d_Tracce/' + new_jobName)
                #         Main(new_jobName, disable_prints=disable_prints)

    badSim = codes.count(301)
    goodSim = codes.count(0)
    nSim = len(codes)
    if sum(codes):
        myWprint('%s out of %s simulations are not possible.' % (badSim, nSim))

    if os.path.exists(namelist.outDir):
        df = pd.DataFrame([[goodSim, badSim, nSim]], columns=['Done', 'Failed', 'Tot'])
        df.to_csv(namelist.outDir + 'SimulationStatus.csv', index=False)

    # toc = datetime.datetime.now()
    # simStart = now.strftime("%Y-%m-%d") + 'T' + now.strftime("%X") + 'Z'

    return


def track_computation(namelist, weight_graph, dist_graph, sh_delay, sh_CO2t, refEdges, hs, crt, wind, delta, wave_b_date, crt_b_date, wind_b_date, EngLoad=0, disable_prints=False, is_benchmark=False):
    if namelist.profiling == 1:
        time_start = time.perf_counter()
    if namelist.forcing.wave == 1 and hs == 'None' and 'cycloid' not in namelist.run.lower():
        # print('Reloading WAVES in track_computation')
        # reload waves from edge_delay_computation()
        const = readConstants()
        hrs2min = const['conversion']['hrs2min']
        if namelist.Tdep == 0:
            n_hours = 0
        else:
            n_hours = namelist.timeGrid.Ntau * namelist.timeGrid.Dtau * namelist.Tdep / hrs2min
        hs, _ = load_env_field(namelist, 'waves', n_hours)

    if namelist.profiling == 1:
        time_start = time.perf_counter()
    # change output into class attribute
    block_print('Least distance route', disable_prints=disable_prints)
    try:
        gdt_metrics, gdt_envFieldStats = gdt_simulation(namelist, dist_graph, sh_delay, sh_CO2t, refEdges, hs, crt, wind, delta, wave_b_date,
                                     crt_b_date, wind_b_date, EngLoad=EngLoad, disable_prints=disable_prints)
    except Exception as e:
        namelist.profiling = 0
        # raise Exception(f'Error during least dist computation:\n{str(e)}')
        eprint(f'Error during least dist computation:\n{str(e)}')
        gdt_metrics, gdt_envFieldStats = {}, {}

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start)
        namelist.CPUtimes = namelist.CPUtimes + [time_elapsed]
        # print('leastd into CPUtimes')
        memMB = peak_rss_MB()
        subblock_print("peak RAM: %5.1f MB" % (memMB), disable_prints=disable_prints)

    if is_sailboat(namelist.vessel) and False:
        extended_graph_name = get_extended_graph_name(namelist.graph)
        dist_graph = nx.read_weighted_edgelist(
            get_path('graph') + '%s/%s.weighted_edgelist' % (extended_graph_name, extended_graph_name))

    if namelist.profiling == 1:
        time_start = time.perf_counter()

    block_print('Least time route', disable_prints=disable_prints)
    try:
        time_metrics, time_envFieldStats = opt_simulation(namelist, weight_graph, dist_graph, sh_delay, sh_CO2t, refEdges, hs, crt, wind,
                                      delta, 'time', gdt_metrics, gdt_envFieldStats, wave_b_date, crt_b_date, wind_b_date,
                                                          EngLoad=EngLoad, disable_prints=disable_prints, is_benchmark=is_benchmark)
    except Exception as e:
        namelist.profiling = 0
        # raise Exception(f'Error during least time computation:\n{str(e)}')
        eprint(f'Least time route not possible:\n{str(e)}')
        # todo define exception codes and LUT table
        # return 301

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start)
        namelist.CPUtimes = namelist.CPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("peak RAM: %5.1f MB" % (memMB), disable_prints=disable_prints)
        time_start = time.perf_counter()

    if (namelist.anlt_flag != 1) and (namelist.forcing.wind != 1 or (namelist.forcing.wind and 'DFDS' in namelist.vessel) or (namelist.forcing.wind and 'SWOPP' in namelist.vessel)):
        block_print('Least CO2 route', disable_prints=disable_prints)
        try:
            co2_metrics, co2_envFieldStats = opt_simulation(namelist, weight_graph, dist_graph, sh_delay, sh_CO2t, refEdges, hs, crt, wind,
                                     delta, 'CO2t', gdt_metrics, gdt_envFieldStats, wave_b_date, crt_b_date, wind_b_date,
                                                            EngLoad=EngLoad, disable_prints=disable_prints)
        except Exception as e:
            namelist.profiling = 0
            if namelist.vessel != 'VISIR1_MIT':
                # raise Exception(f'Error during least CO2 computation:\n{str(e)}')
                eprint(f'Least CO2 route not possible:\n{str(e)}')

        if namelist.profiling == 1:
            time_elapsed = (time.perf_counter() - time_start)
            namelist.CPUtimes = namelist.CPUtimes + [time_elapsed]
            memMB = peak_rss_MB()
            subblock_print("peak RAM: %5.1f MB" % (memMB), disable_prints=disable_prints)
    return 0

if __name__ == "__main__":
    # D.2: --job NAMELIST  → run that namelist non-interactively
    #       (no flag)       → fall back to prompt_jobNames (legacy flow)
    # Also exposes --date and --vessel which Main() already accepts.
    job, ns = parse_job_arg(
        'Tracce',
        extra_args=[
            {'flags': ['--date'], 'default': None,
             'help': 'override the departure date (passes through to Main).'},
            {'flags': ['--vessel'], 'default': None,
             'help': 'override the vessel namelist name.'},
        ],
    )
    sys.exit(Main(jobName=job, date=ns.date, vessel=ns.vessel) or 0)
