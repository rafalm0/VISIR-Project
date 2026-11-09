"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import time
import numpy as np
import os
import sys

if os.getenv('PYTHONPATH') is None:
    print(f'[ERROR] PYTHONPATH variable is not set. See Docs/Manual/VISIR-2_userManual.html for further details.')
    exit(-1)


from _c_Pesi.makeWeightedGraph import make_nx_graph
from _c_Pesi.envField_tInterp import envFields_timeInterp
from _c_Pesi.velocity_eval import vessel_response
from _c_Pesi.make_edge_weights import edge_weight
from _c_Pesi.Pesi_analytic import analytic_response
import datetime
from _c_Pesi.saveEdgeWeight import save_edgeWeight, pesi_output_paths
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.console_logger import (subblock_print, block_print, eprint, myprint, myWprint,
                                    log_time_budget)
from Utilita.exceptions import NamelistParseError
from Utilita.profiling import graph_counts, peak_rss_MB, save_performance_row
from Utilita.logging_utils import initialize_logging, save_namelist
from Utilita.product_log import job_epilogue, log_job_start, record_product_dir
from Utilita.utils import prompt_jobNames, parse_job_arg
from Utilita.read_namelists import read_namelist, report_namelist_error
from Utilita.readConstatsFile import read_const_speed
from Utilita.pathDefinition import get_path


def makePesi(namelist, saveFlag=0, jobName='', is_MAIN_Pesi=False, disable_prints=False):
    namelist.pesiCPUtimes = []

    try:
        wave, curr, wind, stokes, tauGrid, campi_namelist = envFields_timeInterp(namelist, disable_prints=disable_prints)
    except Exception as e:
        namelist.profiling = 0
        raise Exception(f'Error in time interpolation of environmental fields:\n{str(e)}')

    # Time grid. Derived from the namelist's ATD and the tau grid alone, so it
    # is known here -- which is what lets the namelists be logged before the
    # weights are computed rather than after they are saved.
    refdate = namelist.ATD
    isofmt = "%Y-%m-%dT%H:%M:%SZ"
    timeStamps = [(refdate + datetime.timedelta(minutes=float(x))).strftime(isofmt) for x in tauGrid]

    # `envFields_timeInterp` above is what BUILDS campi_namelist, so this is the
    # earliest point at which all three namelists exist. Everything still to
    # come -- vessel_response, edge_weight, make_nx_graph, np.savez -- is the
    # expensive part, and a run that dies in it now leaves its configuration
    # behind. Guarded by the same condition as save_edgeWeight so a run that
    # persists nothing still logs nothing.
    if saveFlag and not namelist.anlt_flag:
        try:
            pesi_outdir, pesi_outname = pesi_output_paths(namelist, timeStamps)
            save_namelist({'Grafi': namelist.graph, 'Pesi': jobName},
                          get_extended_graph_name(namelist.graph),
                          campi_namelist=campi_namelist, pesi_outdir=pesi_outdir,
                          pesi_outname=pesi_outname, pesi_namelist=namelist)
        except Exception as e:
            myWprint(f'Error saving namelist:\n{str(e)}')

    if namelist.profiling == 1:
        time_start = time.perf_counter()

    block_print('Vessel response', disable_prints=disable_prints)
    try:
        if namelist.anlt_flag:
            F, omega_parall, omega_cross, CO2_rate, delta = analytic_response(namelist, wave, curr, wind, stokes)
        else:
            use_transc_solver = 'tr' == namelist.VesselFunEval.deltaMethod.lower()
            F, omega_parall, omega_cross, CO2_rate, delta = vessel_response(namelist, wave, curr, wind, stokes,
                                                                            delta_method='tr' if use_transc_solver else 'it',
                                                                            disable_prints=disable_prints)
    except Exception as e:
        namelist.profiling = 0
        raise Exception(f'Error in vessel response:\n{str(e)}')

    ntime_steps = np.shape(F)[1]
    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start) / ntime_steps
        namelist.pesiCPUtimes = namelist.pesiCPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("vessel_response: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)

    if namelist.profiling == 1:
        time_start = time.perf_counter()


    block_print('Edge weight', disable_prints=disable_prints)
    try:
        SOG, sh_delay, sh_CO2t, CO2_rate = edge_weight(namelist, F, omega_parall, omega_cross, CO2_rate)
    except Exception as e:
        namelist.profiling = 0
        raise Exception(f'Error in edge_weight:\n{str(e)}')

    # The net grid, after `unify_env_field_dimensions` has taken the min across
    # forcings -- it can be narrower than ANY single per-forcing clip reported
    # above. `sh_delay.shape[1]` is the only authoritative count: the `times`
    # array saved beside it is built from the un-clipped tauGrid and so
    # over-promises exactly when the forcing fell short.
    #
    # Skipped for Tdep == 0: that is the static branch, whose tauGrid is the
    # single point [0] by construction (`envField_tInterp.py`), so there is no
    # horizon to fall short of and a row would only ever cry wolf.
    try:
        if namelist.Tdep != 0:
            log_time_budget('edge weights', namelist.ATD,
                            namelist.timeGrid.Ntau * namelist.timeGrid.Dtau / 60.0,
                            got_start=namelist.ATD,
                            got_h=(np.shape(sh_delay)[1] - 1) * namelist.timeGrid.Dtau / 60.0,
                            got_steps=np.shape(sh_delay)[1],
                            req_steps=int(namelist.timeGrid.Ntau) + 1,
                            disable_prints=disable_prints)
    except Exception as e:
        myWprint(f'Could not report the time budget: {str(e)}')

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start) / ntime_steps
        namelist.pesiCPUtimes = namelist.pesiCPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("edge_weight: %5.1f secs/timesteps %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)


    if namelist.profiling == 1:
        time_start = time.perf_counter()

    try:
        edges, g = make_nx_graph(namelist.graph, sh_delay, sh_CO2t, disable_prints=disable_prints)
    except Exception as e:
        namelist.profiling = 0
        raise Exception(f'Error in make_nx_graph:\n{str(e)}')

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start) / ntime_steps
        namelist.pesiCPUtimes = namelist.pesiCPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("make_nx_graph: %5.1f secs/timesteps %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)


    if namelist.profiling == 1:
        time_start = time.perf_counter()

    # NOTE: a hardcoded `saveFlag = False` used to sit here (under a
    # "todo remove this" marker), overriding the argument every caller
    # passes. `save_edgeWeight` has exactly one call site — the one below —
    # so _c_Pesi computed its edge weights and then threw them away: nothing
    # was ever persisted, and _d_Tracce silently routed on whatever .npz
    # happened to survive from an earlier run. The line was commented out
    # until commit 0a0c065e ("merge master and OLS models for MISSION
    # service") uncommented it, so it was a debug toggle re-enabled by
    # accident. `saveFlag` is honoured again.
    try:
        if saveFlag and not namelist.anlt_flag:
            save_edgeWeight(namelist, sh_delay, sh_CO2t, edges, timeStamps, wave, curr, wind, stokes, delta, campi_namelist, jobName=jobName, is_MAIN_Pesi=is_MAIN_Pesi, disable_prints=disable_prints)
    except Exception as e:
        namelist.profiling = 0
        raise Exception(f'Error saving Pesi:\n{str(e)}')

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start) / ntime_steps
        namelist.pesiCPUtimes = namelist.pesiCPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("save_edgeWeight: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)

    if namelist.profiling == 1:
        from _a_Grafi.utils_Grafi import get_extended_graph_name_from_namelist

        graph_namelist = read_namelist(namelist.graph, 'Grafi')
        graph_name = get_extended_graph_name_from_namelist(graph_namelist)
        n_nodes, n_edges = graph_counts(get_path('graph') + graph_name + '/')

        perfFileName = get_path('pesi', graph_name) + f'/Performance_{namelist.vessel}.csv'
        col_names = ['n_nodes', 'n_edges', 'nu', 'invDist', 'wave_Tint', 'current_Tint', 'stokes_Tint', 'wind_Tint',
                     'vessel_response', 'edge_weight', 'make_nx_graph', 'save_edgeWeight', 'peak_RSS_MB']
        perf_data = ([n_nodes, n_edges, graph_namelist.geometry.nu,
                      graph_namelist.geometry.invDx] + namelist.pesiCPUtimes + [peak_rss_MB()])
        # Reports and swallows, like the other three stages: profiling is diagnostic
        # output and used to abort the whole Pesi run when it failed.
        save_performance_row('Pesi', perfFileName, col_names, perf_data,
                             disable_prints=disable_prints)

    return g, sh_delay, sh_CO2t, edges, timeStamps, wave, curr, wind, stokes, delta, wave['b_date'], curr['b_date'], wind['b_date'], stokes['b_date'], campi_namelist, namelist


@job_epilogue
def Main(jobName='', disable_prints=False):
    initialize_logging()
    try:
        if jobName == '':
            user_choice, sorted_namelists = prompt_jobNames('Pesi')
            if user_choice == -1:
                return
            jobName = sorted_namelists[user_choice]

        log_job_start('Pesi', jobName, disable_prints=disable_prints)
        namelist = read_namelist(jobName, 'Pesi')
    except Exception as e:
        return report_namelist_error(e, jobName, 'Pesi')

    # The job-level folder. `makePesi` builds the real per-Plevel directories
    # (`saveEdgeWeight.pesi_output_paths`) but keeps them to itself, and they
    # differ per Plevel anyway -- this is the one folder the whole job writes
    # under, which is what the closing row is for.
    record_product_dir(get_path('pesi', get_extended_graph_name(namelist.graph)))

    isofmt = '%Y-%m-%dT%H:%M:%SZ'
    namelist.ATD = datetime.datetime.strptime(namelist.ATD, isofmt)

    # copied from _d_Tracce/MAIN_Tracce.py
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
                const_speed = read_const_speed()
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
    
        try:
            makePesi(namelist, saveFlag=1, jobName=jobName, is_MAIN_Pesi=True, disable_prints=disable_prints)
        except Exception as e:
            eprint(f'Error in makePesi:\n{str(e)}')
            return
        
        if idxPlevel == len(Plevels) - 1:
            block_print('** Completed run with Plevel = %s **' % Plevel, disable_prints=disable_prints)


        

if __name__ == "__main__":
    # D.2: --job NAMELIST  → run that namelist non-interactively
    #       (no flag)       → fall back to prompt_jobNames (legacy flow)
    job, _ = parse_job_arg('Pesi')
    sys.exit(Main(jobName=job) or 0)