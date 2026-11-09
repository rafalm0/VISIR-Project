"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
import sys

if os.getenv('PYTHONPATH') is None:
    print(f'[ERROR] PYTHONPATH variable is not set. See Docs/Manual/VISIR-2_userManual.html for further details.')
    exit(-1)


import time
import numpy as np
from _b_Campi.edge_Waves import edge_wave_computation as e_wave
from _b_Campi.edge_Currents import edge_curr_computation as e_crt
from _b_Campi.edge_Wind import edge_wind_computation as e_wind
from _b_Campi.edge_Waves_anlt import edge_weights_computation as e_wave_anlt
from _b_Campi.edge_Currents_anlt import edge_crt_analytic as e_crt_anlt
from _b_Campi.edge_Wind_anlt import edge_wind_analytic as e_wind_anlt
from Utilita.logging_utils import save_namelist, save_console_out, initialize_logging
from Utilita.product_log import job_epilogue, log_job_start, record_product_dir
from Utilita.exceptions import NamelistParseError
from Utilita.read_namelists import check_ISO8601, read_namelist, report_namelist_error
from _a_Grafi.utils_Grafi import get_graph_info, get_extended_graph_name
from Utilita.utils import prompt_jobNames, parse_job_arg
from Utilita.pathDefinition import get_path
from Utilita.console_logger import (myprint, myWprint, block_print, subblock_print, eprint,
                                    report_time_budget)
from Utilita.profiling import graph_counts, peak_rss_MB, save_performance_row

@job_epilogue
def MAIN(jobName='', date=None, disable_prints=False):
    initialize_logging()
    try:
        if jobName == '':
            user_choice, sorted_namelists = prompt_jobNames('Campi')

            if user_choice == -1:
                return

            jobName = sorted_namelists[user_choice]

        log_job_start('Campi', jobName, disable_prints=disable_prints)
        inputNameList = read_namelist(jobName, 'Campi')
    except Exception as e:
        return report_namelist_error(e, jobName, 'Campi')

    if date is not None:
        # `--date` overrides startTime AFTER read_namelist, so it bypasses the
        # check there; validate it too rather than let it reach readEnvFields.
        try:
            check_ISO8601(date, '--date')
        except NamelistParseError as e:
            return report_namelist_error(e, jobName, 'Campi')
        inputNameList.startTime = date

    try:
        gnamelist = read_namelist(inputNameList.graph, 'Grafi')
    except (FileNotFoundError, NamelistParseError) as e:
        return report_namelist_error(e, inputNameList.graph, 'Grafi',
                                     referenced_by=f'Campi job {jobName!r}')
    coords = gnamelist.extremes
    lon_0 = coords.lonMin

    graph_info = get_graph_info(inputNameList.graph, lon_0=lon_0)
    outFolder = get_path('campi', graph_info['ext_graph_name'])
    os.makedirs(outFolder, exist_ok=True)
    record_product_dir(outFolder)

    if inputNameList.anlt_flag:
        block_print('Analytic', disable_prints=disable_prints)
        out_path = None
        if inputNameList.forcing.current:
            block_print('current', disable_prints=disable_prints)
            Techy_example = 3  # tDep
            out_path = e_crt_anlt(inputNameList.graph, Techy_example, inputNameList.Sint, disable_prints=disable_prints)
        elif inputNameList.forcing.wave:
            block_print('wave', disable_prints=disable_prints)
            y_zero = 41.0
            out_path = e_wave_anlt(inputNameList.graph, y_zero, disable_prints=disable_prints)
        elif inputNameList.forcing.wind:
            block_print('wind', disable_prints=disable_prints)
            out_path = e_wind_anlt(inputNameList.Sint, outFolder, disable_prints=disable_prints)

        extended_graph_name = get_extended_graph_name(inputNameList.graph)

        try:
            save_namelist({'Grafi': inputNameList.graph, 'Campi': jobName}, extended_graph_name, campi_outdir=out_path, is_analytic=True)
        except Exception as e:
            myWprint(f'Error saving namelist:\n\t\t\t\t{str(e)}', disable_prints=disable_prints)

        try:
            save_console_out({'Grafi': inputNameList.graph, 'Campi': jobName}, extended_graph_name)
        except Exception as e:
            eprint(f'Error in logging:\n\t\t\t\t{str(e)}', disable_prints=disable_prints)
            return

    else:


        if inputNameList.profiling == 1:
            inputNameList.CPUtimes = []
            inputNameList.nt_curr = np.nan
            inputNameList.nt_wave = np.nan
            inputNameList.nt_stokes = np.nan
            inputNameList.nt_wind = np.nan
            time_start = time.perf_counter()

        # `dayStep` converts a file index into the day offset `i` that
        # `readEnvFields.get_readNetCDF` turns into `timedelta(days=i)` to pick
        # the next file out of the `<YYYYMMDD>/` archive. It used to be written
        # inline as `day / forcing_frequency[field]`, which raised
        # ZeroDivisionError on a namelist that left the (now withdrawn) key at 0
        # -- and did so in the custom-file branch too, where `i` is never read.
        if any(inputNameList.forcing_fileNames.values()):  # using custom files
            netCDF_path = inputNameList.forcing_fileNames
            nFiles = inputNameList.forcing
            # One file per forcing, so `day` is always 0 and the offset with it.
            # The edge_* readers infer the real `forcing_frequency` off the
            # netCDF they open (readEnvFields.infer_files_per_day).
            dayStep = {field: 0.0 for field in inputNameList.forcing}
        else:
            nFiles = {}
            netCDF_path = {}
            dayStep = {}
            for field in inputNameList.forcing:
                frequency = inputNameList.forcing_frequency[field]
                nFiles[field] = inputNameList.n_days * frequency
                # fractionary number (e.g. 10 days in one file)
                nFiles[field] = max(int(nFiles[field]), 1)
                netCDF_path[field] = None
                dayStep[field] = 1.0 / frequency if frequency else 1.0

        codes = []

        if inputNameList.forcing.current:
            time_start = time.perf_counter()
            inputNameList.sol_time = 0.0
            block_print('Current', disable_prints=disable_prints)

            for day in range(nFiles['current']):
                try:
                    infoString = 'Current file %s / %s - ' % (day+1, nFiles['current'])
                    codes = codes + [e_crt(jobName, inputNameList, graph_info, inputNameList.startTime,
                                           inputNameList.Sint, outFolder, day * dayStep['current'],
                                           infoString, netCDF_path['current'], inputNameList.n_days, lon_0=lon_0,
                                           disable_prints=disable_prints)]
                except Exception as e:
                    eprint(f'Error processing {infoString.replace(" - ", "")}:\n\t\t\t\t\t{str(e)}')
                    codes += [102]
                    inputNameList.profiling = 0
                    pass

            if inputNameList.profiling == 1:
                time_elapsed = (time.perf_counter() - time_start) / nFiles['current'] / inputNameList.nt_curr
                # Two values per forcing, matching the [0, 0] the disabled branch
                # appends. The SOL time is accumulated over the per-day files by
                # edge_*.py; appending it there gave one value PER FILE and made the
                # row length depend on n_days.
                sol_mean = inputNameList.sol_time / nFiles['current']
                inputNameList.CPUtimes = inputNameList.CPUtimes + [sol_mean, time_elapsed]
                memMB = peak_rss_MB()
                subblock_print("current: %5.1f secs/timestep %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)
        elif inputNameList.profiling == 1:
            inputNameList.CPUtimes = inputNameList.CPUtimes + [0,0]

        if inputNameList.forcing.wave:
            time_start = time.perf_counter()
            inputNameList.sol_time = 0.0
            block_print('Wave', disable_prints=disable_prints)

            for day in range(nFiles['wave']):
                try:
                    infoString = 'Wave file %s / %s - ' % (day+1, nFiles['wave'])
                    codes = codes + [e_wave(jobName, inputNameList, graph_info, inputNameList.startTime,
                                            inputNameList.Sint, outFolder, day * dayStep['wave'],
                                            infoString, netCDF_path['wave'], inputNameList.n_days, lon_0=lon_0,
                                            disable_prints=disable_prints)]
                except Exception as e:
                    eprint(f'Error processing {infoString.replace(" - ", "")}:\n\t\t\t\t\t{str(e)}')
                    codes += [101]
                    inputNameList.profiling = 0
                    pass

            if inputNameList.profiling == 1:
                time_elapsed = (time.perf_counter() - time_start) / nFiles['wave'] / inputNameList.nt_wave
                # Two values per forcing, matching the [0, 0] the disabled branch
                # appends. The SOL time is accumulated over the per-day files by
                # edge_*.py; appending it there gave one value PER FILE and made the
                # row length depend on n_days.
                sol_mean = inputNameList.sol_time / nFiles['wave']
                inputNameList.CPUtimes = inputNameList.CPUtimes + [sol_mean, time_elapsed]
                memMB = peak_rss_MB()
                subblock_print("wave: %5.1f secs/timestep %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)
        elif inputNameList.profiling == 1:
            inputNameList.CPUtimes = inputNameList.CPUtimes + [0,0]

        if inputNameList.forcing.stokes:
            time_start = time.perf_counter()
            inputNameList.sol_time = 0.0
            block_print('Stokes', disable_prints=disable_prints)
            for day in range(nFiles['stokes']):
                try:
                    infoString = 'Stokes file %s / %s - ' % (day+1, nFiles['stokes'])
                    # codes = codes + [e_stokes(jobName, inputNameList, graph_info, inputNameList.startTime, inputNameList.Sint, outFolder, day/inputNameList.forcing_frequency.stokes, infoString, netCDF_path['stokes'], inputNameList.n_days, disable_prints=disable_prints)]
                except Exception as e:
                    eprint(f'Error processing {infoString.replace(" - ", "")}:\n\t\t\t\t\t{str(e)}')
                    codes += [104]
                    inputNameList.profiling = 0
                    pass

            if inputNameList.profiling == 1:
                time_elapsed = (time.perf_counter() - time_start) / nFiles['stokes'] / inputNameList.nt_stokes
                # Two values per forcing, matching the [0, 0] the disabled branch
                # appends. The SOL time is accumulated over the per-day files by
                # edge_*.py; appending it there gave one value PER FILE and made the
                # row length depend on n_days.
                sol_mean = inputNameList.sol_time / nFiles['stokes']
                inputNameList.CPUtimes = inputNameList.CPUtimes + [sol_mean, time_elapsed]
                memMB = peak_rss_MB()
                subblock_print("stokes: %5.1f secs/timestep %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)
        elif inputNameList.profiling == 1:
            inputNameList.CPUtimes = inputNameList.CPUtimes + [0, 0]

        if inputNameList.forcing.wind:
            time_start = time.perf_counter()
            inputNameList.sol_time = 0.0
            block_print('Wind', disable_prints=disable_prints)
            for day in range(nFiles['wind']):
                try:
                    infoString = 'Wind file %s / %s - ' % (day+1, nFiles['wind'])
                    codes = codes + [e_wind(jobName, inputNameList, graph_info, inputNameList.startTime,
                                            inputNameList.Sint, outFolder, day * dayStep['wind'],
                                            infoString, netCDF_path['wind'], inputNameList.n_days, lon_0=lon_0,
                                            disable_prints=disable_prints)]
                except Exception as e:
                    eprint(f'Error processing {infoString.replace(" - ", "")}:\n\t\t\t\t\t{str(e)}')
                    codes += [103]
                    inputNameList.profiling = 0
                    pass
            if inputNameList.profiling == 1:
                time_elapsed = (time.perf_counter() - time_start) / nFiles['wind'] / inputNameList.nt_wind
                # Two values per forcing, matching the [0, 0] the disabled branch
                # appends. The SOL time is accumulated over the per-day files by
                # edge_*.py; appending it there gave one value PER FILE and made the
                # row length depend on n_days.
                sol_mean = inputNameList.sol_time / nFiles['wind']
                inputNameList.CPUtimes = inputNameList.CPUtimes + [sol_mean, time_elapsed]
                memMB = peak_rss_MB()
                subblock_print("wind: %5.1f secs/timestep %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)
        elif inputNameList.profiling == 1:
            inputNameList.CPUtimes = inputNameList.CPUtimes + [0, 0]

        # What was asked for in time, against what the forcing actually carries.
        # The daily-feed branch never checks `startTime + n_days` against the
        # netCDFs it opened -- it uses startTime only to pick the first FOLDER
        # (readEnvFields discards its hour) and n_days only to count files -- so
        # a run that found half the days it wanted looked exactly like a
        # complete one. One row per enabled forcing, from what was persisted.
        report_time_budget(inputNameList, disable_prints=disable_prints)

        if sum(codes):
            subblock_print('%s waves files are missing' % codes.count(101))
            subblock_print('%s currents files are missing' % codes.count(102))
            subblock_print('%s wind files are missing' % codes.count(103))
            subblock_print('%s stokes files are missing' % codes.count(104))

        extended_graph_name = get_extended_graph_name(inputNameList.graph)

        try:
            save_console_out({'Grafi': inputNameList.graph, 'Campi': jobName}, extended_graph_name)
        except Exception as e:
            eprint(f'Error in logging:\n\t\t\t\t{str(e)}', disable_prints=disable_prints)
            return

        if inputNameList.profiling == 1:
            from _a_Grafi.utils_Grafi import get_extended_graph_name_from_namelist

            graph_namelist = read_namelist(inputNameList.graph, 'Grafi')
            graph_name = get_extended_graph_name_from_namelist(graph_namelist)
            n_nodes, n_edges = graph_counts(get_path('graph') + graph_name + '/')

            perfFileName = get_path('campi', graph_name) + '/Performance.csv'
            col_names = ['n_nodes', 'n_edges', 'nu', 'invDist', 'SOL_current', 'current', 'SOL_wave', 'wave',
                         'SOL_stokes', 'stokes', 'SOL_wind', 'wind', 'peak_RSS_MB']
            perf_data = ([n_nodes, n_edges, graph_namelist.geometry.nu,
                          graph_namelist.geometry.invDx] + inputNameList.CPUtimes + [peak_rss_MB()])
            save_performance_row('Campi', perfFileName, col_names, perf_data,
                                 disable_prints=disable_prints)

    return


if __name__ == "__main__":
    # D.2: --job NAMELIST  → run that namelist non-interactively
    #       (no flag)       → fall back to prompt_jobNames (legacy flow)
    job, ns = parse_job_arg(
        'Campi',
        extra_args=[{'flags': ['--date'], 'default': None,
                     'help': 'override the run date (passes through to MAIN).'}],
    )
    sys.exit(MAIN(jobName=job, date=ns.date) or 0)