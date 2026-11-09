"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""
import datetime
import os
import sys
from tqdm import tqdm
import scipy.interpolate as interp
from Utilita.ProjectorClass import ProjectorClass
from Utilita.utils import replace_nan
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.console_logger import eprint, record_time_coverage, subblock_print
from Utilita.logging_utils import save_namelist
from Utilita.readConstatsFile import readConstants
from Utilita.seaOverLand import seaoverland as SOL
from Utilita.console_logger import get_now_time
from _b_Campi.readEnvFields import get_readNetCDF, get_var_list, readNetCDF, campi_prod_exists, infer_files_per_day
import time
from Utilita.angular_utils import *


def edge_wave_computation(jobName, namelist, graph_info, startTime, Sint, outFolder, i=0, infoString=None, netCDF_path=None, n_days=None,  lon_0=0, disable_prints=False):
    time_start = time.perf_counter()

    graph_name = graph_info['graph_name']
    nodes = graph_info['nodes']
    edges = graph_info['edges']
    edges_center = graph_info['edges_center']
    psi_e = graph_info['psi_e']
    sinPsi_e = graph_info['sinPsi_e']
    cosPsi_e = graph_info['cosPsi_e']
    S_method = 'Sint%s' % Sint

    constants = readConstants()
    niter_SOL = constants['numerics']['niter_SOL']

    # A third variant of this dispatch. The Visualizzazioni one is
    # `readEnvFields.load_envField`, which returns plain (lats, lons, times, ...)
    # tuples over the whole domain; this one must stay a graph-cropped Dataset fed
    # by the per-day `get_readNetCDF`, because the .npz it writes carries the
    # pipeline's numerics.
    if netCDF_path:  # user selected file
        waves, timeStamps, b_date = readNetCDF('wave', netCDF_path, graph_name, startTime, n_days,
                                               disable_prints=disable_prints)
        # `forcing_frequency` is no longer a namelist key (it described the
        # operational daily feed). For a user-supplied file the file itself
        # says how many files a day it stands for; record it so the logged
        # namelist carries a real value instead of a hand-written guess.
        namelist.forcing_frequency['wave'] = infer_files_per_day(timeStamps)
    else: # operational data feed
        waves, timeStamps, folder, b_date = get_readNetCDF('wave', startTime, graph_name=graph_name, i=i,
                                                       disable_prints=disable_prints)

    # if campi_prod_exists(timeStamps, outFolder, S_method, b_date, 'wave'):
    #     return

    if waves is None:
        exc_msg = f'Missing {startTime} wave netCDF.'
        with open(outFolder + 'error.txt', 'a+', encoding='utf-8') as f:
            f.write(exc_msg+'\n')
        # return 101
        # eprint(exc_msg)
        raise Exception(exc_msg)


    timeStamps_iso = []

    load_time = (time.perf_counter() - time_start)

    sol_time_elapsed = 0

    # todo make function for all usage (campi, bathy, vis)
    lon_var = [x for x in waves.variables if x.startswith('lon')][0]
    lat_var = [x for x in waves.variables if x.startswith('lat')][0]
    hs_varname = namelist.forcing_varNames.wave_height
    dir_varname = namelist.forcing_varNames.wave_direction
    varlist = get_var_list(waves) 

    if hs_varname not in varlist and 'VTDH' not in varlist:
        raise Exception(f'"{hs_varname}" is not a variable in wave file.\nIn "namelist.forcing_varNames.wave_height" select one of: {varlist}')

    if dir_varname not in varlist and 'VDIR' not in varlist:
        raise Exception(f'"{dir_varname}" is not a variable in wave file.\nIn "namelist.forcing_varNames.wave_direction" select one of: {varlist}')

    projector = ProjectorClass(lon_0=lon_0)
    wgs2mercator = lambda y, x: projector.project(y, x)

    x_wave = np.array(
        [wgs2mercator(in_lat, in_lon) for in_lat, in_lon in zip([0] * len(waves.variables[lon_var]), waves.variables[lon_var])])[:, 1]
    y_wave = np.array(
        [wgs2mercator(in_lat, in_lon) for in_lat, in_lon in zip(waves.variables[lat_var], [0] * len(waves.variables[lat_var]))])[:, 0]


    try:
        ts_list = list(range(len(timeStamps)))
        for timeIdx in tqdm(ts_list, desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout):
            time_start = time.perf_counter()
            timeStamps_iso = timeStamps_iso + [timeStamps[timeIdx].isoformat() + 'Z']

            try:
                wave_h_nc = waves.variables[hs_varname][timeIdx, :, :]
                wave_h_nc = SOL(wave_h_nc, niter_SOL)

                wave_dir_nc = waves.variables[dir_varname][timeIdx, :, :]
                wave_dir_nc = SOL(wave_dir_nc, niter_SOL)
            except Exception:
                # # significant wave height
                wave_h_nc = waves.variables['VTDH'][timeIdx, :, :]
                wave_h_nc = SOL(wave_h_nc, niter_SOL)

                wave_dir_nc = waves.variables['VDIR'][timeIdx, :, :]
                wave_dir_nc = SOL(wave_dir_nc, niter_SOL)

            if namelist.profiling == 1:
                sol_time_elapsed += (time.perf_counter() - time_start)

            wave_u_nc, wave_v_nc = Cartesian_decomposition(wave_dir_nc)

            wave_h_nc = replace_nan(wave_h_nc)
            wave_u_nc = replace_nan(wave_u_nc)
            wave_v_nc = replace_nan(wave_v_nc)

            # Generate field interpolating function
            f_wave_h = interp.interp2d(x_wave, y_wave, wave_h_nc)
            f_wave_u = interp.interp2d(x_wave, y_wave, wave_u_nc)
            f_wave_v = interp.interp2d(x_wave, y_wave, wave_v_nc)

            if Sint == 0:  # Spatial evaluation as mean between head and tail:
                wave_h_onNodes = np.empty(max(edges['edges'][:, 1]) + 1)
                wave_u_onNodes = np.empty(max(edges['edges'][:, 1]) + 1)
                wave_v_onNodes = np.empty(max(edges['edges'][:, 1]) + 1)

                for i in range(np.shape(nodes['node'])[0]):
                    wave_h_onNodes[nodes['node'][i]] = f_wave_h(nodes['x'][i], nodes['y'][i])
                    wave_u_onNodes[nodes['node'][i]] = f_wave_u(nodes['x'][i], nodes['y'][i])
                    wave_v_onNodes[nodes['node'][i]] = f_wave_v(nodes['x'][i], nodes['y'][i])

                # Evaluate field as mean between head and tail
                wave_hs = [(wave_h_onNodes[head] + wave_h_onNodes[tail]) / 2 for head, tail in edges['edges']]
                wave_u = [(wave_u_onNodes[head] + wave_u_onNodes[tail]) / 2 for head, tail in edges['edges']]
                wave_v = [(wave_v_onNodes[head] + wave_v_onNodes[tail]) / 2 for head, tail in edges['edges']]

            if Sint == 1:  # Spatial evaluation as linear interpolation in edge center:
                wave_hs = [float(f_wave_h(i, j)) for i, j in zip(edges_center['x'], edges_center['y'])]
                wave_u = [float(f_wave_u(i, j)) for i, j in zip(edges_center['x'], edges_center['y'])]
                wave_v = [float(f_wave_v(i, j)) for i, j in zip(edges_center['x'], edges_center['y'])]

            wave_dir = planarGridDirections(wave_u, wave_v)

            if timeIdx == 0:
                Hs = wave_hs
                Th_w = wave_dir
            else:
                Hs = np.vstack((Hs, wave_hs))
                Th_w = np.vstack((Th_w, wave_dir))
    except Exception as e:
        if not disable_prints:
            # sys.stdout.write('\r')
            sys.stdout.flush()
        raise Exception(f'  Error interpolating wave field:\n\t\t\t\t\t\t{str(e)}')

    if namelist.profiling == 1:
        namelist.nt_wave = len(timeStamps)
        sol_time_elapsed = sol_time_elapsed / len(timeStamps)
        # ACCUMULATE, don't append: this runs once per forcing FILE, so appending
        # here made the Performance.csv row length depend on n_days. MAIN_Campi
        # divides by nFiles and contributes the single SOL_<field> column.
        namelist.sol_time = namelist.get('sol_time', 0.0) + sol_time_elapsed

    # outFolder = get_path('campi', datetime.datetime.now().strftime('%Y%m%d_%H'), graph_name)
    # os.makedirs(outFolder, exist_ok=True)

    # mask negative values
    if len(Hs[Hs < 0]) > 0 or len(Th_w[Th_w < 0]) > 0:
        # subblock_print('[WARNING] masking negative Hs, Th_w with np.nan. FillValues bug workaround')
        Hs[Hs < 0] = np.nan
        Th_w[Th_w < 0] = np.nan

    if not disable_prints:
        sys.stdout.write('\r')
        sys.stdout.flush()

    dateStr_start = timeStamps_iso[0][:-1].replace('-', '').replace(':', '')
    dateStr_end = timeStamps_iso[-1][:-1].replace('-', '').replace(':', '')
    filename = '_'.join(('waves', dateStr_start, dateStr_end, S_method, 'b' + b_date))
    subblock_print('Saving %s...' % filename, disable_prints=disable_prints)
    # outFolder = outFolder + b_date + '/'
    fmt = ('%Y-%m-%dT%H:%M:%SZ' if 'T' in startTime and 'Z' in startTime else (
        '%Y-%m-%dT%H:%M:%S' if 'T' in startTime else '%Y-%m-%d %H:%M:%S'))
    startTime_date = datetime.datetime.strptime(startTime, fmt)
    outFolder = outFolder + startTime_date.strftime('%Y%m%d%H') + '/'

    os.makedirs(outFolder, exist_ok=True)
    # np.savez(outFolder + b_date + '/' + filename, Hs=Hs.T, Th_w=Th_w.T, edges=edges['edges'], times=timeStamps_iso)
    np.savez(outFolder + filename, Hs=Hs.T, Th_w=Th_w.T, edges=edges['edges'], times=timeStamps_iso)

    # After the savez, like the save_namelist below: coverage that was never
    # persisted must not make the run's time-budget row look satisfied.
    record_time_coverage('wave', timeStamps_iso)
    # np.savetxt(outFolder + filename + '_timeStamps.csv', list(enumerate(timeStamps_iso)), delimiter=',', fmt="%5s,%s")
    # Kept AFTER np.savez on purpose. This copy is named after the field file
    # rather than `_namelist_*`, so Validazioni counts it as real stage output
    # and `_c_Pesi/loadEnvFields.py` globs `<forcing>*` over this folder --
    # writing it first would let a run that dies at np.savez look successful,
    # and would halt the backward search on a folder holding no field at all.
    save_namelist({'Campi': jobName, 'Grafi': namelist.graph},
                  get_extended_graph_name(namelist.graph), campi_namelist=namelist,
                  campi_outdir=outFolder + filename.replace('.npz', ''))
    return 0


if __name__ == "__main__":
    # vesselName = 'MarkoPolo_retro'
    # graph_name = 'AdriaticSea_nu06_inv024_T07'
    # istart = 588
    # tSteps = 20

    # vesselName = 'MarkoPolo_retro'
    graph_name = 'AdriaticSea_nu04_inv012_T07'
    # istart = 588
    Ntau = 25

    # vesselName = 'MIT'
    # graph_name = 'SicilyCanal_nu01_inv030_T3.4'
    # istart = 33
    # Ntau = 21

    # vesselName = 'MIT'
    # graph_name = 'SicilyCanal_nu02_inv094_T3.4'
    # istart = 33
    # Ntau = 10

    # vesselName = 'MIT'
    # graph_name = 'AdriaticSea_nu03_inv012_T07'
    # istart = 33
    # Ntau = 10

    # startTime = '2019-01-25T12:00:00Z'
    startTime = '2019-01-31T15:00:00Z'

    # t = range(istart, istart+tSteps)
    Sint = 1  # Spatial evaluation: 0 = mean head/tail, 1 = linear
    # edge_wave_computation(namelist, graph_name, startTime, Ntau, Sint)

