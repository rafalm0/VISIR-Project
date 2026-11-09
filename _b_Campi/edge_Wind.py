"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
import sys
from tqdm import tqdm
import scipy.interpolate as interp
from Utilita.ProjectorClass import ProjectorClass
import datetime
from Utilita.angular_utils import *
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.console_logger import record_time_coverage, subblock_print
from Utilita.logging_utils import save_namelist
from Utilita.seaOverLand import seaoverland as SOL
from _b_Campi.readEnvFields import get_readNetCDF, get_var_list, readNetCDF, infer_files_per_day
import time
from Utilita.console_logger import get_now_time
from Utilita.readConstatsFile import readConstants


def edge_wind_computation(jobName, namelist, graph_info, startTime, Sint, outFolder, i=0, infoString=None, netCDF_path=None, n_days=None, lon_0=0, disable_prints=False):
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
    ms2kts = constants['conversion']['ms2kts']
    niter_SOL = constants['numerics']['niter_SOL']

    # A third variant of this dispatch. The Visualizzazioni one is
    # `readEnvFields.load_envField`, which returns plain (lats, lons, times, ...)
    # tuples over the whole domain; this one must stay a graph-cropped Dataset fed
    # by the per-day `get_readNetCDF`, because the .npz it writes carries the
    # pipeline's numerics.
    if netCDF_path:  # user selected file
        winds, timeStamps, b_date = readNetCDF('wind', netCDF_path, graph_name, startTime, n_days,
                                               disable_prints=disable_prints)
        # `forcing_frequency` is no longer a namelist key (it described the
        # operational daily feed). For a user-supplied file the file itself
        # says how many files a day it stands for; record it so the logged
        # namelist carries a real value instead of a hand-written guess.
        namelist.forcing_frequency['wind'] = infer_files_per_day(timeStamps)
    else: # operational data feed
        winds, timeStamps, folder, b_date = get_readNetCDF('wind', startTime, graph_name=graph_name, i=i,
                                                       disable_prints=disable_prints)

    if winds is None:
        exc_msg = f'Missing {startTime} wind netCDF.'
        with open(outFolder + 'error.txt', 'a+', encoding='utf-8') as f:
            f.write(exc_msg+'\n')
        # return 103
        # eprint(exc_msg)
        raise Exception(exc_msg)

    timeStamps_iso = []

    load_time = (time.perf_counter() - time_start)

    # print('Data processing...')
    sol_time_elapsed = 0

    lat_var_winds = 'latitude' if 'latitude' in winds.variables else 'lat'
    lon_var_winds = 'longitude' if 'longitude' in winds.variables else 'lon'
    U10M_var_name = namelist.forcing_varNames.wind_U10M
    V10M_var_name = namelist.forcing_varNames.wind_V10M
    varlist = get_var_list(winds) 

    if U10M_var_name not in varlist:
        raise Exception(f'"{U10M_var_name}" is not a variable in wind file.\nIn "namelist.forcing_varNames.wind_U10M" select one of: {varlist}')

    if V10M_var_name not in varlist:
        raise Exception(f'"{V10M_var_name}" is not a variable in wind file.\nIn "namelist.forcing_varNames.wind_V10M" select one of: {varlist}')

    projector = ProjectorClass(lon_0=lon_0)
    wgs2mercator = lambda y, x: projector.project(y, x)


    x_wind = np.array(
        [wgs2mercator(in_lat, in_lon) for in_lat, in_lon in zip([0] * len(winds.variables[lon_var_winds]), winds.variables[lon_var_winds])])[:, 1]
    y_wind = np.array(
        [wgs2mercator(in_lat, in_lon) for in_lat, in_lon in zip(winds.variables[lat_var_winds], [0] * len(winds.variables[lat_var_winds]))])[:, 0]

    try:
        # nMax = np.nan
        # n_tSteps = int(np.nanmin([nMax, len(timeStamps)]))
        ts_list = list(range(len(timeStamps)))
        for timeIdx in tqdm(ts_list, desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout):
            time_start = time.perf_counter()
            timeStamps_iso = timeStamps_iso + [timeStamps[timeIdx].isoformat() + 'Z']

            # if infoString is not None and not disable_prints:
                # subblock_print(infoString + 'timestep %s / %s' % (1 + timeIdx, len(timeStamps)))
                # sys.stdout.write('\r\t\t\t\t' + infoString + 'timestep %s / %s...' % (1 + timeIdx, len(timeStamps)))
                # sys.stdout.flush()

            if len(winds.variables[U10M_var_name].shape) == 3:
                uo = winds.variables[U10M_var_name][timeIdx, :, :]
                vo = winds.variables[V10M_var_name][timeIdx, :, :]
            else:
                try:
                    # more dimensions that expected, try just 3
                    uo = winds.variables[U10M_var_name][timeIdx, 0, :, :]
                    vo = winds.variables[V10M_var_name][timeIdx, 0, :, :]
                except Exception as e:
                    if not disable_prints:
                        sys.stdout.write('\r')
                        sys.stdout.flush()
                    raise Exception(f'  Error in number of dimensions:\n\t\t\t\t\t\t{str(e)}')

            uo = SOL(uo, niter_SOL) * ms2kts
            vo = SOL(vo, niter_SOL) * ms2kts

            if namelist.profiling == 1:
                sol_time_elapsed += (time.perf_counter() - time_start)

            f_uo = interp.interp2d(x_wind, y_wind, uo)
            f_vo = interp.interp2d(x_wind, y_wind, vo)

            # print('Evaluating interpolating function...')

            if Sint == 0:  # Spatial evaluation as mean between head and tail:
                uo_onNodes = np.empty(max(edges['edges'][:, 1]) + 1)
                vo_onNodes = np.empty(max(edges['edges'][:, 1]) + 1)

                for i in range(np.shape(nodes['node'])[0]):
                    uo_onNodes[nodes['node'][i]] = f_uo(nodes['x'][i], nodes['y'][i])
                    vo_onNodes[nodes['node'][i]] = f_vo(nodes['x'][i], nodes['y'][i])

                # print('Evaluating field as mean...')
                uo_edges = np.squeeze([(uo_onNodes[head] + uo_onNodes[tail]) / 2 for head, tail in edges['edges']])
                vo_edges = np.squeeze([(vo_onNodes[head] + vo_onNodes[tail]) / 2 for head, tail in edges['edges']])

            if Sint == 1:  # Spatial evaluation as linear interpolation in edge center:
                uo_edges = np.squeeze([f_uo(i, j) for i, j in zip(edges_center['x'], edges_center['y'])])
                vo_edges = np.squeeze([f_vo(i, j) for i, j in zip(edges_center['x'], edges_center['y'])])

            psi_i_edges = planarGridDirections(uo_edges, vo_edges) # psi_i_edges is expressed in to-direction (Nautical convention)
            tmp_gamma_i = (psi_i_edges - psi_e) % 360
            tmp_gamma_i = angleSwapToFrom(tmp_gamma_i)  # tmp_gamma_i is expressed in from-direction (Nautical convention)
            tmp_gamma_i = angleShift180(tmp_gamma_i)  # change range from [0; 360) to (-180; 180]

            tmp_wind_magn = np.sqrt(np.power(uo_edges, 2) + np.power(vo_edges, 2))

            # print('Edge delay computation...')  eq 10a & 10b GMD-2023
            tmp_parall = np.add(np.multiply(uo_edges, sinPsi_e),  np.multiply(vo_edges, cosPsi_e))
            tmp_cross  = np.add(np.multiply(vo_edges, sinPsi_e), -np.multiply(uo_edges, cosPsi_e))

            if timeIdx == 0:
                wind_parall = tmp_parall
                wind_cross = tmp_cross
                gamma_i = tmp_gamma_i  # values in (-180, 180]
                wind_magn = tmp_wind_magn

            else:
                wind_parall = np.vstack((wind_parall, tmp_parall))
                wind_cross = np.vstack((wind_cross, tmp_cross))
                gamma_i = np.vstack((gamma_i, tmp_gamma_i))  # values in (-180, 180]
                wind_magn = np.vstack((wind_magn, tmp_wind_magn))
    except Exception as e:
        if not disable_prints:
            sys.stdout.write('\r')
            sys.stdout.flush()
        raise Exception(f'  Error interpolating wind field:\n\t\t\t\t\t\t{str(e)}')

    if namelist.profiling == 1:
        namelist.nt_wind = len(timeStamps)
        sol_time_elapsed = sol_time_elapsed / len(timeStamps)
        # ACCUMULATE, don't append: this runs once per forcing FILE, so appending
        # here made the Performance.csv row length depend on n_days. MAIN_Campi
        # divides by nFiles and contributes the single SOL_<field> column.
        namelist.sol_time = namelist.get('sol_time', 0.0) + sol_time_elapsed

    if not disable_prints:
        sys.stdout.write('\r')
        sys.stdout.flush()

    dateStr_start = timeStamps_iso[0][:-1].replace('-', '').replace(':', '')
    dateStr_end = timeStamps_iso[-1][:-1].replace('-', '').replace(':', '')
    filename = '_'.join(('wind', dateStr_start, dateStr_end, S_method, 'b' + b_date))
    subblock_print('Saving %s...' % filename, disable_prints=disable_prints)

    # outFolder = outFolder + b_date + '/'
    fmt = ('%Y-%m-%dT%H:%M:%SZ' if 'T' in startTime and 'Z' in startTime else (
        '%Y-%m-%dT%H:%M:%S' if 'T' in startTime else '%Y-%m-%d %H:%M:%S'))
    startTime_date = datetime.datetime.strptime(startTime, fmt)
    outFolder = outFolder + startTime_date.strftime('%Y%m%d%H') + '/'

    os.makedirs(outFolder, exist_ok=True)

    np.savez(outFolder + filename, wind_parall=wind_parall.T, wind_cross=wind_cross.T, psi_rel=gamma_i.T,
             wind_magn=wind_magn.T, edges=edges['edges'], times=timeStamps_iso)

    # After the savez, like the save_namelist below: coverage that was never
    # persisted must not make the run's time-budget row look satisfied.
    record_time_coverage('wind', timeStamps_iso)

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
    # tSteps = 24

    # vesselName = 'MIT'
    # graph_name = 'SicilyCanal_nu02_inv094_T3.4'
    # istart = 33
    # tSteps = 3

    # vesselName = 'MIT'
    # graph_name = 'SicilyCanal_nu01_inv030_T3.4'
    # istart = 33
    # tSteps = 21

    vesselName = 'MarkoPolo_retro'
    graph_name = 'AdriaticSea_nu04_inv012_T7.0'

    # startTime = '2019-01-25T12:00:00Z'
    startTime = '2019-01-31T15:00:00Z'

    # istart = 587
    Ntau = 25  # hours

    # t = range(istart, istart + tSteps)
    Sint = 1  # Spatial evaluation: 0 = mean head/tail, 1 = linear
    # edge_wind_computation(graph_name, startTime, Sint, outF, )
