"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""
import time

import numpy as np
import scipy.interpolate as interp
import datetime
from _a_Grafi.utils_Grafi import get_extended_graph_name, load_edge_orientation
from Utilita.console_logger import (block_print, subblock_print, eprint, myWprint,
                                    log_time_budget)
from Utilita.profiling import peak_rss_MB
from Utilita.readConstatsFile import readConstants
from _c_Pesi.loadEnvFields import load_env_field
from Utilita.pathDefinition import get_path
from Utilita.angular_utils import *
from Utilita.read_namelists import unify_campi_namelist_dict
from _d_Tracce.voyageplan import compute_psi_from_gamma_and_cog


def envFields_timeInterp(namelist, saveFlag=0, disable_prints=False):
    hrs2min = readConstants()['conversion']['hrs2min']
    # campi_namelist_dict = {forcing: {} for forcing in ['wave', 'current', 'stokes', 'wind']}
    campi_namelist_dict = {}

    if namelist.Tdep == 0:
        n_hours = 0
        tauGrid = np.array([0])
    else:
        n_hours = namelist.timeGrid.Ntau * namelist.timeGrid.Dtau * namelist.Tdep / hrs2min
        # tauGrid = np.arange(0, hrs2min * n_hours - namelist.timeGrid.Dtau, namelist.timeGrid.Dtau)
        tauGrid = np.arange(0, hrs2min * n_hours + 1, namelist.timeGrid.Dtau)

    # t0
    refdate = namelist.ATD


    if namelist.profiling == 1:
        time_start = time.perf_counter() if namelist.forcing.wave == 1 else np.nan
    try:
        wave, wave_campi_namelist = wave_onEdges(namelist, refdate, tauGrid, n_hours, disable_prints=disable_prints)
        if len(wave_campi_namelist) > 0:
            campi_namelist_dict['wave'] = wave_campi_namelist
    except Exception as e:
        exc_msg = "\t\tField on edge (waves) not available for the selected time interval"+'\n'+str(e)
        # eprint(exc_msg)
        # with open(namelist.outDir + 'error.txt', 'a+') as f:
        #     f.write(exc_msg+'\n')
        # return None, None, None, None, None
        raise Exception(exc_msg)

    if namelist.profiling == 1:
        ntime_steps = len(wave['TS']) if np.shape(wave['TS']) else np.nan
        time_elapsed = (time.perf_counter() - time_start) / ntime_steps
        namelist.pesiCPUtimes = namelist.pesiCPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        if namelist.forcing.wave == 1:
            subblock_print("wave: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)


    if namelist.profiling == 1:
        time_start = time.perf_counter() if namelist.forcing.current == 1 else np.nan
    try:
        curr, curr_campi_namelist = current_onEdges(namelist, refdate, tauGrid, n_hours, disable_prints=disable_prints)
        if len(curr_campi_namelist) > 0:
            campi_namelist_dict['current'] = curr_campi_namelist
    except Exception as e:
        exc_msg = "\t\tField on edge (current) not available for the selected time interval:"+'\n\t'+str(e)
        # eprint(exc_msg)
        # with open(namelist.outDir + 'error.txt', 'a+') as f:
        #     f.write(exc_msg+'\n')
        # return None, None, None, None, None
        raise Exception(exc_msg)

    if namelist.profiling == 1:
        ntime_steps = len(curr['TS']) if np.shape(curr['TS']) else np.nan
        time_elapsed = (time.perf_counter() - time_start) / ntime_steps
        namelist.pesiCPUtimes = namelist.pesiCPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        if namelist.forcing.current == 1:
            subblock_print("currents: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)

    if namelist.profiling == 1:
        time_start = time.perf_counter() if namelist.forcing.stokes == 1 else np.nan
    try:
        stokes, stokes_campi_namelist = stokes_onEdges(namelist, refdate, tauGrid, n_hours, disable_prints=disable_prints)
        if len(stokes_campi_namelist) > 0:
            campi_namelist_dict['stokes'] = stokes_campi_namelist
    except Exception as e:
        exc_msg = "\t\tField on edge (stokes) not available for the selected time interval"+'\n\t'+str(e)
        # eprint(exc_msg)
        # with open(namelist.outDir + 'error.txt', 'a+') as f:
        #     f.write(exc_msg+'\n')
        # return None, None, None, None, None
        raise Exception(exc_msg)

    if namelist.profiling == 1:
        ntime_steps = len(stokes['TS']) if np.shape(stokes['TS']) else np.nan
        time_elapsed = (time.perf_counter() - time_start) / ntime_steps
        namelist.pesiCPUtimes = namelist.pesiCPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        if namelist.forcing.stokes == 1:
            subblock_print("stokes: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)



    if namelist.profiling == 1:
        time_start = time.perf_counter() if namelist.forcing.wind == 1 else np.nan

    try:
        wind, wind_campi_namelist = wind_onEdges(namelist, refdate, tauGrid, n_hours, disable_prints=disable_prints)
        if len(wind_campi_namelist) > 0:
            campi_namelist_dict['wind'] = wind_campi_namelist
    except Exception as e:
        exc_msg = "\t\tField on edge (wind) not available for the selected time interval"+'\n\t'+str(e)
        # eprint(exc_msg)
        # with open(namelist.outDir + 'error.txt', 'a+') as f:
        #     f.write(exc_msg+'\n')
        # return None, None, None, None, None
        raise Exception(exc_msg)

    if namelist.profiling == 1:
        ntime_steps = len(wind['TS']) if np.shape(wind['TS']) else np.nan
        time_elapsed = (time.perf_counter() - time_start) / ntime_steps
        namelist.pesiCPUtimes = namelist.pesiCPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        if namelist.forcing.wind == 1:
            subblock_print("wind: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)
    try:
        campi_namelist = unify_campi_namelist_dict(campi_namelist_dict)
    except Exception:
        myWprint('Can\'t unify campi logged namelists', disable_prints=disable_prints)
        campi_namelist = {}
    return wave, curr, wind, stokes, tauGrid, campi_namelist


def wave_onEdges(namelist, refdate, tauGrid, n_hours, disable_prints=False):
    const = readConstants()
    min2sec = const['conversion']['min2sec']
    hrs2min = const['conversion']['hrs2min']
    extended_graph_name = get_extended_graph_name(namelist.graph)
    if namelist.forcing.wave == 1:
        block_print('wave_Tint', disable_prints=disable_prints)
        subblock_print('Loading waves...', disable_prints=disable_prints)
        hs_file, b_date, campi_namelist = load_env_field(namelist, 'waves', n_hours, disable_prints=disable_prints)
        Hs = hs_file['Hs']
        wave_time_rel = [(datetime.datetime.fromisoformat(x[-20:-1]) - refdate).total_seconds() / min2sec for x in
                         hs_file['times']]

        # psi_e = np.load(get_path('graph') + '%s/edge_orientation.npz' % extended_graph_name)[
        #     'orientation']  # From north, clockwise
        # psi_e = (psi_e * np.ones([hs_file['Th_w'].shape[1], 1])).T  # adding temporal dimension

        psi_e = load_edge_orientation(extended_graph_name, output_shape=hs_file['Th_w'].shape)
        # print('psi_e - psi_e_tmp =', (psi_e - psi_e_tmp).sum())


        # angleSwapToFrom to change wave convention from2to
        # todo rename into gamma_a (wave angle from wrt cog) cfr gmd-2023
        gamma_a = angleSwapToFrom(hs_file['Th_w']) - psi_e # here to convention
        # another angleSwapToFrom to reset wave convention to2from
        # since vessel models require wave from
        gamma_a = angleSwapToFrom(gamma_a)  # here from convention
        gamma_a = angleShift180(gamma_a)  # here from convention in +-180
        wave_timestamps = hs_file['times']

        # campi_namelist = hs_file['campi_namelist']

        del hs_file, psi_e

        # interp at actual timestep # todo tauGrid > tauGrid
        requested_tau = tauGrid
        tauGrid = tauGrid[tauGrid <= wave_time_rel[-1]]
        # The clip above is silent and rebinds a LOCAL parameter, so
        # `envFields_timeInterp` still returns the full grid and the .npz it
        # writes advertises more timestamps than it has weight columns. This is
        # the only point where the requested grid, the clipped one and the
        # forcing's own last stamp are all in scope, so the row is emitted here.
        log_time_budget('wave', refdate, requested_tau[-1] / hrs2min,
                        got_start=refdate,
                        got_h=tauGrid[-1] / hrs2min if len(tauGrid) else None,
                        got_steps=len(tauGrid), req_steps=len(requested_tau),
                        disable_prints=disable_prints)

        # Tint=2 option of VISIR-2 manuscript
        if tauGrid[0] < wave_time_rel[0]:
            hs_interpT = interp.interp1d(wave_time_rel, Hs, assume_sorted=True,
                                         bounds_error=False, fill_value=Hs[:, 0])(tauGrid)
            gamma_a_interpT = interp.interp1d(wave_time_rel, gamma_a, assume_sorted=True,
                                                  bounds_error=False, fill_value=gamma_a[:, 0])(tauGrid)
        else:
            hs_interpT = interp.interp1d(wave_time_rel, Hs, assume_sorted=True)(tauGrid)
            gamma_a_interpT = interp.interp1d(wave_time_rel, gamma_a, assume_sorted=True)(tauGrid)

        # code to check correctness
        # th_w = hs_file['Th_w']
        # compute_psi_from_gamma_and_cog = lambda gamma_, cog: angleSwapToFrom(angleSwapToFrom(gamma_) + cog)
        # th_wr = compute_psi_from_gamma_and_cog(gamma_a, psi_e)
        # tmp_diff = th_w - th_wr
        # print(np.nanmin(tmp_diff), np.nanmax(tmp_diff))
        # psi_a = compute_psi_from_gamma_and_cog(gamma_a_interpT, psi_e[:, :np.shape(gamma_a_interpT)[1]])
        psi_a = compute_psi_from_gamma_and_cog(gamma_a_interpT, load_edge_orientation(extended_graph_name, output_shape=np.shape(gamma_a_interpT)))

    else:  # no waves
        hs_interpT = 'None'
        b_date = 'None'
        gamma_a_interpT, psi_a, tauGrid = 0, 0, 'None'
        campi_namelist = {}

    # wave = {'Hs': hs_interpT, 'psiTrue': psi_e_waves_interpT, 'TS': tauGrid, 'b_date': b_date, 'campi_namelist': campi_namelist}
    wave = {'Hs': hs_interpT, 'psiTrue': psi_a, 'gamma_a': gamma_a_interpT, 'TS': tauGrid, 'b_date': b_date}

    return wave, campi_namelist


def stokes_onEdges(namelist, refdate, tauGrid, n_hours, disable_prints=False):
    const = readConstants()
    min2sec = const['conversion']['min2sec']
    if namelist.forcing.stokes == 1:
        block_print('Stokes', disable_prints=disable_prints)
        subblock_print('Loading stokes', disable_prints=disable_prints)
        stokes_file, b_date, campi_namelist = load_env_field(namelist, 'stokes', n_hours, disable_prints=disable_prints)
        stokes_parall = stokes_file['stokes_parall']
        stokes_cross = stokes_file['stokes_cross']
        stokes_time_rel = [(datetime.datetime.fromisoformat(x[-20:-1]) - refdate).total_seconds() / min2sec for x in
                           stokes_file['times']]

        if tauGrid[0] < stokes_time_rel[0]:
            # print('stokes interp')
            stokes_parall_interpT = interp.interp1d(stokes_time_rel, stokes_parall, assume_sorted=True,
                                                    fill_value=stokes_parall[0])(tauGrid)
            stokes_cross_interpT = interp.interp1d(stokes_time_rel, stokes_cross, assume_sorted=True,
                                                   fill_value=stokes_cross[0])(tauGrid)
        else:
            stokes_parall_interpT = interp.interp1d(stokes_time_rel, stokes_parall, assume_sorted=True)(tauGrid)
            stokes_cross_interpT = interp.interp1d(stokes_time_rel, stokes_cross, assume_sorted=True)(tauGrid)

        stokes_timestamps = stokes_file['times']

    else:  # no waves; then use max STW for actual power level
        stokes_timestamps = 'None'
        b_date = 'None'
        stokes_parall_interpT = 0
        stokes_cross_interpT = 0
        campi_namelist = {}

    # stokes = {'stokes_parall': stokes_parall_interpT, 'stokes_cross': stokes_cross_interpT, 'TS': stokes_timestamps, 'b_date': b_date, 'campi_namelist':campi_namelist}
    stokes = {'stokes_parall': stokes_parall_interpT, 'stokes_cross': stokes_cross_interpT, 'TS': stokes_timestamps, 'b_date': b_date}

    return stokes, campi_namelist


def current_onEdges(namelist, refdate, tauGrid, n_hours, disable_prints=False):
    const = readConstants()
    min2sec = const['conversion']['min2sec']
    hrs2min = const['conversion']['hrs2min']
    if namelist.forcing.current == 1:
        block_print('curr_Tint', disable_prints=disable_prints)
        subblock_print('Loading currents', disable_prints=disable_prints)
        curr_file, b_date, campi_namelist = load_env_field(namelist, 'curr', n_hours, disable_prints=disable_prints)
        curr_time_rel = [(datetime.datetime.fromisoformat(x[-20:-1]) - refdate).total_seconds() / min2sec for x in
                         curr_file['times']]

        curr_timestamps = curr_file['times']
        # campi_namelist = curr_file['campi_namelist']

        requested_tau = tauGrid
        tauGrid = tauGrid[tauGrid <= curr_time_rel[-1]]
        # The clip above is silent and rebinds a LOCAL parameter, so
        # `envFields_timeInterp` still returns the full grid and the .npz it
        # writes advertises more timestamps than it has weight columns. This is
        # the only point where the requested grid, the clipped one and the
        # forcing's own last stamp are all in scope, so the row is emitted here.
        log_time_budget('curr', refdate, requested_tau[-1] / hrs2min,
                        got_start=refdate,
                        got_h=tauGrid[-1] / hrs2min if len(tauGrid) else None,
                        got_steps=len(tauGrid), req_steps=len(requested_tau),
                        disable_prints=disable_prints)

        # Tint=2 option of VISIR-2 manuscript
        if tauGrid[0] < curr_time_rel[0]:
            w_parall_interpT = interp.interp1d(curr_time_rel, curr_file['w_parall'], assume_sorted=True,
                                               bounds_error=False, fill_value=curr_file['w_parall'][:, 0])(tauGrid)
            w_cross_interpT = interp.interp1d(curr_time_rel,  curr_file['w_cross'], assume_sorted=True,
                                              bounds_error=False, fill_value=curr_file['w_cross'][:, 0])(tauGrid)
        else:
            w_parall_interpT = interp.interp1d(curr_time_rel, curr_file['w_parall'], assume_sorted=True)(tauGrid)
            w_cross_interpT = interp.interp1d(curr_time_rel,  curr_file['w_cross'], assume_sorted=True)(tauGrid)

        del curr_file
    else:
        curr_timestamps = 'None'
        b_date = 'None'
        w_parall_interpT = 0
        w_cross_interpT = 0
        campi_namelist = {}

    # curr = {'curr_parall': w_parall_interpT, 'curr_cross': w_cross_interpT, 'TS': curr_timestamps, 'b_date': b_date, 'campi_namelist': campi_namelist}
    curr = {'curr_parall': w_parall_interpT, 'curr_cross': w_cross_interpT, 'TS': curr_timestamps, 'b_date': b_date}
    return curr, campi_namelist


def wind_onEdges(namelist, refdate, tauGrid, n_hours, disable_prints=False):
    const = readConstants()
    min2sec = const['conversion']['min2sec']
    hrs2min = const['conversion']['hrs2min']

    if namelist.forcing.wind == 1:
        block_print('Wind_Tint', disable_prints=disable_prints)
        subblock_print('Loading wind', disable_prints=disable_prints)
        wind_file, b_date, campi_namelist = load_env_field(namelist, 'wind', n_hours, disable_prints=disable_prints)
        wind_time_rel = [(datetime.datetime.fromisoformat(x[-20:-1]) - refdate).total_seconds() / min2sec for x in
                         wind_file['times']]

        requested_tau = tauGrid
        tauGrid = tauGrid[tauGrid <= wind_time_rel[-1]]
        # The clip above is silent and rebinds a LOCAL parameter, so
        # `envFields_timeInterp` still returns the full grid and the .npz it
        # writes advertises more timestamps than it has weight columns. This is
        # the only point where the requested grid, the clipped one and the
        # forcing's own last stamp are all in scope, so the row is emitted here.
        log_time_budget('wind', refdate, requested_tau[-1] / hrs2min,
                        got_start=refdate,
                        got_h=tauGrid[-1] / hrs2min if len(tauGrid) else None,
                        got_steps=len(tauGrid), req_steps=len(requested_tau),
                        disable_prints=disable_prints)

        # campi_namelist = wind_file['campi_namelist']

        # Tint=2 option of VISIR-2 manuscript
        if tauGrid[0] < wind_time_rel[0]:
            gamma_i_interp = interp.interp1d(wind_time_rel, wind_file['psi_rel'], assume_sorted=True,
                                              bounds_error=False, fill_value=wind_file['psi_rel'][:, 0])(tauGrid)
            wind_magn_interp = interp.interp1d(wind_time_rel, wind_file['wind_magn'], assume_sorted=True,
                                               bounds_error=False, fill_value=wind_file['wind_magn'][:, 0])(tauGrid)
            wind_parall_interp = interp.interp1d(wind_time_rel, wind_file['wind_parall'], assume_sorted=True,
                                                 bounds_error=False, fill_value=wind_file['wind_parall'][:, 0])(tauGrid)
            wind_cross_interp = interp.interp1d(wind_time_rel, wind_file['wind_cross'], assume_sorted=True,
                                                bounds_error=False, fill_value=wind_file['wind_cross'][:, 0])(tauGrid)
        else:
            # wind_psi_interp -> gamma_i_interp
            gamma_i_interp = interp.interp1d(wind_time_rel, wind_file['psi_rel'], assume_sorted=True)(tauGrid)
            wind_magn_interp = interp.interp1d(wind_time_rel,  wind_file['wind_magn'], assume_sorted=True)(tauGrid)
            wind_parall_interp = interp.interp1d(wind_time_rel, wind_file['wind_parall'], assume_sorted=True)(tauGrid)
            wind_cross_interp = interp.interp1d(wind_time_rel,  wind_file['wind_cross'], assume_sorted=True)(tauGrid)

        psi_e = load_edge_orientation(get_extended_graph_name(namelist.graph), output_shape=np.shape(gamma_i_interp))
        psi_i = compute_psi_from_gamma_and_cog(gamma_i_interp, psi_e[:, :np.shape(gamma_i_interp)[1]])

        del wind_file
    else:
        b_date = 'None'
        wind_timestamps = 'None'
        gamma_i_interp = 0
        psi_i = 0
        wind_magn_interp = 0
        wind_parall_interp = 0
        wind_cross_interp = 0
        campi_namelist = {}

    # psi_rel -> gamma_i
    wind = {'psi_rel': gamma_i_interp, 'wind_dir': psi_i, 'wind_magn': wind_magn_interp, 'wind_parall': wind_parall_interp,
            # 'wind_cross': wind_cross_interp, 'TS': tauGrid, 'b_date': b_date, 'campi_namelist': campi_namelist}
            'wind_cross': wind_cross_interp, 'TS': tauGrid, 'b_date': b_date}

    return wind, campi_namelist

