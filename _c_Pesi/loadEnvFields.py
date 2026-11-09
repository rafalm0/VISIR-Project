"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import sys

import munch
import numpy as np
import os

import yaml
from tqdm import tqdm

from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.console_logger import (eprint, format_time_coverage, get_now_time, myWprint,
                                    short_path, subblock_print)
from Utilita.utils import str2datetime
import datetime
from Utilita.pathDefinition import get_path
import glob
import datetime


def get_file_from_list_tqdm(file_list_, disable_prints=False):
    return file_list_ if disable_prints else tqdm(file_list_, desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout)


def select_files(namelist, forcing, n_hours):
    day0 = str2datetime(namelist.ATD)
    extended_graph_name = get_extended_graph_name(namelist.graph)
    campi_folder = get_path('campi', extended_graph_name)
    folder = campi_folder + day0.strftime('%Y%m%d%H') + '/'
    # Mario workoaround: no hours in date pattern matching
    # folder = campi_folder + day0.strftime('%Y%m')
    # matching_folders = glob.glob(folder + '*')
    # if len(matching_folders) > 0:
        # folder = matching_folders[0] + '/'
    # else:
        # raise Exception
    i = 0
    while not len(glob.glob(folder + forcing + '*')):
        i = i+1
        day_i = (day0-datetime.timedelta(hours=i))
        folder = campi_folder + day_i.strftime('%Y%m%d%H') + '/'
        if i == 744: # go backwards up to 31 days (744 hours)
            # eprint('No matching environmental field found.')
            raise Exception(f'\t\t\t\tNo matching environmental field found for ATD = {day0}')
    files = []
    for file in os.listdir(folder):
        if file.endswith('.npz') and file.startswith(forcing):
            field, t_start, t_end, Sint, b_date = file.replace('.npz', '').split('_')
            if Sint == 'Sint' + str(namelist.Sint):
                # select files that overlap [ATD : ATD+n_hours] time interval
                if str2datetime(t_start) <= day0 + datetime.timedelta(hours=n_hours + 24):
                    if str2datetime(t_end) >= day0 - datetime.timedelta(hours=6):
                        files = files + [folder + file]
    # todo check for analytics
    # if forcing == 'curr':
    #     files_12 = [fileName for fileName in files if fileName.endswith('12')]
    #     if len(files_12):
    #         files = files_12
    files = sorted(files)
    files_return = [file for file in files if file.endswith('npz')]
    if len(files_return) == 0:
        raise Exception(f'\t\t\t\tNo matching environmental field found for ATD = {day0}')
    return files_return


def get_new_timestamp_id_list(in_file, ref_times, times_var='times'):
    """
        Returns id of timestamps in in_file[times_var]
        s.t. in_file[times_var][id] not already included in ref_time.
        Prevents duplicate timepstamps data when loading campi output files
    """
    ts_out = []
    for idt, ts in enumerate(in_file[times_var]):
        if ts not in ref_times:
            ts_out.append(idt)
    return ts_out


def load_crt(files, disable_prints=False):
    crt = np.load(files[0], allow_pickle=True)
    crt_times = crt['times']
    # campi_curr_namelist = crt['namelist'][0]
    try:
        campi_curr_namelist = munch.munchify(yaml.load(open(files[0].replace('.npz', '.yaml'), 'r', encoding='utf-8'), Loader=yaml.BaseLoader))
    except Exception:
        try:
            analytic_path = glob.glob('/'.join(files[0].split('/')[:-1])+'/*.*ml')[0]
            campi_curr_namelist = munch.munchify(
                yaml.load(open(analytic_path, 'r', encoding='utf-8'), Loader=yaml.BaseLoader))
        except Exception:
            myWprint('Can\'t read logged campi namelist for current', disable_prints=disable_prints)
            campi_curr_namelist = {}

    if np.shape(crt['times'])[0] == 1:  # daily data
        w_cross = np.array([crt['w_cross']]).T
        w_parall = np.array([crt['w_parall']]).T
    else:
        w_cross = crt['w_cross']
        w_parall = crt['w_parall']

    file_list = get_file_from_list_tqdm(files[1:], disable_prints=disable_prints)

    for file in file_list:
        crt = np.load(file)
        new_timestamp = get_new_timestamp_id_list(crt, crt_times)
        if len(new_timestamp) > 0:
            if np.shape(crt['times'])[0] == 1:  # daily data
                crt_times = np.hstack((crt_times, crt['times'][new_timestamp]))
                w_cross = np.hstack((w_cross, np.array([crt['w_cross'][:, new_timestamp]]).T))
                w_parall = np.hstack((w_parall, np.array([crt['w_parall'][:, new_timestamp]]).T))
            else:
                crt_times = np.hstack((crt_times, crt['times'][new_timestamp]))
                w_cross = np.hstack((w_cross, crt['w_cross'][:, new_timestamp]))
                w_parall = np.hstack((w_parall, crt['w_parall'][:, new_timestamp]))
    try:
        # return {'times': crt_times, 'w_cross': w_cross, 'w_parall': w_parall, 'campi_namelist': campi_curr_namelist}, files[0].split('_b')[1].replace('.npz', '')
        return {'times': crt_times, 'w_cross': w_cross, 'w_parall': w_parall}, files[0].split('_b')[-1].replace('.npz', ''), campi_curr_namelist
    except Exception:
        # analytic case
        return {'times': crt_times, 'w_cross': w_cross, 'w_parall': w_parall}, '2000010100', campi_curr_namelist


def load_wind(files, disable_prints=False):
    wind = np.load(files[0], allow_pickle=True)
    wind_times = wind['times']
    # campi_wind_namelist = wind['namelist'][0]
    try:
        campi_wind_namelist = munch.munchify(yaml.load(open(files[0].replace('.npz', '.yaml'), 'r', encoding='utf-8'), Loader=yaml.BaseLoader))
    except Exception:
        try:
            analytic_path = glob.glob('/'.join(files[0].split('/')[:-1]) + '/*.*ml')[0]
            campi_wind_namelist = munch.munchify(
                yaml.load(open(analytic_path, 'r', encoding='utf-8'), Loader=yaml.BaseLoader))
        except Exception:
            myWprint('Can\'t read logged campi namelist for wind', disable_prints=disable_prints)
            campi_wind_namelist = {}

    if np.shape(wind['times'])[0] == 1:  # daily data
        wind_cross = np.array([wind['wind_cross']]).T
        wind_parall = np.array([wind['wind_parall']]).T
        wind_magn = np.array([wind['wind_magn']]).T
        wind_psi_rel = np.array([wind['psi_rel']]).T
    else:
        wind_cross = wind['wind_cross']
        wind_parall = wind['wind_parall']
        wind_magn = wind['wind_magn']
        wind_psi_rel = wind['psi_rel']

    file_list = get_file_from_list_tqdm(files[1:], disable_prints=disable_prints)
    for file in file_list:
        wind = np.load(file)
        new_timestamp = get_new_timestamp_id_list(wind, wind_times)
        if len(new_timestamp) > 0:
            if np.shape(wind['times'])[0] == 1:  # daily data
                wind_times = np.hstack((wind_times, wind['times'][new_timestamp]))
                wind_cross = np.hstack((wind_cross, np.array([wind['wind_cross'][:, new_timestamp]]).T))
                wind_parall = np.hstack((wind_parall, np.array([wind['wind_parall'][:, new_timestamp]]).T))
                wind_magn = np.hstack((wind_magn, np.array([wind['wind_magn'][:, new_timestamp]]).T))
                wind_psi_rel = np.hstack((wind_psi_rel, np.array([wind['psi_rel'][:, new_timestamp]]).T))
            else:
                wind_times = np.hstack((wind_times, wind['times'][new_timestamp]))
                wind_cross = np.hstack((wind_cross, wind['wind_cross'][:, new_timestamp]))
                wind_parall = np.hstack((wind_parall, wind['wind_parall'][:, new_timestamp]))
                wind_magn = np.hstack((wind_magn, wind['wind_magn'][:, new_timestamp]))
                wind_psi_rel = np.hstack((wind_psi_rel, wind['psi_rel'][:, new_timestamp]))
    # return {'times': wind_times, 'wind_cross': wind_cross, 'wind_parall': wind_parall, 'wind_magn': wind_magn, 'psi_rel': wind_psi_rel, 'campi_namelist': campi_wind_namelist}, files[0].split('_b')[1].replace('.npz', '')
    return {'times': wind_times, 'wind_cross': wind_cross, 'wind_parall': wind_parall, 'wind_magn': wind_magn, 'psi_rel': wind_psi_rel}, files[0].split('_b')[-1].replace('.npz', ''), campi_wind_namelist


def load_wave(files, disable_prints=False):
    wave = np.load(files[0], allow_pickle=True)
    wave_times = wave['times']
    Hs = wave['Hs']
    Th_w = wave['Th_w']
    # campi_wave_namelist = wave['namelist'][0]
    try:
        campi_wave_namelist = munch.munchify(yaml.load(open(files[0].replace('.npz', '.yaml'), 'r', encoding='utf-8'), Loader=yaml.BaseLoader))
    except Exception:
        myWprint('Can\'t read logged campi namelist for wave', disable_prints=disable_prints)
        campi_wave_namelist = {}


    file_list = get_file_from_list_tqdm(files[1:], disable_prints=disable_prints)
    for file in file_list:
        wave = np.load(file)
        # fix equal timestamp possible bug:
        # skip first timestamp
        # nequal_timestamp = wave['times'][0] != wave_times[-1]
        new_timestamp = get_new_timestamp_id_list(wave, wave_times)
        if len(new_timestamp) > 0:
            wave_times    = np.hstack((wave_times, wave['times'][new_timestamp]))
            Hs            = np.hstack((Hs, wave['Hs'][:, new_timestamp]))
            Th_w          = np.hstack((Th_w, wave['Th_w'][:, new_timestamp]))

    # return {'times': wave_times, 'Hs': Hs, 'Th_w': Th_w, 'campi_namelist': campi_wave_namelist}, files[0].split('_b')[1].replace('.npz', '')
    return {'times': wave_times, 'Hs': Hs, 'Th_w': Th_w}, files[0].split('_b')[-1].replace('.npz', ''), campi_wave_namelist


def load_stokes(files, disable_prints=False):
    stokes = np.load(files[0], allow_pickle=True)
    stokes_times = stokes['times']
    stokes_parall = stokes['stokes_parall']
    stokes_cross = stokes['stokes_cross']
    # campi_stokes_namelist = stokes['namelist'][0]
    try:
        campi_stokes_namelist = munch.munchify(yaml.load(open(files[0].replace('.npz', '.yaml'), 'r', encoding='utf-8'), Loader=yaml.BaseLoader))
    except Exception:
        myWprint('Can\'t read logged campi namelist for stokes', disable_prints=disable_prints)
        campi_stokes_namelist = {}

    file_list = get_file_from_list_tqdm(files[1:], disable_prints=disable_prints)
    for file in file_list:
        stokes = np.load(file)
        # fix equal timestamp possible bug:
        # skip first timestamp
        nequal_timestamp = stokes['times'][0] != stokes_times[-1]
        stokes_times     = np.hstack((stokes_times, stokes['times'] if nequal_timestamp else stokes['times'][1:]))
        stokes_parall    = np.hstack((stokes_parall, stokes['stokes_parall'] if nequal_timestamp else stokes['stokes_parall'][:, 1:]))
        stokes_cross     = np.hstack((stokes_cross, stokes['stokes_cross'] if nequal_timestamp else stokes['stokes_cross'][:, 1:]))
    # return {'times': stokes_times, 'stokes_parall': stokes_parall, 'stokes_cross': stokes_cross, 'campi_namelist': campi_stokes_namelist}, files[0].split('_b')[1].replace('.npz', '')
    return {'times': stokes_times, 'stokes_parall': stokes_parall, 'stokes_cross': stokes_cross}, files[0].split('_b')[-1].replace('.npz', ''), campi_stokes_namelist


# Campi .npz sets already announced, keyed on the tuple of paths. select_files
# walks backwards up to 744 h looking for a usable day, so which files it settles
# on is exactly the thing a user cannot otherwise see.
_announced_campi_sets: set = set()


def _log_campi_files(forcing, files, times, disable_prints=False):
    """Name the Campi .npz files merged for `forcing`, with the merged coverage.

    One entry per distinct SET of files: the per-file loop is wrapped in a tqdm
    bar (`get_file_from_list_tqdm`), so a print inside it would tear the bar, and
    the coverage that matters downstream is the merged axis Pesi interpolates over.
    """
    key = tuple(files)
    if key in _announced_campi_sets:
        return False
    _announced_campi_sets.add(key)
    coverage = format_time_coverage(times)
    header = f'Read {forcing} from Campi: {len(files)} file(s)'
    if coverage:
        header += f'  [{coverage}]'
    subblock_print(header, disable_prints=disable_prints)
    for f in files:
        subblock_print(f'  {short_path(f)}', disable_prints=disable_prints)
    return True


def load_env_field(namelist, forcing, n_hours, disable_prints=False):
    # try:
    try:
        files = select_files(namelist, forcing, n_hours)
    except Exception as e:
        raise Exception(f'\t\t\tError while searching for environmental field files(s):\n{str(e)}')
    try:
        loader = {'waves': load_wave, 'curr': load_crt,
                  'wind': load_wind, 'stokes': load_stokes}.get(forcing)
        if loader is None:
            return None, None
        result = loader(files, disable_prints=disable_prints)
        _log_campi_files(forcing, files, result[0].get('times'),
                         disable_prints=disable_prints)
        return result
    except Exception as e:
        raise Exception(f'\t\t\tError while loading environmental field files(s):\n{str(e)}')
    # except Exception as e:
    #     exc_msg = "Field on edge (waves) not available for the selected time interval"
    #     eprint(exc_msg)
    #     with open(namelist.outDir + 'error.txt', 'a+') as f:
    #         f.write(exc_msg+'\n')
        # raise Exception(exc_msg)


