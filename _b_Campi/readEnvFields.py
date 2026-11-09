"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
import numpy as np
from netCDF4 import Dataset
import datetime

from Utilita.console_logger import subblock_print, eprint, warn_once, log_input_file
from Utilita.pathDefinition import get_path
import scipy.interpolate as interp
import gc
from Utilita.netCDF_utils import *


def get_var_list(ncfile, exclude_time_lat_lon=True):
    return list(ncfile.variables) if not exclude_time_lat_lon else \
        [varn for varn in ncfile.variables if 'time' not in varn.lower() and 'lat' not in varn.lower() and 'lon' not in varn.lower()]

def campi_prod_exists(timeStamps, outFolder, S_method, b_date, forcing):
    # check if campi product file exists
    timeStamps_iso = [timeStamps[timeIdx].isoformat() + 'Z' for timeIdx in range(len(timeStamps))]
    dateStr_start = timeStamps_iso[0][:-1].replace('-', '').replace(':', '')
    dateStr_end = timeStamps_iso[-1][:-1].replace('-', '').replace(':', '')
    filename = '_'.join((forcing, dateStr_start, dateStr_end, S_method, 'b' + b_date)) + '.npz'
    outFolder = outFolder + '/'
    # print('outFolder ',outFolder)
    # print('filename ',filename)
    # print('=======')
    file_exists = os.path.exists(outFolder + filename)
    if file_exists:
        print(f'{outFolder + filename} already computed. Skip')
    return file_exists

def get_readNetCDF(field, startTime, graph_name=None, n_days=0, i=0, disable_prints=False):
    """
    WARNING: Specific file system structure and file nomenclature
             are assumed  within this function!
    """
    if isinstance(startTime, str):
        startTime = int(startTime[:10].replace('-', ''))

    env_field_dir = get_path(field)
    folder = selectDir(startTime, env_field_dir)

    if folder is None:
        exc_msg = "Input environmental fields (%s) not found" % field
        # eprint(exc_msg)
        # return None, None, None, None
        raise Exception(exc_msg)

    if field == 'current':
        file_time = datetime.datetime.strptime(str(startTime), '%Y%m%d') + datetime.timedelta(days=i)
        netCDF_path, b_date = getCrtFile(file_time.strftime('%Y%m%d'), env_field_dir + folder, n_days)
    elif field == 'wave':
        file_time = datetime.datetime.strptime(str(startTime), '%Y%m%d') + datetime.timedelta(days=i)
        netCDF_path, b_date = getWaveFile(file_time.strftime('%Y%m%d%H'), env_field_dir + folder, n_days)
    elif field == 'wind':
        file_time = datetime.datetime.strptime(str(startTime), '%Y%m%d') + datetime.timedelta(days=i)
        netCDF_path, b_date = getWindFile(file_time.strftime('%Y%m%d%H'), env_field_dir + folder, n_days)
    if netCDF_path is None:
        exc_msg = "Input environmental fields (%s) not found for time = '%s'" % (field, file_time)
        # eprint(exc_msg)
        # return None, None, None, None
        raise Exception(exc_msg)

    NCfile = Dataset(netCDF_path)  # loading NetCDF file
    timeStamps = get_netCDF_timestamps(NCfile)
    log_input_file(field, netCDF_path, timeStamps, disable_prints=disable_prints)
    
    if graph_name is not None:
        ext_graph_name, area_limits, _ = get_extended_graph_name(graph_name, return_graph_limits=True)

        lon_var = [var for var in NCfile.variables if 'lon' in var.lower()][0]
        lat_var = [var for var in NCfile.variables if 'lat' in var.lower()][0]

        lons = NCfile.variables[lon_var]
        lats = NCfile.variables[lat_var]

        lonm, lonM, latm, latM, glonm, glonM, glatm, glatM = check_fields_graph_overlapping(lons, lats, area_limits)

    return NCfile, timeStamps, folder, b_date


def getCrtFile(startTime, folder, n=0):
    # fileString = '_h-CMCC--RFVL-MFSeas7-MEDATL-'
    fileString = '-CURR-'
    # fileString = '-RFVL-MFSeas'

    startTime = startTime[:8]
    filelist = [filename for filename in os.listdir(folder) if fileString in filename]
    filelist_select = [folder + '/' + filename for filename in filelist if filename.startswith(str(startTime))]
    if len(filelist_select) == 0:
        fileString = '-RFVL-MFSeas'
        filelist = [filename for filename in os.listdir(folder) if fileString in filename]
        filelist_select = [folder + '/' + filename for filename in filelist if filename.startswith(str(startTime))]
        if len(filelist_select) == 0:
            raise Exception(f'[ERROR] No current file found for startTime = {startTime}')
        if len(filelist_select) > 1:
            raise Exception(f'[ERROR] More than one current file found for startTime = {startTime}')

    if len(filelist_select) > 1:
        raise Exception(f'[ERROR] More than one current file found for startTime = {startTime}')

    ret_file = filelist_select[0]
    b_date = startTime + '00'  # filelist[0].split('-b')[-1][:8] + '00'

    return ret_file, b_date




def getWaveFile(startTime, folder, n=0):
    fileString = '_h-HCMR--WAVE-MEDWAM3-MEDATL-'
    fileString = '-WAVE-'

    startTime = startTime[:8]
    filelist = [filename for filename in os.listdir(folder) if fileString in filename]
    filelist_select = [folder + '/' + filename for filename in filelist if filename.startswith(str(startTime))]
    if len(filelist_select) == 0:
        raise Exception(f'[ERROR] No wave file found for startTime = {startTime}')
    if len(filelist_select) > 1:
        raise Exception(f'[ERROR] More than one wave file found for startTime = {startTime}')
    ret_file = filelist_select[0]
    b_date = startTime + '00'  # filelist[0].split('-b')[-1][:8] + '00'

    return ret_file, b_date



def getWindFile(startTime, folder, n=0):
    startTime = startTime[:8]
    fileString = 'ECMWF---AM0100'
    filelist = [filename for filename in os.listdir(folder) if fileString in filename]
    filelist_select = [folder + '/' + filename for filename in filelist if filename.startswith(str(startTime))]
    if len(filelist_select) == 0:
        fileString = '-WIND-'
        filelist = [filename for filename in os.listdir(folder) if fileString in filename]
        filelist_select = [folder + '/' + filename for filename in filelist if filename.startswith(str(startTime))]
        if len(filelist_select) == 0:
            raise Exception(f'[ERROR] No wind file found for startTime = {startTime}')
        if len(filelist_select) > 1:
            raise Exception(f'[ERROR] More than one wind file found for startTime = {startTime}')

    if len(filelist_select) > 1:
        raise Exception(f'[ERROR] More than one wind file found for startTime = {startTime}')
    ret_file = filelist_select[0]
    b_date = startTime + '00'  # filelist[0].split('-b')[-1][:8] + '00'
    return ret_file, b_date


def selectDir(startTime, file_dir):
    if startTime > 1e8:
        startTime = startTime / 100

    def isIntLike(str_in):
        try:
            tmp = int(str_in)
            return True
        except Exception:
            return False

    folders = np.array([int(x) for x in os.listdir(file_dir) if x not in ['.DS_Store', 'README.md'] and isIntLike(x)])

    # print("==== %s ====" % file_dir)
    # print("== %s ==" % folders)
    # print("== %s ==" % startTime)
    try:
        return str(max(folders[folders <= startTime]))
    except Exception:
        return None


def _daily_env_paths(field, startTime, folder, n_days):
    """Per-day source paths for `field`, truncated at the first missing day.

    concat_envFiles asks for a +1-day buffer past the end of the voyage, so the last
    day is routinely absent from an archive holding only the days the pipeline ran on.
    getCrtFile/getWaveFile/getWindFile raise on a miss, which used to abort the whole
    map plot; keep the contiguous run that does exist and warn once instead. A day-0
    miss is still fatal -- there is nothing to plot.
    """
    getter = {'current': getCrtFile, 'wave': getWaveFile, 'wind': getWindFile}[field]
    netCDF_paths = []
    b_date = None
    for i in range(n_days):
        day = (startTime + datetime.timedelta(days=i)).strftime('%Y%m%d')
        try:
            netCDF_path, b_date = getter(day, folder)
        except Exception as e:
            if i == 0:
                raise
            warn_once(f'envFields_missing_day_{field}',
                      f'concat_envFiles: no {field} file for {day} '
                      f'(requested as buffer beyond the voyage); using the {i} day(s) '
                      f'available from {startTime.strftime("%Y%m%d")}. [{str(e)}]')
            break
        netCDF_paths = netCDF_paths + [netCDF_path]
    return netCDF_paths, b_date


# --------------------------------------------------------------------------- #
# Variable-name / shape / mask normalisation, shared by both source readers.
# --------------------------------------------------------------------------- #

# Historical hardcoded spellings, in priority order, used when the namelist does not
# name a variable the file actually has. `_b_Campi` has always honoured
# namelist.forcing_varNames (edge_Currents.py, edge_Wind.py, edge_Waves.py) while the
# whole Visualizzazioni path hardcoded these -- so a user file with custom variable
# names routed fine but plotted nothing.
_VAR_FALLBACKS = {
    'curr_U': ('uo',),
    'curr_V': ('vo',),
    'wind_U10M': ('U10M','u10m'),
    'wind_V10M': ('V10M','u10m'),
    'wave_height': ('VHM0', 'VHM0_WW', 'VTDH'),
    'wave_direction': ('VMDR', 'VMDR_WW', 'VDIR'),
}


def _envField_var(ncvars, key, var_names=None):
    """Name of the variable to read for `key` (a `forcing_varNames` key).

    Resolution order: the namelist's choice when the file actually carries it, else the
    first of `_VAR_FALLBACKS[key]` that it does. `var_names=None` means pure fallback,
    i.e. exactly the behaviour every Visualizzazioni caller had before.

    The two rules cannot disagree on the shipped archive: no file under
    `__data/envFields` carries both the `_WW` and the plain spelling of a wave variable,
    which is the only key with more than one fallback. So honouring the namelist leaves
    the operational feed bit-identical while making a user-supplied file with
    non-CMEMS names work. Stokes (`VSDX`/`VSDY`) has no `forcing_varNames` key and stays
    hardcoded at the call site.

    Raises naming the file's variables, the way `_b_Campi/edge_Currents.py` does.
    """
    ncvars = list(ncvars)
    requested = None
    if var_names is not None:
        try:
            requested = var_names[key]
        except (KeyError, TypeError):
            requested = None
    if requested and requested in ncvars:
        return requested
    for candidate in _VAR_FALLBACKS[key]:
        if candidate in ncvars:
            return candidate
    wanted = requested or ' / '.join(_VAR_FALLBACKS[key])
    raise Exception(f'"{wanted}" is not a variable in the {key} file.\n'
                    f'In "namelist.forcing_varNames.{key}" select one of: {ncvars}')


def _as_3d(var, what):
    """A source cube sliced to [time, lat, lon], dropping a depth axis if the file has one.

    Takes the netCDF variable (or an array) and slices IT, so a 4-D cube is never
    materialised in full just to keep depth level 0. Returns whatever the slice yields --
    a masked array for a netCDF4 variable, a plain one for an ndarray -- and leaves the
    mask decision to the caller (`_nan_filled` on the user path, `np.array` on the
    operational one, which is what it has always done).

    Replaces three different idioms that used to sit in netCDF_generator.makeNetCDF:
    `try [:, 0, :, :] except [:, :, :]` for current, nothing at all for wave (so a 4-D
    wave file simply broke), and an explicit ndim test for wind.
    """
    ndim = len(np.shape(var))
    if ndim == 4:
        return var[:, 0, :, :]
    if ndim == 3:
        return var[:, :, :]
    raise Exception(f'  Error in number of dimensions:\n\t\t\t\t\t\t{what} has '
                    f'{ndim} dimensions, expected 3 [time, lat, lon] or '
                    f'4 [time, depth, lat, lon].')


def _nan_filled(a):
    """Masked cells as NaN, plain ndarrays untouched.

    The repo idiom, cf. `_e_Visualizzazioni/netCDF_generator._sample_at`. netCDF4 hands
    back masked arrays, so the user-file branch gets NaN exactly where `_sample_at` used
    to put them; `concat_envFiles` hands back plain ndarrays carrying raw fill values and
    `np.ma.filled` is a no-op there, so the operational feed is untouched.
    """
    if np.ma.isMaskedArray(a):
        # .astype keeps the mask (np.asarray would drop it and make the fill a no-op);
        # the float cast is what lets NaN be written into an integer-typed source.
        return np.ma.filled(a.astype(float), np.nan)
    return np.asarray(a)


def _latlon_names(ncvars):
    """The ('latitude'|'lat', 'longitude'|'lon') pair this file uses."""
    ncvars = list(ncvars)
    lat = 'latitude' if 'latitude' in ncvars else 'lat'
    lon = 'longitude' if 'longitude' in ncvars else 'lon'
    return lat, lon


def concat_envFiles(field, startTime, n_days=4, use_stokes=False, var_names=None):
    """
    ONLY USED IN VISUALIZZAZIONI
    WARNING: Specific file system structure and file nomenclature
             are assumed  within this function!

    `var_names` is a `forcing_varNames` mapping; None keeps the historical hardcoded
    spellings (see `_envField_var`). Prefer `load_envField`, which dispatches here or to
    `readNetCDF` depending on whether the user supplied a file of their own.
    """
    env_field_dir = get_path(field)
    folder = selectDir(int(startTime.strftime('%Y%m%d%H')), env_field_dir)
    if field == 'current':
        netCDF_paths, b_date_crt = _daily_env_paths('current', startTime, env_field_dir + folder, n_days)
        if '/day/' in netCDF_paths[0]:
            netCDF_path, b_date_crt = getCrtFile((startTime - datetime.timedelta(days=1)).strftime('%Y%m%d'),
                                                 env_field_dir + folder)
            netCDF_paths = [netCDF_path] + netCDF_paths
        idxs = [i for i, val in enumerate(netCDF_paths) if val != None]

        if len(idxs) == 0:
            return None, None, None, None, None

        crt = Dataset(netCDF_paths[idxs[0]])

        lat_var_name = 'lat' if 'lat' in crt.variables else 'latitude'
        lon_var_name = 'lon' if 'lon' in crt.variables else 'longitude'

        lats = np.array(crt.variables[lat_var_name])
        lons = np.array(crt.variables[lon_var_name])
        uo_varname = _envField_var(crt.variables, 'curr_U', var_names)
        vo_varname = _envField_var(crt.variables, 'curr_V', var_names)
        uo = np.array(_as_3d(crt.variables[uo_varname], uo_varname))
        vo = np.array(_as_3d(crt.variables[vo_varname], vo_varname))

        crt_times = get_netCDF_timestamps(crt)
        log_input_file(field, netCDF_paths[idxs[0]], crt_times)

        for idx in idxs[1:]:
            crt = Dataset(netCDF_paths[idx])
            uo = np.concatenate((uo, np.array(_as_3d(crt.variables[uo_varname], uo_varname))), axis=0)
            vo = np.concatenate((vo, np.array(_as_3d(crt.variables[vo_varname], vo_varname))), axis=0)

            # hoisted out of the concatenate so the day just opened can be announced
            # with its own coverage rather than the running total's
            crt_file_times = get_netCDF_timestamps(crt)
            log_input_file(field, netCDF_paths[idx], crt_file_times)
            crt_times = np.concatenate((crt_times, crt_file_times), axis=0)
            del crt
            gc.collect()

        return lats, lons, crt_times, uo, vo
    elif field == 'wave':
        netCDF_paths, b_date_wave = _daily_env_paths('wave', startTime, env_field_dir + folder, n_days)


        stokes_uo, stokes_vo = [], []
        # netCDF_paths, b_date_wave = getWaveFile(startTime.strftime('%Y%m%d'), env_field_dir + folder, n_days)
        idxs = [i for i, val in enumerate(netCDF_paths) if val != None]
        if len(idxs) == 0:
            return None, None, None, None, None

        # todo unify wind and wave reading like currents (make function)
        wave = Dataset(netCDF_paths[idxs[0]])
        lon_varname = [var for var in wave.variables if 'lon' in var.lower()][0]
        lat_varname = [var for var in wave.variables if 'lat' in var.lower()][0]

        hs_varname = _envField_var(wave.variables, 'wave_height', var_names)
        dir_varname = _envField_var(wave.variables, 'wave_direction', var_names)
        lats = np.array(wave.variables[lat_varname])
        lons = np.array(wave.variables[lon_varname])
        Hs = np.array(wave.variables[hs_varname])
        Th_w = np.array(wave.variables[dir_varname])
        if use_stokes:
            stokes_uo = np.array(wave.variables['VSDX'])
            stokes_vo = np.array(wave.variables['VSDY'])
        # stokes_uo = np.array([])
        # stokes_vo = np.array([])
        wave_times = get_netCDF_timestamps(wave)
        log_input_file(field, netCDF_paths[idxs[0]], wave_times)

        for idx in idxs[1:]:
            wave = Dataset(netCDF_paths[idx])
            Hs = np.concatenate((Hs, np.array(wave.variables[hs_varname])), axis=0)
            Th_w = np.concatenate((Th_w, np.array(wave.variables[dir_varname])), axis=0)
            if use_stokes:
                stokes_uo = np.concatenate((stokes_uo, np.array(wave.variables['VSDX'])), axis=0)
                stokes_vo = np.concatenate((stokes_vo, np.array(wave.variables['VSDY'])), axis=0)
            wave_file_times = get_netCDF_timestamps(wave)
            log_input_file(field, netCDF_paths[idx], wave_file_times)
            wave_times = np.concatenate((wave_times, wave_file_times), axis=0)
            del wave
            gc.collect()

        return lats, lons, wave_times, Hs, Th_w, stokes_uo, stokes_vo
    elif field == 'wind':
        netCDF_paths, b_date_wind = _daily_env_paths('wind', startTime, env_field_dir + folder, n_days)

        idxs = [i for i, val in enumerate(netCDF_paths) if val != None]
        if len(idxs) == 0:
            return None, None, None, None, None

        # todo unify wind and wave reading like currents (make function)
        wind = Dataset(netCDF_paths[idxs[0]])

        lon_varname = [var for var in wind.variables if 'lon' in var.lower()][0]
        lat_varname = [var for var in wind.variables if 'lat' in var.lower()][0]

        U10_VNAME = _envField_var(wind.variables, 'wind_U10M', var_names)
        V10_VNAME = _envField_var(wind.variables, 'wind_V10M', var_names)

        lats = np.array(wind.variables[lat_varname])
        lons = np.array(wind.variables[lon_varname])
        U10M = np.array(wind.variables[U10_VNAME][:, :, :])
        V10M = np.array(wind.variables[V10_VNAME][:, :, :])
        wind_times = get_netCDF_timestamps(wind)
        log_input_file(field, netCDF_paths[idxs[0]], wind_times)

        for idx in idxs[1:]:
            wind = Dataset(netCDF_paths[idx])
            U10M = np.concatenate((U10M, np.array(wind.variables[U10_VNAME])), axis=0)
            V10M = np.concatenate((V10M, np.array(wind.variables[V10_VNAME])), axis=0)
            wind_file_times = get_netCDF_timestamps(wind)
            log_input_file(field, netCDF_paths[idx], wind_file_times)
            wind_times = np.concatenate((wind_times, wind_file_times), axis=0)
            del wind
            gc.collect()

        return lats, lons, wind_times, U10M, V10M


def readNetCDF(field, netCDF_path, graph_name=None, startTime=None, n_days=None,
               disable_prints=False):
    env_field_dir = get_path(field)
    try:
        netCDF = Dataset(env_field_dir + netCDF_path)
    except Exception:
        exc_msg = "%s netCDF not found. Provided path: %s" % (field, env_field_dir + netCDF_path)
        # eprint(exc_msg)
        # return None, None, None, None
        raise Exception(exc_msg)

    if graph_name is not None:
        netCDF = select_area(netCDF, graph_name)

    netCDF, timeStamps, b_date = select_times(netCDF, start=startTime, n_days=n_days)

    # `timeStamps` is the window select_times actually selected, not the file's raw
    # axis -- it drops the last timestamp on purpose (netCDF_utils.select_times sets
    # idx_end = len - 2). Reporting the raw axis would make the log disagree with
    # what the run consumed.
    log_input_file(field, env_field_dir + netCDF_path, timeStamps,
                   disable_prints=disable_prints)

    return netCDF, timeStamps, b_date


def infer_files_per_day(timeStamps):
    """Files per day implied by ONE file's own time axis.

    `forcing_frequency` used to be hand-written in the Campi namelist, and for a
    user-supplied netCDF it could not be anything but a guess -- the benchmark
    `_b_Campi/alboran_cw.yaml` wrote `1/5` for a file covering five days. The
    file itself knows: one file spanning N days is 1/N files per day.

    Only meaningful for the user-supplied-file branch, where `_b_Campi` reads a
    single netCDF per forcing. The operational daily feed keeps the value the
    namelist (or `DEPRECATED_KEYS`) declares, because there the count of files
    is exactly what cannot be read off any one of them.
    """
    if timeStamps is None or len(timeStamps) < 2:
        return 1.0
    span_days = (timeStamps[-1] - timeStamps[0]).total_seconds() / 86400.0
    return 1.0 / max(int(np.ceil(span_days)), 1)


def _load_user_envFile(field, netCDF_path, var_names=None, use_stokes=False):
    """Whole-domain gridded forcing read from the single netCDF the USER supplied.

    `netCDF_path` is `forcing_fileNames.<field>` from the Campi namelist, relative to
    `__data/envFields/<field>/`. Absorbs the name/shape/mask normalisation that used to
    be open-coded three times in `netCDF_generator.makeNetCDF`, inconsistently: only the
    wind branch did `[:]` on lat/lon, only current and wind had a depth fallback, and the
    `VHM0_WW`/`VHM0` choice ignored the namelist.

    `readNetCDF` is called with `startTime=None, n_days=None` DELIBERATELY, so the gif
    frames and the shell map are drawn from the identical time window. That drops the
    file's last timestamp (`Utilita/netCDF_utils.select_times` sets `idx_end = len - 2`,
    then `+= 1`); the shell has always lived with it, and changing it here would silently
    move every shell `.nc` this release ships.
    """
    netCDF, timeStamps, _b_date = readNetCDF(field, netCDF_path)
    lat_name, lon_name = _latlon_names(netCDF.variables)
    lats = np.asarray(netCDF.variables[lat_name][:])
    lons = np.asarray(netCDF.variables[lon_name][:])

    if field == 'current':
        u_name = _envField_var(netCDF.variables, 'curr_U', var_names)
        v_name = _envField_var(netCDF.variables, 'curr_V', var_names)
        uo = _nan_filled(_as_3d(netCDF.variables[u_name], u_name))
        vo = _nan_filled(_as_3d(netCDF.variables[v_name], v_name))
        return lats, lons, timeStamps, uo, vo

    if field == 'wind':
        u_name = _envField_var(netCDF.variables, 'wind_U10M', var_names)
        v_name = _envField_var(netCDF.variables, 'wind_V10M', var_names)
        U10M = _nan_filled(_as_3d(netCDF.variables[u_name], u_name))
        V10M = _nan_filled(_as_3d(netCDF.variables[v_name], v_name))
        return lats, lons, timeStamps, U10M, V10M

    if field == 'wave':
        hs_name = _envField_var(netCDF.variables, 'wave_height', var_names)
        dir_name = _envField_var(netCDF.variables, 'wave_direction', var_names)
        Hs = _nan_filled(_as_3d(netCDF.variables[hs_name], hs_name))
        Th_w = _nan_filled(_as_3d(netCDF.variables[dir_name], dir_name))
        # Stokes drift has no forcing_varNames key, so its spelling stays fixed. Empty
        # lists when it is not wanted, exactly as concat_envFiles returns them.
        stokes_uo, stokes_vo = [], []
        if use_stokes:
            missing = [v for v in ('VSDX', 'VSDY') if v not in netCDF.variables]
            if missing:
                raise Exception(f'"{", ".join(missing)}" is not a variable in the wave '
                                f'file; Stokes drift was requested. Available: '
                                f'{list(netCDF.variables)}')
            stokes_uo = _nan_filled(_as_3d(netCDF.variables['VSDX'], 'VSDX'))
            stokes_vo = _nan_filled(_as_3d(netCDF.variables['VSDY'], 'VSDY'))
        return lats, lons, timeStamps, Hs, Th_w, stokes_uo, stokes_vo

    raise Exception(f'Unknown environmental field: {field}')


def load_envField(field, startTime, n_days=4, netCDF_path=None, var_names=None,
                  use_stokes=False):
    """ONLY USED IN VISUALIZZAZIONI. Whole-domain gridded forcing, from either source.

    Two sources, one contract. A non-empty `netCDF_path` -- the Campi namelist key
    `forcing_fileNames.<field>`, i.e. a file the USER supplied -- is read with
    `readNetCDF`; otherwise the operational daily feed under
    `__data/envFields/<field>/<YYYYMMDD>/` is concatenated with `concat_envFiles`. The
    two used to be open-coded side by side in `netCDF_generator.makeNetCDF` (three
    near-identical branches) and only the operational one existed in
    `envFieldCore._build_source_ds`, which is why a job configured with a user file got
    shell maps but no gif frames at all -- the reported bug.

    Returns EXACTLY the tuple `concat_envFiles` returns, in SOURCE units (m/s for current
    and wind, m for Hs, deg for the wave direction), so `make_crt_nc` / `make_wave_nc` /
    `make_wind_nc` and `_build_source_ds` all keep working unchanged:

        current : (lats, lons, times, uo,   vo)
        wind    : (lats, lons, times, U10M, V10M)
        wave    : (lats, lons, times, Hs,   Th_w, stokes_uo, stokes_vo)

    `lats`/`lons` are 1-D float ndarrays; `times` is a sequence of `datetime.datetime`;
    every field array is 3-D [time, lat, lon]. `lats` MAY BE DESCENDING -- callers
    already handle that and must keep doing so. When no source is available every element
    is None, with the right arity for the field.

    `startTime` and `n_days` steer the operational branch only: a user file is read whole
    (see `_load_user_envFile` for why, and for the one timestamp that costs).
    """
    if netCDF_path:
        return _load_user_envFile(field, netCDF_path, var_names=var_names,
                                  use_stokes=use_stokes)

    out = concat_envFiles(field, startTime, n_days, use_stokes=use_stokes,
                          var_names=var_names)
    # concat_envFiles' wave branch returns 5 Nones on a miss but 7 values on success,
    # while both callers unpack 7 -- a ValueError where the clean 'No wave file
    # available.' path was meant. Normalise the arity here.
    if field == 'wave' and len(out) == 5:
        return (None,) * 7
    return out


def load_envField_times(field, startTime, n_days=4, netCDF_path=None):
    """ONLY USED IN VISUALIZZAZIONI. The time axis `load_envField` would return, no data.

    Same two sources and the same window as `load_envField` -- it lives next to it
    precisely so the two branch structures cannot drift -- but it opens each netCDF only
    to read its time variable. The horizon annotations (`_e_Visualizzazioni/horizons.py`)
    need the coverage on figures that read no forcing at all (isolines, line charts), and
    loading the 3-D fields just to learn where they end would make those plots pay for the
    whole source grid.

    The user-file branch inherits `_load_user_envFile`'s dropped last timestamp (see its
    docstring and `Utilita.netCDF_utils.select_times`), which is the point: the box must
    state the coverage the renderers actually see, not the one the file advertises.

    Returns a sequence of `datetime.datetime`, or None when no source is available.
    """
    if netCDF_path:
        return readNetCDF(field, netCDF_path)[1]

    env_field_dir = get_path(field)
    folder = selectDir(int(startTime.strftime('%Y%m%d%H')), env_field_dir)
    if folder is None:
        return None
    netCDF_paths, _b_date = _daily_env_paths(field, startTime, env_field_dir + folder, n_days)
    # concat_envFiles prepends the previous day for the daily current feed; without it the
    # coverage would start a day later than the field the shell and the gif are drawn from.
    if field == 'current' and len(netCDF_paths) and '/day/' in netCDF_paths[0]:
        prev_path, _b_date = getCrtFile((startTime - datetime.timedelta(days=1)).strftime('%Y%m%d'),
                                        env_field_dir + folder)
        netCDF_paths = [prev_path] + netCDF_paths

    times = []
    for netCDF_path_i in [p for p in netCDF_paths if p is not None]:
        netCDF = Dataset(netCDF_path_i)
        times = times + list(get_netCDF_timestamps(netCDF))
        del netCDF
        gc.collect()
    return times or None
