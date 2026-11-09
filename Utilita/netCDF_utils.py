"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import netCDF4 as nc

from Utilita.console_logger import eprint, myWprint
from Utilita.utils import get_path
from Utilita.angular_utils import *
from netCDF4 import Dataset
import numpy as np
import datetime
from _a_Grafi.utils_Grafi import get_extended_graph_name


def wind2human(bDate, fileName):
    env_field_dir = get_path('wind') + '/%s/' % bDate

    netCDF_path = env_field_dir + fileName

    # Read file
    wind = Dataset(netCDF_path)

    lats_wind = np.array(wind.variables['lat'])
    lons_wind = np.array(wind.variables['lon'])
    U10M = np.array(wind.variables['U10M'][:, :, :])
    V10M = np.array(wind.variables['V10M'][:, :, :])
    wind_times = np.array(wind.variables['time'])
    time_reference = wind.variables['time'].units
    time_units = time_reference.split(' ')[0]

    # Write file
    fileName = env_field_dir + 'wind_human.nc'
    ds = nc.Dataset(fileName, 'w', format='NETCDF4')

    lat = ds.createDimension('lat', len(lats_wind))
    lon = ds.createDimension('lon', len(lons_wind))
    time = ds.createDimension('time', len(wind_times))

    lats = ds.createVariable('lat', 'f4', ('lat',))
    lons = ds.createVariable('lon', 'f4', ('lon',))
    times = ds.createVariable('time', 'f4', ('time',))
    lats[:] = lats_wind
    lons[:] = lons_wind
    times = wind_times

    wind_magn = ds.createVariable('wind_magn', 'f4', ('time', 'lat', 'lon',))
    wind_dir = ds.createVariable('wind_dir', 'f4', ('time', 'lat', 'lon',))

    for i in range(len(wind_times)):
        with np.errstate(over='ignore'):
            wind_magn[i, :, :] = np.sqrt(np.add(np.power(U10M[i, :, :], 2), (np.power(V10M[i, :, :], 2))))
            wind_dir[i, :, :] = planarGridDirections(U10M[i, :, :], V10M[i, :, :])

    ds.close()

    return

def get_refData_from_time_reference(time_reference):
    isofmt = "%Y-%m-%d %H:%M:%S"
    tref = time_reference.replace('00:00:00.0', '')
    try:
        refDate = datetime.datetime.strptime(' '.join(tref.split(' ')[-2:]), isofmt)
    except Exception:
        # new currents files
        refDate = datetime.datetime.strptime(' '.join(tref.split(' ')[-2:]).replace('since', '').strip(),
                                         isofmt.split(' ')[0])

    return refDate

def get_netCDF_timestamps(NCfile):
    time_var_list = [v for v in NCfile.variables if 'time' in v.lower()]
    if len(time_var_list) == 0:
        eprint('Unable to find any valid time variable in netcdf file.')
        raise Exception()

    time_var = time_var_list[0]

    time_reference = NCfile.variables[time_var].units.replace('.0', '')
    time_units = time_reference.split(' ')[0]

    # isofmt = "%Y-%m-%d %H:%M:%S"
    # refDate = datetime.datetime.strptime(' '.join(time_reference.split(' ')[-2:]), isofmt)
    refDate = get_refData_from_time_reference(time_reference)
    if 'sec' in time_units:
        timeStamps = [(refDate + datetime.timedelta(seconds=float(x))) for x in NCfile.variables[time_var][:]]
    elif 'min' in time_units:
        timeStamps = [(refDate + datetime.timedelta(minutes=float(x))) for x in NCfile.variables[time_var][:]]
    elif 'hour' in time_units:
        timeStamps = [(refDate + datetime.timedelta(hours=float(x))) for x in NCfile.variables[time_var][:]]
    else:
        eprint('Unknown time_units')
        timeStamps = None

    return timeStamps


def select_times(NCfile, start=None, n_days=None):
    timeStamps = get_netCDF_timestamps(NCfile)
    b_date = timeStamps[0].strftime('%Y%m%d%H')
    idx_start = 0
    idx_end = len(timeStamps)
    if start:
        if not isinstance(start, datetime.datetime):
            iso_fmt = "%Y-%m-%dT%H:%M:%SZ"
            try:
                start = datetime.datetime.strptime(start, iso_fmt)
            except Exception:
                start = datetime.datetime.strptime(start, '%Y-%m-%d %H:%M:%S')
        idx_start = np.searchsorted(timeStamps, start) - 1 + (np.in1d(timeStamps, start).any())
    else:
        start = timeStamps[0]

    if not timeStamps[0] <= start < timeStamps[-1]:
        raise Exception(f'Error while cutting netCDF in temporal dimension:\n\t\t\t\tProvided startTime=\'{start}\' is not available in the netCDF.')

    if isinstance(n_days, int) or isinstance(n_days, float):
        t_end = start + datetime.timedelta(days=n_days)
        if t_end > timeStamps[-1]:
            myWprint(f'Too many days required ({n_days}), using all timestamps in netCDF starting form provided startTime=\'{start}\'')
            idx_end = len(timeStamps) - 2
        else:
            idx_end = np.searchsorted(timeStamps, t_end)
    else:
        idx_end = len(timeStamps) - 2

    idx_end += 1
    timeStamps = timeStamps[idx_start:idx_end]

    if len(timeStamps) == 0:
        raise Exception('Error while cutting netCDF in temporal dimension: 0 timestamps selected.')

    for var in NCfile.variables:
        if not ('lat' in var.lower() or 'lon' in var.lower()) and var != 'depth':
            NCfile.variables[var] = NCfile.variables[var][idx_start:idx_end]

    return NCfile, timeStamps, b_date


def check_fields_graph_overlapping(lons, lats, area_limits):
    # lons: netcdf longitudes
    # lats: netcdf latitudes
    # area_limits: graph bounding box [lon_min, lon_max, lat_min, lat_max]
    # check graph overlaps netcdf
    lonm, lonM = np.nanmin(lons), np.nanmax(lons)
    latm, latM = np.nanmin(lats), np.nanmax(lats)
    glonm, glonM = area_limits[0], area_limits[1]
    glatm, glatM = area_limits[2], area_limits[3]

    # env field lon in [0, 360]
    all_lon_positive = min(lons) >= 0
    if all_lon_positive:
        pm180to360 = lambda x: x if x >= 0 else x % 180 + 180
        glonm, glonM = pm180to360(glonm), pm180to360(glonM)

    if not (latm <= glatM <=latM and latm <= glatm <=latM) or\
       not (lonm <= glonM <=lonM and lonm <= glonm <=lonM):
        raise Exception(f'Graph extremes do not overlap netCDF ones:\n' +
                        f'graph extremes:\n\tlon in [{glonm}, {glonM}]'+
                        f'\n\tlat in [{glatm}, {glatM}]'+
                        f'\nNETCDF extremes:\n\tlon in [{lonm}, {lonM}]'+
                        f'\n\tlat in [{latm}, {latM}]')

    return lonm, lonM, latm, latM, glonm, glonM, glatm, glatM

def select_area(NCfile, graph_name, buffer=0, return_lims=False):
    ext_graph_name, graph_limits, _ = get_extended_graph_name(graph_name, return_graph_limits=True)

    area_limits = graph_limits + np.array([-1, 1, -1, 1]) * buffer

    lon_var = [var for var in NCfile.variables if var.lower().startswith('lon')][0]
    lat_var = [var for var in NCfile.variables if var.lower().startswith('lat')][0]

    lons = NCfile.variables[lon_var]
    lats = NCfile.variables[lat_var]

    lonm, lonM, latm, latM, glonm, glonM, glatm, glatM = check_fields_graph_overlapping(lons, lats, area_limits)

    lonli = np.argmin(np.abs(lons - glonm))
    lonui = np.argmin(np.abs(lons - glonM)) + 1
    latli = np.argmin(np.abs(lats - glatm))
    latui = np.argmin(np.abs(lats - glatM)) + 1

    if return_lims:
        return lonli, lonui, latli, latui


    # check if lat idx needs to be swapped
    if latli > latui:
        latli, latui = latui, latli

    for var in NCfile.variables:
        nvars = len(np.shape(NCfile.variables[var]))
        if nvars == 4:
            NCfile.variables[var] = NCfile.variables[var][:, :, latli:latui, lonli:lonui]
        elif nvars == 3:
            NCfile.variables[var] = NCfile.variables[var][:, latli:latui, lonli:lonui]
        elif var == lon_var:
            NCfile.variables[lon_var] = NCfile.variables[lon_var][lonli:lonui]
        elif var == lat_var:
            NCfile.variables[lat_var] = NCfile.variables[lat_var][latli:latui]
        else:
            pass
            # print('%s not cropped.' % var)

    return NCfile


if __name__ == '__main__':
    wind2human('20220420', 'wind_Adriatic_short_2.nc')
