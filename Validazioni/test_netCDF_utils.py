"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for Utilita/netCDF_utils.py.

Covers:
  - `get_refData_from_time_reference`  — CF-style "<units> since <iso>" parsing
  - `get_netCDF_timestamps`            — full round-trip on a tmp netCDF
  - `check_fields_graph_overlapping`   — graph/forcing bbox sanity check
"""
import datetime

import numpy as np
import pytest
from netCDF4 import Dataset

from Utilita.netCDF_utils import (
    check_fields_graph_overlapping,
    get_netCDF_timestamps,
    get_refData_from_time_reference,
)


# --------------------------------------------------------------------------- #
# get_refData_from_time_reference
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    'ref_str, expected',
    [
        ('hours since 1990-01-01 00:00:00.0', datetime.datetime(1990, 1, 1)),
        ('seconds since 2000-06-15 12:00:00', datetime.datetime(2000, 6, 15, 12)),
        ('days since 2020-01-01',             datetime.datetime(2020, 1, 1)),
    ],
)
def test_get_refData_from_time_reference(ref_str, expected):
    assert get_refData_from_time_reference(ref_str) == expected


# --------------------------------------------------------------------------- #
# get_netCDF_timestamps — write a tiny file, read it back
# --------------------------------------------------------------------------- #

def _write_small_netcdf(path, time_values, time_units):
    ds = Dataset(path, 'w', format='NETCDF4')
    ds.createDimension('time', len(time_values))
    t = ds.createVariable('time', 'f8', ('time',))
    t.units = time_units
    t[:] = time_values
    ds.close()


def test_get_netCDF_timestamps_hours(tmp_path):
    nc_path = tmp_path / 'tiny_hours.nc'
    _write_small_netcdf(nc_path, [0.0, 6.0, 12.0], 'hours since 2024-01-01 00:00:00')
    ds = Dataset(nc_path)
    stamps = get_netCDF_timestamps(ds)
    ds.close()
    assert stamps == [
        datetime.datetime(2024, 1, 1, 0),
        datetime.datetime(2024, 1, 1, 6),
        datetime.datetime(2024, 1, 1, 12),
    ]


def test_get_netCDF_timestamps_seconds(tmp_path):
    nc_path = tmp_path / 'tiny_sec.nc'
    _write_small_netcdf(nc_path, [0.0, 60.0, 120.0], 'seconds since 2024-06-01 00:00:00')
    ds = Dataset(nc_path)
    stamps = get_netCDF_timestamps(ds)
    ds.close()
    assert stamps == [
        datetime.datetime(2024, 6, 1, 0, 0, 0),
        datetime.datetime(2024, 6, 1, 0, 1, 0),
        datetime.datetime(2024, 6, 1, 0, 2, 0),
    ]


def test_get_netCDF_timestamps_minutes(tmp_path):
    nc_path = tmp_path / 'tiny_min.nc'
    _write_small_netcdf(nc_path, [0.0, 30.0], 'minutes since 1970-01-01 00:00:00')
    ds = Dataset(nc_path)
    stamps = get_netCDF_timestamps(ds)
    ds.close()
    assert stamps == [
        datetime.datetime(1970, 1, 1, 0, 0),
        datetime.datetime(1970, 1, 1, 0, 30),
    ]


def test_get_netCDF_timestamps_no_time_var_raises(tmp_path):
    nc_path = tmp_path / 'no_time.nc'
    ds = Dataset(nc_path, 'w', format='NETCDF4')
    ds.createDimension('lat', 2)
    lat = ds.createVariable('lat', 'f4', ('lat',))
    lat[:] = [0.0, 1.0]
    ds.close()
    ds = Dataset(nc_path)
    with pytest.raises(Exception):
        get_netCDF_timestamps(ds)
    ds.close()


# --------------------------------------------------------------------------- #
# check_fields_graph_overlapping
# --------------------------------------------------------------------------- #

def test_check_fields_graph_overlapping_inside():
    lons = np.array([0.0, 5.0, 10.0])
    lats = np.array([40.0, 45.0, 50.0])
    out = check_fields_graph_overlapping(lons, lats, [1.0, 9.0, 41.0, 49.0])
    # returns (lonm, lonM, latm, latM, glonm, glonM, glatm, glatM)
    assert out == (0.0, 10.0, 40.0, 50.0, 1.0, 9.0, 41.0, 49.0)


def test_check_fields_graph_overlapping_lat_out_of_bounds_raises():
    lons = np.array([0.0, 5.0, 10.0])
    lats = np.array([40.0, 45.0, 50.0])
    # Graph latitudes 60-70 sit outside forcing latitudes 40-50
    with pytest.raises(Exception, match='do not overlap'):
        check_fields_graph_overlapping(lons, lats, [1.0, 9.0, 60.0, 70.0])


def test_check_fields_graph_overlapping_lon_out_of_bounds_raises():
    lons = np.array([0.0, 5.0, 10.0])
    lats = np.array([40.0, 45.0, 50.0])
    with pytest.raises(Exception, match='do not overlap'):
        check_fields_graph_overlapping(lons, lats, [20.0, 30.0, 41.0, 49.0])


def test_check_fields_graph_overlapping_zero_to_360_convention():
    # Forcing in [0, 360) convention, graph given in [-180, 180].
    # The function should rebase graph lon and accept the overlap.
    lons = np.array([350.0, 355.0, 359.0])  # all positive => triggers rebase
    lats = np.array([40.0, 45.0, 50.0])
    # Graph lon = [-5, -1] => rebased to [355, 359]
    out = check_fields_graph_overlapping(lons, lats, [-5.0, -1.0, 41.0, 49.0])
    # The rebased glon range is what the function returns in slots 4-5
    assert out[4] >= 0.0
    assert out[5] >= 0.0
