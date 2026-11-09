"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Pins the one behaviour risk in moving forcing resolution into readEnvFields.load_envField:
the shell netCDFs must not move by a single number.

Before, netCDF_generator.makeNetCDF handed get_crts/get_waves/get_winds whatever netCDF4
gave it -- a np.ma.MaskedArray -- on the user-file branch, and _sample_at did the
NaN fill per band. Now load_envField fills at load time and hands down a plain ndarray.

The values are the same either way, but the SUBCLASS is not, and that is not obviously
harmless: get_crts opens with

    vo = np.full_like(vo_netCDF[t0, latli:latui, lonli:lonui], np.nan, dtype=np.double)

and np.full_like defaults to subok=True, so with a masked input `vo` came back a
MaskedArray that had inherited the slice's mask through __array_finalize__, where now it
is a plain ndarray. Everything downstream is expected to converge -- the band writes
clear the mask where they land, `vo[vo > 10000] = np.nan` is a no-op on NaN, and both
paths end at np.ma.masked_array(vo, mask=[np.isnan(vo)]), which rebuilds the mask from
the data. Expected, but worth proving rather than reasoning about: these tests run the
real get_crts/get_waves twice on the same data, once each way, and compare.
"""
import datetime
import json

import numpy as np
import pytest
from shapely.geometry import box

from _e_Visualizzazioni.netCDF_generator import get_crts, get_waves

NT, NLAT, NLON = 6, 9, 11
START = datetime.datetime(2023, 6, 8, 0)
FILL = 1e20

_VP_KEYS = ('waypoint_ID', 'SOG', 'HDG', 'COG', 'Load', 'cumDist', 'cumTime', 'cumCO2',
            'CO2rate', 'delta', 'Hs', 'Th_wave', 'psi_a', 'gamma_a', 'delta_a',
            'wind_dir', 'psi_i', 'gamma_i', 'delta_i', 'wind_magn', 'w_parallel',
            'w_cross', 'crtMagn', 'psi_w', 'gamma_w', 'delta_w')


@pytest.fixture
def run_folder(tmp_path):
    """A _d_Tracce-shaped folder with one voyageplan, enough for get_extremes."""
    folder = tmp_path / 'run'
    folder.mkdir()
    waypoints = [dict({k: 0.0 for k in _VP_KEYS}, lat=lat, lon=lon, ISO_date=iso)
                 for lat, lon, iso in [(35.5, -4.0, '2023-06-08T00:00:00Z'),
                                       (36.5, -1.0, '2023-06-08T12:00:00Z')]]
    (folder / 'time_voyageplan.json').write_text(json.dumps(waypoints))
    return str(folder)


@pytest.fixture
def grid():
    lats = np.linspace(34.0, 38.0, NLAT)
    lons = np.linspace(-6.0, 1.0, NLON)
    times = [START + datetime.timedelta(hours=3 * i) for i in range(NT)]
    return lats, lons, times


@pytest.fixture
def polygon_dict():
    """The {poly_idx: [polygon_list, poly_time]} shape make_polygon_dict produces.
    Three overlapping bands so several distinct time indices are exercised."""
    return {i: [[box(-6.0, 34.0, -6.0 + 2.5 * (i + 1), 38.0)],
                START + datetime.timedelta(hours=3 * i)]
            for i in range(3)}


def _field(offset, masked_at):
    """One source cube plus its two spellings: masked (the old user-file path) and
    NaN-filled (what load_envField now returns)."""
    data = offset + np.arange(NT * NLAT * NLON, dtype=float).reshape(NT, NLAT, NLON)
    mask = np.zeros(data.shape, dtype=bool)
    for idx in masked_at:
        mask[idx] = True
        data[idx] = FILL
    as_masked = np.ma.masked_array(data, mask=mask)
    as_filled = np.ma.filled(as_masked.astype(float), np.nan)
    return as_masked, as_filled


MASKED_AT = [(0, 0, 0), (1, 4, 5), (2, 8, 10), (3, 3, 3), (5, 1, 2)]


def test_get_crts_is_unchanged_by_filling_at_load_time(run_folder, grid, polygon_dict):
    lats, lons, times = grid
    uo_masked, uo_filled = _field(0.0, MASKED_AT)
    vo_masked, vo_filled = _field(1000.0, MASKED_AT)

    old = get_crts(run_folder, polygon_dict, lats, lons, times, uo_masked, vo_masked)
    new = get_crts(run_folder, polygon_dict, lats, lons, times, uo_filled, vo_filled)

    assert len(old) == len(new) == 4
    for a, b in zip(old, new):
        a, b = np.ma.filled(a, np.nan), np.ma.filled(b, np.nan)
        assert a.shape == b.shape
        assert np.array_equal(a, b, equal_nan=True)


def test_get_crts_actually_produced_both_data_and_nans(run_folder, grid, polygon_dict):
    """Guard against the comparison above passing on two all-NaN arrays."""
    lats, lons, times = grid
    _um, uo = _field(0.0, MASKED_AT)
    _vm, vo = _field(1000.0, MASKED_AT)

    uo_out, _vo_out, lons_out, lats_out = get_crts(run_folder, polygon_dict, lats, lons,
                                                   times, uo, vo)

    filled = np.ma.filled(uo_out, np.nan)
    assert np.isfinite(filled).any(), 'no band was ever sampled'
    assert len(lons_out) and len(lats_out)


def test_get_waves_is_unchanged_by_filling_at_load_time(run_folder, grid, polygon_dict):
    lats, lons, times = grid
    hs_masked, hs_filled = _field(0.0, MASKED_AT)
    dir_masked, dir_filled = _field(10.0, MASKED_AT)

    old = get_waves(run_folder, polygon_dict, lats, lons, times,
                    hs_masked, dir_masked, [], [])
    new = get_waves(run_folder, polygon_dict, lats, lons, times,
                    hs_filled, dir_filled, [], [])

    assert len(old) == len(new)
    for a, b in zip(old, new):
        if a is None or (isinstance(a, list) and not a):
            assert (b is None) or (isinstance(b, list) and not b)
            continue
        a, b = np.ma.filled(a, np.nan), np.ma.filled(b, np.nan)
        assert a.shape == b.shape
        assert np.array_equal(a, b, equal_nan=True)


def test_get_waves_honours_max_time_the_same_way(run_folder, grid, polygon_dict):
    """max_time drives the nan_mask branch of _band_time_index, the one path the plain
    comparison above does not reach."""
    lats, lons, times = grid
    hs_masked, hs_filled = _field(0.0, MASKED_AT)
    dir_masked, dir_filled = _field(10.0, MASKED_AT)
    max_time = START + datetime.timedelta(hours=3)

    old = get_waves(run_folder, polygon_dict, lats, lons, times,
                    hs_masked, dir_masked, [], [], max_time=max_time)
    new = get_waves(run_folder, polygon_dict, lats, lons, times,
                    hs_filled, dir_filled, [], [], max_time=max_time)

    for a, b in zip(old, new):
        if a is None or (isinstance(a, list) and not a):
            continue
        a, b = np.ma.filled(a, np.nan), np.ma.filled(b, np.nan)
        assert np.array_equal(a, b, equal_nan=True)
