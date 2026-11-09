"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for _b_Campi.readEnvFields.load_envField and its normalisation helpers.

VISIR-2 resolves a forcing netCDF two ways: a file the user names in the Campi namelist
(`forcing_fileNames.<field>`, read literally by `readNetCDF`) or the operational daily
feed under `__data/envFields/<field>/<YYYYMMDD>/`, whose reader matches filenames that
START with the date and carry a magic token. Only the shell maps knew about the first;
the gif-like plots always took the second, so a job configured with its own netCDF --
alboran, whose files are `20230607/RTOFS20230607163103216_visir.nc` under a `startTime`
of the 8th -- got shell maps and `No current file found for startTime = 20230608` for
every gif. `load_envField` is the one seam that now answers both, for both callers.

These tests pin, in order of what would hurt most if it broke:
  * the operational path is unchanged -- raw fill values still come through un-NaN'd;
  * a user file is read whole and normalised (names, depth axis, mask);
  * `forcing_varNames` is honoured, with the historical spellings as the fallback;
  * the source is chosen by `netCDF_path` alone, never by what happens to be on disk.

No network, no __product/: every netCDF here is written into tmp_path.
"""
import datetime

import numpy as np
import pytest
from netCDF4 import Dataset

import _b_Campi.readEnvFields as ref
from _b_Campi.readEnvFields import load_envField_times
from _b_Campi.readEnvFields import (_as_3d, _envField_var, _nan_filled, concat_envFiles,
                                    load_envField)

START = datetime.datetime(2022, 8, 24)
TIME_UNITS = 'hours since 2022-08-24 00:00:00'
FILL = -32767.0

# The real operational naming, as in test_readEnvFields_daily_paths.py
CURRENT_NAMES = '{day}00_h--CURR-b{day}_fc00-sv07.00.nc'

# 4 timestamps in, 3 out: readNetCDF is called with start=None/n_days=None, and
# select_times then sets idx_end = len - 2 before its += 1. Pinned by test_user_current_3d.
NT = 4
NLAT, NLON = 3, 5


def _write_env_nc(path, varmap, ndepth=None, lat_name='latitude', lon_name='longitude',
                  fill_at=None, nt=NT):
    """One synthetic forcing file. `varmap` is {variable name: additive offset}."""
    ds = Dataset(str(path), 'w', format='NETCDF4')
    ds.createDimension('time', nt)
    ds.createDimension(lat_name, NLAT)
    ds.createDimension(lon_name, NLON)
    t = ds.createVariable('time', 'f8', ('time',))
    t.units = TIME_UNITS
    t[:] = np.arange(nt) * 3.0
    la = ds.createVariable(lat_name, 'f4', (lat_name,))
    la[:] = np.linspace(35.0, 37.0, NLAT)
    lo = ds.createVariable(lon_name, 'f4', (lon_name,))
    lo[:] = np.linspace(-5.0, 0.0, NLON)

    if ndepth:
        ds.createDimension('depth', ndepth)
        dims = ('time', 'depth', lat_name, lon_name)
        shape = (nt, ndepth, NLAT, NLON)
    else:
        dims = ('time', lat_name, lon_name)
        shape = (nt, NLAT, NLON)

    for name, offset in varmap.items():
        v = ds.createVariable(name, 'f4', dims, fill_value=FILL)
        data = offset + np.arange(int(np.prod(shape)), dtype='f4').reshape(shape)
        if fill_at is not None:
            data[fill_at] = FILL
        v[:] = data
    ds.close()


@pytest.fixture
def env_root(tmp_path, monkeypatch):
    """Redirect get_path so every read lands under tmp_path/<field>/."""
    monkeypatch.setattr(ref, 'get_path',
                        lambda field, graph_name=None: f'{tmp_path}/{field}/')
    for field in ('current', 'wave', 'wind'):
        (tmp_path / field).mkdir()
    return tmp_path


def _user_file(env_root, field, varmap, sub='userdir', name='MY_FORCING_file.nc', **kw):
    """A user-supplied file whose name is deliberately NOT date-prefixed and whose
    folder is not the run's date -- exactly the alboran shape the operational scan
    cannot match."""
    folder = env_root / field / sub
    folder.mkdir(exist_ok=True)
    _write_env_nc(folder / name, varmap, **kw)
    return f'{sub}/{name}'


# --------------------------------------------------------------------------- #
# the operational path must not move -- this is the no-numerics-change pin
# --------------------------------------------------------------------------- #

def _operational_archive(env_root, field='current', days=(0, 1), fill_at=None):
    folder = env_root / field / '20220824'
    folder.mkdir(exist_ok=True)
    for offset in days:
        day = (START + datetime.timedelta(days=offset)).strftime('%Y%m%d')
        _write_env_nc(folder / CURRENT_NAMES.format(day=day),
                      {'uo': 100.0 * offset, 'vo': 200.0 * offset},
                      lat_name='lat', lon_name='lon', fill_at=fill_at)
    return folder


def test_operational_path_is_byte_identical_to_concat_envFiles(env_root):
    _operational_archive(env_root)

    via_loader = load_envField('current', START, 2)
    direct = concat_envFiles('current', START, 2)

    assert len(via_loader) == len(direct) == 5
    (lats_a, lons_a, times_a, uo_a, vo_a) = via_loader
    (lats_b, lons_b, times_b, uo_b, vo_b) = direct
    assert list(times_a) == list(times_b)   # datetimes, not a numeric array
    for a, b in ((lats_a, lats_b), (lons_a, lons_b), (uo_a, uo_b), (vo_a, vo_b)):
        assert np.array_equal(np.asarray(a, dtype=float),
                              np.asarray(b, dtype=float), equal_nan=True)


def test_operational_path_keeps_raw_fill_values(env_root):
    """concat_envFiles has always handed the raw sentinel downstream; _sample_at is what
    turns it into NaN later. Moving the mask handling into the loader must NOT change
    that, or every operational curr.nc/wave.nc/wind.nc would shift."""
    _operational_archive(env_root, fill_at=(0, 0, 0))

    _lats, _lons, _times, uo, _vo = load_envField('current', START, 2)

    assert uo[0, 0, 0] == pytest.approx(FILL)
    assert not np.isnan(uo).any()


def test_operational_path_concatenates_every_day(env_root):
    _operational_archive(env_root, days=(0, 1, 2))

    _lats, _lons, times, uo, _vo = load_envField('current', START, 3)

    assert uo.shape == (3 * NT, NLAT, NLON)
    assert len(times) == 3 * NT


# --------------------------------------------------------------------------- #
# the user-file path: the bug this change fixes
# --------------------------------------------------------------------------- #

def test_user_current_3d(env_root):
    path = _user_file(env_root, 'current', {'uo': 0.0, 'vo': 1000.0},
                      fill_at=(1, 2, 3))

    lats, lons, times, uo, vo = load_envField('current', START, 4, netCDF_path=path)

    # plain 1-D ndarrays, not live netCDF4 Variables coerced by __array__
    assert type(lats) is np.ndarray and lats.ndim == 1 and len(lats) == NLAT
    assert type(lons) is np.ndarray and lons.ndim == 1 and len(lons) == NLON
    # 4 timestamps in the file, 3 out (select_times drops the last)
    assert uo.ndim == vo.ndim == 3
    assert uo.shape == vo.shape == (NT - 1, NLAT, NLON)
    assert len(times) == NT - 1
    assert times[0] == datetime.datetime(2022, 8, 24, 0)
    # the masked cell became NaN, and only that cell
    assert np.isnan(uo[1, 2, 3])
    assert np.count_nonzero(np.isnan(uo)) == 1


def test_user_current_4d_takes_depth_level_zero(env_root):
    path = _user_file(env_root, 'current', {'uo': 0.0, 'vo': 1000.0}, ndepth=2)

    _lats, _lons, _times, uo, vo = load_envField('current', START, 4, netCDF_path=path)

    assert uo.shape == vo.shape == (NT - 1, NLAT, NLON)
    expected = 0.0 + np.arange(NT * 2 * NLAT * NLON,
                               dtype='f4').reshape(NT, 2, NLAT, NLON)[:NT - 1, 0]
    assert np.allclose(uo, expected)


@pytest.mark.parametrize('lat_name, lon_name', [('latitude', 'longitude'),
                                                ('lat', 'lon')])
def test_user_wind_both_coordinate_spellings(env_root, lat_name, lon_name):
    path = _user_file(env_root, 'wind', {'U10M': 0.0, 'V10M': 500.0},
                      lat_name=lat_name, lon_name=lon_name)

    lats, lons, _times, U10M, V10M = load_envField('wind', START, 4, netCDF_path=path)

    assert len(lats) == NLAT and len(lons) == NLON
    assert U10M.shape == V10M.shape == (NT - 1, NLAT, NLON)


def test_user_wind_4d(env_root):
    path = _user_file(env_root, 'wind', {'U10M': 0.0, 'V10M': 500.0}, ndepth=3)

    _lats, _lons, _times, U10M, V10M = load_envField('wind', START, 4, netCDF_path=path)

    assert U10M.shape == V10M.shape == (NT - 1, NLAT, NLON)


@pytest.mark.parametrize('hs, direction', [('VHM0_WW', 'VMDR_WW'), ('VHM0', 'VMDR')])
def test_user_wave_both_variable_spellings(env_root, hs, direction):
    path = _user_file(env_root, 'wave', {hs: 0.0, direction: 90.0})

    lats, lons, times, Hs, Th_w, su, sv = load_envField('wave', START, 4,
                                                        netCDF_path=path)

    assert Hs.shape == Th_w.shape == (NT - 1, NLAT, NLON)
    assert len(lats) == NLAT and len(lons) == NLON and len(times) == NT - 1
    assert su == [] and sv == []          # matches concat_envFiles when stokes is off


def test_user_wave_4d(env_root):
    """netCDF_generator's wave branch never had the depth fallback current and wind had,
    so a 4-D wave file used to break get_waves further downstream."""
    path = _user_file(env_root, 'wave', {'VHM0': 0.0, 'VMDR': 90.0}, ndepth=2)

    _l, _o, _t, Hs, Th_w, _su, _sv = load_envField('wave', START, 4, netCDF_path=path)

    assert Hs.shape == Th_w.shape == (NT - 1, NLAT, NLON)


def test_user_wave_stokes(env_root):
    path = _user_file(env_root, 'wave',
                      {'VHM0': 0.0, 'VMDR': 90.0, 'VSDX': 1.0, 'VSDY': 2.0})

    *_head, su, sv = load_envField('wave', START, 4, netCDF_path=path, use_stokes=True)

    assert su.shape == sv.shape == (NT - 1, NLAT, NLON)


def test_user_wave_stokes_missing_raises_naming_the_variable(env_root):
    path = _user_file(env_root, 'wave', {'VHM0': 0.0, 'VMDR': 90.0})

    with pytest.raises(Exception, match='VSDX'):
        load_envField('wave', START, 4, netCDF_path=path, use_stokes=True)


# --------------------------------------------------------------------------- #
# forcing_varNames
# --------------------------------------------------------------------------- #

def test_user_file_with_custom_variable_names(env_root):
    """_b_Campi has always honoured namelist.forcing_varNames; the whole Visualizzazioni
    path hardcoded uo/vo/U10M/V10M, so a file like this routed fine but plotted nothing."""
    path = _user_file(env_root, 'wind', {'eastward_wind': 0.0, 'northward_wind': 7.0})
    var_names = {'wind_U10M': 'eastward_wind', 'wind_V10M': 'northward_wind'}

    _l, _o, _t, U10M, V10M = load_envField('wind', START, 4, netCDF_path=path,
                                           var_names=var_names)

    assert U10M.shape == V10M.shape == (NT - 1, NLAT, NLON)
    assert not np.allclose(U10M, V10M)


def test_unknown_variable_raises_listing_what_the_file_has(env_root):
    path = _user_file(env_root, 'wind', {'eastward_wind': 0.0, 'northward_wind': 7.0})

    with pytest.raises(Exception) as exc:
        load_envField('wind', START, 4, netCDF_path=path)

    assert 'forcing_varNames.wind_U10M' in str(exc.value)
    assert 'eastward_wind' in str(exc.value)     # the file's actual variables


def test_namelist_default_still_finds_the_WW_spelling(env_root):
    """The template default is wave_height: VHM0, but the MEDWAM archive ships VHM0_WW.
    The fallback list must still win when the namelist name is not in the file -- this is
    what keeps the operational feed unchanged."""
    path = _user_file(env_root, 'wave', {'VHM0_WW': 0.0, 'VMDR_WW': 90.0})
    var_names = {'wave_height': 'VHM0', 'wave_direction': 'VMDR'}

    _l, _o, _t, Hs, Th_w, _su, _sv = load_envField('wave', START, 4, netCDF_path=path,
                                                   var_names=var_names)

    assert Hs.shape == Th_w.shape == (NT - 1, NLAT, NLON)


def test_envField_var_prefers_the_namelist_over_the_fallback():
    assert _envField_var(['VHM0', 'VHM0_WW'], 'wave_height', {'wave_height': 'VHM0_WW'}) == 'VHM0_WW'
    # no namelist -> the historical priority order
    assert _envField_var(['VHM0', 'VHM0_WW'], 'wave_height') == 'VHM0'
    assert _envField_var(['VHM0'], 'wave_height') == 'VHM0'


# --------------------------------------------------------------------------- #
# source selection
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('empty', ['', None])
def test_empty_path_takes_the_operational_branch(env_root, monkeypatch, empty):
    seen = []
    monkeypatch.setattr(ref, 'concat_envFiles',
                        lambda *a, **k: seen.append((a, k)) or (1, 2, 3, 4, 5))

    assert load_envField('current', START, 2, netCDF_path=empty) == (1, 2, 3, 4, 5)
    assert len(seen) == 1


def test_a_named_file_wins_over_a_valid_archive(env_root, monkeypatch):
    """Both sources resolvable: the namelist's file must be the one that is read."""
    _operational_archive(env_root)
    path = _user_file(env_root, 'current', {'uo': 7.0, 'vo': 9.0})
    monkeypatch.setattr(ref, 'concat_envFiles',
                        lambda *a, **k: pytest.fail('operational reader must not run'))

    _l, _o, _t, uo, _vo = load_envField('current', START, 2, netCDF_path=path)

    assert uo.shape == (NT - 1, NLAT, NLON)
    assert uo[0, 0, 0] == pytest.approx(7.0)


def test_wave_no_source_returns_the_right_arity(env_root, monkeypatch):
    """concat_envFiles' wave miss returns 5 Nones while its success returns 7, and both
    callers unpack 7 -- a ValueError where the clean 'No wave file available.' was meant."""
    monkeypatch.setattr(ref, 'concat_envFiles', lambda *a, **k: (None,) * 5)

    out = load_envField('wave', START, 2)

    assert len(out) == 7 and all(x is None for x in out)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def test_as_3d_rejects_an_unexpected_rank():
    with pytest.raises(Exception, match='number of dimensions'):
        _as_3d(np.zeros((4, 3)), 'uo')


def test_nan_filled_keeps_the_mask_and_leaves_plain_arrays_alone():
    masked = np.ma.masked_array([[1.0, 2.0]], mask=[[True, False]])
    out = _nan_filled(masked)
    assert not np.ma.isMaskedArray(out)
    assert np.isnan(out[0, 0]) and out[0, 1] == 2.0

    plain = np.array([[FILL, 2.0]])
    assert np.array_equal(_nan_filled(plain), plain)     # no-op, fill value survives


# --------------------------------------------------------------------------- #
# load_envField_times: the same window, without reading the fields
# --------------------------------------------------------------------------- #
# The horizon annotations (_e_Visualizzazioni/horizons.py) need to know where a forcing
# ENDS on figures that read no forcing at all -- the isolines map, the line charts. Loading
# the whole 3-D source just to learn that would make those plots pay for the entire grid,
# so the reader has a time-axis-only twin. It is only useful if it reports EXACTLY the
# window load_envField reports: a box saying the fields end at +44 h while the frames are
# drawn from data ending elsewhere is worse than no box.


def test_times_only_matches_the_operational_loader(env_root):
    _operational_archive(env_root, days=(0, 1, 2))

    times = load_envField_times('current', START, 3)

    assert list(times) == list(load_envField('current', START, 3)[2])


def test_times_only_matches_the_user_file_loader(env_root):
    """Including the dropped last timestamp: select_times' idx_end = len - 2 is inherited
    on purpose, because the shell .nc and the gif frames inherit it too."""
    path = _user_file(env_root, 'wave', {'VHM0_WW': 1.0, 'VMDR_WW': 90.0})

    times = load_envField_times('wave', START, 4, netCDF_path=path)

    assert list(times) == list(load_envField('wave', START, 4, netCDF_path=path)[2])
    assert len(times) == NT - 1          # the last timestamp is the one select_times drops


@pytest.mark.parametrize('field', ['current', 'wave', 'wind'])
def test_times_only_agrees_with_the_loader_for_every_field(env_root, field):
    varmap = {'current': {'uo': 0.0, 'vo': 1.0},
              'wave': {'VHM0_WW': 1.0, 'VMDR_WW': 90.0},
              'wind': {'U10M': 1.0, 'V10M': 2.0}}[field]
    path = _user_file(env_root, field, varmap)

    assert list(load_envField_times(field, START, 4, netCDF_path=path)) == \
        list(load_envField(field, START, 4, netCDF_path=path)[2])


def test_times_only_returns_none_when_there_is_no_source(env_root, monkeypatch):
    monkeypatch.setattr(ref, 'selectDir', lambda startTime, env_field_dir: None)

    assert load_envField_times('current', START, 2) is None


def test_times_only_does_not_read_any_field_variable(env_root, monkeypatch):
    """The whole point: no 3-D array is materialised."""
    _operational_archive(env_root)
    monkeypatch.setattr(ref, '_as_3d',
                        lambda var, name: pytest.fail(f'_as_3d was called for {name}'))

    assert len(load_envField_times('current', START, 2)) == 2 * NT
