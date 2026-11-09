"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Regression tests for the reported gif bug: _e_Visualizzazioni.envFieldCore._build_source_ds
could only read the OPERATIONAL forcing archive.

`python _e_Visualizzazioni/MAIN_Visualizzazioni.py --job alboran` produced shell maps but
no gif frames at all, one `[ERROR] No current file found for startTime = 20230608` per
run folder. The alboran forcing is a pair of files the user named in the Campi namelist
(`20230607/RTOFS20230607163103216_visir.nc`) -- a name that does not start with the run
date, in a folder that is not the run date -- so the operational scan could never match
them, and `_build_source_ds` had no other way to look. The shell path had had the
user-file branch all along; only the gif was missing it.

The fixtures below reproduce exactly that shape: a forcing file whose name carries no
date and whose folder is the day BEFORE startTime. Before the fix every case here raised.
"""
import datetime
import json

import numpy as np
import pytest
import xarray as xr
from netCDF4 import Dataset

import _b_Campi.readEnvFields as ref
import _e_Visualizzazioni.envFieldGif as gif_mod
from _e_Visualizzazioni.envFieldCore import _build_source_ds

# startTime on the 8th, forcing folder named for the 7th -- the alboran mismatch
START = datetime.datetime(2023, 6, 8, 18)
TIME_UNITS = 'hours since 2023-06-08 00:00:00'
ARCHIVE_DIR = '20230607'
# no date prefix, no -CURR-/-WIND-/-WAVE- token: unmatchable by the operational scan
USER_NAME = 'RTOFS20230607163103216_visir.nc'

NT, NLAT, NLON = 4, 6, 7
BBOX = (-6.0, 1.0, 34.0, 38.0)

FIELD_VARS = {
    'current': {'uo': 0.5, 'vo': -0.25},
    'wind': {'U10M': 3.0, 'V10M': -4.0},
    'wave': {'VHM0': 1.5, 'VMDR': 90.0},
}


def _write(path, varmap):
    ds = Dataset(str(path), 'w', format='NETCDF4')
    ds.createDimension('time', NT)
    ds.createDimension('latitude', NLAT)
    ds.createDimension('longitude', NLON)
    t = ds.createVariable('time', 'f8', ('time',))
    t.units = TIME_UNITS
    t[:] = np.arange(NT) * 6.0
    la = ds.createVariable('latitude', 'f4', ('latitude',))
    la[:] = np.linspace(34.0, 38.0, NLAT)
    lo = ds.createVariable('longitude', 'f4', ('longitude',))
    lo[:] = np.linspace(-6.0, 1.0, NLON)
    for name, value in varmap.items():
        v = ds.createVariable(name, 'f4', ('time', 'latitude', 'longitude'))
        v[:] = np.full((NT, NLAT, NLON), value, dtype='f4')
    ds.close()


@pytest.fixture
def env_root(tmp_path, monkeypatch):
    monkeypatch.setattr(ref, 'get_path',
                        lambda field, graph_name=None: f'{tmp_path}/{field}/')
    for field in ('current', 'wave', 'wind'):
        (tmp_path / field / ARCHIVE_DIR).mkdir(parents=True)
    return tmp_path


def _user_src(env_root, field):
    _write(env_root / field / ARCHIVE_DIR / USER_NAME, FIELD_VARS[field])
    return f'{ARCHIVE_DIR}/{USER_NAME}'


@pytest.mark.parametrize('field', ['current', 'wind', 'wave'])
def test_user_file_now_builds_the_gif_source_dataset(env_root, field):
    src_file = _user_src(env_root, field)

    ds = _build_source_ds(field, START, 2, src_file=src_file)

    assert isinstance(ds, xr.Dataset)
    assert set(ds.dims) == {'time', 'lat', 'lon'}
    assert len(ds.lat) == NLAT and len(ds.lon) == NLON
    assert len(ds.time) == NT - 1            # select_times drops the last timestamp
    for var in ds.data_vars:
        assert ds[var].dims == ('time', 'lat', 'lon')


@pytest.mark.parametrize('field', ['current', 'wind', 'wave'])
def test_without_the_file_the_operational_scan_still_fails(env_root, field):
    """The original symptom, pinned: this is what every gif hit before the fix, and it
    must stay a loud failure for a job that really has no forcing on disk."""
    _user_src(env_root, field)

    with pytest.raises(Exception, match='file found for startTime'):
        _build_source_ds(field, START, 2)


def test_current_components_stay_in_source_units(env_root):
    """_build_source_ds' contract is SOURCE units (m/s); the knots conversion belongs to
    the renderers, because the shell path feeds them arrays already in knots."""
    src_file = _user_src(env_root, 'current')

    ds = _build_source_ds('current', START, 2, src_file=src_file)

    assert np.allclose(ds['uo'].values, 0.5)
    assert np.allclose(ds['vo'].values, -0.25)


def test_wave_direction_is_decomposed_and_flipped(env_root):
    """Wave direction is in the FROM convention, so make_wave_nc and _build_source_ds
    both flip it; a 90 deg (from-east) sea must point WEST, i.e. Hs_u < 0."""
    src_file = _user_src(env_root, 'wave')

    ds = _build_source_ds('wave', START, 2, src_file=src_file)

    assert np.allclose(ds['wave_height'].values, 1.5)
    assert np.all(ds['Hs_u'].values < 0)
    assert np.allclose(ds['Hs_v'].values, 0.0, atol=1e-6)


def test_custom_variable_names_reach_the_gif_source(env_root):
    _write(env_root / 'wind' / ARCHIVE_DIR / USER_NAME,
           {'eastward_wind': 3.0, 'northward_wind': -4.0})

    ds = _build_source_ds('wind', START, 2, src_file=f'{ARCHIVE_DIR}/{USER_NAME}',
                          var_names={'wind_U10M': 'eastward_wind',
                                     'wind_V10M': 'northward_wind'})

    assert np.allclose(ds['U10M'].values, 3.0)
    assert np.allclose(ds['V10M'].values, -4.0)


# --------------------------------------------------------------------------- #
# make_env_field_gif must actually forward what MAIN_Visualizzazioni hands it
# --------------------------------------------------------------------------- #

# Every key read_voyageplan reads; only lat/lon/ISO_date carry meaning here.
_VP_KEYS = ('waypoint_ID', 'SOG', 'HDG', 'COG', 'Load', 'cumDist', 'cumTime', 'cumCO2',
            'CO2rate', 'delta', 'Hs', 'Th_wave', 'psi_a', 'gamma_a', 'delta_a',
            'wind_dir', 'psi_i', 'gamma_i', 'delta_i', 'wind_magn', 'w_parallel',
            'w_cross', 'crtMagn', 'psi_w', 'gamma_w', 'delta_w')


def _voyageplan(folder, name='time_voyageplan.json'):
    """A minimal but complete voyageplan -- read_voyageplan insists on every key."""
    waypoints = [dict({k: 0.0 for k in _VP_KEYS},
                      lat=lat, lon=lon, ISO_date=iso)
                 for lat, lon, iso in [(36.0, -5.0, '2023-06-08T18:00:00Z'),
                                       (36.1, -1.0, '2023-06-09T06:00:00Z')]]
    (folder / name).write_text(json.dumps(waypoints))



def test_make_env_field_gif_forwards_src_file_and_var_names(tmp_path, monkeypatch):
    """The other half of the bug: even a dual-source _build_source_ds is useless if the
    file never reaches it. get_extremes only needs lat/lon/ISO_date, and the `ds is None`
    early return fires before any plotting, so this stays a unit test."""
    folder = tmp_path / 'run'
    folder.mkdir()
    _voyageplan(folder)

    seen = {}

    def _recorder(field, startDate, n_days, src_file='', var_names=None):
        seen.update(field=field, src_file=src_file, var_names=var_names)
        return None                       # -> make_env_field_gif returns before plotting

    monkeypatch.setattr(gif_mod, '_build_source_ds', _recorder)

    gif_mod.make_env_field_gif(str(folder), 'current', BBOX, None,
                               src_file='20230607/RTOFS_x.nc',
                               var_names={'curr_U': 'uo'})

    assert seen['field'] == 'current'
    assert seen['src_file'] == '20230607/RTOFS_x.nc'
    assert seen['var_names'] == {'curr_U': 'uo'}


def test_make_env_field_gif_defaults_to_the_operational_feed(tmp_path, monkeypatch):
    folder = tmp_path / 'run'
    folder.mkdir()
    _voyageplan(folder)

    seen = {}
    monkeypatch.setattr(gif_mod, '_build_source_ds',
                        lambda f, s, n, src_file='', var_names=None:
                        seen.update(src_file=src_file) or None)

    gif_mod.make_env_field_gif(str(folder), 'wind', BBOX, None)

    assert seen['src_file'] == ''


# --------------------------------------------------------------------------- #
# the per-frame persistence notes reach the workers
# --------------------------------------------------------------------------- #
# Frames render in worker processes, so a note cannot be read from module state -- it has
# to ride the parameter tuple, one entry per frame. The two notes say DIFFERENT things and
# a frame can carry either or both: the ROUTE was computed on a frozen field past
# min(forcing, Ntau*Dtau), while the FIELD DRAWN is frozen only past this source's own
# coverage. The gif loads more days than the route ever saw (ceil(span/24)+1), so the first
# routinely fires on frames whose field is perfectly real -- which is the tyrr case.

_T0 = datetime.datetime(2023, 6, 8, 18)


def _source_ds(hours):
    """A source dataset covering `hours` from the departure, shaped like the current one."""
    times = np.array([_T0 + datetime.timedelta(hours=i) for i in range(hours + 1)],
                     dtype='datetime64[ns]')
    shape = (len(times), 2, 2)
    return xr.Dataset({'uo': (('time', 'lat', 'lon'), np.zeros(shape)),
                       'vo': (('time', 'lat', 'lon'), np.zeros(shape))},
                      coords={'time': times, 'lat': [36.0, 36.2], 'lon': [-5.0, -1.0]})


def _capture_frames(monkeypatch, coverage_h):
    """Run make_env_field_gif far enough to build frame_notes, then stop."""
    seen = {}

    def _spy(times, ds, plot_fn, routes, route_styles, coast_geoms, bbox, figsize,
             transform, title, outDir, field_name, nproc, plot_kw=None,
             forbidden_geoms=None, frame_notes=None):
        seen.update(times=times, frame_notes=frame_notes)
        return len(times)

    monkeypatch.setattr(gif_mod, '_build_source_ds',
                        lambda f, s, n, src_file='', var_names=None: _source_ds(coverage_h))
    monkeypatch.setattr(gif_mod, '_crop', lambda ds, bbox, margin=0.5: ds)
    monkeypatch.setattr(gif_mod, '_prepare_coast', lambda shoreline, bbox: None)
    monkeypatch.setattr(gif_mod, 'make_gif_frames_parallel', _spy)
    return seen


def _horizons(effective_h, binding='simulation'):
    from _e_Visualizzazioni.horizons import HorizonInfo
    return HorizonInfo(t0=_T0, forcing_last=_T0 + datetime.timedelta(hours=48),
                       forcing_h=48.0, forcing_field='current', sim_h=effective_h,
                       effective_last=_T0 + datetime.timedelta(hours=effective_h),
                       effective_h=float(effective_h), binding=binding,
                       route_h=12.0, exceeded=True)


def test_a_frame_past_the_routing_horizon_is_annotated(tmp_path, monkeypatch):
    """tyrr's shape: the source still covers the frame, so only the route note appears."""
    folder = tmp_path / 'run'
    folder.mkdir()
    _voyageplan(folder)
    seen = _capture_frames(monkeypatch, coverage_h=48)

    gif_mod.make_env_field_gif(str(folder), 'current', BBOX, None,
                               horizons=_horizons(6))

    notes = seen['frame_notes']
    assert notes is not None and len(notes) == len(seen['times'])
    assert notes[0] == []                                   # departure, inside both
    assert any('route:' in ln for ln in notes[-1])
    assert not any('field shown' in ln for ln in notes[-1])


def test_a_frame_past_the_source_coverage_is_annotated_differently(tmp_path, monkeypatch):
    """No horizons at all: the field note still fires off the source's own coverage."""
    folder = tmp_path / 'run'
    folder.mkdir()
    _voyageplan(folder)
    seen = _capture_frames(monkeypatch, coverage_h=6)

    gif_mod.make_env_field_gif(str(folder), 'current', BBOX, None)

    notes = seen['frame_notes']
    assert any('field shown: held constant' in ln for ln in notes[-1])
    assert not any('route:' in ln for ln in notes[-1])


def test_a_frame_past_both_carries_both_notes(tmp_path, monkeypatch):
    """adri's shape: a 90 h route outruns Ntau*Dtau AND, later, the source itself."""
    folder = tmp_path / 'run'
    folder.mkdir()
    _voyageplan(folder)
    seen = _capture_frames(monkeypatch, coverage_h=6)

    gif_mod.make_env_field_gif(str(folder), 'current', BBOX, None,
                               horizons=_horizons(3))

    notes = seen['frame_notes']
    assert any('route:' in ln for ln in notes[-1])
    assert any('field shown: held constant' in ln for ln in notes[-1])


def test_a_fully_covered_run_passes_no_notes_at_all(tmp_path, monkeypatch):
    """Nothing to report -> frame_notes is None, and every frame is drawn as before."""
    folder = tmp_path / 'run'
    folder.mkdir()
    _voyageplan(folder)
    seen = _capture_frames(monkeypatch, coverage_h=48)

    gif_mod.make_env_field_gif(str(folder), 'current', BBOX, None,
                               horizons=_horizons(48))

    assert seen['frame_notes'] is None


def test_frame_notes_of_the_wrong_length_is_refused():
    """A miscounted list would silently misattribute notes to frames."""
    with pytest.raises(ValueError, match='frame_notes has 1 entries for 2 frames'):
        gif_mod.make_gif_frames_parallel(['a', 'b'], None, None, {}, {}, None, BBOX,
                                         (1, 1), None, '', '/tmp', 'current', 1,
                                         frame_notes=[[]])


def test_render_gif_frame_accepts_a_note_without_one_being_given():
    """The parameter is optional: every existing caller keeps working unchanged."""
    import inspect
    sig = inspect.signature(gif_mod.render_gif_frame)
    assert sig.parameters['frame_note'].default is None
