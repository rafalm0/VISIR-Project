"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for `_e_Visualizzazioni.horizons`: which of the two horizons caps the forcing,
and what the figures are told to say about it.

Both directions occur in the shipped jobs and both must be reported correctly:

  * adri / tyrr ask for `Ntau*Dtau = 20 h` of a 48 h forcing -- the SIMULATION binds;
  * the Alboran benchmark asks for 60 h of a 54 h forcing -- the FORCING binds, and
    `_c_Pesi` truncates its tauGrid there without a word (its product `.npz` holds 241
    timestamps against 217 weight columns, which is why the horizon is read from the raw
    source netCDF and never from that file).

Hermetic: every case builds its own inputs and stubs the two readers, so nothing here
touches `__product/` or `__data/`.
"""
import datetime

import munch
import pytest

import _e_Visualizzazioni.horizons as hz

T0 = datetime.datetime(2022, 1, 9, 3)


def _info(**kw):
    """A HorizonInfo for the tyrr case (simulation binding), overridable per test."""
    base = dict(t0=T0, forcing_last=datetime.datetime(2022, 1, 10, 23), forcing_h=44.0,
                forcing_field='wave', sim_h=20.0,
                effective_last=T0 + datetime.timedelta(hours=20), effective_h=20.0,
                binding='simulation', route_h=33.7, exceeded=True)
    base.update(kw)
    return hz.HorizonInfo(**base)


def _stub(monkeypatch, times, sim=None, route_h=33, warning=True, used=('wave',)):
    """Stub out everything `_build` reads from disk."""
    monkeypatch.setattr(hz, 'get_extremes', lambda folder: (None, T0, route_h, T0))
    monkeypatch.setattr(hz, "forcing_was_used", lambda folder, field: field in used)
    monkeypatch.setattr(hz, 'load_envField_times',
                        lambda field, startTime, n_days, netCDF_path=None: times)
    monkeypatch.setattr(hz, '_persistence_engaged', lambda folder: warning)
    hz.reset_cache()
    nl = munch.munchify({'timeGrid': {'Ntau': 40, 'Dtau': 30}}) if sim is None else sim
    campi = munch.munchify({'forcing_fileNames': {'wave': '', 'current': '', 'wind': ''}})
    return campi, nl


# --------------------------------------------------------------------------- #
# Which horizon binds
# --------------------------------------------------------------------------- #

def test_simulation_binds_when_ntau_is_shorter_than_the_forcing(monkeypatch):
    """The shipped adri/tyrr shape: 48 h of forcing, Ntau*Dtau = 20 h."""
    times = [T0 - datetime.timedelta(hours=3) + datetime.timedelta(hours=i) for i in range(48)]
    campi, nl = _stub(monkeypatch, times)
    info = hz.compute_horizons('/run', campi, nl)
    assert info.forcing_h == pytest.approx(44.0)
    assert info.sim_h == pytest.approx(20.0)
    assert info.binding == 'simulation'
    assert info.effective_h == pytest.approx(20.0)
    assert info.effective_last == T0 + datetime.timedelta(hours=20)


def test_forcing_binds_when_the_forecast_runs_out_first(monkeypatch):
    """The Alboran / Pacific-forecast shape: Ntau*Dtau = 60 h but only 54 h of fields."""
    times = [T0 + datetime.timedelta(hours=i) for i in range(55)]      # +0 .. +54
    campi, nl = _stub(monkeypatch, times,
                      sim=munch.munchify({'timeGrid': {'Ntau': 240, 'Dtau': 15}}))
    info = hz.compute_horizons('/run', campi, nl)
    assert info.sim_h == pytest.approx(60.0)
    assert info.forcing_h == pytest.approx(54.0)
    assert info.binding == 'forcing'
    assert info.effective_h == pytest.approx(54.0)


def test_the_earliest_ending_forcing_binds_across_several(monkeypatch):
    """A route frozen as soon as ANY forcing it uses runs out, not the last one."""
    ends = {'wave': 44, 'wind': 30, 'current': 40}
    monkeypatch.setattr(hz, 'get_extremes', lambda folder: (None, T0, 60, T0))
    monkeypatch.setattr(hz, 'forcing_was_used', lambda folder, field: True)
    monkeypatch.setattr(hz, 'load_envField_times',
                        lambda field, startTime, n_days, netCDF_path=None:
                        [T0, T0 + datetime.timedelta(hours=ends[field])])
    monkeypatch.setattr(hz, '_persistence_engaged', lambda folder: True)
    hz.reset_cache()
    campi = munch.munchify({'forcing_fileNames': {'wave': '', 'current': '', 'wind': ''}})
    info = hz.compute_horizons('/run', campi,
                               munch.munchify({'timeGrid': {'Ntau': 240, 'Dtau': 15}}))
    assert info.forcing_field == 'wind'
    assert info.forcing_h == pytest.approx(30.0)


def test_one_field_is_asked_for_when_named(monkeypatch):
    """The per-field figures (shell map, gif) get that field's own coverage."""
    asked = []
    monkeypatch.setattr(hz, 'get_extremes', lambda folder: (None, T0, 33, T0))
    monkeypatch.setattr(hz, 'forcing_was_used', lambda folder, field: True)

    def fake(field, startTime, n_days, netCDF_path=None):
        asked.append(field)
        return [T0, T0 + datetime.timedelta(hours=44)]

    monkeypatch.setattr(hz, 'load_envField_times', fake)
    monkeypatch.setattr(hz, '_persistence_engaged', lambda folder: True)
    hz.reset_cache()
    campi = munch.munchify({'forcing_fileNames': {'wave': '', 'current': '', 'wind': ''}})
    hz.compute_horizons('/run', campi, munch.munchify({'timeGrid': {'Ntau': 40, 'Dtau': 30}}),
                        field='wind')
    assert asked == ['wind']


def test_the_read_window_covers_the_simulation_horizon_not_just_the_voyage(monkeypatch):
    """Sized on the voyage alone, a short forecast would look like OUR read stopping early.

    A 12 h voyage asking for a 60 h Ntau must still open enough days to discover that the
    forcing ends at 54 h, or the box would report a horizon we imposed ourselves.
    """
    seen = {}
    monkeypatch.setattr(hz, 'get_extremes', lambda folder: (None, T0, 12, T0))
    monkeypatch.setattr(hz, 'forcing_was_used', lambda folder, field: field == 'wave')

    def fake(field, startTime, n_days, netCDF_path=None):
        seen['n_days'] = n_days
        return [T0, T0 + datetime.timedelta(hours=54)]

    monkeypatch.setattr(hz, 'load_envField_times', fake)
    monkeypatch.setattr(hz, '_persistence_engaged', lambda folder: False)
    hz.reset_cache()
    campi = munch.munchify({'forcing_fileNames': {'wave': '', 'current': '', 'wind': ''}})
    hz.compute_horizons('/run', campi, munch.munchify({'timeGrid': {'Ntau': 240, 'Dtau': 15}}))
    assert seen['n_days'] == 4          # ceil(60 / 24) + 1, not ceil(12 / 24) + 1 == 2


# --------------------------------------------------------------------------- #
# Whether persistence engaged
# --------------------------------------------------------------------------- #

def test_the_tracce_warning_file_is_what_decides_exceeded(monkeypatch):
    """`warning.txt` is written by the code that applied the clamp, so it is ground truth.

    A ceil-rounded voyage span cannot decide this on its own: get_extremes reports 20 for a
    19.2 h route, which would tie with a 20.0 h horizon.
    """
    times = [T0 + datetime.timedelta(hours=i) for i in range(45)]
    campi, nl = _stub(monkeypatch, times, route_h=20, warning=False)
    assert hz.compute_horizons('/run', campi, nl).exceeded is False
    campi, nl = _stub(monkeypatch, times, route_h=20, warning=True)
    assert hz.compute_horizons('/run', campi, nl).exceeded is True


def test_exceeded_falls_back_to_the_comparison_when_no_record_exists(monkeypatch):
    """`_persistence_engaged` returns None when it could not read the file at all."""
    times = [T0 + datetime.timedelta(hours=i) for i in range(45)]
    campi, nl = _stub(monkeypatch, times, route_h=90, warning=None)
    assert hz.compute_horizons('/run', campi, nl).exceeded is True
    campi, nl = _stub(monkeypatch, times, route_h=15, warning=None)
    assert hz.compute_horizons('/run', campi, nl).exceeded is False


def test_persistence_engaged_reads_the_warning_file(tmp_path):
    assert hz._persistence_engaged(str(tmp_path)) is False
    (tmp_path / 'warning.txt').write_text(
        'Assuming persisting conditions during time optimal simulation\n', encoding='utf-8')
    assert hz._persistence_engaged(str(tmp_path)) is True


# --------------------------------------------------------------------------- #
# Degradation: an annotation must never cost a figure
# --------------------------------------------------------------------------- #

def test_a_namelist_without_timegrid_still_yields_the_forcing_horizon(monkeypatch):
    times = [T0 + datetime.timedelta(hours=i) for i in range(45)]
    campi, _ = _stub(monkeypatch, times)
    info = hz.compute_horizons('/run', campi, munch.munchify({}))
    assert info.sim_h is None
    assert info.binding == 'forcing'
    assert info.forcing_h == pytest.approx(44.0)


def test_no_forcing_and_no_timegrid_gives_none(monkeypatch):
    campi, _ = _stub(monkeypatch, None)
    assert hz.compute_horizons('/run', campi, munch.munchify({})) is None


def test_a_raising_reader_does_not_propagate(monkeypatch):
    campi, nl = _stub(monkeypatch, None)
    monkeypatch.setattr(hz, 'get_extremes', lambda folder: 1 / 0)
    hz.reset_cache()
    assert hz.compute_horizons('/run', campi, nl) is None


def test_the_result_is_cached_per_folder_and_field(monkeypatch):
    """Four plot branches ask independently; the source time axis opens once."""
    calls = []
    times = [T0 + datetime.timedelta(hours=i) for i in range(45)]
    campi, nl = _stub(monkeypatch, times)
    real = hz.load_envField_times
    monkeypatch.setattr(hz, 'load_envField_times',
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    hz.compute_horizons('/run', campi, nl, field='wave')
    hz.compute_horizons('/run', campi, nl, field='wave')
    assert len(calls) == 1
    hz.compute_horizons('/run', campi, nl, field='wind')
    assert len(calls) == 2


# --------------------------------------------------------------------------- #
# The text
# --------------------------------------------------------------------------- #

def test_box_lines_have_the_specified_format():
    lines = hz.horizon_box_lines(_info())
    assert len(lines) == 3
    assert lines[0].startswith('forcing horizon:')
    assert '44.0 hours' in lines[0]
    assert lines[1].startswith('simulation horizon:')
    assert '20.0 hours' in lines[1]
    assert lines[2] == 'latest available timestamp 2022-01-09 23:00 (20.0 h)'


def test_box_lines_carry_no_plus_sign_and_no_binding_marker():
    """An elapsed time cannot be negative, so the sign carried no information; and the
    third line is by construction the smaller horizon, so naming it is redundant."""
    for info in (_info(),
                 _info(forcing_h=54.0, sim_h=60.0, binding='forcing', effective_h=54.0,
                       effective_last=T0 + datetime.timedelta(hours=54))):
        for line in hz.horizon_box_lines(info):
            assert '+' not in line
            assert 'binding' not in line


def test_box_lines_name_the_binding_forcing():
    assert '(wave)' in hz.horizon_box_lines(_info())[0]


def test_box_lines_say_unknown_rather_than_crash_on_a_missing_horizon():
    lines = hz.horizon_box_lines(_info(sim_h=None, binding='forcing', effective_h=44.0,
                                       effective_last=T0 + datetime.timedelta(hours=44)))
    assert 'unknown' in lines[1]


def test_box_lines_of_none_is_empty():
    assert hz.horizon_box_lines(None) == []


# --------------------------------------------------------------------------- #
# The gif frame notes -- two conditions, worded apart
# --------------------------------------------------------------------------- #

def test_a_frame_inside_both_horizons_says_nothing():
    assert hz.frame_note_lines(_info(), T0 + datetime.timedelta(hours=10)) == []


def test_a_frame_past_the_route_horizon_reports_the_route_only():
    """tyrr's shape: the gif loads more days than the route saw, so the field is real."""
    lines = hz.frame_note_lines(_info(), T0 + datetime.timedelta(hours=30),
                                cov_max=datetime.datetime(2022, 1, 11, 23))
    assert any('route:' in ln for ln in lines)
    assert not any('field shown' in ln for ln in lines)
    assert any('simulation horizon 20.0 h' in ln for ln in lines)


def test_a_frame_past_the_source_reports_both_conditions():
    """adri's shape: 90.9 h route, so late frames outrun the source as well."""
    lines = hz.frame_note_lines(_info(), T0 + datetime.timedelta(hours=75),
                                cov_max=datetime.datetime(2022, 1, 11, 23))
    assert any('route:' in ln for ln in lines)
    assert any('field shown: held constant' in ln for ln in lines)


def test_a_frame_before_coverage_reports_the_source_start():
    lines = hz.frame_note_lines(None, T0,
                                cov_min=T0 + datetime.timedelta(hours=5),
                                cov_max=T0 + datetime.timedelta(hours=40))
    assert any('source starts' in ln for ln in lines)


def test_frame_notes_without_horizons_still_report_the_field():
    lines = hz.frame_note_lines(None, T0 + datetime.timedelta(hours=75),
                                cov_max=datetime.datetime(2022, 1, 11, 23))
    assert lines == ['field shown: held constant, source ends 2022-01-11 23:00']


def test_a_stale_warning_file_is_vetoed_by_the_comparison(monkeypatch):
    """`warning.txt` is append-only and never cleared between Tracce runs.

    Re-route the same folder with an Ntau the voyage now fits inside and the old line is
    still there -- but the route no longer reaches the horizon, so there is nothing to
    report and the figures must go back to looking untouched.
    """
    times = [T0 + datetime.timedelta(hours=i) for i in range(200)]
    campi, _ = _stub(monkeypatch, times, route_h=91, warning=True,
                     sim=munch.munchify({'timeGrid': {'Ntau': 600, 'Dtau': 15}}))
    info = hz.compute_horizons('/run', campi,
                               munch.munchify({'timeGrid': {'Ntau': 600, 'Dtau': 15}}))
    assert info.effective_h == pytest.approx(150.0)      # Ntau raised well past the voyage
    assert info.exceeded is False
