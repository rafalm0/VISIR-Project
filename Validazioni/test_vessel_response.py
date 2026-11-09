"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for _c_Pesi/velocity_eval.py::vessel_response.

This is the dispatcher that turns environmental fields into a vessel response.
It branches on vessel type (motorboat / sailboat / WASP) and on the
delta method ('tr' / 'it'), and every branch feeds a different `data_dict`
shape to the vessel model.

Two of the eight defects fixed on this branch lived exactly here, both on the
sailboat path and both invisible because the caller swallowed the exception:

  * `draft` / `trim` / `days_since_cleaning` were scoped inside the motorboat
    branch but used unconditionally  -> UnboundLocalError for every sailboat
  * `namelist.model.type` was read off the *Pesi* namelist, which has no
    `model` key -> AttributeError for every sailboat

The two regression tests at the end of this file are what keeps them fixed.
The solvers and the vessel models are stubbed; nothing loads from disk.
"""
import numpy as np
import pytest
from munch import munchify

from _c_Pesi import velocity_eval
from _c_Pesi.velocity_eval import vessel_response


SHAPE = (2, 3)

# Distinguishable constants, so a swapped return position is caught.
F_TR, DELTA_TR, OMC_TR, OMP_TR = 1.0, 2.0, 3.0, 4.0
F_IT, DELTA_IT, OMC_IT, OMP_IT = 11.0, 12.0, 13.0, 14.0
CO2_VALUE = 99.0


def _fields():
    return (
        {'Hs': np.full(SHAPE, 1.5), 'gamma_a': np.full(SHAPE, 30.0)},
        {'curr_parall': np.full(SHAPE, 0.5), 'curr_cross': np.full(SHAPE, 0.25)},
        {'wind_magn': np.full(SHAPE, 15.0), 'psi_rel': np.full(SHAPE, 45.0)},
        {'stokes_parall': np.full(SHAPE, 0.1), 'stokes_cross': np.full(SHAPE, 0.2)},
    )


def _namelist(vessel='StubBoat', wave=1, current=1, stokes=1, leeway=0):
    """A *Pesi* namelist -- deliberately without a `model` key."""
    return munchify({
        'vessel': vessel,
        'power_levels': {'chi_values': 0.8},
        'forcing': {'wave': wave, 'current': current,
                    'stokes': stokes, 'leeway': leeway},
        'VesselFunEval': {'EvalType': 'n', 'IterNumArcsin': 5},
    })


@pytest.fixture
def stub_pipeline(monkeypatch):
    """Stub every disk- and model-backed call vessel_response makes.

    Returns a dict recording what the solvers were handed, so the tests can
    assert on the arguments as well as on the outputs.
    """
    recorded = {}

    def _read_namelist(vessel, module):
        return munchify({'model': {'type': recorded.get('type', 'motorboat')}})

    def _vessel_condition(namelist):
        return {'draft': 6.5, 'trim': 0.2, 'days_since_cleaning': 90}

    def _transcendental(namelist, gamma_i, windMagn, gamma_a, Hs,
                        w_cross, w_parall, engLoad, is_motorboat, **kwargs):
        recorded['tr'] = dict(kwargs, engLoad=engLoad,
                              is_motorboat=is_motorboat,
                              w_cross=w_cross, w_parall=w_parall,
                              Hs=Hs, gamma_i=gamma_i, gamma_a=gamma_a,
                              windMagn=windMagn)
        ones = np.ones(SHAPE)
        return (F_TR * ones, DELTA_TR * ones, OMC_TR * ones,
                OMP_TR * ones, ones, ones)

    def _iterative(namelist, gamma_i, windMagn, gamma_a, Hs,
                   w_cross, w_parall, engLoad, is_motorboat, **kwargs):
        recorded['it'] = dict(kwargs, engLoad=engLoad,
                              is_motorboat=is_motorboat,
                              w_cross=w_cross, w_parall=w_parall,
                              Hs=Hs, gamma_i=gamma_i, gamma_a=gamma_a,
                              windMagn=windMagn)
        ones = np.ones(SHAPE)
        return (F_IT * ones, DELTA_IT * ones, OMC_IT * ones,
                OMP_IT * ones, ones, ones)

    def _co2(vesselType, vessel_name, data_dict, **kwargs):
        recorded['co2_data_dict'] = data_dict
        recorded['co2_vesselType'] = vesselType
        return np.full(SHAPE, CO2_VALUE)

    monkeypatch.setattr(velocity_eval, 'read_namelist', _read_namelist)
    monkeypatch.setattr(velocity_eval, 'get_vessel_condition',
                        _vessel_condition)
    monkeypatch.setattr(velocity_eval, 'solve_delta_transcendental_eq',
                        _transcendental)
    monkeypatch.setattr(velocity_eval, 'solve_delta_iterative_eq', _iterative)
    monkeypatch.setattr(velocity_eval, 'CO2rate_model_switch', _co2)
    monkeypatch.setattr(velocity_eval, 'read_const_speed', lambda: 0)
    return recorded


# --------------------------------------------------------------------------- #
# Return contract
# --------------------------------------------------------------------------- #

def test_iterative_method_returns_the_iterative_solution(stub_pipeline):
    """Order is (F, omega_parall, omega_cross, CO2_rate, delta)."""
    wave, curr, wind, stokes = _fields()

    F, omega_parall, omega_cross, CO2_rate, delta = vessel_response(
        _namelist(), wave, curr, wind, stokes, delta_method='it',
        disable_prints=True)

    assert F == pytest.approx(np.full(SHAPE, F_IT))
    assert omega_parall == pytest.approx(np.full(SHAPE, OMP_IT))
    assert omega_cross == pytest.approx(np.full(SHAPE, OMC_IT))
    assert delta == pytest.approx(np.full(SHAPE, DELTA_IT))
    assert CO2_rate == pytest.approx(np.full(SHAPE, CO2_VALUE))


def test_transcendental_method_returns_the_transcendental_solution(
        stub_pipeline):
    wave, curr, wind, stokes = _fields()

    F, omega_parall, omega_cross, _, delta = vessel_response(
        _namelist(), wave, curr, wind, stokes, delta_method='tr',
        disable_prints=True)

    assert F == pytest.approx(np.full(SHAPE, F_TR))
    assert omega_parall == pytest.approx(np.full(SHAPE, OMP_TR))
    assert omega_cross == pytest.approx(np.full(SHAPE, OMC_TR))
    assert delta == pytest.approx(np.full(SHAPE, DELTA_TR))


def test_only_the_requested_solver_runs(stub_pipeline):
    wave, curr, wind, stokes = _fields()

    vessel_response(_namelist(), wave, curr, wind, stokes,
                    delta_method='it', disable_prints=True)

    assert 'it' in stub_pipeline
    assert 'tr' not in stub_pipeline


# --------------------------------------------------------------------------- #
# Drift assembly
# --------------------------------------------------------------------------- #

def test_stokes_drift_is_added_to_the_current(stub_pipeline):
    wave, curr, wind, stokes = _fields()

    vessel_response(_namelist(), wave, curr, wind, stokes,
                    delta_method='it', disable_prints=True)

    assert stub_pipeline['it']['w_cross'] == pytest.approx(
        np.full(SHAPE, 0.25 + 0.2))
    assert stub_pipeline['it']['w_parall'] == pytest.approx(
        np.full(SHAPE, 0.5 + 0.1))


def test_drift_is_zeroed_when_neither_current_nor_stokes_is_active(
        stub_pipeline):
    wave, curr, wind, stokes = _fields()

    vessel_response(_namelist(current=0, stokes=0), wave, curr, wind, stokes,
                    delta_method='it', disable_prints=True)

    assert stub_pipeline['it']['w_cross'] == pytest.approx(np.zeros(SHAPE))
    assert stub_pipeline['it']['w_parall'] == pytest.approx(np.zeros(SHAPE))


def test_engine_load_is_a_percentage_of_the_power_level(stub_pipeline):
    wave, curr, wind, stokes = _fields()

    vessel_response(_namelist(), wave, curr, wind, stokes,
                    delta_method='it', disable_prints=True)

    assert stub_pipeline['it']['engLoad'] == pytest.approx(80.0)


# --------------------------------------------------------------------------- #
# Hull condition -- regression for defect 3
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('vessel_type, wave', [
    ('motorboat', 1),      # a motorboat is graded on the wave field
    ('sailboat', 0),       # a sailboat on the wind field
])
def test_hull_condition_reaches_the_solver_for_every_vessel_type(
        stub_pipeline, vessel_type, wave):
    """draft/trim/fouling are resolved before the type branch, not inside it.

    Regression for the UnboundLocalError that crashed every sailboat run.
    """
    stub_pipeline['type'] = vessel_type
    wave_fields, curr, wind, stokes = _fields()

    vessel_response(_namelist(wave=wave), wave_fields, curr, wind, stokes,
                    delta_method='it', disable_prints=True)

    passed = stub_pipeline['it']
    assert passed['draft'] == 6.5
    assert passed['trim'] == 0.2
    assert passed['days_since_cleaning'] == 90


def test_plain_motorboat_without_wave_forcing_raises(stub_pipeline):
    """A plain, non-WASP motorboat needs the wave forcing enabled.

    Only the WASP sub-branch populates `gamma_i_interpT`, so a plain
    motorboat run with `forcing.wave = 0` leaves the relative angle as None
    and dies inside the CO2 block. Pinned as-is; see LATENT_BUGS.md
    (velocity_eval.py:71).
    """
    wave_fields, curr, wind, stokes = _fields()

    with pytest.raises(Exception, match='Error computing CO2rate'):
        vessel_response(_namelist(wave=0), wave_fields, curr, wind, stokes,
                        delta_method='it', disable_prints=True)


# --------------------------------------------------------------------------- #
# Sailboat path -- regression for defect 4
# --------------------------------------------------------------------------- #

def test_sailboat_runs_on_a_pesi_namelist_that_has_no_model_key(stub_pipeline):
    """The vessel type comes from the Navi namelist, not from this one.

    Regression for `AttributeError: model`, which used to fire on the CO2
    branch for every sailboat.
    """
    stub_pipeline['type'] = 'sailboat'
    wave, curr, wind, stokes = _fields()
    namelist = _namelist(wave=0)
    assert 'model' not in namelist

    F, _, _, CO2_rate, _ = vessel_response(
        namelist, wave, curr, wind, stokes, delta_method='it',
        disable_prints=True)

    assert F == pytest.approx(np.full(SHAPE, F_IT))
    # a sailboat at zero engine power emits nothing
    assert CO2_rate == pytest.approx(np.zeros(SHAPE))


def test_sailboat_is_flagged_as_such_to_the_solver(stub_pipeline):
    stub_pipeline['type'] = 'sailboat'
    wave, curr, wind, stokes = _fields()

    vessel_response(_namelist(wave=0), wave, curr, wind, stokes,
                    delta_method='it', disable_prints=True)

    assert stub_pipeline['it']['is_motorboat'] is False


def test_motorboat_is_flagged_as_such_to_the_solver(stub_pipeline):
    wave, curr, wind, stokes = _fields()

    vessel_response(_namelist(), wave, curr, wind, stokes,
                    delta_method='it', disable_prints=True)

    assert stub_pipeline['it']['is_motorboat'] is True


# --------------------------------------------------------------------------- #
# Vessel-specific CO2 data dictionaries
# --------------------------------------------------------------------------- #

def test_motorboat_co2_uses_wave_height_and_engine_load(stub_pipeline):
    wave, curr, wind, stokes = _fields()

    vessel_response(_namelist(), wave, curr, wind, stokes,
                    delta_method='it', disable_prints=True)

    assert {'Hs', 'psi', 'EngLoad'} <= set(stub_pipeline['co2_data_dict'])


def test_wasp_co2_uses_separate_wind_and_wave_angles(stub_pipeline):
    stub_pipeline['type'] = 'WASP'
    wave, curr, wind, stokes = _fields()

    vessel_response(_namelist(), wave, curr, wind, stokes,
                    delta_method='it', disable_prints=True)

    assert {'Vw', 'psi_wind', 'Hs', 'psi_wave', 'EngLoad'} <= set(
        stub_pipeline['co2_data_dict'])


def test_constant_speed_override_injects_stw(stub_pipeline, monkeypatch):
    monkeypatch.setattr(velocity_eval, 'read_const_speed', lambda: 12.0)
    wave, curr, wind, stokes = _fields()

    vessel_response(_namelist(), wave, curr, wind, stokes,
                    delta_method='it', disable_prints=True)

    assert stub_pipeline['co2_data_dict']['STW'] == pytest.approx(
        np.full(SHAPE, 12.0))


# --------------------------------------------------------------------------- #
# Failures are reported with context rather than swallowed
# --------------------------------------------------------------------------- #

def test_missing_vessel_namelist_is_reported(monkeypatch):
    def _boom(vessel, module):
        raise FileNotFoundError('no such namelist')
    monkeypatch.setattr(velocity_eval, 'read_namelist', _boom)
    wave, curr, wind, stokes = _fields()

    with pytest.raises(Exception, match='Error reading vessel namelist'):
        vessel_response(_namelist(), wave, curr, wind, stokes,
                        disable_prints=True)


def test_solver_failure_is_reported_as_a_delta_error(stub_pipeline,
                                                     monkeypatch):
    def _boom(*args, **kwargs):
        raise ValueError('solver blew up')
    monkeypatch.setattr(velocity_eval, 'solve_delta_iterative_eq', _boom)
    wave, curr, wind, stokes = _fields()

    with pytest.raises(Exception, match='Error computing delta angle'):
        vessel_response(_namelist(), wave, curr, wind, stokes,
                        delta_method='it', disable_prints=True)


def test_co2_model_failure_is_reported_as_a_co2_error(stub_pipeline,
                                                      monkeypatch):
    def _boom(*args, **kwargs):
        raise ValueError('model missing')
    monkeypatch.setattr(velocity_eval, 'CO2rate_model_switch', _boom)
    wave, curr, wind, stokes = _fields()

    with pytest.raises(Exception, match='Error computing CO2rate'):
        vessel_response(_namelist(), wave, curr, wind, stokes,
                        delta_method='it', disable_prints=True)
