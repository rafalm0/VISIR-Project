"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for the heading-correction solvers in _c_Pesi/velocity_balance_utils.py.

`delta` is the angle by which the ship must steer off its course to hold the
intended track against a cross flow. VISIR-2 ships two independent solvers for
the same relation (GMD-2023 Eq. 13 and Eq. A1/A2):

    'tr'  solve_delta_transcendental_eq   scipy root per (edge, timestep)
    'it'  solve_delta_iterative_eq        vectorised arcsin fixed point

Both must satisfy  sin(delta) = omega_cross / F(|delta - gamma|).  Nothing in
the production code checks that they agree; the equivalence tests at the bottom
of this file do.

The vessel speed models are stubbed with closed-form functions, so no neural
net, B-spline or LUT is loaded from disk.
"""
import numpy as np
import pytest
from munch import munchify

from _c_Pesi import velocity_balance_utils as vbu
from _c_Pesi.velocity_balance_utils import (
    solve_delta_iterative_eq,
    solve_delta_transcendental_eq,
)


F_CONST = 10.0          # [kn] stub still-water speed
W_CROSS = 5.0           # [kn] cross-flow -> sin(delta) = 0.5 -> delta = 30 deg


def _namelist(vessel='StubBoat', iterations=20, leeway=0, wave=0,
              eval_type='n'):
    return munchify({
        'vessel': vessel,
        'VesselFunEval': {'EvalType': eval_type, 'IterNumArcsin': iterations},
        'forcing': {'leeway': leeway, 'wave': wave},
    })


def _fields(w_cross=W_CROSS, w_parall=0.0, gamma=0.0, shape=(1, 1)):
    """gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall."""
    return (np.full(shape, gamma),        # gamma_i_interpT
            np.full(shape, 15.0),         # windMagn_interpT
            np.full(shape, gamma),        # gamma_a_interpT
            np.full(shape, 1.0),          # Hs_interpT
            np.full(shape, w_cross),      # w_cross_interp
            np.full(shape, w_parall))     # w_parall_interp


@pytest.fixture
def constant_speed_models(monkeypatch):
    """Every vessel model returns F_CONST, whatever it is asked."""
    def _stw_switch(vesselType, vessel_name, data_dict, **kwargs):
        psi = [v for k, v in data_dict.items() if 'psi' in k][0]
        return np.full_like(np.asarray(psi, dtype=float), F_CONST)

    monkeypatch.setattr(vbu, 'STW_model_switch', _stw_switch)
    monkeypatch.setattr(vbu, 'load_models',
                        lambda *args, **kwargs: (None,) * 6)
    monkeypatch.setattr(vbu, 'motorboat_response_deltaF',
                        lambda *args, **kwargs: F_CONST)
    monkeypatch.setattr(vbu, 'sailboat_response_deltaF',
                        lambda *args, **kwargs: F_CONST)


@pytest.fixture
def speed_depends_on_heading(monkeypatch):
    """F decreases with the relative angle, so the fixed point is non-trivial."""
    def _f_of_psi(psi):
        return F_CONST - 0.01 * np.abs(np.asarray(psi, dtype=float))

    def _stw_switch(vesselType, vessel_name, data_dict, **kwargs):
        psi = [v for k, v in data_dict.items() if 'psi' in k][0]
        return _f_of_psi(psi)

    monkeypatch.setattr(vbu, 'STW_model_switch', _stw_switch)
    monkeypatch.setattr(vbu, 'load_models',
                        lambda *args, **kwargs: (None,) * 6)
    monkeypatch.setattr(vbu, 'motorboat_response_deltaF',
                        lambda vessel_name, psi, *args, **kwargs:
                        float(_f_of_psi(psi)))
    monkeypatch.setattr(vbu, 'sailboat_response_deltaF',
                        lambda psi, *args, **kwargs: float(_f_of_psi(psi)))


# --------------------------------------------------------------------------- #
# Iterative solver -- Eq. A1 / A2
# --------------------------------------------------------------------------- #

def test_iterative_solver_recovers_the_arcsin_fixed_point(constant_speed_models):
    """sin(delta) = omega_cross / F  ->  delta = arcsin(0.5) = 30 deg."""
    gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall = _fields()

    F, delta, omega_cross, omega_parall, _, _ = solve_delta_iterative_eq(
        _namelist(), gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall,
        engLoad=80.0, is_motorboat=True, disable_prints=True)

    assert delta[0][0] == pytest.approx(30.0)
    assert F[0][0] == pytest.approx(F_CONST)
    assert omega_cross[0][0] == pytest.approx(W_CROSS)
    assert omega_parall[0][0] == pytest.approx(0.0)


def test_zero_iterations_returns_an_uncorrected_heading(constant_speed_models):
    """IterNumArcsin = 0 skips the loop entirely and leaves delta at zero.

    The vessel then sails as if there were no cross flow, silently: no warning
    is emitted. Pinned so the behaviour is at least visible; see
    LATENT_BUGS.md section 27.
    """
    gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall = _fields()

    _, delta, _, _, _, _ = solve_delta_iterative_eq(
        _namelist(iterations=0), gamma_i, windMagn, gamma_a, Hs,
        w_cross, w_parall, engLoad=80.0, is_motorboat=True,
        disable_prints=True)

    assert delta == pytest.approx(np.zeros_like(delta))


def test_iterative_solver_handles_a_sailboat(constant_speed_models):
    gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall = _fields()

    _, delta, omega_cross, _, _, _ = solve_delta_iterative_eq(
        _namelist(), gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall,
        engLoad=None, is_motorboat=False, disable_prints=True)

    assert delta[0][0] == pytest.approx(30.0)
    # no leeway forcing -> the drift is the bare current
    assert omega_cross[0][0] == pytest.approx(W_CROSS)


def test_cross_flow_beyond_the_ship_speed_yields_nan(constant_speed_models):
    """|omega_cross| > F has no solution: arcsin of >1 must give NaN."""
    gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall = _fields(
        w_cross=2 * F_CONST)

    _, delta, _, _, _, _ = solve_delta_iterative_eq(
        _namelist(), gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall,
        engLoad=80.0, is_motorboat=True, disable_prints=True)

    assert np.isnan(delta[0][0])


def test_iterative_solver_forwards_the_hull_condition(monkeypatch):
    """draft / trim / fouling must reach the vessel model."""
    seen = {}

    def _stw_switch(vesselType, vessel_name, data_dict, **kwargs):
        seen.update(data_dict)
        return np.full_like(np.asarray(data_dict['psi'], dtype=float), F_CONST)

    monkeypatch.setattr(vbu, 'STW_model_switch', _stw_switch)
    gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall = _fields()

    solve_delta_iterative_eq(
        _namelist(), gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall,
        engLoad=80.0, is_motorboat=True, disable_prints=True,
        draft=6.5, trim=0.2, days_since_cleaning=90)

    assert seen['draft'] == 6.5
    assert seen['trim'] == 0.2
    assert seen['days_since_cleaning'] == 90


def test_wasp_vessel_gets_separate_wind_and_wave_angles(monkeypatch):
    seen = {}

    def _stw_switch(vesselType, vessel_name, data_dict, **kwargs):
        seen.update(data_dict)
        return np.full_like(np.asarray(data_dict['psi_wind'], dtype=float),
                            F_CONST)

    monkeypatch.setattr(vbu, 'STW_model_switch', _stw_switch)
    gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall = _fields()

    solve_delta_iterative_eq(
        _namelist(), gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall,
        engLoad=80.0, is_motorboat=True, vesselType='WASP',
        disable_prints=True)

    assert {'psi_wind', 'psi_wave', 'Vw', 'Hs'} <= set(seen)


# --------------------------------------------------------------------------- #
# Transcendental solver -- Eq. 13
# --------------------------------------------------------------------------- #

def test_transcendental_solver_recovers_the_same_root(constant_speed_models):
    gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall = _fields()

    F, delta, omega_cross, omega_parall, _, _ = solve_delta_transcendental_eq(
        _namelist(), gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall,
        engLoad=80.0, is_motorboat=True, disable_prints=True)

    assert delta[0][0] == pytest.approx(30.0, abs=1e-6)
    assert F[0][0] == pytest.approx(F_CONST)
    assert omega_cross[0][0] == pytest.approx(W_CROSS)


def test_transcendental_solver_writes_nan_on_an_unsolvable_cell(
        constant_speed_models):
    """The per-cell `except Exception` degrades to NaN across all six outputs."""
    gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall = _fields(
        w_cross=2 * F_CONST)

    F, delta, omega_cross, omega_parall, wL_par, wL_cro = \
        solve_delta_transcendental_eq(
            _namelist(), gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall,
            engLoad=80.0, is_motorboat=True, disable_prints=True)

    assert np.isnan(delta[0][0])


def test_transcendental_solver_covers_every_cell(constant_speed_models):
    gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall = _fields(shape=(2, 3))

    _, delta, _, _, _, _ = solve_delta_transcendental_eq(
        _namelist(), gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall,
        engLoad=80.0, is_motorboat=True, disable_prints=True)

    assert delta.shape == (2, 3)
    assert delta == pytest.approx(np.full((2, 3), 30.0), abs=1e-6)


def test_transcendental_solver_ignores_the_hull_condition(
        constant_speed_models):
    """draft / trim / fouling are accepted and never used on this path.

    The iterative solver forwards them (see above); this one does not, so the
    two methods model a different ship. Pinned as-is; see LATENT_BUGS.md
    (velocity_balance_utils.py:163).
    """
    gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall = _fields()
    common = dict(engLoad=80.0, is_motorboat=True, disable_prints=True)

    _, clean, _, _, _, _ = solve_delta_transcendental_eq(
        _namelist(), gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall,
        draft=0, trim=0, days_since_cleaning=0, **common)
    _, fouled, _, _, _, _ = solve_delta_transcendental_eq(
        _namelist(), gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall,
        draft=9.9, trim=1.5, days_since_cleaning=900, **common)

    assert clean == pytest.approx(fouled)


# --------------------------------------------------------------------------- #
# The two solvers must agree
# --------------------------------------------------------------------------- #

def test_both_solvers_agree_for_a_speed_independent_ship(constant_speed_models):
    gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall = _fields(shape=(2, 2))
    common = dict(engLoad=80.0, is_motorboat=True, disable_prints=True)

    F_tr, delta_tr, om_c_tr, om_p_tr, _, _ = solve_delta_transcendental_eq(
        _namelist(), gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall,
        **common)
    F_it, delta_it, om_c_it, om_p_it, _, _ = solve_delta_iterative_eq(
        _namelist(), gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall,
        **common)

    assert delta_tr == pytest.approx(delta_it, abs=1e-6)
    assert F_tr == pytest.approx(F_it)
    assert om_c_tr == pytest.approx(om_c_it)
    assert om_p_tr == pytest.approx(om_p_it)


# 2.0 sits in the same interior regime as 5.0; 0.0 is the degenerate
# delta=0 case and 8.0 approaches the |omega| -> F limit
@pytest.mark.parametrize('w_cross', [0.0, 5.0, 8.0])
def test_both_solvers_agree_when_speed_depends_on_heading(
        speed_depends_on_heading, w_cross):
    """The non-trivial fixed point: 'it' must converge onto the 'tr' root."""
    gamma_i, windMagn, gamma_a, Hs, w_c, w_parall = _fields(w_cross=w_cross)
    common = dict(engLoad=80.0, is_motorboat=True, disable_prints=True)

    _, delta_tr, _, _, _, _ = solve_delta_transcendental_eq(
        _namelist(iterations=40), gamma_i, windMagn, gamma_a, Hs, w_c,
        w_parall, **common)
    _, delta_it, _, _, _, _ = solve_delta_iterative_eq(
        _namelist(iterations=40), gamma_i, windMagn, gamma_a, Hs, w_c,
        w_parall, **common)

    assert delta_it[0][0] == pytest.approx(delta_tr[0][0], abs=1e-4)


def test_both_solvers_agree_for_a_sailboat(speed_depends_on_heading):
    gamma_i, windMagn, gamma_a, Hs, w_cross, w_parall = _fields(w_cross=3.0)
    common = dict(engLoad=None, is_motorboat=False, disable_prints=True)

    _, delta_tr, _, _, _, _ = solve_delta_transcendental_eq(
        _namelist(iterations=40), gamma_i, windMagn, gamma_a, Hs,
        w_cross, w_parall, **common)
    _, delta_it, _, _, _, _ = solve_delta_iterative_eq(
        _namelist(iterations=40), gamma_i, windMagn, gamma_a, Hs,
        w_cross, w_parall, **common)

    assert delta_it[0][0] == pytest.approx(delta_tr[0][0], abs=1e-4)
