"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for the pure helpers in _c_Pesi/velocity_balance_utils.py.

These implement the vessel velocity balance of Mannarini et al., GMD 2023.
Each function is checked against the equation it is annotated with in the
source, so a future refactor has to preserve the published physics and not
merely the current numbers:

    Eq. 4    epsilon(deltaF)          sign of the leeway contribution
    Eq. 6    alphaL(STW, leeway)      leeway angle
    Eq. 10a/b  wL_cross / wL_parall   leeway velocity components
    Eq. 11a/b  omega = current + wL   total drift components

The disk- and Keras-backed model evaluators are stubbed; nothing here reads a
file or loads a vessel model.
"""
import numpy as np
import pytest

from _c_Pesi import velocity_balance_utils as vbu
from _c_Pesi.velocity_balance_utils import (
    compute_alphaL,
    epsilon_deltaF,
    get_res_fun_eval,
    omega_deltaF,
    returnsol_deltaF,
    unify_env_field_dimensions,
    wL_deltaF,
)


# --------------------------------------------------------------------------- #
# Eq. 4 -- epsilon
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('delta, expected', [
    (0.0, 1.0),
    (179.0, 1.0),
    (180.0, -1.0),
    (181.0, -1.0),
    (359.0, -1.0),
    (360.0, 1.0),
    (-1.0, -1.0),
    (-180.0, -1.0),
])
def test_epsilon_is_plus_one_on_the_starboard_half_plane(delta, expected):
    assert epsilon_deltaF(np.array([delta]))[0] == pytest.approx(expected)


def test_epsilon_only_ever_returns_plus_or_minus_one():
    delta = np.linspace(-540.0, 540.0, 401)
    assert set(np.unique(epsilon_deltaF(delta))) <= {-1.0, 1.0}


# --------------------------------------------------------------------------- #
# Eq. 6 -- leeway angle
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('stw, leeway, expected', [
    (10.0, 0.0, 0.0),
    (10.0, 10.0, 45.0),
    (1.0, np.sqrt(3.0), 60.0),
    (10.0, -10.0, -45.0),
])
def test_alpha_l_is_the_arctangent_of_leeway_over_stw(stw, leeway, expected):
    assert compute_alphaL(np.array([stw]),
                          np.array([leeway]))[0] == pytest.approx(expected)


def test_alpha_l_of_zero_speed_is_not_finite():
    """A stopped vessel has no defined leeway angle; the division warns-and-NaNs."""
    out = compute_alphaL(np.array([0.0]), np.array([0.0]))
    assert np.isnan(out[0])


# --------------------------------------------------------------------------- #
# Eq. 10a / 10b -- leeway velocity components
# --------------------------------------------------------------------------- #

@pytest.fixture
def constant_leeway(monkeypatch):
    """Replace the disk-backed leeway model with a fixed 2 kn."""
    monkeypatch.setattr(vbu, 'sailboat_response_deltaF',
                        lambda delta, wind_magn, *args, **kwargs:
                        np.full_like(np.asarray(delta, dtype=float), 2.0))
    return 2.0


def test_leeway_is_zero_when_the_forcing_is_disabled():
    """use_leeway=False must zero both components regardless of the angles."""
    delta = np.array([0.0, 45.0, 90.0, 270.0])
    gamma = np.zeros_like(delta)

    wL_cross, wL_parall = wL_deltaF(delta, gamma, np.full_like(delta, 15.0),
                                    'n', None, None, None, None,
                                    use_leeway=False)

    assert wL_cross == pytest.approx(np.zeros_like(delta))
    assert wL_parall == pytest.approx(np.zeros_like(delta))


@pytest.mark.parametrize('delta, expected_cross, expected_parall', [
    (0.0, -2.0, 0.0),      # eps=+1: leeway sets against the cross axis
    (90.0, 0.0, -2.0),
    (270.0, 0.0, -2.0),    # eps=-1 flips the sign, sin(270) flips it back
])
def test_leeway_components_follow_eq_10(constant_leeway, delta,
                                        expected_cross, expected_parall):
    delta_arr = np.array([delta])
    gamma = np.array([0.0])

    wL_cross, wL_parall = wL_deltaF(delta_arr, gamma, np.array([15.0]),
                                    'n', None, None, None, None,
                                    use_leeway=True)

    assert wL_cross[0] == pytest.approx(expected_cross, abs=1e-12)
    assert wL_parall[0] == pytest.approx(expected_parall, abs=1e-12)


def test_leeway_magnitude_is_preserved_across_the_two_components(
        constant_leeway):
    delta = np.array([0.0, 30.0, 60.0, 120.0, 200.0, 300.0])
    gamma = np.zeros_like(delta)

    wL_cross, wL_parall = wL_deltaF(delta, gamma, np.full_like(delta, 15.0),
                                    'n', None, None, None, None,
                                    use_leeway=True)

    assert np.hypot(wL_cross, wL_parall) == pytest.approx(
        np.full_like(delta, 2.0))


# --------------------------------------------------------------------------- #
# Eq. 11a / 11b -- total drift
# --------------------------------------------------------------------------- #

def test_omega_is_the_current_plus_the_leeway(constant_leeway):
    delta = np.array([0.0])
    gamma = np.array([0.0])
    curr_cross, curr_parall = np.array([1.5]), np.array([-0.5])

    omega_cross, omega_parall, wL_cross, wL_parall = omega_deltaF(
        delta, curr_cross, curr_parall, gamma, np.array([15.0]),
        'n', None, None, None, None, use_leeway=True)

    assert omega_cross[0] == pytest.approx(curr_cross[0] + wL_cross[0])
    assert omega_parall[0] == pytest.approx(curr_parall[0] + wL_parall[0])
    assert omega_cross[0] == pytest.approx(-0.5)


def test_omega_reduces_to_the_current_without_leeway():
    delta = np.array([30.0, 200.0])
    curr_cross, curr_parall = np.array([1.0, 2.0]), np.array([3.0, 4.0])

    omega_cross, omega_parall, _, _ = omega_deltaF(
        delta, curr_cross, curr_parall, np.zeros_like(delta),
        np.full_like(delta, 15.0), 'n', None, None, None, None,
        use_leeway=False)

    assert omega_cross == pytest.approx(curr_cross)
    assert omega_parall == pytest.approx(curr_parall)


# --------------------------------------------------------------------------- #
# Root finder
# --------------------------------------------------------------------------- #

def test_returnsol_finds_a_simple_root():
    sol = returnsol_deltaF(lambda x: x - 2.0, init_guess=0.0)
    assert float(sol) == pytest.approx(2.0)


def test_returnsol_returns_nan_when_no_root_exists():
    """Non-convergence must surface as NaN, never as a bogus number."""
    sol = returnsol_deltaF(lambda x: x ** 2 + 1.0, init_guess=0.0)
    assert np.isnan(sol)


# --------------------------------------------------------------------------- #
# Shape unification
# --------------------------------------------------------------------------- #

def test_fields_are_truncated_to_the_common_shape():
    envF1, envF2 = unify_env_field_dimensions(np.ones((3, 5)), np.ones((2, 7)))
    assert envF1.shape == (2, 5)
    assert envF2.shape == (2, 5)


def test_integer_placeholder_passes_through_untouched():
    """A disabled forcing is carried as the int 0, not as an array."""
    out_a, out_b = unify_env_field_dimensions(0, np.ones((2, 7)))
    assert out_a == 0
    assert out_b.shape == (2, 7)


def test_empty_field_passes_through_untouched():
    empty = np.zeros((0, 4))
    out_a, out_b = unify_env_field_dimensions(empty, np.ones((2, 7)))
    assert out_a.shape == (0, 4)
    assert out_b.shape == (2, 7)


def test_float_scalar_placeholder_raises():
    """Only `int` is recognised as a placeholder, so a float 0.0 crashes.

    Pinned as-is; see LATENT_BUGS.md section 26
    (velocity_balance_utils.py:457).
    """
    with pytest.raises(IndexError):
        unify_env_field_dimensions(0.0, np.ones((2, 7)))


# --------------------------------------------------------------------------- #
# Evaluation-mode switch
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('dof, expected', [
    # the two cases that bracket the `dof < 1e6` threshold carry all of it
    (999_999, 0),
    (1_000_000, 1),
])
def test_timestep_wise_evaluation_kicks_in_above_a_million_dof(dof, expected):
    assert get_res_fun_eval(dof) == expected
