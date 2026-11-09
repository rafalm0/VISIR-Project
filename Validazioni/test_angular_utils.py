"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for Utilita/angular_utils.py.

Pin existing behaviour of the angular helpers used throughout the
environmental-field and vessel-response code. All tests are pure and
deterministic; no I/O, no namelist, no benchmark data.
"""
import numpy as np
import pytest

from Utilita.angular_utils import (
    Cartesian_decomposition,
    angleShift180,
    angleSwapToFrom,
    circular_mean,
    dueE2dueN,
    dueN2dueE,
    flipComponents,
    planarGridDirections,
)


# --------------------------------------------------------------------------- #
# dueN2dueE / dueE2dueN
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "psi_in, expected",
    [(0.0, 90.0), (90.0, 0.0), (180.0, 270.0), (270.0, 180.0), (360.0, 90.0)],
)
def test_dueN2dueE_cardinals(psi_in, expected):
    assert np.isclose(dueN2dueE(psi_in), expected, atol=1e-9)


@pytest.mark.parametrize(
    "psi_in, expected",
    [(0.0, 90.0), (90.0, 0.0), (180.0, 270.0), (270.0, 180.0)],
)
def test_dueE2dueN_cardinals(psi_in, expected):
    assert np.isclose(dueE2dueN(psi_in), expected, atol=1e-9)


def test_dueN2dueE_round_trip_scalar():
    # dueN2dueE and dueE2dueN are involutions: applying twice = identity
    for psi in [12.5, 37.0, 175.3, 359.9]:
        assert np.isclose(dueE2dueN(dueN2dueE(psi)), psi % 360, atol=1e-9)


def test_dueN2dueE_round_trip_array():
    psi = np.linspace(0, 360, 73, endpoint=False)
    out = dueE2dueN(dueN2dueE(psi))
    assert np.allclose(out % 360, psi % 360, atol=1e-9)


def test_dueN2dueE_returns_scalar_for_scalar_input():
    out = dueN2dueE(45.0)
    assert np.ndim(out) == 0


def test_dueN2dueE_radians_mode():
    # In radian mode, 0 N → π/2 E
    out = dueN2dueE(0.0, isDeg=0)
    assert np.isclose(out, np.pi / 2, atol=1e-9)


# --------------------------------------------------------------------------- #
# angleShift180
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "theta, expected",
    [
        (0, 0),
        (90, 90),
        (180, 180),       # boundary kept on the +180 side per spec
        (190, -170),
        (-170, -170),
        (-190, 170),
        (360, 0),
        (540, 180),
    ],
)
def test_angleShift180_scalar(theta, expected):
    assert np.isclose(angleShift180(theta), expected, atol=1e-9)


def test_angleShift180_array():
    theta = np.array([0, 90, 180, 190, -170, -190, 360, 540])
    expected = np.array([0, 90, 180, -170, -170, 170, 0, 180])
    assert np.allclose(angleShift180(theta), expected, atol=1e-9)


def test_angleShift180_radian_round_trip():
    theta_rad = np.array([np.pi / 4, np.pi, 3 * np.pi / 2])
    out = angleShift180(theta_rad, isDeg=0)
    # output must remain in (-π, π]
    assert np.all(out <= np.pi + 1e-9)
    assert np.all(out > -np.pi - 1e-9)


# --------------------------------------------------------------------------- #
# angleSwapToFrom
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "theta, expected",
    [(0, 180), (90, 270), (180, 0), (270, 90), (45, 225)],
)
def test_angleSwapToFrom_scalar(theta, expected):
    assert np.isclose(angleSwapToFrom(theta), expected, atol=1e-9)


def test_angleSwapToFrom_list_input_does_not_raise():
    # Accepts list and returns ndarray
    out = angleSwapToFrom([0, 90, 180, 270])
    assert isinstance(out, np.ndarray)
    assert np.allclose(out, [180, 270, 0, 90], atol=1e-9)


def test_angleSwapToFrom_involution():
    # Applying twice is the identity (mod 360)
    theta = np.array([10.0, 45.0, 137.5, 359.0])
    twice = angleSwapToFrom(angleSwapToFrom(theta))
    assert np.allclose(twice % 360, theta % 360, atol=1e-9)


# --------------------------------------------------------------------------- #
# Cartesian_decomposition / planarGridDirections (inverse pair)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "theta, exp_u, exp_v",
    [
        (0.0, 0.0, 1.0),
        (90.0, 1.0, 0.0),
        (180.0, 0.0, -1.0),
        (270.0, -1.0, 0.0),
    ],
)
def test_Cartesian_decomposition_cardinals(theta, exp_u, exp_v):
    u, v = Cartesian_decomposition(theta)
    assert np.isclose(u, exp_u, atol=1e-9)
    assert np.isclose(v, exp_v, atol=1e-9)


def test_cartesian_round_trip():
    theta = np.linspace(0, 360, 360, endpoint=False)
    u, v = Cartesian_decomposition(theta)
    recovered = planarGridDirections(u, v)
    assert np.allclose(recovered, theta, atol=1e-6)


# --------------------------------------------------------------------------- #
# flipComponents
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# circular_mean
# --------------------------------------------------------------------------- #

def test_circular_mean_wraps_across_zero():
    # 350° and 10° straddle 0°. Arithmetic mean would be 180°.
    # Circular mean should be 0° (== 360°).
    out = circular_mean([350.0, 10.0])
    assert np.isclose(out % 360, 0.0, atol=1e-6)


def test_circular_mean_ignores_nan():
    # NaN is dropped via nan_policy='omit'
    out = circular_mean([1.0, 2.0, 3.0, np.nan])
    assert np.isclose(out, 2.0, atol=1e-6)


