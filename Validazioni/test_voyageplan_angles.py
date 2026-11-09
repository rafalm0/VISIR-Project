"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for the relative-angle helpers in _d_Tracce/voyageplan.py.

These four functions convert between the two angle conventions VISIR-2 mixes:

  * meteorological / "from"  -- where the wave, wind or current comes FROM
  * nautical / "to"          -- where the ship is heading TO

`Utilita/angular_utils.py` provides the primitives and is already covered; what
is untested is the *composition*, which is where a convention flip turns into a
silent sign error in the voyage plan. Each test therefore pins the closed form
the composition reduces to, not just a handful of sampled values.
"""
import numpy as np
import pytest

from Utilita.angular_utils import angleShift180
from _d_Tracce.voyageplan import (
    compute_delta,
    compute_deltaF,
    compute_delta_and_delta_a,
    compute_psi_from_gamma_and_cog,
)


ANGLES = np.array([0.0, 1.0, 45.0, 89.0, 90.0, 179.0, 180.0,
                   181.0, 270.0, 359.0])


# --------------------------------------------------------------------------- #
# compute_psi_from_gamma_and_cog
# --------------------------------------------------------------------------- #

def test_psi_from_gamma_and_cog_reduces_to_a_plain_sum_mod_360():
    """The double swapToFrom cancels: psi = (gamma + cog) mod 360."""
    cog = np.full_like(ANGLES, 37.0)
    assert compute_psi_from_gamma_and_cog(ANGLES, cog) == pytest.approx(
        (ANGLES + cog) % 360)


# --------------------------------------------------------------------------- #
# compute_deltaF  --  relative angle of a "from" field w.r.t. a "to" reference
# --------------------------------------------------------------------------- #

def test_deltaF_reduces_to_the_signed_difference():
    """swapToFrom on both sides cancels: deltaF = shift180(reference - psi)."""
    reference = np.full_like(ANGLES, 10.0)
    assert compute_deltaF(ANGLES, reference) == pytest.approx(
        angleShift180(reference - ANGLES))


@pytest.mark.parametrize('psi, reference, expected', [
    (0.0, 0.0, 0.0),          # field dead ahead of the heading
    (45.0, 10.0, -35.0),      # field to port  -> negative
    (350.0, 10.0, 20.0),      # field to starboard across north -> positive
    (180.0, 10.0, -170.0),
    (10.0, 190.0, 180.0),     # exactly astern maps to +180, not -180
])
def test_deltaF_known_values(psi, reference, expected):
    out = compute_deltaF(np.array([psi]), np.array([reference]))
    assert out[0] == pytest.approx(expected)


def test_deltaF_is_antisymmetric_away_from_the_180_boundary():
    psi = np.array([10.0, 45.0, 100.0])
    reference = np.array([80.0, 90.0, 30.0])
    forward = compute_deltaF(psi, reference)
    backward = compute_deltaF(reference, psi)
    assert forward == pytest.approx(-backward)


# --------------------------------------------------------------------------- #
# compute_delta  --  heading minus course over ground
# --------------------------------------------------------------------------- #

def test_delta_is_positive_when_heading_is_to_starboard_of_course():
    """Documented sign convention: delta > 0 means HDG right of COG."""
    delta = compute_delta([100.0], [90.0], 1)
    assert delta[0] == pytest.approx(10.0)


def test_delta_is_negative_when_heading_is_to_port_of_course():
    delta = compute_delta([80.0], [90.0], 1)
    assert delta[0] == pytest.approx(-10.0)


def test_delta_wraps_across_north():
    delta = compute_delta([5.0], [355.0], 1)
    assert delta[0] == pytest.approx(10.0)


def test_delta_truncates_at_nan_idx():
    """Only the first nan_idx entries are consumed."""
    delta = compute_delta([100.0, 110.0, 120.0], [90.0, 90.0, 90.0], 2)
    assert len(delta) == 2
    assert delta == pytest.approx([10.0, 20.0])


# --------------------------------------------------------------------------- #
# compute_delta_and_delta_a  --  the composition used by the voyage plan
# --------------------------------------------------------------------------- #

def _leg(values, trailing_nan=True):
    """Voyage-plan columns carry a trailing 'NaN' sentinel for the last node."""
    return list(values) + (['NaN'] if trailing_nan else [])


def test_delta_and_delta_a_returns_all_four_relative_angles():
    HDG = _leg([90.0, 100.0])
    COG = _leg([80.0, 80.0])
    th_wave = _leg([10.0, 10.0])
    windDir = _leg([200.0, 200.0])
    psi_w = _leg([45.0, 45.0])

    delta, delta_a, delta_i, delta_w = compute_delta_and_delta_a(
        HDG, COG, th_wave, windDir, psi_w)

    assert delta[:2] == pytest.approx([10.0, 20.0])
    assert delta_a[:2] == pytest.approx([80.0, 90.0])
    assert delta_i[:2] == pytest.approx([-110.0, -100.0])
    assert delta_w[:2] == pytest.approx([45.0, 55.0])


def test_delta_and_delta_a_reappends_the_trailing_nan_sentinel():
    """A trailing 'NaN' is stripped for the maths and restored afterwards."""
    HDG = _leg([90.0, 100.0])
    outputs = compute_delta_and_delta_a(
        HDG, _leg([80.0, 80.0]), _leg([10.0, 10.0]),
        _leg([200.0, 200.0]), _leg([45.0, 45.0]))

    for column in outputs:
        assert len(column) == len(HDG)
        assert column[-1] == 'NaN'


def test_delta_and_delta_a_without_a_sentinel_keeps_full_length():
    HDG = [90.0, 100.0]
    outputs = compute_delta_and_delta_a(
        HDG, [80.0, 80.0], [10.0, 10.0], [200.0, 200.0], [45.0, 45.0])

    for column in outputs:
        assert len(column) == 2
        assert 'NaN' not in list(column)


def test_unavailable_forcing_falls_back_to_nan_columns():
    """A missing field ('NaN' strings) must not crash the voyage plan."""
    HDG = _leg([90.0, 100.0])
    delta, delta_a, delta_i, delta_w = compute_delta_and_delta_a(
        HDG, _leg([80.0, 80.0]),
        _leg(['NaN', 'NaN']),        # no wave forcing
        _leg([200.0, 200.0]),
        _leg(['NaN', 'NaN']))        # no current forcing

    assert delta[:2] == pytest.approx([10.0, 20.0])
    assert all(np.isnan(value) for value in delta_a[:2])
    assert delta_i[:2] == pytest.approx([-110.0, -100.0])
    assert all(np.isnan(value) for value in delta_w[:2])
