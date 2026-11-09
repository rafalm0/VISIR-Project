"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for the voyage-average helpers in Utilita/envField_utils.py.

`compute_wgt_mean` is a linear time-weighted mean and is right for a speed, a
wave height or a relative angle on (-180, 180]. It is wrong for a compass
bearing, which is what `COGAvg` and `HDGAvg` are: `Solutions.csv` used to
report a mean course of 201 deg for a Tyrrhenian route whose legs run north
and north-west, because the due-north legs enter a linear mean as 0.

What is pinned here is the property that makes the circular mean the right
answer and the linear one the wrong one -- invariance under the choice of
branch, i.e. whether a heading a hair west of north is written -0.53 or
359.47. That is exactly the freedom `_d_Tracce/OPT_simulation.py` and
`GDT_simulation.py` have when they add a signed drift correction to a COG
already on [0, 360), so the two fixes are two halves of one contract.

Pure and deterministic; no I/O, no namelist, no product tree.
"""
import numpy as np
import pytest

from Utilita.angular_utils import circular_mean
from Utilita.envField_utils import compute_wgt_circular_mean, compute_wgt_mean


def _cum(*durations):
    """A cumTime axis: N leg durations become the N+1 cumulative stamps."""
    return list(np.concatenate([[0.0], np.cumsum(durations)]))


# --------------------------------------------------------------------------- #
# the property the whole fix rests on
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('offset', [-360.0, 0.0, 360.0, 720.0])
def test_the_circular_mean_does_not_care_which_branch_a_bearing_is_written_on(offset):
    """359.47 and -0.53 are the same heading and must average the same."""
    bearings = np.array([0.0, 10.5, 349.7, 270.0, 88.25])
    weights = _cum(1.0, 2.5, 0.25, 3.0, 1.75)

    shifted = compute_wgt_circular_mean(bearings + offset, weights)
    assert shifted == pytest.approx(
        compute_wgt_circular_mean(bearings, weights), abs=1e-9)


def test_the_linear_mean_is_the_one_that_does_care():
    """The anti-vacuity case: without it the test above pins nothing.

    A guard that cannot be made to fail has not been verified -- the same
    inputs through compute_wgt_mean must move by the offset.
    """
    bearings = np.array([0.0, 10.5, 349.7, 270.0, 88.25])
    weights = _cum(1.0, 2.5, 0.25, 3.0, 1.75)

    assert compute_wgt_mean(bearings - 360.0, weights) == pytest.approx(
        compute_wgt_mean(bearings, weights) - 360.0)


def test_a_heading_just_west_of_north_is_averaged_as_north_not_as_south():
    """The Tyrrhenian symptom, reduced: equal time on 359 and 1 deg."""
    weights = _cum(1.0, 1.0)
    assert compute_wgt_circular_mean([359.0, 1.0], weights) == pytest.approx(0.0, abs=1e-9)
    # ... which is precisely what the linear mean gets wrong
    assert compute_wgt_mean(np.array([359.0, 1.0]), weights) == pytest.approx(180.0)


# --------------------------------------------------------------------------- #
# agreement with the existing unweighted helper, and with the weights
# --------------------------------------------------------------------------- #

def test_equal_legs_reproduce_the_unweighted_circular_mean():
    """With equal weights it must be scipy's circmean, used for psi_* already."""
    bearings = np.array([12.0, 300.0, 47.5, 199.0, 358.0])
    out = compute_wgt_circular_mean(bearings, _cum(*([1.0] * len(bearings))))
    assert out == pytest.approx(circular_mean(bearings) % 360, abs=1e-9)


def test_the_leg_durations_really_do_weight_the_result():
    """Three hours due north and one due east: atan2(1, 3), not 45 deg."""
    out = compute_wgt_circular_mean([0.0, 90.0], _cum(3.0, 1.0))
    assert out == pytest.approx(np.rad2deg(np.arctan2(1.0, 3.0)))


def test_a_single_leg_is_its_own_mean():
    assert compute_wgt_circular_mean([123.75], _cum(2.0)) == pytest.approx(123.75)


# --------------------------------------------------------------------------- #
# range and degenerate inputs
# --------------------------------------------------------------------------- #

def test_the_result_stays_strictly_inside_the_half_open_range():
    """A resultant a hair clockwise of north: (-1e-14) % 360 rounds to 360.0."""
    out = compute_wgt_circular_mean([350.0, 10.0], _cum(1.0, 1.0))
    assert 0.0 <= out < 360.0
    assert out == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize('values, weights', [
    ([], [0.0]),                       # no legs at all
    ([45.0], _cum(0.0)),               # a voyage of zero duration
    ([45.0, 90.0], _cum(0.0, 0.0)),    # ... with more than one leg
])
def test_a_voyage_with_no_duration_has_no_mean_course(values, weights):
    """NaN, matching compute_wgt_mean's division by wgt_list[-1] == 0."""
    assert np.isnan(compute_wgt_circular_mean(values, weights))


# --------------------------------------------------------------------------- #
# the wiring -- that get_envFieldStats actually reaches for the circular mean
# --------------------------------------------------------------------------- #

def _env_fields_info(COG, HDG, cumTime):
    """A minimal voyage: every column get_envFieldStats unpacks, unused ones blank.

    A real voyage plan carries a trailing 'NaN' sentinel on every per-leg
    column (`_d_Tracce/voyageplan.py`), which `remove_values_from_list` strips,
    so the shape here is the shape the pipeline hands over.
    """
    blank = ['NaN'] * (len(cumTime) - 1) + ['NaN']
    info = {key: list(blank) for key in (
        'SOG', 'delta', 'w_cross', 'w_parall', 'crtMagn', 'psi_w', 'gamma_w',
        'delta_w', 'Hs', 'psi_a', 'gamma_a', 'delta_a', 'wind_magn', 'psi_i',
        'gamma_i', 'delta_i')}
    info.update(COG=list(COG) + ['NaN'], HDG=list(HDG) + ['NaN'], cumTime=cumTime)
    return info


def test_COGAvg_and_HDGAvg_are_circular_means_not_linear_ones():
    """The Tyrrhenian case: due-north legs must not drag the mean course down.

    COG holds a due-north leg written as 0; HDG is the same route with the
    signed drift correction applied, which is what used to write -0.53 there.
    """
    from Utilita.envField_utils import get_envFieldStats

    COG = [0.0, 350.0, 340.0]
    HDG = [-0.5, 349.0, 341.0]          # as the unwrapped sum used to write it
    cumTime = _cum(1.0, 1.0, 1.0)

    stats = get_envFieldStats(_env_fields_info(COG, HDG, cumTime))

    assert stats['COGAvg'] == pytest.approx(
        compute_wgt_circular_mean(COG, cumTime), abs=1e-9)
    assert stats['HDGAvg'] == pytest.approx(
        compute_wgt_circular_mean(HDG, cumTime), abs=1e-9)
    # both sit just west of north, where the legs actually point -- a linear
    # mean of the same COG lands at 230, which is south-west
    assert stats['COGAvg'] > 340.0
    assert stats['HDGAvg'] > 340.0
    assert compute_wgt_mean(np.array(COG), cumTime) == pytest.approx(230.0)


def test_HDGAvg_is_the_same_whether_HDG_was_wrapped_or_not():
    """Pins the two fixes together: wrapping HDG must not move the average."""
    from Utilita.envField_utils import get_envFieldStats

    HDG = [-0.5, 349.0, 341.0]
    cumTime = _cum(1.0, 1.0, 1.0)
    COG = [0.0, 350.0, 340.0]

    unwrapped = get_envFieldStats(_env_fields_info(COG, HDG, cumTime))['HDGAvg']
    wrapped = get_envFieldStats(
        _env_fields_info(COG, list(np.array(HDG) % 360), cumTime))['HDGAvg']
    assert unwrapped == pytest.approx(wrapped, abs=1e-9)
