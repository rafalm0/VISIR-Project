"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for _c_Pesi/make_edge_weights.py and _c_Pesi/Pesi_analytic.py.

`edge_weight` turns a vessel response into the two arrays the graph search
actually consumes -- `sh_delay` (transit time per edge and timestep) and
`sh_CO2t` (emissions per edge and timestep). It encodes, from GMD-2023:

    Eq. 18   |omega_cross| <= F          the cross-flow condition
    Eq. 1/8  SOG = omega_parall + sqrt(F^2 - omega_cross^2)
    Eq. 9    SOG < 0  ->  NaN            edge unavailable for sailing
    Eq. 12   sh_delay = edge_length / SOG

A wrong sign or a dropped mask here does not crash: it produces a route that
looks plausible and is wrong. The only file it reads is the graph's
edgeLengths.npz, which these tests write into tmp_path.
"""
import numpy as np
import pytest
from munch import munchify

from _c_Pesi import Pesi_analytic, make_edge_weights
from _c_Pesi.Pesi_analytic import analytic_response
from _c_Pesi.make_edge_weights import edge_weight


CO2_CONV_FACTOR = 5.39e-04     # __data/constants.yaml physics.CO2_convFactor


@pytest.fixture
def graph_with_edge_lengths(tmp_path, monkeypatch):
    """Install a stub graph product and return its edge lengths."""
    lengths = np.array([10.0, 20.0, 30.0])
    graph_dir = tmp_path / 'stub_graph'
    graph_dir.mkdir()
    np.savez(graph_dir / 'edgeLengths.npz', edges_lengths=lengths)

    monkeypatch.setattr(make_edge_weights, 'get_path',
                        lambda key: str(tmp_path) + '/')
    monkeypatch.setattr(make_edge_weights, 'get_extended_graph_name',
                        lambda name: 'stub_graph')
    return lengths


def _namelist(current=0, stokes=0, vessel='StubBoat'):
    return munchify({
        'graph': 'stub_graph',
        'forcing': {'current': current, 'stokes': stokes},
        'vessel': vessel,
    })


def _col(values):
    """A single-timestep column of per-edge values."""
    return np.array(values, dtype=float).reshape(-1, 1)


# --------------------------------------------------------------------------- #
# No current, no stokes: SOG is the still-water speed
# --------------------------------------------------------------------------- #

def test_without_drift_sog_is_the_ship_speed(graph_with_edge_lengths):
    lengths = graph_with_edge_lengths
    F = _col([10.0, 20.0, 30.0])

    SOG, sh_delay, sh_CO2t, CO2_rate = edge_weight(
        _namelist(), F, _col([0.0] * 3), _col([0.0] * 3), _col([1.0] * 3))

    assert SOG.ravel() == pytest.approx([10.0, 20.0, 30.0])
    # Eq. 12: every edge takes exactly one hour here
    assert sh_delay.ravel() == pytest.approx(lengths / np.array([10., 20., 30.]))
    assert sh_CO2t.ravel() == pytest.approx(sh_delay.ravel())


# --------------------------------------------------------------------------- #
# Eq. 1/8 and Eq. 18: drift is superposed, cross flow is bounded by the thrust
# --------------------------------------------------------------------------- #

def test_drift_is_superposed_on_the_ship_speed(graph_with_edge_lengths):
    lengths = graph_with_edge_lengths
    F = _col([10.0, 10.0, 10.0])
    omega_cross = _col([6.0, 0.0, 8.0])
    omega_parall = _col([1.0, 2.0, -3.0])

    SOG, sh_delay, _, _ = edge_weight(
        _namelist(current=1), F, omega_parall, omega_cross, _col([1.0] * 3))

    # 1 + sqrt(100-36)=9 ; 2 + sqrt(100)=12 ; -3 + sqrt(100-64)=3
    assert SOG.ravel() == pytest.approx([9.0, 12.0, 3.0])
    assert sh_delay.ravel() == pytest.approx(lengths / np.array([9., 12., 3.]))


def test_cross_flow_stronger_than_the_thrust_masks_the_edge(
        graph_with_edge_lengths):
    """Eq. 18: |omega_cross| > F leaves SOG (and hence the delay) NaN."""
    F = _col([10.0, 10.0, 10.0])
    omega_cross = _col([11.0, 4.0, 0.0])
    omega_parall = _col([0.0, 0.0, 0.0])

    SOG, sh_delay, _, _ = edge_weight(
        _namelist(current=1), F, omega_parall, omega_cross, _col([1.0] * 3))

    assert np.isnan(SOG[0][0])
    assert np.isnan(sh_delay[0][0])
    assert np.isfinite(SOG[1][0])


def test_cross_flow_exactly_equal_to_the_thrust_is_allowed(
        graph_with_edge_lengths):
    """The condition is `<=`, so the boundary case still yields a route."""
    SOG, _, _, _ = edge_weight(
        _namelist(current=1), _col([10.0]), _col([2.0]), _col([10.0]),
        _col([1.0]))

    assert SOG[0][0] == pytest.approx(2.0)


def test_negative_speed_over_ground_is_masked(graph_with_edge_lengths):
    """Eq. 9: a vessel pushed backwards cannot use the edge."""
    SOG, sh_delay, _, _ = edge_weight(
        _namelist(current=1), _col([10.0]), _col([-11.0]), _col([0.0]),
        _col([1.0]))

    assert np.isnan(SOG[0][0])
    assert np.isnan(sh_delay[0][0])


def test_stokes_drift_alone_also_enables_the_superposition_branch(
        graph_with_edge_lengths):
    SOG, _, _, _ = edge_weight(
        _namelist(stokes=1), _col([10.0]), _col([1.0]), _col([6.0]),
        _col([1.0]))

    assert SOG[0][0] == pytest.approx(9.0)


# --------------------------------------------------------------------------- #
# Emissions
# --------------------------------------------------------------------------- #

def test_emissions_are_the_rate_times_the_transit_time(
        graph_with_edge_lengths):
    lengths = graph_with_edge_lengths
    CO2_rate = _col([2.0, 3.0, 4.0])

    _, sh_delay, sh_CO2t, returned_rate = edge_weight(
        _namelist(), _col([10.0, 10.0, 10.0]), _col([0.0] * 3),
        _col([0.0] * 3), CO2_rate)

    assert sh_CO2t.ravel() == pytest.approx(
        (CO2_rate * sh_delay).ravel())
    assert returned_rate.ravel() == pytest.approx(CO2_rate.ravel())


def test_visir1_markopolo_overrides_the_emission_rate(
        graph_with_edge_lengths):
    """That vessel's CO2 rate is a cubic law in the still-water speed."""
    F = _col([10.0, 12.0, 14.0])

    _, sh_delay, sh_CO2t, CO2_rate = edge_weight(
        _namelist(vessel='VISIR1_MarkoPolo'), F, _col([0.0] * 3),
        _col([0.0] * 3), _col([999.0] * 3))

    assert CO2_rate.ravel() == pytest.approx(
        CO2_CONV_FACTOR * F.ravel() ** 3)
    assert sh_CO2t.ravel() == pytest.approx(
        (CO2_rate * sh_delay).ravel())


def test_other_vessels_keep_the_supplied_rate(graph_with_edge_lengths):
    supplied = _col([7.0, 7.0, 7.0])

    _, _, _, CO2_rate = edge_weight(
        _namelist(vessel='VISIR1_MIT'), _col([10.0] * 3), _col([0.0] * 3),
        _col([0.0] * 3), supplied)

    assert CO2_rate.ravel() == pytest.approx(supplied.ravel())


# --------------------------------------------------------------------------- #
# Shape handling
# --------------------------------------------------------------------------- #

def test_one_dimensional_input_is_promoted_to_a_single_timestep_column(
        graph_with_edge_lengths):
    lengths = graph_with_edge_lengths
    F = np.array([10.0, 20.0, 30.0])

    _, sh_delay, sh_CO2t, _ = edge_weight(
        _namelist(), F, np.zeros(3), np.zeros(3), np.ones(3))

    assert sh_delay.shape == (3, 1)
    assert sh_CO2t.shape == (3, 1)
    assert sh_delay.ravel() == pytest.approx(lengths / F)


def test_multiple_timesteps_are_preserved(graph_with_edge_lengths):
    lengths = graph_with_edge_lengths
    F = np.array([[10.0, 20.0], [10.0, 20.0], [10.0, 20.0]])

    _, sh_delay, _, _ = edge_weight(
        _namelist(), F, np.zeros((3, 2)), np.zeros((3, 2)), np.ones((3, 2)))

    assert sh_delay.shape == (3, 2)
    # Eq. 12 applies column-wise, with the edge length broadcast across time
    assert sh_delay[:, 0] == pytest.approx(lengths / 10.0)
    assert sh_delay[:, 1] == pytest.approx(lengths / 20.0)


def test_speed_array_is_mutated_in_place_without_drift(
        graph_with_edge_lengths):
    """Without current/stokes, SOG *is* the caller's F array, not a copy.

    The Eq. 9 mask therefore writes NaN into the caller's vessel response.
    Pinned as-is; see LATENT_BUGS.md (make_edge_weights.py:38).
    """
    F = _col([10.0, -5.0, 3.0])

    SOG, _, _, _ = edge_weight(
        _namelist(), F, _col([0.0] * 3), _col([0.0] * 3), _col([1.0] * 3))

    assert SOG is F
    assert np.isnan(F[1][0])


# --------------------------------------------------------------------------- #
# Pesi_analytic.analytic_response
# --------------------------------------------------------------------------- #

@pytest.fixture
def stub_vessel_namelist(monkeypatch):
    monkeypatch.setattr(
        Pesi_analytic, 'read_namelist',
        lambda name, module: munchify({'engine': {'Vmax_kts': 12.0}}))


def test_analytic_response_for_a_current_benchmark(stub_vessel_namelist):
    curr = {'curr_parall': np.array([[1.0, 2.0]]),
            'curr_cross': np.array([[3.0, 4.0]])}
    namelist = munchify({'vessel': 'Stub',
                         'forcing': {'wind': 0, 'current': 1}})

    F, omega_parall, omega_cross, CO2_rate, delta = analytic_response(
        namelist, None, curr, None, None)

    assert F == pytest.approx(np.full((1, 2), 12.0))
    assert omega_parall == pytest.approx(curr['curr_parall'])
    assert omega_cross == pytest.approx(curr['curr_cross'])
    assert np.isnan(CO2_rate)
    assert delta == pytest.approx(np.zeros((1, 2)))


def test_analytic_response_for_a_wind_benchmark_is_not_implemented(
        stub_vessel_namelist):
    """The wind branch is a stub: F is NaN and the drift is zero."""
    namelist = munchify({'vessel': 'Stub',
                         'forcing': {'wind': 1, 'current': 0}})

    F, omega_parall, omega_cross, _, delta = analytic_response(
        namelist, None, None, None, None)

    assert np.isnan(F)
    assert omega_parall == pytest.approx(0.0)
    assert omega_cross == pytest.approx(0.0)
    assert delta == pytest.approx(0.0)


def test_analytic_response_reports_a_missing_vessel_namelist(monkeypatch):
    def _boom(name, module):
        raise FileNotFoundError('no such namelist')
    monkeypatch.setattr(Pesi_analytic, 'read_namelist', _boom)
    namelist = munchify({'vessel': 'Missing',
                         'forcing': {'wind': 0, 'current': 1}})

    with pytest.raises(Exception, match='Error reading vessel namelist'):
        analytic_response(namelist, None, None, None, None)


def test_analytic_response_reports_an_unsupported_forcing(stub_vessel_namelist):
    """Neither wind nor current leaves the response undefined.

    The failure escapes as a bare UnboundLocalError rather than through the
    'Error computing analytic response' wrapper, because `delta =
    np.zeros_like(F)` sits outside the guarded block. Pinned as-is; see
    LATENT_BUGS.md section 6 (Pesi_analytic.py:37).
    """
    namelist = munchify({'vessel': 'Stub',
                         'forcing': {'wind': 0, 'current': 0}})

    with pytest.raises(UnboundLocalError):
        analytic_response(namelist, None, None, None, None)
