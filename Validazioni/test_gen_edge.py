"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for _a_Grafi/gen_edge.py.

The full `edges_definition()` requires a namelist, a bathymetry netCDF
and projection — out of scope for a fast unit test. We focus on the
pure helper `possible_hops(nu, prune_collinear)` that defines the graph
connectivity stencil and is called by every graph build.

These tests pin the current (correct) behaviour:

  * `nu` controls the maximum hop range in both axes.
  * Hops along the negative y-axis are removed.
  * Hops are returned sorted by Euclidean distance.
  * When prune_collinear=True, only one representative per slope is kept,
    so e.g. (0,2) is dropped in favour of (0,1) — same direction.
"""
import numpy as np
import pytest

from _a_Grafi.gen_edge import possible_hops


def test_possible_hops_nu1_no_prune_count():
    # Full square 3x3 neighbourhood minus (0,0) and minus negative-y row
    # = (3*2) hops with j in {0,1}, minus (0,0). Then keep filter:
    # keep = (i>0) | (j!=0). So j=0 keeps only i>0 → (1,0). j=1 keeps all i.
    hops = possible_hops(1, prune_collinear=False, disable_prints=True)
    expected = {(1, 0), (-1, 1), (0, 1), (1, 1)}
    assert {tuple(h) for h in hops} == expected


def test_possible_hops_nu1_pruning_is_a_noop():
    """At nu=1 no collinear pair exists yet, so pruning must leave the stencil
    alone. An over-eager pruner (one that also dropped (1,1)) would satisfy the
    nu=2 test below, which only asserts a subset plus four removals — this is
    what catches it.
    """
    hops = possible_hops(1, prune_collinear=True, disable_prints=True)
    assert {tuple(h) for h in hops} == {(1, 0), (-1, 1), (0, 1), (1, 1)}


def test_possible_hops_nu2_prune_removes_doubles():
    pruned = {tuple(h) for h in possible_hops(2, prune_collinear=True, disable_prints=True)}
    unpruned = {tuple(h) for h in possible_hops(2, prune_collinear=False, disable_prints=True)}
    # Pruning must be a subset of unpruned.
    assert pruned.issubset(unpruned)
    # (2, 0) is collinear with (1, 0); (2, 2) is collinear with (1, 1);
    # (0, 2) is collinear with (0, 1); (-2, 2) is collinear with (-1, 1).
    # All four doubles must be pruned away.
    for h in [(2, 0), (2, 2), (0, 2), (-2, 2)]:
        assert h not in pruned, f'expected {h} pruned but it survived'


def test_possible_hops_sorted_by_distance():
    hops = possible_hops(3, prune_collinear=False, disable_prints=True)
    dists = np.linalg.norm(hops, axis=1)
    # Sorted in non-decreasing order
    assert np.all(np.diff(dists) >= -1e-12)


def test_possible_hops_no_negative_y_component():
    for nu in (1, 2, 3, 4):
        hops = possible_hops(nu, prune_collinear=False, disable_prints=True)
        # j (column index) must be >= 0 — the filter keeps either j>=1 or
        # (j==0 AND i>0); never j<0.
        assert np.all(hops[:, 1] >= 0), f'negative y-hop survived at nu={nu}'


def test_possible_hops_no_zero_vector():
    for nu in (1, 2, 3, 4):
        hops = possible_hops(nu, prune_collinear=False, disable_prints=True)
        assert not np.any((hops[:, 0] == 0) & (hops[:, 1] == 0))


# nu=1 and nu=2 are pinned exactly by the set-equality tests above
@pytest.mark.parametrize('nu', [3, 4])
def test_possible_hops_range_bounded_by_nu(nu):
    hops = possible_hops(nu, prune_collinear=False, disable_prints=True)
    assert hops[:, 0].min() >= -nu
    assert hops[:, 0].max() <= nu
    assert hops[:, 1].max() <= nu


def test_possible_hops_pruned_directions_unique():
    """Each pruned hop must have a unique slope (and (1,0) the +x axis)."""
    hops = possible_hops(4, prune_collinear=True, disable_prints=True)
    slopes = []
    for i, j in hops:
        # +x axis special-cased (j==0): only (1, 0) survives, no slope
        if j == 0:
            slopes.append(np.inf)
        else:
            slopes.append(i / j)
    assert len(set(slopes)) == len(slopes), 'duplicate slope in pruned hops'
