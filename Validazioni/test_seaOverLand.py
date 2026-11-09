"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for Utilita/seaOverLand.py.

`seaoverland` extrapolates a 2-D masked grid one ring of cells per
iteration so that bilinear interpolation works close to the coastline.
These tests pin the current behaviour without exercising any netCDF
input — the algorithm is a pure NumPy routine.

Covered:
  - non-masked input passes through unchanged
  - single sea cell at the centre fills its 8-neighborhood in 1 iter
  - boundary ring is never written (documented limitation)
  - copy=True does not mutate the input
  - copy=False mutates in place
  - fully-masked input stays fully masked
"""
import numpy as np

from Utilita.seaOverLand import seaoverland


def test_unmasked_array_passes_through():
    plain = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = seaoverland(plain, iterations=1, copy=True)
    # A plain ndarray (not masked) returns unchanged
    assert np.array_equal(plain, out)


def test_single_sea_cell_fills_eight_neighbours_in_one_iter():
    data = np.ma.masked_all((5, 5))
    data[2, 2] = 10.0
    out = seaoverland(data, iterations=1, copy=True)
    # The 3x3 ring around (2, 2) must be filled with 10.0
    inner = out[1:4, 1:4]
    assert not np.any(np.ma.getmaskarray(inner))
    assert np.all(inner == 10.0)


def test_outer_boundary_never_filled():
    # Boundary cells (row/col 0 and -1) are excluded by the [1:-1, 1:-1] view.
    # No matter how many iterations, they stay masked when not initially set.
    data = np.ma.masked_all((5, 5))
    data[2, 2] = 7.0
    out = seaoverland(data, iterations=10, copy=True)
    assert np.ma.getmaskarray(out)[0, :].all()
    assert np.ma.getmaskarray(out)[-1, :].all()
    assert np.ma.getmaskarray(out)[:, 0].all()
    assert np.ma.getmaskarray(out)[:, -1].all()


def test_copy_true_does_not_mutate_input():
    data = np.ma.masked_all((5, 5))
    data[2, 2] = 3.14
    mask_before = data.mask.copy()
    _ = seaoverland(data, iterations=1, copy=True)
    # Input mask unchanged
    assert np.array_equal(data.mask, mask_before)


def test_copy_false_mutates_in_place():
    data = np.ma.masked_all((5, 5))
    data[2, 2] = 3.14
    out = seaoverland(data, iterations=1, copy=False)
    # Output IS the input (same object) and the central ring is now unmasked
    assert out is data
    assert not np.ma.getmaskarray(data)[2, 1]
    assert data[2, 1] == 3.14


def test_fully_masked_stays_fully_masked():
    data = np.ma.masked_all((4, 4))
    out = seaoverland(data, iterations=3, copy=True)
    # Nothing to spread from → mask must stay fully True
    assert np.ma.getmaskarray(out).all()


def test_averages_multiple_neighbours():
    # Two known sea cells should average where their fill regions overlap.
    data = np.ma.masked_all((5, 5))
    data[2, 1] = 2.0
    data[2, 3] = 4.0
    out = seaoverland(data, iterations=1, copy=True)
    # Cell (2, 2) sees both (2, 1)=2 and (2, 3)=4 among its 8 neighbours.
    # The mean over the non-masked neighbours must be (2+4)/2 = 3.0.
    assert np.isclose(out[2, 2], 3.0, atol=1e-9)


def test_iterations_expand_one_ring_per_step():
    # Place a single point near the centre of a large grid; count the
    # unmasked cells. Each iteration grows the unmasked region by (at most)
    # one ring → expected count grows like (2k+1)**2 for k iterations.
    data = np.ma.masked_all((11, 11))
    data[5, 5] = 1.0

    out1 = seaoverland(data, iterations=1, copy=True)
    out2 = seaoverland(data, iterations=2, copy=True)

    n1 = (~np.ma.getmaskarray(out1)).sum()
    n2 = (~np.ma.getmaskarray(out2)).sum()
    # Strictly more cells filled after 2 iterations than after 1
    assert n2 > n1
    # Upper bound: (2*1+1)**2 = 9 for one iteration, (2*2+1)**2 = 25 for two
    assert n1 <= 9
    assert n2 <= 25
