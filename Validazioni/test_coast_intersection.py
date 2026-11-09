"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for the geometric intersection primitives that gate graph
edge creation in _a_Grafi.

Covers:
  - `_a_Grafi.check_intersect.intersection`  — polyline ↔ polyline crossings
  - `_a_Grafi.coast_intersection.check_edge` — high-level allowed/forbidden
    decision for a single graph edge against a pseudo-coastline
  - small helpers (`get_coastP_dict_key`, `get_nodes_coords_list`)

The tests use hand-crafted geometries so they do not depend on any
namelist, bathymetry netCDF, or projection.
"""
from types import SimpleNamespace

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.spatial import KDTree as KDT

from _a_Grafi.check_intersect import intersection
from _a_Grafi.coast_intersection import (
    check_edge,
    get_coastP_dict_key,
    get_nodes_coords_list,
)


# --------------------------------------------------------------------------- #
# intersection(x1, y1, x2, y2)  — polyline ↔ polyline
# --------------------------------------------------------------------------- #

def _arr(*v):
    return np.asarray(v, dtype=float)


def test_intersection_two_crossing_segments():
    # (0,0)->(1,1) crosses (0,1)->(1,0) at (0.5, 0.5)
    x, y = intersection(_arr(0, 1), _arr(0, 1), _arr(0, 1), _arr(1, 0))
    assert len(x) == 1
    assert np.isclose(x[0], 0.5, atol=1e-9)
    assert np.isclose(y[0], 0.5, atol=1e-9)


def test_intersection_parallel_segments_returns_empty():
    x, y = intersection(_arr(0, 1), _arr(0, 0), _arr(0, 1), _arr(1, 1))
    assert len(x) == 0
    assert len(y) == 0


def test_intersection_far_apart_returns_empty():
    # bounding-box prune should reject these without any solve
    x, y = intersection(_arr(0, 1), _arr(0, 1), _arr(100, 101), _arr(100, 101))
    assert len(x) == 0


def test_intersection_collinear_touching_endpoints_returns_empty():
    # Singular linear system -> NaN solution -> filtered out by t in [0,1]
    # This pins current (well-defined) behaviour: collinear segments that
    # share only an endpoint are NOT reported as a crossing.
    x, y = intersection(_arr(0, 1), _arr(0, 1), _arr(1, 2), _arr(1, 2))
    assert len(x) == 0


def test_intersection_polyline_crosses_twice():
    # Triangular wave (0,0)->(1,1)->(2,0) crosses horizontal y=0.5 twice
    x, y = intersection(_arr(0, 1, 2), _arr(0, 1, 0), _arr(0, 2), _arr(0.5, 0.5))
    assert len(x) == 2
    assert np.allclose(sorted(x), [0.5, 1.5], atol=1e-9)
    assert np.allclose(y, [0.5, 0.5], atol=1e-9)


def test_intersection_symmetry_xy_swap():
    # intersection(A, B) == intersection(B, A) on the resulting point set
    x1, y1 = _arr(0, 1), _arr(0, 1)
    x2, y2 = _arr(0, 1), _arr(1, 0)
    xa, ya = intersection(x1, y1, x2, y2)
    xb, yb = intersection(x2, y2, x1, y1)
    assert np.allclose(sorted(xa), sorted(xb), atol=1e-9)
    assert np.allclose(sorted(ya), sorted(yb), atol=1e-9)


# --------------------------------------------------------------------------- #
# check_edge — high-level coast-intersection gate
# --------------------------------------------------------------------------- #

def _make_vertical_coast(x=0.5, y0=0.0, y1=1.0):
    """Build a minimal (coast, coastP_dict, kdt) triple for a vertical coast."""
    verts = np.array([[x, y0], [x, y1]])
    coast = [MplPath(verts)]
    kdt = KDT(verts)
    coastP_dict = {get_coastP_dict_key(v): [0] for v in verts}
    return coast, coastP_dict, kdt


def test_check_edge_crossing_returns_False():
    coast, cdict, kdt = _make_vertical_coast()
    # Edge from (0, 0.5) to (1, 0.5) crosses the vertical coast at x=0.5
    edge_x = np.array([0.0, 1.0])
    edge_y = np.array([0.5, 0.5])
    assert check_edge(edge_y, edge_x, coast, cdict, kdt) is False


def test_check_edge_far_from_coast_returns_True():
    coast, cdict, kdt = _make_vertical_coast()
    # Edge far above coast extent
    edge_x = np.array([0.0, 1.0])
    edge_y = np.array([5.0, 5.0])
    assert check_edge(edge_y, edge_x, coast, cdict, kdt) is True


def test_check_edge_minCoastDist_rejects_close_edges():
    # An edge close to but not crossing the coast must be rejected when
    # minCoastDist > 0 and the edge sampling finds a coast point within tol.
    coast, cdict, kdt = _make_vertical_coast(x=0.5)
    # Edge from (0.6, 0) to (0.6, 1) — parallel, 0.1 away from coast.
    edge_x = np.array([0.6, 0.6])
    edge_y = np.array([0.0, 1.0])
    # minCoastDist = 0.2 → coast points lie within 0.2 of midpoints → reject
    assert check_edge(edge_y, edge_x, coast, cdict, kdt, minCoastDist=0.2) is False
    # minCoastDist = 0.01 → coast points lie outside tolerance → accept
    assert check_edge(edge_y, edge_x, coast, cdict, kdt, minCoastDist=0.01) is True


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #

def test_get_coastP_dict_key_truncates_below_its_precision():
    """The key is a memoisation key for the per-coast-point intersection
    cache, so the contract is that float noise must NOT split one coast point
    into two entries: anything below the 10th decimal has to collapse.

    Asserting only that the same input yields the same string would pass for
    any pure format expression and would not see a precision change.
    """
    p = [1.2345678912, 2.3456789123]
    noise = [p[0] + 1e-13, p[1] - 1e-13]

    assert get_coastP_dict_key(noise) == get_coastP_dict_key(p), \
        'sub-precision noise must not create a second cache entry'
    # ... while a difference the format can represent must still separate them.
    assert get_coastP_dict_key([p[0] + 1e-9, p[1]]) != get_coastP_dict_key(p)
    assert get_coastP_dict_key(p).count('_') == 1


def test_get_nodes_coords_list_row_major_over_y_then_x():
    nodes = SimpleNamespace(x=np.array([0.0, 1.0, 2.0]),
                            y=np.array([10.0, 20.0]))
    coords = get_nodes_coords_list(nodes)
    # Order is: outer loop over y, inner loop over x
    assert coords == [
        (0.0, 10.0), (1.0, 10.0), (2.0, 10.0),
        (0.0, 20.0), (1.0, 20.0), (2.0, 20.0),
    ]
