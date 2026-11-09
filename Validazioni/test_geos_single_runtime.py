"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

There is exactly one GEOS in this process, and this is what says so.

`Shapely==1.8.4` is a repaired wheel carrying its own GEOS 3.10.3, and it
reaches that library by two independent routes:

  * its compiled extensions -- `speedups/_speedups` and `vectorized/
    _vectorized` -- name the bundled copy in their import table, under the
    hash-mangled file name the wheel repair tool gave it
    (`Shapely.libs/geos_c-68c11f36....dll`, `shapely/.dylibs/
    libgeos_c.1.16.1.dylib`). They can call nothing else. Speedups are
    enabled by default, so every geometry is CONSTRUCTED there;
  * `shapely/geos.py` builds the ctypes proxy `lgeos` -- the one
    `shapely.predicates`, `shapely.topology`, `shapely.prepared` and
    `shapely.ops` go through -- by a separate search, and its win32 branch
    prefers `%CONDA_PREFIX%\\Library\\bin\\geos_c.dll` whenever that file
    exists.

When a conda env supplies that second DLL, the two routes end at two
independently loaded GEOS C++ runtimes. Different base names, so the Windows
loader cannot merge them; construction succeeds and then the first predicate
dereferences an object belonging to the other library's heap and vtable. The
whole suite shows it at once: 18 failures across `test_gui_basemap.py`,
`test_mapBase_clip.py`, `test_netCDF_generator_masked_inputs.py` and
`test_plot_graph_forbidden.py`, every one an
`OSError: exception: access violation`, and a `PreparedGeometry.__del__`
unraisable warning from the garbage collector as an aftershock.

Pinning conda's geos to the wheel's version does not fix it -- `geos=3.10.6`
sat in `visir-venv.yaml` for exactly that reason and changed nothing, because
the fault is two runtimes, not two versions. The fix is that no conda package
may put a `geos_c` next to the interpreter at all; see the note at the top of
`visir-venv.yaml`. macOS never showed the bug: its branch globs
`shapely/.dylibs/` BEFORE the conda check, so both routes already agreed.

This module is the standing guard on that invariant. It is deliberately cheap
and import-only, in the manner of `test_encoding_is_declared.py` and
`test_suite_is_hermetic.py`: it checks the environment the suite is running
in, not any VISIR code.
"""
import glob
import os
import sys

import numpy as np
import pytest

import shapely
import shapely.geos
from shapely import affinity
from shapely.geometry import Point, box
from shapely.ops import unary_union
from shapely.prepared import prep


def _shapely_root():
    """The directory shapely itself lives in."""
    return os.path.dirname(os.path.abspath(shapely.__file__))


def _bundled_geos():
    """Paths of the GEOS the wheel carries, if this is a repaired wheel.

    Windows repair puts it in a sibling `Shapely.libs/`; macOS and Linux
    repair put it inside the package, in `.dylibs/` or `.libs/`.
    """
    root = _shapely_root()
    patterns = (os.path.join(root, os.pardir, 'Shapely.libs', 'geos*.dll'),
                os.path.join(root, '.dylibs', '*geos*.dylib'),
                os.path.join(root, '.libs', '*geos*.so*'))
    found = []
    for pattern in patterns:
        found.extend(glob.glob(os.path.abspath(pattern)))
    return sorted(found)


def _diagnosis():
    """Everything a reader needs, appended to whichever assertion fires."""
    try:
        import shapely.speedups as speedups
        speedups_state = f'available={speedups.available} enabled={speedups.enabled}'
    except Exception as exc:                                   # pragma: no cover
        speedups_state = f'<import failed: {exc}>'

    lgeos = getattr(shapely.geos, '_lgeos', None)
    return (
        f'\n    shapely            {shapely.__version__} at {_shapely_root()}'
        f'\n    geos_version       {getattr(shapely.geos, "geos_version_string", "?")}'
        f'\n    lgeos (ctypes)     {getattr(lgeos, "_name", "<none>")}'
        f'\n    bundled in wheel   {_bundled_geos() or "<none: not a repaired wheel>"}'
        f'\n    speedups           {speedups_state}'
        f'\n    sys.prefix         {sys.prefix}'
    )


_REMEDY = (
    'Remove whatever put a `geos_c` alongside the interpreter: nothing in the '
    'conda block of visir-venv.yaml may depend on `geos`, directly or '
    'transitively (conda `cartopy` does, through its own `shapely` -- that is '
    'why cartopy is pinned in the pip block instead). Editing the yaml is not '
    'enough for an env that already exists; recreate it with '
    '`conda env remove -n visir-venv && conda env create -f visir-venv.yaml`.'
)


def test_the_ctypes_proxy_uses_the_geos_the_wheel_carries():
    """`lgeos` must be the same library the compiled extensions link.

    This is the invariant stated directly, and it is the one that actually
    fails on a mis-built Windows env -- before any geometry is touched, so it
    reports a path instead of an access violation.
    """
    bundled = _bundled_geos()
    if not bundled:
        pytest.skip('shapely was not installed from a repaired wheel, so it has '
                    'only one GEOS to find and the two-runtime split cannot arise')

    lgeos = getattr(shapely.geos, '_lgeos', None)
    if lgeos is None:                                          # pragma: no cover
        pytest.skip('shapely 2.x has no ctypes proxy: one GEOS by construction')

    loaded = os.path.abspath(str(getattr(lgeos, '_name', '')))
    root = _shapely_root()
    inside = os.path.commonpath([loaded, root]) == root if loaded else False
    # `Shapely.libs/` is a sibling of the package, not a child of it.
    sibling = os.path.dirname(root)
    inside = inside or (loaded and os.path.dirname(loaded)
                        == os.path.join(sibling, 'Shapely.libs'))

    assert inside, (
        f'shapely is driving a GEOS that its own compiled extensions cannot '
        f'call: two GEOS runtimes in one process, which faults with '
        f'`OSError: exception: access violation` on the first predicate. '
        f'{_REMEDY}{_diagnosis()}'
    )


def test_a_geometry_built_by_the_speedups_survives_every_geos_call():
    """Construct, then operate -- the exact sequence the split breaks.

    One assertion per call, so a broken env names the first route that
    faults rather than dumping a C traceback over the whole session.
    """
    a, b = box(0.0, 0.0, 1.0, 1.0), box(0.5, 0.5, 2.0, 2.0)

    assert a.intersects(b) is True, f'predicates{_diagnosis()}'
    assert a.intersection(b).area == pytest.approx(0.25), f'topology{_diagnosis()}'
    assert unary_union([a, b]).area == pytest.approx(3.0), f'ops{_diagnosis()}'
    assert prep(a).contains(Point(0.5, 0.5)) is True, f'prepared{_diagnosis()}'
    assert a.buffer(0).area == pytest.approx(1.0), f'buffer{_diagnosis()}'
    assert a.simplify(0.0).equals(a) is True, f'simplify/equals{_diagnosis()}'
    assert a.bounds == pytest.approx((0.0, 0.0, 1.0, 1.0)), f'bounds{_diagnosis()}'
    assert affinity.translate(a, xoff=1.0).bounds == pytest.approx(
        (1.0, 0.0, 2.0, 1.0)), f'affinity{_diagnosis()}'


def test_the_vectorized_extension_agrees_with_the_proxy():
    """`shapely.vectorized` is the one compiled extension VISIR calls directly.

    `_e_Visualizzazioni/netCDF_generator.py:355` runs it once per isochrone
    band, and it reaches GEOS by BOTH routes at once -- the extension's own
    import table, and `shapely.prepared.prep` underneath -- so it is the
    single most sensitive call in the codebase to the split.
    """
    vectorized = pytest.importorskip('shapely.vectorized')

    square = box(0.0, 0.0, 1.0, 1.0)
    axis = np.array([0.25, 0.50, 0.75])
    X, Y = np.meshgrid(axis, axis)

    assert vectorized.contains(square, X, Y).sum() == 9, (
        f'shapely.vectorized disagrees with the ctypes proxy{_diagnosis()}')
