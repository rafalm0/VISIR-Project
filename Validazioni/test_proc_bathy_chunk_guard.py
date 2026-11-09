"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

A bathymetry read costs one chunk, not one window -- and this says so out loud.

`MED_BS_EMODNET2020_s27.4n48.5w-9.e45.nc` shipped with `elevation` stored as a
SINGLE zlib chunk spanning the whole (1, 14166, 47418) array: 2.50 GiB. HDF5
has to inflate a chunk in full before it can return any element of it, so the
Tyrrhenian window -- 3020 x 7507 points, a fraction of the file -- cost this,
measured on macOS:

                        two-step read          pushed-down read
                        `var[0][la, lo]`       `var[0, la, lo]`
    one 2.50 GiB chunk  16.4 s  5.02 GiB       8.1 s  4.67 GiB
    512 x 512 chunks     9.8 s  4.41 GiB       0.5 s  0.35 GiB

The Windows box could not make the 5 GiB allocation, and netCDF reported it as
a bare `NetCDF: HDF error` under `Error in edges_definition()` -- naming
neither the file nor the reason, because `load_bathy` guards the `Dataset()`
open while the fault is in the variable read.

Note that neither half of the fix is sufficient alone; only the diagonal is
cheap. `cut_bathy` now does the read in one indexing operation so netCDF4
pushes the window down to HDF5, and the shipped file has been re-chunked. This
module pins the third part: the warning that tells the next person which of
the two they are missing, before the allocation fails.

Companion guard: `test_geos_single_runtime.py`, the other environment-shaped
Windows trap.
"""
import numpy as np
import pytest

netCDF4 = pytest.importorskip('netCDF4')

from _a_Grafi.proc_bathy import _MAX_SANE_CHUNK_BYTES, _warn_on_pathological_chunking


def _write(path, chunksizes, zlib=True, lat=64, lon=64):
    """A minimal (time, lat, lon) elevation file with the chunking asked for."""
    with netCDF4.Dataset(path, 'w') as ds:
        ds.createDimension('time', 1)
        ds.createDimension('lat', lat)
        ds.createDimension('lon', lon)
        var = ds.createVariable('elevation', 'f4', ('time', 'lat', 'lon'),
                                zlib=zlib,
                                contiguous=(chunksizes is None and not zlib),
                                chunksizes=chunksizes)
        var[0] = np.zeros((lat, lon), dtype='f4')
    return path


def _chunking_of(path):
    ds = netCDF4.Dataset(path)
    return ds, ds.variables['elevation']


def test_a_sensibly_chunked_file_says_nothing(tmp_path, capsys):
    path = _write(str(tmp_path / 'fine.nc'), chunksizes=(1, 32, 32))
    ds, var = _chunking_of(path)
    try:
        _warn_on_pathological_chunking(var, 'fine.nc')
    finally:
        ds.close()
    assert capsys.readouterr().out == ''


def test_a_contiguous_netcdf3_file_is_exempt(tmp_path, capsys):
    """netCDF-3 is neither chunked nor compressed: a slice reads its own bytes.

    This is the shipped GEBCO layout. netCDF4 spells "not chunked" two
    different ways -- `None` for a netCDF-3 variable and the string
    `'contiguous'` for an uncompressed netCDF-4 one -- and the guard has to
    let both through, which it does by testing for `list` rather than against
    either spelling.
    """
    path = str(tmp_path / 'classic.nc')
    with netCDF4.Dataset(path, 'w', format='NETCDF3_CLASSIC') as ds:
        ds.createDimension('lat', 32)
        ds.createDimension('lon', 32)
        ds.createVariable('elevation', 'i2', ('lat', 'lon'))[:] = 0
    ds, var = _chunking_of(path)
    try:
        assert var.chunking() in (None, 'contiguous')
        _warn_on_pathological_chunking(var, 'classic.nc')
    finally:
        ds.close()
    assert capsys.readouterr().out == ''


def test_one_oversized_chunk_is_reported_with_its_size_and_the_remedy(tmp_path,
                                                                      capsys):
    """The shipped EMODnet layout in miniature: one chunk covering everything.

    A real 2.50 GiB chunk cannot be written in a unit test, so the threshold is
    lowered instead -- the arithmetic and the message are what is under test.
    """
    path = _write(str(tmp_path / 'one_chunk.nc'), chunksizes=(1, 64, 64))
    ds, var = _chunking_of(path)
    try:
        assert var.chunking() == [1, 64, 64]
        _warn_on_pathological_chunking(var, 'one_chunk.nc')
        assert capsys.readouterr().out == '', 'still under the real threshold'

        import _a_Grafi.proc_bathy as pb
        original = pb._MAX_SANE_CHUNK_BYTES
        pb._MAX_SANE_CHUNK_BYTES = 1024          # 64*64*4 = 16 KiB is now "too big"
        try:
            pb._warn_on_pathological_chunking(var, 'one_chunk.nc')
        finally:
            pb._MAX_SANE_CHUNK_BYTES = original
    finally:
        ds.close()

    said = capsys.readouterr().out
    assert '[WARNING]' in said
    assert 'one_chunk.nc' in said, 'the file has to be named or it is not actionable'
    assert 'elevation' in said
    assert '[1, 64, 64]' in said, 'the actual chunk shape belongs in the message'
    assert 'nccopy' in said, 'the remedy has to be in the message, not in a docstring'


def test_the_threshold_is_the_one_the_shipped_file_broke():
    """256 MiB: generous for a tile, far below where the allocation fails.

    The EMODnet file was 2.50 GiB in one chunk, so it has to trip this by a
    wide margin -- otherwise the guard would have stayed silent on the exact
    file it was written for.
    """
    emodnet_chunk_bytes = 1 * 14166 * 47418 * 4
    assert emodnet_chunk_bytes / 2 ** 30 == pytest.approx(2.50, abs=0.01)
    assert emodnet_chunk_bytes > 9 * _MAX_SANE_CHUNK_BYTES
