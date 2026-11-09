"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np
import netCDF4 as net

from Utilita.console_logger import eprint, warn_once
from Utilita.pathDefinition import get_path


# A single HDF5 chunk has to be inflated in full before ANY element of it can
# be returned, so an over-large one turns every read into a whole-file read.
# `MED_BS_EMODNET2020_s27.4n48.5w-9.e45.nc` shipped with `elevation` stored as
# ONE 2.50 GiB chunk covering the entire (1, 14166, 47418) array: reading a
# 100x100 window cost 17.8 s and 4.9 GiB of RSS, which a Windows box with less
# memory than that cannot do -- it surfaces as a bare `NetCDF: HDF error`.
# 256 MiB is generous for a bathymetry tile and still well clear of the point
# where the allocation is what fails.
_MAX_SANE_CHUNK_BYTES = 256 * 2 ** 20


def _warn_on_pathological_chunking(var, filename):
    """Warn if one chunk of `var` is too big to inflate comfortably.

    Warns rather than raises: a machine with the memory to spare should still
    be allowed to run.

    Unchunked variables are exempt: they are not compressed either, so a slice
    reads only its own bytes. netCDF4 spells that two ways -- `None` for a
    netCDF-3 variable, which is what the shipped GEBCO files are, and the
    string `'contiguous'` for an uncompressed netCDF-4 one -- so the test is
    for `list`, not against either spelling.
    """
    try:
        chunking = var.chunking()
    except Exception:                       # pragma: no cover - driver detail
        return
    if not isinstance(chunking, list):      # None / 'contiguous' => not chunked
        return

    chunk_bytes = var.dtype.itemsize
    for length in chunking:
        chunk_bytes *= length
    if chunk_bytes <= _MAX_SANE_CHUNK_BYTES:
        return

    warn_once('big_bathy_chucnks',f'{filename}: \'{var.name}\' is stored as chunks of '
             f'{chunk_bytes / 2 ** 30:.2f} GiB ({chunking}).\n\tHDF5 must inflate '
             f'a whole chunk to return even one point. Check dimensions names with:\n\t\t'
             f'$> ncdump -hs {filename} | grep -E "dimensions|_ChunkSizes|_DeflateLevel|_Shuffle" -A3\n\t' 
             f'then, if "time", "lat" and "lon" are valid dimensions re-chunk it once with:\n\t\t'
             f'$> nccopy -d 1 -c "time/1,lat/512,lon/512" {filename} rechunked.nc')


def load_bathy(namelist):
    dataDir = get_path('data')
    # check that bathy filename and var name have been passed in input namelist,
    # raise exception otherwise
    if 'file_name' not in namelist.bathymetry.__dict__ or 'var_name' not in namelist.bathymetry.__dict__ or \
        len(str(namelist.bathymetry.file_name)) == 0 or len(str(namelist.bathymetry.var_name)) == 0:
        eprint(f'Bathymetry file_name or var_name info missing in input namelist.')
        raise Exception()

    filename = namelist.bathymetry.file_name
    nameVar  = namelist.bathymetry.var_name
    # load bathy file
    try:
        bathy = net.Dataset(f'{dataDir}bathymetry/{filename}')
    except Exception as e:
        eprint(f"Error loading bathymetry file:\n\t\t\t\t{str(e)}")
        raise Exception()

    if nameVar not in bathy.variables:
        eprint(f'No variable named \'{nameVar}\' in bathymetry file.')
        raise Exception()

    _warn_on_pathological_chunking(bathy.variables[nameVar], filename)

    return bathy, nameVar


def cut_bathy(namelist):



    bathy, nameVar = load_bathy(namelist)

    z_sign = -1 if nameVar == 'elevation' else 1

    if 'SicilyCanal' in namelist.productName:
        lats = bathy.variables['latitude'][:]
        lons = bathy.variables['longitude'][:]
    else:
        lats = bathy.variables['lat'][:]
        lons = bathy.variables['lon'][:]

    latli = np.argmin(np.abs(lats - namelist.extremes.latMin))
    latui = np.argmin(np.abs(lats - namelist.extremes.latMax))

    lom, loM = namelist.extremes.lonMin, namelist.extremes.lonMax

    # gebco lon in [0, 360]
    all_lon_positive = min(lons) >= 0
    if all_lon_positive:
        pm180to360 = lambda x: x if x >= 0 else x % 180 + 180
        lom, loM = pm180to360(lom), pm180to360(loM)

    lonli = np.argmin(np.abs(lons - lom))
    lonui = np.argmin(np.abs(lons - loM))

    n = 10 # safety bounding box i.e. number of element included in every direction
    laStart, laEnd = latli-n if latli > n else 0, latui+n if latui+n < len(lats) else len(lats) - 1
    loStart, loEnd = lonli-n if lonli > n else 0, lonui+n if lonui+n < len(lons) else len(lons) - 1

    # One indexing operation, so netCDF4 pushes the window down to HDF5 and only
    # the chunks it overlaps are read. The previous form sliced the variable
    # twice -- `var[0]` first, which materialises the WHOLE lat/lon slab, and
    # only then took the window out of it in numpy. On the EMODnet file that
    # cost 17.8 s and 4.9 GiB for a 100x100 window; pushed down against the
    # re-chunked file it is 0.009 s and 0.04 GiB. Both halves matter: the
    # re-chunking alone still needed 4.6 GiB through the old two-step form.
    var = bathy.variables[nameVar]

    try:
        if len(np.shape(var)) == 3:
            #MED_BS emodnet bathy
            z = var[0, laStart:laEnd, loStart:loEnd] * z_sign
            # mask land
            z[np.isnan(z)] = -9999999
        else:
            z = var[laStart:laEnd, loStart:loEnd] * z_sign
    except Exception as e:
        # Without this the caller only ever sees `NetCDF: HDF error` under
        # `Error in edges_definition()`, which names neither the file nor the
        # reason. `load_bathy` guards the open, not the read, and the read is
        # where an oversized chunk or a truncated file actually bites.
        eprint(f"Error reading '{nameVar}' from bathymetry file "
               f"{namelist.bathymetry.file_name}:\n\t\t\t\t{str(e)}\n\t\t\t\t"
               f"If this is 'NetCDF: HDF error', the most likely cause is that "
               f"the variable is stored in chunks too large to inflate on this "
               f"machine (see the warning above) or that the file is truncated.")
        raise

    lat = lats[laStart:laEnd]
    lon = lons[loStart:loEnd]

    # if namelist.productName == 'AdriaticSea':
    #     z, lat, lon = adriatic_filter_apply(z, lat, lon)

    return z, lat, lon


def resample_bathy(namelist, lat_target, lon_target, return_ztarget=True):

    z, lat, lon = cut_bathy(namelist)

    # gebco lon in [0, 360]
    all_lon_positive = min(lon) >= 0
    if all_lon_positive:
        pm180to360 = lambda x: x if x >= 0 else x % 180 + 180
        lon_target = [pm180to360(k) for k in lon_target]

    idx_lat = [(np.abs(lat - k)).argmin() for k in lat_target]
    idx_lon = [(np.abs(lon - k)).argmin() for k in lon_target]

    # comment out to speedup plot_graph [MS]
    z_target = []
    if return_ztarget:
        z_target = z[:, idx_lon]
        z_target = z_target[idx_lat, :]

    return z, lat, lon, z_target

