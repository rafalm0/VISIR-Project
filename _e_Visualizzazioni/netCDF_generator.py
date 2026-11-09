"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
import sys
from shapely import geometry
from shapely.ops import unary_union
from shapely.vectorized import contains as shp_contains
from tqdm import tqdm
from Utilita.angular_utils import *
from Utilita.console_logger import get_now_time, subblock_print, myprint, myWprint
from Utilita.seaOverLand import seaoverland as SOL
from _e_Visualizzazioni.isolines import isolinesContour, get_isochrones_step, ISOCHRONE_STEP_ATTR
from _b_Campi.readEnvFields import load_envField
import json
import numpy as np
import glob
import netCDF4 as nc
from Utilita.pathDefinition import get_path
import datetime
import matplotlib.pyplot as plt
import pandas as pd
from Utilita.readConstatsFile import readConstants
from _e_Visualizzazioni.mapPlot import get_isoline_step


def makeNetCDF(folder, wave_flag=True, curr_flag=True, wind_flag=False, wave_file='', curr_file='', wind_file='',
               proj_param_dict=None, coord_converter=None, var_names=None):
    """Build the shell curr.nc / wave.nc / wind.nc for one _d_Tracce run folder.

    `<field>_file` is the Campi namelist key `forcing_fileNames.<field>`: non-empty means
    the user supplied that forcing themselves, empty means the operational daily feed.
    `var_names` is the namelist's `forcing_varNames` mapping (None keeps the historical
    hardcoded spellings). Both are handed straight to `load_envField`, which is the one
    place that knows how to resolve either source -- and the same call the gif-like
    frames make, so shell and gif are always drawn from the same data.
    """

    # print('Setting use_stokes to False.')
    use_stokes = False

    # subblock_print('Processing ' + folder)
    codes = []
    codes = codes + make_isolines(folder)

    wave_rDate, curr_rDate, wind_rDate = get_rDates(folder)

    area_limits, startDate, nHours, envDate = get_extremes(folder)
    # ceil (not floor //24) + 1-day buffer: floor truncates a >24 h voyage to 1 day, so the far
    # end of the corridor would fall past the loaded forcing and clamp to stale (last) timestamps
    n_days = max(1, int(np.ceil(nHours / 24.0)) + 1)

    # subblock_print(f'nHours = {nHours}, n_days = {n_days}')

    # Create auxiliary DS for env field plot
    IsolinesTable = pd.read_csv(folder + '/IsolinesTable.csv')

    # The isochrone step IS the temporal resolution of the shell: every grid point inside a
    # band is painted with the forcing at that band's START time, so a `time_step` hour band
    # means the field in a cell can be up to `time_step` hours stale. It was hardcoded to 12 h,
    # which on a 25 h voyage is two bands for the whole corridor; get_isochrones_step() returns
    # 1 h (or 3 h for long voyages). It also sets how many polygons the sampler tests per grid
    # point -- affordable now that _band_time_index() is vectorised.
    time_step = get_isochrones_step(IsolinesTable)
    isolines = isolinesContour(IsolinesTable, 'time', area_limits, step=time_step, proj_param_dict=proj_param_dict, coord_converter=coord_converter)
    plt.close()
    polygon_dict = make_polygon_dict(isolines, IsolinesTable, startDate, time_step, coord_converter=coord_converter)

    if curr_rDate is not None and curr_flag:
        curr_lats, curr_lons, curr_timeStamps, uo_netCDF, vo_netCDF = load_envField(
            'current', startDate, n_days, netCDF_path=curr_file, var_names=var_names)
        if curr_lats is None:
            print('No current file available.\n')
            return
        codes = codes + [make_crt_nc(folder, polygon_dict, curr_lats, curr_lons, curr_timeStamps, uo_netCDF, vo_netCDF, coord_converter=coord_converter, isochrone_step=time_step)]

    if wave_rDate is not None and wave_flag:
        wave_lats, wave_lons, wave_timeStamps, wave_h, wave_dir, stokes_uo, stokes_vo = load_envField(
            'wave', startDate, n_days, netCDF_path=wave_file, var_names=var_names,
            use_stokes=use_stokes)
        if wave_lats is None:
            print('No wave file available.\n')
            return
        codes = codes + [make_wave_nc(folder, polygon_dict, wave_lats, wave_lons, wave_timeStamps, wave_h, wave_dir, stokes_uo, stokes_vo, use_stokes=use_stokes, coord_converter=coord_converter, isochrone_step=time_step)]

    if wind_rDate is not None and wind_flag:
        wind_lats, wind_lons, wind_timeStamps, U10M, V10M = load_envField(
            'wind', startDate, n_days, netCDF_path=wind_file, var_names=var_names)
        if wind_lats is None:
            print('No wind file available.\n')
            return
        codes = codes + [make_wind_nc(folder, polygon_dict, wind_lats, wind_lons, wind_timeStamps, U10M, V10M, coord_converter=coord_converter, isochrone_step=time_step)]

    if sum(codes):
        print('%s .csv files are damaged' % codes.count(401))
        print('%s wave netCDF creation failed due to missing environmental file.' % codes.count(101))
        print('%s current netCDF creation failed due to missing environmental file.' % codes.count(102))
        print('%s wind netCDF creation failed due to missing environmental file.' % codes.count(103))
    return


def make_isolines(folder):
    """
        folder is a __product/_d_Tracce/ folder
    """
    out_codes = []
    outDir = folder.replace('/_d_Tracce/', '/_e_Visualizzazioni/') + '/'
    os.makedirs(outDir, exist_ok=True)
    Table = pd.read_csv(folder + '/IsolinesTable.csv')

    # If there are np.inf values in IsolinesTable.csv, replace them with np.nan
    if np.isinf(Table).any().any():
        Table.replace(np.inf, np.nan, inplace=True)

    variables = [var for var in Table.columns.tolist() if var not in ['nodeID', 'lat', 'lon']]
    for optim_var in variables:
        step = get_isoline_step(Table, optim_var)
        lons = Table['lon'].unique()
        lats = Table['lat'].unique()
        field2d = np.reshape([Table[optim_var]], (len(lats), len(lons)))
        n_fields = int(np.nanmax(Table[optim_var]))
        levels = np.setdiff1d(np.arange(0, n_fields, step), [0])
        if n_fields % step == 0:
           levels = np.append(levels, n_fields)
        cs = plt.contour(lons, lats, field2d, levels)
        data = []
        levels_with_paths = set()
        for i, level in enumerate(levels):
            paths = cs.collections[i].get_paths()
            if paths:
                levels_with_paths.add(level)
            for k in range(len(paths)):
                data = data + [(vert[0], vert[1], level, k + level * 1000) for vert in
                               paths[k].vertices]

        isolines = pd.DataFrame(data, columns=[['lon', 'lat', optim_var, 'plotIdx']])



        isolines.to_csv(outDir + optim_var + '.csv', index=False)
        # output check: the CSV must round-trip and contain every level that ACTUALLY produced
        # a contour. Levels the field never crosses in the domain produce no contour and are
        # legitimately absent -- validating against `levels_with_paths` (not all requested
        # `levels`) avoids the spurious "damaged" flag.
        try:
            outFile = pd.read_csv(outDir + optim_var + '.csv')
        except Exception:
            print("Input file for UI isoline rendering missing")
            with open(outDir + 'error.txt', 'a+', encoding='utf-8') as f:
                f.write(optim_var + '.csv missing\n')
            out_codes = out_codes + [401]
            continue
        levels_out = set(outFile[optim_var])
        if (levels_with_paths - {n_fields}).issubset(levels_out):
            pass
        else:
            print("Input file for UI isoline rendering damaged")
            with open(outDir + 'error.txt', 'a+', encoding='utf-8') as f:
                f.write(optim_var + '.csv damaged\n')
            out_codes = out_codes + [401]

    plt.close()

    return out_codes


def _robust_union(polys, poly_idx, path_idx, what):
    """unary_union() that survives a GEOS failure instead of aborting the whole run.

    GEOS can raise on a degenerate / self-touching ring set ('TopologyException: side location
    conflict'); shapely then hands back a null geometry and `unary_union` dies with
    'No Shapely geometry can be created from null value', which used to kill makeNetCDF
    outright -- one bad ring in one isochrone band cost the entire .nc. The fast path is
    unchanged (plain unary_union, so output stays bit-identical whenever it succeeds); the
    fallbacks only run after a failure:
      1. buffer(0) each ring first -- the standard GEOS self-intersection repair -- then union;
      2. fold the rings in one at a time, skipping only the ones that still fail;
      3. give up on this path and return None.
    """
    try:
        return unary_union(polys)
    except Exception as e:
        myWprint(f'make_polygon_dict: unary_union of {len(polys)} {what} failed on band '
                 f'{poly_idx} path {path_idx} ({e}); repairing.')

    repaired = []
    for p in polys:
        try:
            q = p if p.is_valid else p.buffer(0)
            if not q.is_empty:
                repaired.append(q)
        except Exception:
            pass                      # unrepairable ring, drop it
    if repaired:
        try:
            return unary_union(repaired)
        except Exception:
            pass

    acc = None
    dropped = 0
    for p in repaired:
        try:
            acc = p if acc is None else acc.union(p)
        except Exception:
            dropped += 1
    if acc is None:
        myWprint(f'make_polygon_dict: no usable {what} on band {poly_idx} path {path_idx}; '
                 f'skipping this path.')
    elif dropped:
        myWprint(f'make_polygon_dict: recovered {what} on band {poly_idx} path {path_idx} '
                 f'by dropping {dropped} of {len(repaired)} rings.')
    return acc


def make_polygon_dict(isolines, isolines_table, startDate, time_step, coord_converter=None):
    """
        Function that creates and returns a dictionary with this structure:

        { poly_idx : [polygon, poly_time] }

        where polygons are isolines polygons
    """
    # maps poly_idx to isolines polygons
    polygon_dict = {
        # poly_idx : [polygon, poly_time]
    }
    # populate auxiliaty data structure
    for poly_idx, poly_isolines in enumerate(isolines):
        # if poly_idx == 190:
        #     print('')
        poly_time = startDate + datetime.timedelta(hours=int(poly_idx*time_step)) # todo to be aligned with isochrones step
        poly_list = []

        for path_idx, path in enumerate(poly_isolines.get_paths()):
            # A single contourf level is one compound Path bundling many rings. Reading
            # path.vertices directly concatenates them all into one ring, forcing Shapely
            # to join separate rings with straight chords -> self-intersecting polygons
            # with spurious triangular wedges that mis-tag grid points. Use to_polygons()
            # to recover the individual rings.
            #
            # CAUTION: a single level's path can contain MANY exterior (filled) regions,
            # not just one exterior + holes. So we must NOT assume ring[0] is the only
            # exterior and subtract the rest (that erases real filled regions and leaves
            # empty gaps between isochrones). Classify each ring by orientation instead:
            # matplotlib contourf emits exterior rings CCW (positive signed area) and
            # holes CW (negative). Union all exteriors, then subtract the union of holes.
            try:
                rings = path.to_polygons()
            except Exception as e:
                print(f'[ERROR] in make_polygon_dict processing path {path_idx} in poly_idx {poly_idx}:\n', e)
                continue

            exteriors, holes = [], []
            for ring in rings:
                if len(ring) < 3:
                    continue  # degenerate ring, cannot form a polygon
                x, y = ring[:, 0], ring[:, 1]
                signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
                (exteriors if signed_area > 0 else holes).append(geometry.Polygon(ring))

            if not exteriors:
                continue

            polygon = _robust_union(exteriors, poly_idx, path_idx, 'exteriors')
            if polygon is None:
                continue        # nothing usable in this path; other paths/bands still stand
            if holes:
                hole_union = _robust_union(holes, poly_idx, path_idx, 'holes')
                if hole_union is not None:
                    try:
                        polygon = polygon.difference(hole_union)
                    except Exception as e:
                        # keep the un-holed exterior rather than lose the filled region: an
                        # extra covered cell is a far smaller error than a missing band
                        myWprint(f'make_polygon_dict: hole subtraction failed on band '
                                 f'{poly_idx} path {path_idx} ({e}); keeping the exterior.')

            # self-heal any residual invalid geometry (e.g. self-touching rings)
            try:
                if not polygon.is_valid:
                    polygon = polygon.buffer(0)
            except Exception as e:
                myWprint(f'make_polygon_dict: buffer(0) failed on band {poly_idx} path '
                         f'{path_idx} ({e}); using the geometry as is.')

            # union/difference/buffer(0) can yield a MultiPolygon: keep poly_list a flat
            # list of Polygon objects, as the downstream containment loops expect.
            if polygon.geom_type == 'MultiPolygon':
                poly_list.extend(polygon.geoms)
            elif not polygon.is_empty:
                poly_list.append(polygon)

        polygon_dict[poly_idx] = (
            poly_list,
            poly_time
        )

    return polygon_dict


def _set_isochrone_step(ds, isochrone_step):
    if isochrone_step is not None:
        ds.setncattr(ISOCHRONE_STEP_ATTR, float(isochrone_step))


# Sentinel for _band_time_index(): a grid point that no isochrone band contains. It must not
# collide with a real source-time index, and np.searchsorted can legitimately return -1 here.
_NO_BAND = -9999


def _band_time_index(polygon_dict, lats, lons, latli, latui, lonli, lonui, timeStamps,
                     coord_converter=None, max_time=-1):
    """Source-time index of the isochrone band containing each cropped grid point.

    Returns (tgrid, nan_mask), both shaped (nlat, nlon) like the cropped field:
      tgrid    : int, the netCDF time index to sample the forcing at; _NO_BAND where no band
                 contains the point (the field stays NaN there and is later grown into by
                 seaoverland);
      nan_mask : True where the containing band is at/after `max_time` -- those cells must
                 stay NaN even though a band was found.

    Replaces the per-grid-point loop that built one shapely Point per point and tested it
    against every polygon of every band (the multi-minute stage on wide domains). The
    semantics are deliberately unchanged:
      * shapely.vectorized.contains() is the same predicate as Point.within() -- the polygon
        boundary belongs to neither side;
      * bands are visited in polygon_dict order (ascending isochrone) and a later band
        OVERWRITES an earlier one, because the old loop's `break` left only the inner polygon
        loop and therefore kept the LAST hit, not the first. Do not "fix" that here: it would
        change output in the overlap case and hide it inside a speed change;
      * ProjectorClass.wgs2mercator treats lat and lon independently, so projecting the two
        1-D cropped axes once yields exactly the values the per-point calls produced.
    """
    lat_c = np.asarray(lats[latli:latui], dtype=float)
    lon_c = np.asarray(lons[lonli:lonui], dtype=float)
    y1d, x1d = coord_converter(lat_c, lon_c) if coord_converter is not None else (lat_c, lon_c)
    X, Y = np.meshgrid(np.asarray(x1d, dtype=float), np.asarray(y1d, dtype=float))

    tgrid = np.full(X.shape, _NO_BAND, dtype=int)
    nan_mask = np.zeros(X.shape, dtype=bool)

    for polygon_list, poly_time in tqdm(polygon_dict.values(), total=len(polygon_dict),
                                        desc=get_now_time() + ' [INFO]', colour='GREEN',
                                        file=sys.stdout):
        inside = np.zeros(X.shape, dtype=bool)
        for polygon in polygon_list:
            inside |= shp_contains(polygon, X, Y)
        if not inside.any():
            continue
        tgrid[inside] = np.searchsorted(timeStamps, poly_time) - 1 \
                        + (np.in1d(timeStamps, poly_time).any())
        nan_mask[inside] = bool(max_time != -1 and poly_time >= max_time)

    return tgrid, nan_mask


def _sample_at(source, tIdx, latli, latui, lonli, lonui):
    """One time slice of a source forcing field, cropped, with masked cells as NaN.

    np.ma.filled() reproduces the per-point assignment this replaces: assigning a MASKED
    source element into a float array used to yield NaN (numpy's "converting a masked element
    to nan"), whereas a bulk masked-array assignment inserts the raw fill value instead. On a
    plain ndarray -- what load_envField returns from either source, having already done
    this fill on the user-file branch -- filled() is a no-op, so the operational feed keeps
    its raw fill values exactly as before. Kept as the guard that makes this function
    correct for any caller, not because the loader leaves work undone.
    """
    return np.ma.filled(source[tIdx, latli:latui, lonli:lonui], np.nan)


def get_extremes(folder):
    lats = []
    lons = []
    ISO_date = []
    for fileName in glob.glob(folder + '/*voyageplan.json'):
        with open(fileName, encoding='utf-8') as json_file:
            data = json.load(json_file)
        lats = lats + [wp['lat'] for wp in data]
        lons = lons + [wp['lon'] for wp in data]
        try:
            # accumulate across ALL voyageplans (was `= [] + [...]`, which kept only the last
            # file's dates) so nHours reflects the LONGEST route's span, not an arbitrary one
            ISO_date = ISO_date + [datetime.datetime.fromisoformat(wp['ISO_date'][:-1]) for wp in data]
        except Exception:
            pass
    refDate = min(ISO_date)
    nHours = int(np.ceil((max(ISO_date) - min(ISO_date)).total_seconds() / 3600))
    lon_min = min(lons)
    lon_max = max(lons)
    lat_min = min(lats)
    lat_max = max(lats)
    delta_lon = max((lon_max - lon_min) * 0.2, 0.7) + 0.5
    delta_lat = max((lat_max - lat_min) * 0.2, 0.7) + 0.5
    limits = np.array([lon_min - delta_lon, lon_max + delta_lon, lat_min - delta_lat, lat_max + delta_lat])
    return limits, refDate, nHours, min(ISO_date)


def get_waves(folder, polygon_dict, lats, lons, timeStamps, wave_h, wave_dir, stokes_uo_in, stokes_vo_in, use_stokes=False, max_time=-1, coord_converter=None):
    stokes_uo, stokes_vo = [], []
    # print('Processing waves...')
    constants = readConstants()
    ms2kts = constants['conversion']['ms2kts']
    niter_SOL = 0# constants['numerics']['niter_SOL']

    area_limits, startDate, _, envDate = get_extremes(folder)

    t0 = np.searchsorted(timeStamps, startDate) - 1 + (np.in1d(timeStamps, startDate).any())
    if t0 < 0: t0 = 0
    lonli = np.argmin(np.abs(lons - area_limits[0]))
    lonui = np.argmin(np.abs(lons - area_limits[1]))

    # NOTE: lats may be in descending order!!
    li_idx = 3 if lats[0] > lats[-1] else 2
    ui_idx = 2 if lats[0] > lats[-1] else 3
    latli = np.argmin(np.abs(lats - area_limits[li_idx]))
    latui = np.argmin(np.abs(lats - area_limits[ui_idx]))

    # if (t0 + maxT) >= np.shape(VHM0)[0]:
    #     print('%s not covered by environmental fields.\n' % folder)
    #     return None, None, None, None

    Hs = np.full_like(wave_h[t0, latli:latui, lonli:lonui], np.nan, dtype=np.double)
    Th_w = np.full_like(wave_dir[t0, latli:latui, lonli:lonui], np.nan, dtype=np.double)
    if use_stokes:
        stokes_uo = np.full_like(stokes_uo_in[t0, latli:latui, lonli:lonui], np.nan, dtype=np.double)
        stokes_vo = np.full_like(stokes_vo_in[t0, latli:latui, lonli:lonui], np.nan, dtype=np.double)

    # for each grid point: the time of the isochrone band containing it (one vectorised
    # containment test per band, instead of one shapely Point per grid point)
    tgrid, past_max = _band_time_index(polygon_dict, lats, lons, latli, latui, lonli, lonui,
                                       timeStamps, coord_converter=coord_converter,
                                       max_time=max_time)

    for tIdx in np.unique(tgrid[tgrid != _NO_BAND]):
        band = tgrid == tIdx
        vals = band & ~past_max
        if vals.any():
            Hs[vals] = _sample_at(wave_h, tIdx, latli, latui, lonli, lonui)[vals]
            Th_w[vals] = _sample_at(wave_dir, tIdx, latli, latui, lonli, lonui)[vals]
        if use_stokes:
            # the loop this replaces assigned stokes for every band, ignoring the max_time rule
            stokes_uo[band] = _sample_at(stokes_uo_in, tIdx, latli, latui, lonli, lonui)[band]
            stokes_vo[band] = _sample_at(stokes_vo_in, tIdx, latli, latui, lonli, lonui)[band]

    # Hs[np.isnan(Hs)] = -1
    # Th_w[np.isnan(Th_w)] = -1
    with np.errstate(invalid='ignore'):
        Th_w[Th_w < 0] = np.nan
        Hs[Hs < 0] = np.nan
        Hs = np.ma.masked_array(Hs, mask=[np.isnan(Hs)])
        Th_w = np.ma.masked_array(Th_w, mask=[np.isnan(Th_w)])
        Hs = SOL(Hs, niter_SOL)
        Th_w = SOL(Th_w, niter_SOL)
        Th_w[Th_w < 0] = np.nan
        Hs[Hs < 0] = np.nan
        if use_stokes:
            stokes_uo = SOL(stokes_uo, niter_SOL)
            stokes_vo = SOL(stokes_vo, niter_SOL)

    if use_stokes:
        stokes_uo = stokes_uo * ms2kts
        stokes_vo = stokes_vo * ms2kts

    return Hs, Th_w, stokes_uo, stokes_vo, lons[lonli:lonui], lats[latli:latui]


def get_crts(folder, polygon_dict, lats, lons, timeStamps, uo_netCDF, vo_netCDF, coord_converter=None):
    # print('Processing currents...')
    constants = readConstants()
    ms2kts = constants['conversion']['ms2kts']
    niter_SOL = 0#constants['numerics']['niter_SOL']

    area_limits, startDate, _, envDate = get_extremes(folder)

    t0 = np.searchsorted(timeStamps, startDate) - 1 + (np.in1d(timeStamps, startDate).any())
    if t0 < 0: t0 = 0
    lonli = np.argmin(np.abs(lons - area_limits[0]))
    lonui = np.argmin(np.abs(lons - area_limits[1]))
    latli = np.argmin(np.abs(lats - area_limits[2]))
    latui = np.argmin(np.abs(lats - area_limits[3]))

    # if (t0 + maxT) >= np.shape(vo_netCDF)[0]:
    #     print('%s not covered by environmental fields.\n' % folder)
    #     return None, None, None, None

    vo = np.full_like(vo_netCDF[t0, latli:latui, lonli:lonui], np.nan, dtype=np.double)
    uo = np.full_like(uo_netCDF[t0, latli:latui, lonli:lonui], np.nan, dtype=np.double)

    tgrid, _ = _band_time_index(polygon_dict, lats, lons, latli, latui, lonli, lonui,
                                timeStamps, coord_converter=coord_converter)

    for tIdx in np.unique(tgrid[tgrid != _NO_BAND]):
        band = tgrid == tIdx
        vo[band] = _sample_at(vo_netCDF, tIdx, latli, latui, lonli, lonui)[band]
        uo[band] = _sample_at(uo_netCDF, tIdx, latli, latui, lonli, lonui)[band]

    # vo[np.isnan(vo)] = 10001
    # uo[np.isnan(uo)] = 10001
    with np.errstate(invalid='ignore'):
        vo[vo > 10000] = np.nan
        uo[uo > 10000] = np.nan
        vo = np.ma.masked_array(vo, mask=[np.isnan(vo)])
        uo = np.ma.masked_array(uo, mask=[np.isnan(uo)])
        vo = SOL(vo, niter_SOL)
        uo = SOL(uo, niter_SOL)
        vo[vo > 10000] = np.nan
        uo[uo > 10000] = np.nan
    vo = vo * ms2kts
    uo = uo * ms2kts
    return uo, vo, lons[lonli:lonui], lats[latli:latui]


def get_winds(folder, polygon_dict, lats, lons, timeStamps, U10M_netCDF, V10M_netCDF, coord_converter=None):
    constants = readConstants()
    ms2kts = constants['conversion']['ms2kts']
    niter_SOL = 0#constants['numerics']['niter_SOL']

    area_limits, startDate, maxT, envDate = get_extremes(folder)

    t0 = np.searchsorted(timeStamps, startDate) - 1 + (np.in1d(timeStamps, startDate).any())
    if t0 < 0: t0 = 0

    lonli = np.argmin(np.abs(lons - area_limits[0]))
    lonui = np.argmin(np.abs(lons - area_limits[1]))

    # NOTE: lats in wind file may be in descending order!!
    li_idx = 3 if lats[0] > lats[-1] else 2
    ui_idx = 2 if lats[0] > lats[-1] else 3
    latli = np.argmin(np.abs(lats - area_limits[li_idx]))
    latui = np.argmin(np.abs(lats - area_limits[ui_idx]))

    # if (t0 + maxT) >= np.shape(V10M_netCDF)[0]:
    #     print('%s not covered by environmental fields.\n' % folder)
    #     return None, None, None, None

    V10M = np.full_like(V10M_netCDF[t0, latli:latui, lonli:lonui], np.nan, dtype=np.double)
    U10M = np.full_like(U10M_netCDF[t0, latli:latui, lonli:lonui], np.nan, dtype=np.double)

    tgrid, _ = _band_time_index(polygon_dict, lats, lons, latli, latui, lonli, lonui,
                                timeStamps, coord_converter=coord_converter)

    for tIdx in np.unique(tgrid[tgrid != _NO_BAND]):
        band = tgrid == tIdx
        V10M[band] = _sample_at(V10M_netCDF, tIdx, latli, latui, lonli, lonui)[band]
        U10M[band] = _sample_at(U10M_netCDF, tIdx, latli, latui, lonli, lonui)[band]

    # vo[np.isnan(vo)] = 10001
    # uo[np.isnan(uo)] = 10001
    max_val = 1000
    with np.errstate(invalid='ignore'):
        V10M[V10M > max_val] = np.nan
        U10M[U10M > max_val] = np.nan
        V10M[V10M < -max_val] = np.nan
        U10M[U10M < -max_val] = np.nan
        V10M = np.ma.masked_array(V10M, mask=[np.isnan(V10M)])
        U10M = np.ma.masked_array(U10M, mask=[np.isnan(U10M)])
        V10M = SOL(V10M, niter_SOL)
        U10M = SOL(U10M, niter_SOL)
        V10M[V10M > max_val] = np.nan
        U10M[U10M > max_val] = np.nan
        V10M[V10M < -max_val] = np.nan
        U10M[U10M < -max_val] = np.nan
    V10M = V10M * ms2kts
    U10M = U10M * ms2kts
    return U10M, V10M, lons[lonli:lonui], lats[latli:latui]


def make_wave_nc(folder, polygon_dict, wave_lats, wave_lons, wave_timeStamps, wave_h, wave_dir, stokes_uo, stokes_vo, use_stokes=False, max_time=-1, coord_converter=None, isochrone_step=None):
    stokes_uo, stokes_vo = [], []
    outDir = folder.replace('/_d_Tracce/', '/_e_Visualizzazioni/') + '/'
    os.makedirs(outDir, exist_ok=True)
    fileName = outDir + 'wave.nc'
    if os.path.exists(fileName):
        myWprint(f'{fileName} already exists. Skipping wave netCDF creation.')
        return 0
    fill_val = 9999
    Hs, Th_w, stokes_uo, stokes_vo, lons_wave, lats_wave = get_waves(folder, polygon_dict, wave_lats, wave_lons, wave_timeStamps, wave_h, wave_dir, stokes_uo, stokes_vo, use_stokes=use_stokes, coord_converter=coord_converter)

    Hs[np.isnan(Hs)] = fill_val
    Th_w[np.isnan(Th_w)] = fill_val
    if use_stokes:
        stokes_uo[np.isnan(stokes_uo)] = fill_val
        stokes_vo[np.isnan(stokes_vo)] = fill_val
    if Hs is None:
        return 101
    fileName = outDir + 'wave.nc'

    if os.path.exists(fileName):
        os.remove(fileName)

    ds = nc.Dataset(fileName, 'w', format='NETCDF4')
    # Stamp the isochrone step that produced this shell. The skip-if-exists guard above means
    # a .nc on disk can predate a change of step, so a consumer must read the step from the
    # data instead of recomputing it -- mapPlot.envFieldPlot uses it to draw the time isolines
    # exactly on the colour-band boundaries.
    _set_isochrone_step(ds, isochrone_step)
    lat = ds.createDimension('lat', len(lats_wave))
    lon = ds.createDimension('lon', len(lons_wave))
    lats = ds.createVariable('lat', 'f4', ('lat',))
    lons = ds.createVariable('lon', 'f4', ('lon',))
    ds.createDimension('components', 2)
    waveDir = ds.createVariable('wave_dir', np.float32, ('components', 'lat', 'lon'), fill_value=fill_val)
    Hs_magn = ds.createVariable('wave_height', 'f4', ('lat', 'lon',))
    Hs_magn.units = 'm'
    Hs_magn[:, :] = Hs
    Hs_u = ds.createVariable('Hs_u', 'f4', ('lat', 'lon',))
    Hs_v = ds.createVariable('Hs_v', 'f4', ('lat', 'lon',))

    Hs_u[:, :], Hs_v[:, :] = Cartesian_decomposition(Th_w[:, :])
    # flip needed, wave is in FROM convention
    Hs_u[:, :], Hs_v[:, :] = flipComponents(Hs_u[:, :], Hs_v[:, :])

    components = np.concatenate([Hs_u[:].squeeze(), Hs_v[:].squeeze()])
    waveDir[0, :, :] = Hs_u[:]
    waveDir[1, :, :] = Hs_v[:]
    Hs_u.units = 'm'
    Hs_v.units = 'm'
    lats[:] = lats_wave
    lons[:] = lons_wave
    ds.close()


    if use_stokes:
        fileName = outDir + 'stokes.nc'

        if os.path.exists(fileName):
            os.remove(fileName)

        ds = nc.Dataset(fileName, 'w', format='NETCDF4')
        lat = ds.createDimension('lat', len(lats_wave))
        lon = ds.createDimension('lon', len(lons_wave))
        lats = ds.createVariable('lat', 'f4', ('lat',))
        lons = ds.createVariable('lon', 'f4', ('lon',))
        lats[:] = lats_wave
        lons[:] = lons_wave

        stokes_uo_nc = ds.createVariable('stokes_uo', 'f4', ('lat', 'lon',))
        stokes_uo_nc.units = 'kts'
        stokes_vo_nc = ds.createVariable('stokes_vo', 'f4', ('lat', 'lon',))
        stokes_vo_nc.units = 'kts'
        stokes_uo_nc[:, :] = stokes_uo
        stokes_vo_nc[:, :] = stokes_vo
        ds.createDimension('components', 2)
        stokesDir = ds.createVariable('stokes_dir', np.float32, ('components', 'lat', 'lon'), fill_value=fill_val)
        stokes_magn = ds.createVariable('stokes_magn', 'f4', ('lat', 'lon',))
        with np.errstate(over='ignore'):
            stokes_magn[:, :] = np.sqrt(np.add(np.power(stokes_uo_nc, 2), (np.power(stokes_vo_nc, 2))))
        components = np.concatenate([stokes_uo_nc[:].squeeze(), stokes_vo_nc[:].squeeze()])
        stokesDir[0, :, :] = stokes_uo_nc[:]
        stokesDir[1, :, :] = stokes_vo_nc[:]
        ds.close()

    return 0


def make_crt_nc(folder, polygon_dict, curr_lats, curr_lons, curr_timeStamps, uo_netCDF, vo_netCDF, coord_converter=None, isochrone_step=None):
    fill_val = 9999
    outDir = folder.replace('/_d_Tracce/', '/_e_Visualizzazioni/')  + '/'
    os.makedirs(outDir, exist_ok=True)
    fileName = outDir + 'curr.nc'
    if os.path.exists(fileName):
        myWprint(f'{fileName} already exists. Skipping current netCDF creation.')
        return 0
    uo, vo, lons_crt, lats_crt = get_crts(folder, polygon_dict, curr_lats, curr_lons, curr_timeStamps, uo_netCDF, vo_netCDF, coord_converter=coord_converter)
    uo[np.isnan(uo)] = fill_val
    vo[np.isnan(vo)] = fill_val
    if uo is None:
        return 102
    fileName = outDir + 'curr.nc'

    if os.path.exists(fileName):
        os.remove(fileName)

    ds = nc.Dataset(fileName, 'w', format='NETCDF4')
    # Stamp the isochrone step that produced this shell. The skip-if-exists guard above means
    # a .nc on disk can predate a change of step, so a consumer must read the step from the
    # data instead of recomputing it -- mapPlot.envFieldPlot uses it to draw the time isolines
    # exactly on the colour-band boundaries.
    _set_isochrone_step(ds, isochrone_step)
    lat = ds.createDimension('lat', len(lats_crt))
    lon = ds.createDimension('lon', len(lons_crt))
    lats = ds.createVariable('lat', 'f4', ('lat',))
    lons = ds.createVariable('lon', 'f4', ('lon',))
    uo_nc = ds.createVariable('uo', 'f4', ('lat', 'lon',))

    uo_nc.units = 'kts'
    vo_nc = ds.createVariable('vo', 'f4', ('lat', 'lon',))
    vo_nc.units = 'kts'
    lats[:] = lats_crt
    lons[:] = lons_crt
    uo_nc[:, :] = uo
    vo_nc[:, :] = vo
    ds.createDimension('components', 2)

    crtDir = ds.createVariable('curr_dir', np.float32, ('components', 'lat', 'lon'), fill_value=fill_val)
    crt_magn = ds.createVariable('curr_magn', 'f4', ('lat', 'lon',))
    with np.errstate(over='ignore'):
        crt_magn[:, :] = np.sqrt(np.add(np.power(uo_nc, 2), (np.power(vo_nc, 2))))

    #todo: come vento

    components = np.concatenate([uo_nc[:].squeeze(), vo_nc[:].squeeze()])
    crtDir[0, :, :] = uo_nc[:]
    crtDir[1, :, :] = vo_nc[:]
    ds.close()

    return 0


def make_wind_nc(folder, polygon_dict, wind_lats, wind_lons, wind_timeStamps, U10M_netCDF, V10M_netCDF, coord_converter=None, isochrone_step=None):
    fill_val = 9999
    outDir = folder.replace('/_d_Tracce/', '/_e_Visualizzazioni/') + '/'
    os.makedirs(outDir, exist_ok=True)
    fileName = outDir + 'wind.nc'
    if os.path.exists(fileName):
        myWprint(f'{fileName} already exists. Skipping wind netCDF creation.')
        return 0
    U10M, V10M, lons_wind, lats_wind = get_winds(folder, polygon_dict, wind_lats, wind_lons, wind_timeStamps, U10M_netCDF, V10M_netCDF, coord_converter=coord_converter)
    U10M[np.isnan(U10M)] = np.nan
    V10M[np.isnan(V10M)] = np.nan
    if U10M is None:
        return 103
    fileName = outDir + 'wind.nc'

    if os.path.exists(fileName):
        os.remove(fileName)

    ds = nc.Dataset(fileName, 'w', format='NETCDF4')
    # Stamp the isochrone step that produced this shell. The skip-if-exists guard above means
    # a .nc on disk can predate a change of step, so a consumer must read the step from the
    # data instead of recomputing it -- mapPlot.envFieldPlot uses it to draw the time isolines
    # exactly on the colour-band boundaries.
    _set_isochrone_step(ds, isochrone_step)
    lat = ds.createDimension('lat', len(lats_wind))
    lon = ds.createDimension('lon', len(lons_wind))
    lats = ds.createVariable('lat', 'f4', ('lat',))
    lons = ds.createVariable('lon', 'f4', ('lon',))
    U10M_nc = ds.createVariable('U10M', 'f4', ('lat', 'lon',))
    U10M_nc.units = 'kts'
    V10M_nc = ds.createVariable('V10M', 'f4', ('lat', 'lon',))
    V10M_nc.units = 'kts'
    lats[:] = lats_wind
    lons[:] = lons_wind
    # no flip needed, wind is in TO convention
    # U10M_nc[:, :], V10M_nc[:, :] = flipComponents(U10M, V10M)
    U10M_nc[:, :], V10M_nc[:, :] = U10M, V10M
    ds.createDimension('components', 2)

    windDir = ds.createVariable('wind_dir', np.float32, ('components', 'lat', 'lon'), fill_value=fill_val)
    wind_magn = ds.createVariable('wind_magn', 'f4', ('lat', 'lon',))
    with np.errstate(over='ignore'):
        wind_magn[:, :] = np.sqrt(np.add(np.power(U10M_nc, 2), (np.power(V10M_nc, 2))))
    components = np.concatenate([U10M_nc[:].squeeze(), V10M_nc[:].squeeze()])
    windDir[0, :, :] = U10M_nc[:]
    windDir[1, :, :] = V10M_nc[:]
    ds.close()

    return 0


def get_rDates(folder):
    iso_fmt_from = '%Y-%m-%d %H:%M'
    df = pd.read_csv(folder + '/Solutions.csv').iloc[0]
    try:
        wave_rDate = datetime.datetime.strptime(df['b-time-wave'], iso_fmt_from)
    except Exception:
        wave_rDate = None
    try:
        curr_rDate = datetime.datetime.strptime(df['b-time-crt'], iso_fmt_from)
    except Exception:
        curr_rDate = None
    try:
        wind_rDate = datetime.datetime.strptime(df['b-time-wind'], iso_fmt_from)
    except Exception:
        wind_rDate = None
    return wave_rDate, curr_rDate, wind_rDate


def forcing_was_used(folder, field):
    """True if the routes in `folder` were computed WITH `field` forcing.

    Solutions.csv records one b-time-<field> per forcing _c_Pesi actually applied, so a
    wind-only (Fwi) run leaves b-time-crt empty. makeNetCDF already declines to build the
    shell for such a field (`curr_rDate is None`), but MAIN_Visualizzazioni honoured
    mapOptions.current regardless and asked envFieldPlot to open the curr.nc that was
    never written -- one [Errno 2] plus a misleading, field-less current_map.png per
    folder per run, and the `Shell .nc carries no isochrone_step_hours` warning on top,
    since band_step stays None when the read fails. Ask first instead.

    Raises if Solutions.csv is missing, exactly where makeNetCDF would have.
    """
    wave_rDate, curr_rDate, wind_rDate = get_rDates(folder)
    return {'wave': wave_rDate, 'current': curr_rDate,
            'curr': curr_rDate, 'wind': wind_rDate}[field] is not None


if __name__ == '__main__':

    # routes = ['ALDRZ_ITBDS', 'ALDRZ_ITBRI', 'GRGPA_ITBDS', 'GRIGO_ITBDS', 'HRDBV_ITAOI', 'HRDBV_ITBDS', 'HRDBV_ITBRI', 'HRRJK_ITAOI', 'HRSPU_ITAOI', 'HRSPU_ITBRI', 'HRZAD_ITAOI', 'HRZAD_ITBLT', 'HRZAD_ITRAN', 'ITAOI_HRDBV', 'ITAOI_HRRJK', 'ITAOI_HRSPU', 'ITAOI_HRZAD', 'ITBDS_ALDRZ', 'ITBDS_GRGPA', 'ITBDS_GRIGO', 'ITBDS_HRDBV', 'ITBDS_MEBAR', 'ITBLT_HRZAD', 'ITBRI_ALDRZ', 'ITBRI_HRDBV', 'ITBRI_HRSPU', 'ITBRI_MEBAR', 'ITRAN_HRZAD', 'MEBAR_ITBDS', 'MEBAR_ITBRI']
    # date = datetime.datetime.now().strftime('%Y%m%d_%H')

    route = 'Wind_J24'
    date = '20211015_12'

    routes = ['AI__CrtWind_J24_leeway', 'AI__Wind_J24_leeway']  # , 'CrtWind_J24_old', 'CrtWind_J24']
    routes = ['VISIR1_sail_2_13_check']
    for route in routes:
        makeNetCDF(route, graphName='zoomAdriatic', wave_flag=False, current_flag=False, wind_flag=True)

