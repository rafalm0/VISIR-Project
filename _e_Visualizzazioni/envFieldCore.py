"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Shared plumbing for the env-field renderers: unit constants, the grayscale colormap, the
source-field reader, time interpolation and the grid/mask/smoothing helpers that BOTH
current renderers (envStreamlines, envParticles) build on.

Nothing here knows how a field is drawn, and nothing here may import `mapPlot` or
`envFieldGif`. The import direction is one-way,

    mapPlot / envFieldGif -> envStreamlines / envParticles -> envFieldStyle -> envFieldCore

so that the shell plots (mapPlot.plot_env_field_shells) and the gif-like plots
(envFieldGif) can share the same renderers without an import cycle.

Split out of envFieldGif.py, which had grown past 500 lines while carrying both the
plumbing and the plotting.
"""

import os

import numpy as np
import pandas as pd
import xarray as xr
import cartopy.crs as ccrs

from Utilita.readConstatsFile import readConstants
from Utilita.angular_utils import Cartesian_decomposition, flipComponents
from _b_Campi.readEnvFields import load_envField

ms2kts = readConstants()['conversion']['ms2kts']

# env field colormap for every gif frame / shell overlay (grayscale, per request)
CMAP = 'Greys'


def parse_gif_times(raw):
    """Normalise the namelist `gif_times` value into a list of ISO strings or None.

    Accepts '' / None (-> None, meaning 'use the CO2 waypoints'), a single ISO string,
    or a list of ISO strings (read_namelist turns a comma-separated field into a list).
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = raw.strip()
        return [raw] if raw else None
    times = [str(x).strip() for x in raw if str(x).strip()]
    return times or None


def _crop(ds, bbox, margin=0.5):
    """Subset the (whole-domain) source Dataset to the map bbox (+margin).

    load_envField returns the full source grid (e.g. the entire Mediterranean); without
    cropping, every frame's pcolormesh/streamplot/interp runs over the whole grid, which is
    very slow. isel with a boolean mask is order-agnostic (source lat may be descending).
    """
    lon_min, lon_max, lat_min, lat_max = bbox
    lon = ds.lon.values
    lat = ds.lat.values
    lon_idx = np.where((lon >= lon_min - margin) & (lon <= lon_max + margin))[0]
    lat_idx = np.where((lat >= lat_min - margin) & (lat <= lat_max + margin))[0]
    if len(lon_idx) == 0 or len(lat_idx) == 0:
        return ds
    return ds.isel(lon=lon_idx, lat=lat_idx)


def _lon_spans(lon_min, lon_max):
    """Split a possibly dateline-crossing lon range into spans that live inside [-180, 180].

    Graph domains arrive in whichever convention the graph namelist uses: the Pacific graph is
    `lonMin: 110, lonMax: 260` (0..360 style), while MAIN_Visualizzazioni can also hand over an
    already-wrapped pair such as (169, -170). Shapefile geometries (Natural Earth, GSHHS) are
    ALWAYS in [-180, 180], so a single `sgeom.box` built from the raw pair silently keeps only
    the part of the world that happens to fall inside it -- on the Pacific route that dropped
    every American coastline and left Asia standing alone.

    Returns a list of (lon_lo, lon_hi) pairs, each inside [-180, 180]: one pair for an ordinary
    domain, two when the window straddles the dateline, and the whole world if it is wider than
    360 degrees.
    """
    lo, hi = float(lon_min), float(lon_max)
    if hi < lo:                     # already-wrapped pair, e.g. (169, -170) -> (169, 190)
        hi += 360.0
    if hi - lo >= 360.0:
        return [(-180.0, 180.0)]
    while lo >= 180.0:              # shift the whole window down into [-180, 180)
        lo -= 360.0
        hi -= 360.0
    while lo < -180.0:
        lo += 360.0
        hi += 360.0
    if hi <= 180.0:
        return [(lo, hi)]
    return [(lo, 180.0), (-180.0, hi - 360.0)]


def _ensure_ascending(lon, lat, comps):
    """streamplot needs strictly increasing lon/lat; flip axes (and the 2D comps) if needed."""
    lon = np.asarray(lon)
    lat = np.asarray(lat)
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        comps = [c[::-1, :] for c in comps]
    if lon[0] > lon[-1]:
        lon = lon[::-1]
        comps = [c[:, ::-1] for c in comps]
    return lon, lat, comps


def _default_times(routes, ref_obj):
    """All reference-route (least-CO2) waypoint times, plus the minimal extra timestamps
    needed for the other routes to reach their destination (their waypoint times that fall
    after the reference route has already ended). Returned as sorted ISO 'Z' strings.
    """
    ref_t = pd.to_datetime(routes[ref_obj]['ISO_date'], utc=True)
    times = set(ref_t)
    last_ref = ref_t.max()
    for obj, df in routes.items():
        if obj == ref_obj:
            continue
        tt = pd.to_datetime(df['ISO_date'], utc=True)
        times.update(t for t in tt if t > last_ref)
    return [t.strftime('%Y-%m-%dT%H:%M:%SZ') for t in sorted(times)]


def _fmt_title_time(t):
    """Human-readable UTC stamp for the frame title."""
    try:
        return pd.to_datetime(t, utc=True).strftime('%Y-%m-%d %H:%M UTC')
    except Exception:
        return str(t)


def _unit_vectors(u, v):
    """Normalise (u, v) to unit direction vectors (NaN where magnitude is 0/invalid), so a
    direction quiver draws uniform-length arrows (magnitude is then only in the raster).
    """
    with np.errstate(invalid='ignore', divide='ignore'):
        n = np.sqrt(u ** 2 + v ** 2)
        return np.where(n > 0, u / n, np.nan), np.where(n > 0, v / n, np.nan)


def _interp(ds, time_str):
    """Env field at a single ISO time.

    Linear time-interpolation while the requested time lies within the netCDF coverage;
    if it lies OUTSIDE (coverage smaller than requested), the field is persisted (held
    constant at the nearest available timestamp) rather than extrapolated.
    """
    t = np.datetime64(str(time_str).replace('Z', ''), 'ns')
    tmin = ds.time.values.min()
    tmax = ds.time.values.max()
    if t < tmin:          # persist: requested time before coverage
        t = tmin
    elif t > tmax:        # persist: requested time after coverage
        t = tmax
    return ds.interp(time=t, method='linear')


def _proj_grid(ax, nx, ny):
    """1-D lon/lat vectors of a grid uniform in the axes' Mercator x/y.

    Mercator is separable (x = x(lon), y = y(lat)), so a grid that is uniform in
    projection space is fully described by two 1-D vectors -- which is what makes
    ds.interp onto it cheap. See envStreamlines for why the regrid is done here rather
    than left to cartopy.
    """
    x = np.linspace(*ax.get_xlim(), nx)
    y = np.linspace(*ax.get_ylim(), ny)
    pc = ccrs.PlateCarree()
    lon = pc.transform_points(ax.projection, x, np.full_like(x, y[len(y) // 2]))[:, 0]
    lat = pc.transform_points(ax.projection, np.full_like(y, x[len(x) // 2]), y)[:, 1]
    return x, y, lon, lat


def _water_mask_fn(lon, lat, water):
    """Nearest-neighbour water lookup on the (possibly descending) source grid.

    Used to reject streamline seeds / particle spawns on land: for a shell field the wet
    mask IS the isochrone corridor, so the same test also keeps particles inside it.
    """
    from scipy.interpolate import RegularGridInterpolator
    lon = np.asarray(lon); lat = np.asarray(lat)
    w = np.asarray(water, dtype=float)
    if lat[0] > lat[-1]:
        lat, w = lat[::-1], w[::-1, :]
    if lon[0] > lon[-1]:
        lon, w = lon[::-1], w[:, ::-1]
    f = RegularGridInterpolator((lat, lon), w, method='nearest',
                                bounds_error=False, fill_value=0)
    return lambda slon, slat: f(np.column_stack([slat, slon])) > 0.5


def _prep_uv(u, v, sigma, min_speed):
    """Land-aware smoothing + slack removal, returning NaN-free arrays for streamplot.

    Smoothing is weight-normalised, smooth(u*valid)/smooth(valid), so the zeros standing
    in for land do not bleed a fake onshore flow into the coast. Cells slower than
    min_speed are zeroed because streamplot terminates a trajectory on zero speed, which
    stops lines from meandering through near-stagnant water (where the frame-to-frame
    wobble is largest and the least informative).
    """
    valid = np.isfinite(u) & np.isfinite(v)
    u = np.where(valid, np.nan_to_num(u), 0.0)
    v = np.where(valid, np.nan_to_num(v), 0.0)
    if sigma:
        from scipy.ndimage import gaussian_filter
        w = gaussian_filter(valid.astype(float), sigma)
        us = gaussian_filter(u, sigma)
        vs = gaussian_filter(v, sigma)
        ok = w > 0.05
        u = np.where(ok & valid, us / np.where(ok, w, 1.0), 0.0)
        v = np.where(ok & valid, vs / np.where(ok, w, 1.0), 0.0)
    mag = np.hypot(u, v)
    if min_speed:
        slack = ~(mag >= min_speed)
        u = np.where(slack, 0.0, u)
        v = np.where(slack, 0.0, v)
    return u, v, mag


def _build_source_ds(field, startDate, n_days, src_file='', var_names=None):
    """Assemble a time-dependent xarray Dataset (time, lat, lon) of the raw source field.

    Uses load_envField -- the same dual-source reader makeNetCDF uses -- so the gif frames
    read exactly the same source fields as the shell plots whether the forcing came from
    the operational daily feed or from a netCDF the user supplied. `src_file` is that
    user file (the Campi namelist key `forcing_fileNames.<field>`); empty means the
    operational feed. It used to call the operational reader unconditionally, so a job
    configured with its own file got shell maps but no gif frames.

    Components are returned in the SOURCE units (m/s for current and wind); the
    conversion to knots is done by the callers, since the shell path feeds the same
    renderers arrays that are already in knots. Returns None if no source is available.

    The sentinel scrubbing below (|x| > 1e4, Hs > 50, Th_w < 0) stays HERE on purpose: it
    is the gif's own handling of the operational feed's raw fill values, and moving it
    into load_envField would change what make_crt_nc/make_wave_nc receive.
    """
    field = field.lower()
    if field in ('current', 'curr'):
        lats, lons, times, uo, vo = load_envField('current', startDate, n_days, netCDF_path=src_file, var_names=var_names)
        if lats is None:
            return None
        uo = np.asarray(uo, dtype=float)
        vo = np.asarray(vo, dtype=float)
        uo[np.abs(uo) > 1e4] = np.nan
        vo[np.abs(vo) > 1e4] = np.nan
        return xr.Dataset(
            {'uo': (('time', 'lat', 'lon'), uo), 'vo': (('time', 'lat', 'lon'), vo)},
            coords={'time': np.asarray(times, dtype='datetime64[ns]'),
                    'lat': np.asarray(lats), 'lon': np.asarray(lons)})

    if field == 'wind':
        lats, lons, times, U10M, V10M = load_envField('wind', startDate, n_days, netCDF_path=src_file, var_names=var_names)
        if lats is None:
            return None
        U10M = np.asarray(U10M, dtype=float)
        V10M = np.asarray(V10M, dtype=float)
        U10M[np.abs(U10M) > 1e3] = np.nan
        V10M[np.abs(V10M) > 1e3] = np.nan
        return xr.Dataset(
            {'U10M': (('time', 'lat', 'lon'), U10M), 'V10M': (('time', 'lat', 'lon'), V10M)},
            coords={'time': np.asarray(times, dtype='datetime64[ns]'),
                    'lat': np.asarray(lats), 'lon': np.asarray(lons)})

    if field == 'wave':
        lats, lons, times, Hs, Th_w, _su, _sv = load_envField('wave', startDate, n_days, netCDF_path=src_file, var_names=var_names, use_stokes=False)
        if lats is None:
            return None
        Hs = np.asarray(Hs, dtype=float)
        Th_w = np.asarray(Th_w, dtype=float)
        Hs[Hs > 50] = np.nan            # fill / land
        Th_w[Th_w < 0] = np.nan
        Hs_u, Hs_v = Cartesian_decomposition(Th_w)
        Hs_u, Hs_v = flipComponents(Hs_u, Hs_v)   # wave is in FROM convention (cf. make_wave_nc)
        return xr.Dataset(
            {'wave_height': (('time', 'lat', 'lon'), Hs),
             'Hs_u': (('time', 'lat', 'lon'), Hs_u),
             'Hs_v': (('time', 'lat', 'lon'), Hs_v)},
            coords={'time': np.asarray(times, dtype='datetime64[ns]'),
                    'lat': np.asarray(lats), 'lon': np.asarray(lons)})

    return None
