"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Particle renderer for the surface-current field (mode='particles').

A drifting cloud drawn as Windy-style comet streaks. For the gif-like frames the advection
(advect_particles) runs ONCE, serially, in the parent process and the drawing
(draw_particles) runs per frame in a worker. For a shell map there is a single field, so
the same advection is run for one frame through _UVStatic and the result is a static flow
texture. The knobs live in envFieldStyle; this module must not import mapPlot/envFieldGif.
"""

import numpy as np
import matplotlib.collections as mcoll
import matplotlib.colors as mcolors
import cartopy.crs as ccrs

from _e_Visualizzazioni.envFieldCore import ms2kts, _prep_uv, _water_mask_fn
from _e_Visualizzazioni.envFieldStyle import resolve_stream_kw


# --- particle streaks (mode='particles') --------------------------------------------
# Windy-style comet trails: many small particles drifting with the flow, each drawn as a
# short streak that is opaque at the head and fades out along the tail, so its LENGTH is
# proportional to the local speed. Three things make this fundamentally different from the
# streamlines next door, and all three are easy to get wrong:
#
# * DISPLAY TIME, NOT PHYSICAL TIME. Over a 28 deg wide map a 0.4 kn current carries a
#   particle ~0.5 km per 30-min frame -- 0.02 % of the map width, i.e. no visible motion at
#   all. Every animation of this kind (Windy, earth.nullschool.net) therefore advects at an
#   exaggerated rate, and so does this one: `step_frac` states how far a MEDIAN-speed
#   particle should travel per frame as a fraction of the map width, and the advection step
#   `dt_h` is derived from it ONCE, from the median speed over the whole run, so the
#   animation keeps one constant rate. The motion is therefore a picture of the field's
#   GEOMETRY and of RELATIVE speeds. A streak is NOT a 30-minute trajectory and its length
#   must never be read as a distance -- say so in any caption.
#
# * STATE BETWEEN FRAMES. A particle's position at frame k+1 follows from frame k, but the
#   frames are rendered by independent worker processes that share nothing. The whole run is
#   therefore advected in ONE serial pass in the parent process (advect_particles) and each
#   frame is handed its own finished trail array. This is also why the RNG here is safe: it
#   is drawn once, in the parent, never inside a worker -- unlike the streamlines' seed grid,
#   which every worker recomputes and which must stay deterministic for that reason.
#
# * THE TRAIL LIVES INSIDE ONE FRAME. A streak is the particle's path across the `substeps`
#   of that single frame, not its positions at earlier frames. That is what keeps it short
#   and makes its length automatically proportional to speed, with one knob (`step_frac`)
#   controlling motion and streak length together -- and it is what makes the renderer work
#   on a single static field too (the shell case).
KM_PER_DEG = 111.195      # mean meridional degree [km]
KN_TO_KMH = 1.852


class _UVTime:
    """(u,v) [kn] at ANY requested time, smoothed, with the two bracketing slices cached.

    Same result as envFieldCore._interp: linear in time between the bracketing netCDF steps,
    held constant (persisted) outside coverage. The frames are the route's own waypoint
    times, so the field must follow those timestamps and not snap to the netCDF hours -- a
    30-min waypoint really is interpolated between the hourly steps, exactly as the raster is.

    What it avoids is the COST: _interp runs ds.interp over the whole cropped cube for every
    frame, which dominates the advection loop. Blending only the two bracketing slices is the
    same arithmetic on a fraction of the data. The land-aware smoothing is applied to those
    slices and the SMOOTHED fields are blended, which is equivalent because
    smooth(u*wet)/smooth(wet) is linear in u -- the denominator depends only on the land mask,
    which does not vary in time for currents.

    Input units: the source cube is in m/s (load_envField), converted to knots here.
    """

    def __init__(self, ds, sigma=0.0, keep=3):
        self.ds, self.sigma, self.keep = ds, sigma, keep
        self.tv = ds.time.values
        self._slices = {}

    def _slice(self, i):
        if i not in self._slices:
            if len(self._slices) >= self.keep:      # bounded: 2 brackets are ever live
                self._slices.pop(next(iter(self._slices)))
            d = self.ds.isel(time=i)
            u = d['uo'].transpose('lat', 'lon').values * ms2kts
            v = d['vo'].transpose('lat', 'lon').values * ms2kts
            if self.sigma:
                wet = np.isfinite(u) & np.isfinite(v)
                us, vs, _ = _prep_uv(u, v, self.sigma, 0)
                u = np.where(wet, us, np.nan)       # keep land NaN: it triggers the respawn
                v = np.where(wet, vs, np.nan)
            self._slices[i] = (u, v)
        return self._slices[i]

    def at(self, time_str):
        t = np.datetime64(str(time_str).replace('Z', ''), 'ns')
        tv = self.tv
        if t <= tv[0]:                              # persist, exactly like _interp
            return self._slice(0)
        if t >= tv[-1]:
            return self._slice(len(tv) - 1)
        j = int(np.searchsorted(tv, t))
        i = j - 1
        w = float((t - tv[i]) / (tv[j] - tv[i]))
        u0, v0 = self._slice(i)
        u1, v1 = self._slice(j)
        return (1 - w) * u0 + w * u1, (1 - w) * v0 + w * v1


class _UVStatic:
    """Constant-field stand-in for _UVTime: ONE slice, u/v already in KNOTS.

    This is what lets a SHELL map use the particle renderer. A shell is a single composite
    field, but it is not timeless: each isochrone band holds the forcing at that band's own
    time (one isochrone step, typically 1 h, apart), so advecting a cloud through the
    composite is a legitimate picture of the flow the ship actually met along the corridor.
    With a single frame there is no motion, so the result is a static flow texture; a streak
    still reads as relative speed and direction, never as a distance.

    Applies the same land-aware _prep_uv smoothing _UVTime does, so both paths agree; land
    (and, on a shell, everything outside the corridor) stays NaN, which is what makes a
    particle die and respawn there.
    """

    def __init__(self, u_kn, v_kn, lon, lat, sigma=0.0):
        u = np.asarray(u_kn, dtype=float)
        v = np.asarray(v_kn, dtype=float)
        self.lon = np.asarray(lon, dtype=float)   # advect_particles reads the grid off here
        self.lat = np.asarray(lat, dtype=float)
        if sigma:
            wet = np.isfinite(u) & np.isfinite(v)
            us, vs, _ = _prep_uv(u, v, sigma, 0)
            u = np.where(wet, us, np.nan)
            v = np.where(wet, vs, np.nan)
        self._uv = (u, v)
        self.tv = np.array([np.datetime64('1970-01-01', 'ns')])

    def at(self, time_str=None):
        return self._uv


def _uv_sampler(u, v, lon, lat):
    """Bilinear (u,v) [kn] sampler on the source grid; NaN on land and off-domain.

    NaN propagates through the bilinear weights, so a particle that drifts within one cell
    of the coast samples NaN and is respawned rather than beaching itself. u,v come from
    _UVTime/_UVStatic, i.e. already smoothed: the raw 1/24 deg field is eddy-dominated and
    particles in it jitter instead of tracing the circulation (`p_smooth`, in SOURCE cells --
    unlike the streamlines' `smooth`, which is in regrid cells).
    """
    from scipy.interpolate import RegularGridInterpolator
    u = np.asarray(u, float).copy()
    v = np.asarray(v, float).copy()
    la, lo = np.asarray(lat, float), np.asarray(lon, float)
    if la[0] > la[-1]:
        la, u, v = la[::-1], u[::-1, :], v[::-1, :]
    if lo[0] > lo[-1]:
        lo, u, v = lo[::-1], u[:, ::-1], v[:, ::-1]
    fu = RegularGridInterpolator((la, lo), u, bounds_error=False, fill_value=np.nan)
    fv = RegularGridInterpolator((la, lo), v, bounds_error=False, fill_value=np.nan)

    def sample(plon, plat):
        pts = np.column_stack([plat, plon])
        return fu(pts), fv(pts)
    return sample


def _median_speed(uvt, min_speed, n_probe=8):
    """Median wet-cell speed [kn] of the FIELD, used to set the display rate once.

    Probed over the netCDF coverage, deliberately NOT over the requested frame times: the
    display rate then depends only on (field, domain, step_frac), so a 3-frame test render
    drifts at exactly the same rate as a full 146-frame one, and a coarser `times` sampling
    does not change the look. The consequence to keep in mind is the other side of the same
    coin: particle motion advances per FRAME, not per hour of field time, so halving the
    frame cadence does not halve the drift.
    """
    med = []
    tv = uvt.tv
    for k in np.linspace(0, len(tv) - 1, min(n_probe, len(tv))).astype(int):
        u, v = uvt.at(tv[k])
        m = np.hypot(u, v)
        m = m[np.isfinite(m) & (m >= min_speed)]
        if m.size:
            med.append(float(np.median(m)))
    return float(np.median(med)) if med else 0.3


def advect_particles(ds, times, stream_kw=None, bbox=None, uv=None):
    """Advect the particle cloud through the whole run, once, in the parent process.

    ds    : the time-dependent source Dataset (uo/vo in m/s). Ignored when `uv` is given.
    uv    : optional pre-built field sampler exposing .at(t) and .tv -- pass a _UVStatic to
            advect through a SINGLE field (the shell case) instead of a time-dependent cube.
            Everything else (the RK2 loop, the water-only rejection seeding, the display-rate
            derivation) is shared between the two paths.

    Returns (frames, dt_h): `frames` holds one dict per requested time,
    {'xy': (n_part, substeps+1, 2) float32 lon/lat, head LAST, NaN where the trail is not
    drawable (just respawned / ran into land / left the domain), 'dt_h': dt_h}. `dt_h` is
    the derived hours of advection per frame -- a DISPLAY rate, see the note above.
    """
    spec = resolve_stream_kw(stream_kw)
    if uv is None:
        lon, lat = ds.lon.values, ds.lat.values
    else:
        lon, lat = uv.lon, uv.lat
    lon0, lon1 = (bbox[0], bbox[1]) if bbox else (float(np.min(lon)), float(np.max(lon)))
    lat0, lat1 = (bbox[2], bbox[3]) if bbox else (float(np.min(lat)), float(np.max(lat)))
    n = int(spec['n_part'])
    sub = max(1, int(spec['substeps']))
    life = max(1, int(spec['life']))
    rng = np.random.default_rng(spec['seed'])     # parent-process only, see the note above

    # One time-interpolating field cache for the whole pass: every frame is sampled at ITS
    # OWN timestamp (the route waypoint times), see _UVTime.
    uvt = uv if uv is not None else _UVTime(ds, spec['p_smooth'])

    med = _median_speed(uvt, spec['min_speed'])
    width_km = (lon1 - lon0) * KM_PER_DEG * np.cos(np.deg2rad(0.5 * (lat0 + lat1)))
    dt_h = spec['step_frac'] * width_km / (max(med, 1e-3) * KN_TO_KMH)

    # Seed IN WATER only. A Mediterranean bbox is half land (Italy, the Balkans, North
    # Africa): a uniform draw puts ~half the cloud ashore, where it samples NaN, dies on its
    # first substep and is respawned -- so most particles would carry a 1-point trail and the
    # cloud would churn instead of drifting. Rejection-sample against the same water mask the
    # streamline seed grid uses. On a SHELL field that mask is the isochrone corridor, so the
    # cloud is confined to the corridor for free.
    is_water = _water_mask_fn(lon, lat, np.isfinite(uvt.at(times[0])[0]))
    plon = np.empty(n); plat = np.empty(n)
    age = rng.integers(0, life, n).astype(float)  # staggered, so respawns never pulse

    def respawn(mask):
        todo = np.flatnonzero(mask)
        for _ in range(40):                       # ~50 % water -> converges immediately
            if todo.size == 0:
                break
            clon = rng.uniform(lon0, lon1, todo.size)
            clat = rng.uniform(lat0, lat1, todo.size)
            wet = is_water(clon, clat)
            plon[todo[wet]] = clon[wet]
            plat[todo[wet]] = clat[wet]
            age[todo[wet]] = 0.0
            todo = todo[~wet]
        if todo.size:                             # give up: park them off-map, retried next frame
            plon[todo] = np.nan; plat[todo] = np.nan; age[todo] = 0.0
    respawn(np.ones(n, bool))

    h = dt_h / sub
    frames = []
    for t in times:
        sample = _uv_sampler(*uvt.at(t), lon, lat)   # interpolated to the frame's own time
        xy = np.full((n, sub + 1, 2), np.nan, np.float32)
        xy[:, 0, 0], xy[:, 0, 1] = plon, plat
        dead = np.zeros(n, bool)
        for s in range(1, sub + 1):
            u1, v1 = sample(plon, plat)                      # RK2 midpoint
            bad = ~(np.isfinite(u1) & np.isfinite(v1))
            u1 = np.where(bad, 0.0, u1); v1 = np.where(bad, 0.0, v1)
            cosl = np.cos(np.deg2rad(plat)).clip(0.1, None)
            f = KN_TO_KMH * 0.5 * h / KM_PER_DEG
            mlon, mlat = plon + u1 * f / cosl, plat + v1 * f
            u2, v2 = sample(mlon, mlat)
            bad |= ~(np.isfinite(u2) & np.isfinite(v2))
            u2 = np.where(bad, 0.0, u2); v2 = np.where(bad, 0.0, v2)
            slow = np.hypot(u2, v2) < spec['min_speed']      # stubs in slack water
            g = KN_TO_KMH * h / KM_PER_DEG
            plon = np.where(slow, plon, plon + u2 * g / cosl)
            plat = np.where(slow, plat, plat + v2 * g)
            dead |= bad | (plon < lon0) | (plon > lon1) | (plat < lat0) | (plat > lat1)
            xy[:, s, 0] = np.where(dead, np.nan, plon)       # trail stops where it died
            xy[:, s, 1] = np.where(dead, np.nan, plat)
        frames.append({'xy': xy, 'dt_h': dt_h})
        age += 1.0
        respawn(dead | (age >= life))
    return frames, dt_h


def draw_particles(ax, particles, spec, transform=None, zorder=2):
    """Draw one frame of comet streaks as a single LineCollection.

    Per-segment RGBA is the only way to taper a streak: one collection carries one alpha, so
    the fade has to live in the colours (the same reason as _fade_cmap). Coordinates are
    projected here rather than handed to cartopy as a lon/lat collection, matching what the
    streamlines do and keeping one transform call for tens of thousands of segments.

    zorder: the SAME layer as the magnitude raster this draws over (the raster is added
            first, so insertion order keeps the streaks on top of it), and strictly below the
            land polygons. The halo underlay and the streaks share it for the same reason.
    """
    xy = np.asarray(particles['xy'])
    dt_h = float(particles['dt_h'])
    n, k, _ = xy.shape
    if k < 2:
        return None

    p = ax.projection.transform_points(ccrs.PlateCarree(),
                                       xy[..., 0].ravel(), xy[..., 1].ravel())
    X = p[:, 0].reshape(n, k); Y = p[:, 1].reshape(n, k)
    segs = np.stack([np.stack([X[:, :-1], Y[:, :-1]], -1),
                     np.stack([X[:, 1:], Y[:, 1:]], -1)], axis=2)      # (n, k-1, 2, 2)

    ramp = (np.arange(1, k) / (k - 1.0)) ** spec['p_taper']            # 0 tail -> 1 head
    alpha = np.repeat(ramp[None, :], n, 0) * spec['p_alpha']
    lw = np.repeat((spec['p_lw'] * (spec['p_lw_tail'] +
                                    (1 - spec['p_lw_tail']) * ramp))[None, :], n, 0)

    if spec['fade']:   # dim the WHOLE streak by the particle's own speed. In particle mode
                       # the fade is always an alpha ramp: 'lightness' would pale the streak
                       # into the light (slow-current) end of the Greys raster.
        with np.errstate(invalid='ignore'):   # dead particles carry NaN lat/lon by design
            length_km = np.nansum(np.hypot(np.diff(xy[..., 0], axis=1) *
                                           np.cos(np.deg2rad(xy[:, :-1, 1])),
                                           np.diff(xy[..., 1], axis=1)), axis=1) * KM_PER_DEG
        speed = length_km / max(dt_h * KN_TO_KMH, 1e-9)                # kn, exact: dt is fixed
        r = np.clip(speed / (spec['fade_vmax'] or spec['vmax']), 0, 1) ** spec['fade_gamma']
        alpha *= (spec['fade_min'] + (1 - spec['fade_min']) * r)[:, None]

    ok = np.isfinite(segs).all(axis=(2, 3))
    rgb = np.asarray(mcolors.to_rgb(spec['p_color'] or spec['color']))
    rgba = np.concatenate([np.tile(rgb, (int(ok.sum()), 1)),
                           alpha[ok][:, None].clip(0, 1)], axis=1)
    if spec['stroke']:
        # The halo is a second, WIDER WHITE collection underneath -- NOT pe.withStroke.
        # withStroke on a 40k-segment collection costs ~12 s of savefig against ~0.9 s
        # without it (measured): the stroke machinery re-draws every path individually.
        # An underlay is one extra collection, i.e. roughly one extra cheap draw. Its alpha
        # follows the same per-segment ramp (times stroke_alpha) so it cannot leave a white
        # ghost where the streak has already faded out.
        sa = 1.0 if spec['stroke_alpha'] is None else spec['stroke_alpha']
        halo_rgba = np.concatenate([np.ones((int(ok.sum()), 3)),
                                    (alpha[ok] * sa).clip(0, 1)[:, None]], axis=1)
        ax.add_collection(mcoll.LineCollection(segs[ok], colors=halo_rgba,
                                               linewidths=lw[ok] + 1.2, zorder=zorder))
    lc = mcoll.LineCollection(segs[ok], colors=rgba, linewidths=lw[ok],
                              capstyle='round', zorder=zorder)
    ax.add_collection(lc)
    return lc


_draw_particles = draw_particles      # the pre-split private name, kept for old callers
