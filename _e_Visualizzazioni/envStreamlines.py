"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Streamline renderer for the surface-current field (mode='streamlines').

Fixed-anchor streamlines: a deterministic seed grid, short trajectories, optional
speed-scaled width and a magnitude fade. The knobs themselves live in envFieldStyle;
this module is only the drawing. Used by BOTH the gif-like frames (envFieldGif) and the
shell maps (mapPlot.plot_env_field_shells), so it must not import either of them.
"""

import numpy as np
import matplotlib.axes as maxes
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import cartopy.crs as ccrs

from _e_Visualizzazioni.envFieldCore import _prep_uv, _proj_grid, _water_mask_fn


# --- surface-current streamlines ----------------------------------------------------
# Why every knob here exists:
#
# * FIXED SEEDS. Without `start_points` streamplot picks its own seeds -- it walks a
#   density grid and starts a trajectory only where no earlier one passed -- so the seed
#   set is a function of the field itself and the whole pattern reshuffles between
#   frames. That is what made persistent features (gyres, the Algerian current) unwatchable
#   in the previous VISIR-2 gif frames. The seed grid here is deterministic (never
#   np.random), so every frame AND every worker process draws the identical anchors.
#   `broken=False` (broken_streamlines) additionally removes the collision truncation,
#   which is field-dependent too.
#
# * SHORT LINES. A long streamline wanders far enough that a 30-min field change
#   reshapes it even from a fixed anchor. `maxlength` (axes coords, matplotlib default
#   4.0) is the main persistence knob. CAREFUL: `minlength` (default 0.1) silently
#   DISCARDS trajectories shorter than itself, so it must come down together with
#   maxlength. With direction='both' the arrowhead lands on the trajectory MIDPOINT,
#   i.e. exactly on the seed, so the arrowheads are perfectly stationary.
#
# * SMOOTHING. At 1/24 deg over a 28x10 deg domain the field is eddy-dominated and
#   streamlines tangle into noise at any seed density. `smooth` (gaussian sigma, in
#   regrid cells) is applied to u,v before integrating so the lines trace the
#   large-scale, persistent flow. `raster_smooth` does the same for the magnitude
#   raster; 0 keeps the raster on the RAW field.
#
# * OWN REGRID. cartopy's GeoAxes.streamplot regrids u,v into Mercator coordinates with
#   regrid_shape = 30*density and forwards **kwargs untouched to matplotlib -- it never
#   transforms `start_points`, so lon/lat seeds are read as Mercator metres and
#   rejected. We instead interpolate onto a grid uniform in Mercator x/y and call
#   matplotlib's streamplot directly: grid resolution and `density` become independent
#   knobs, the density mask is aspect-correct on a wide domain, and projection-uniform
#   seeds look regular on screen instead of stretched northwards. Mercator is separable
#   (x=x(lon), y=y(lat)) so the target grid is two 1-D lon/lat vectors and ds.interp is
#   cheap; being conformal its local scale factor is isotropic, so integrating raw (u,v)
#   in projection coordinates gives exactly the right streamline GEOMETRY (only the
#   parametrisation along the line differs).
#
# * FADE. Line WIDTH alone still draws slack water with the same ink as a real jet, so weak,
#   uninformative flow competes for attention. `fade` additionally ramps the ink INTENSITY
#   with |crt| at each point. It is carried by a COLORMAP (see _fade_cmap), not by an
#   `alpha=` on the artist, because streamplot returns ONE LineCollection for the whole
#   field: a per-artist alpha is uniform, whereas a 2-D `color` array makes matplotlib emit
#   one segment per integration step with `set_array`/cmap/norm -- and colour each arrowhead
#   with cmap(norm(value)) -- so lines and heads fade per point for free, with no change to
#   the integration or the seeding. `stroke_alpha` exists because an OPAQUE white halo under
#   a faded line paints a white ghost brighter than the raster it sits on.

def _seed_grid(x0, x1, y0, y1, nx, ny, inset=0.02):
    """Deterministic (nx*ny, 2) seed grid, inset from the boundary.

    streamplot rejects start_points on/outside the domain edge, hence the inset.
    """
    dx, dy = x1 - x0, y1 - y0
    sx = np.linspace(x0 + inset * dx, x1 - inset * dx, nx)
    sy = np.linspace(y0 + inset * dy, y1 - inset * dy, ny)
    SX, SY = np.meshgrid(sx, sy)
    return np.column_stack([SX.ravel(), SY.ravel()])


def _fade_cmap(base_color, mode, fade_min, gamma, n=256):
    """Colormap of ONE colour whose visibility ramps with the mapped value (see FADE above).

    'alpha'     : constant RGB, alpha = fade_min + (1-fade_min)*t**gamma -- see-through lines
    'lightness' : constant alpha, RGB blended towards white by the same ramp -- pale lines
    """
    t = np.linspace(0.0, 1.0, n) ** gamma
    rgb = np.asarray(mcolors.to_rgb(base_color))
    rgba = np.ones((n, 4))
    if mode == 'alpha':
        rgba[:, :3] = rgb
        rgba[:, 3] = fade_min + (1.0 - fade_min) * t
    elif mode == 'lightness':
        rgba[:, :3] = 1.0 - (1.0 - rgb)[None, :] * np.maximum(t, fade_min)[:, None]
    else:
        raise ValueError(f"unknown fade {mode!r}; expected None, 'alpha' or 'lightness'")
    return mcolors.ListedColormap(rgba)


def draw_streamlines(ax, d, lon, lat, water, spec, vmax, zorder=2):
    """Draw fixed-anchor streamlines of the current field at one time.

    ax    : the Mercator GeoAxes (its x/y limits define the projection-uniform regrid)
    d     : Dataset with uo/vo ALREADY IN KNOTS on (lat, lon). The two call sites differ in
            source units -- the gif reads m/s from load_envField, the shells read knots
            straight out of curr.nc -- so the conversion belongs to the caller.
    lon,lat, water : the SOURCE grid axes and its wet mask (for the seed water test). On a
            shell field that mask is the isochrone corridor, which keeps the seeds inside it.
    spec  : a resolved style spec (envFieldStyle.resolve_stream_kw)
    vmax  : raster cap [kn], the reference for linewidth='speed'
    zorder: the SAME layer as the magnitude raster this draws over (the raster is added
            first, so insertion order keeps the lines on top of it), and strictly below the
            land polygons
    Returns matplotlib's StreamplotSet.
    """
    # --- streamlines, on a grid uniform in projection space (see the note above)
    x, y, tlon, tlat = _proj_grid(ax, *spec['regrid'])
    di = d.interp(lon=tlon, lat=tlat)
    u, v, m = _prep_uv(di['uo'].transpose('lat', 'lon').values,
                       di['vo'].transpose('lat', 'lon').values,
                       spec['smooth'], spec['min_speed'])
    kw = dict(density=spec['density'], arrowsize=spec['arrowsize'],
              arrowstyle=spec['arrowstyle'], maxlength=spec['maxlength'],
              minlength=spec['minlength'], broken_streamlines=spec['broken'],
              integration_direction=spec['direction'], zorder=zorder,
              linewidth=(m / vmax * spec['lw_gain'] + spec['lw_min']
                         if spec['linewidth'] == 'speed' else spec['linewidth']))
    if spec['fade']:   # per-POINT ink, carried by the colormap (see FADE above). `m` is the
                       # same smoothed magnitude the line width uses, so the two agree.
        kw['color'] = m
        kw['cmap'] = _fade_cmap(spec['color'], spec['fade'], spec['fade_min'],
                                spec['fade_gamma'])
        kw['norm'] = mcolors.Normalize(vmin=0.0, vmax=spec['fade_vmax'] or spec['vmax'],
                                       clip=True)
    else:
        kw['color'] = spec['color']
    if spec['seeds'] is not None:
        xy = _seed_grid(x[0], x[-1], y[0], y[-1], *spec['seeds'])
        sll = ccrs.PlateCarree().transform_points(ax.projection, xy[:, 0], xy[:, 1])
        kw['start_points'] = xy[_water_mask_fn(lon, lat, water)(sll[:, 0], sll[:, 1])]
    # x/y already ARE the axes' data coordinates -> bypass cartopy's own regridding
    sp = maxes.Axes.streamplot(ax, x, y, u, v, **kw)

    sa = spec['stroke_alpha']
    halo = ([pe.withStroke(linewidth=2.4, foreground='w',
                           **({} if sa is None else {'alpha': sa}))]
            if spec['stroke'] else None)
    if halo:
        sp.lines.set_path_effects(halo)
    for a in ax.patches:                # streamplot adds one patch per arrowhead
        if isinstance(a, mpatches.FancyArrowPatch):
            if spec['head_lw']:
                a.set_linewidth(spec['head_lw'])
            if halo:
                a.set_path_effects(halo)
    return sp
