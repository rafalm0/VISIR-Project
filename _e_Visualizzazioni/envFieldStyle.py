"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

The one style registry for the env-field overlays: every knob, its default, and the named
presets. Shared by the gif-like frames (envFieldGif) and the shell maps
(mapPlot.plot_env_field_shells) so the two look identical.

Two independent blocks:
  * STREAM_* -- the CURRENT field. Both renderers read the SAME resolved spec; `mode`
    selects which one consumes it (see envStreamlines / envParticles for the reasoning
    behind the values).
  * QUIVER_* -- the WIND and WAVE direction arrows, sized as a fraction of the map so the
    same numbers work on a 28-degree Mediterranean domain and on a 9-degree Tyrrhenian one.
"""

import numpy as np


STREAM_DEFAULTS = dict(
    mode='streamlines',   # 'streamlines' (everything below) | 'particles' (see the particle
                          # section further down: a different renderer, not a restyling)
    regrid=(140, 60),     # streamline grid, uniform in projection space
    smooth=1.5,           # gaussian sigma [regrid cells] on u,v (0 = raw field)
    seeds=(26, 12),       # fixed seed grid (nx, ny); None -> matplotlib auto-seeding
    density=(12, 12),     # streamplot collision mask; fine mask = fewer truncations
    broken=False,         # broken_streamlines
    maxlength=0.14,       # axes coords: THE persistence knob
    minlength=0.01,       # must stay below maxlength or lines are silently dropped
    direction='both',     # 'both' -> seed is the midpoint (and the arrowhead sits on it)
    linewidth='speed',    # scalar, or 'speed' -> width proportional to |crt|
    lw_gain=1.8,          # linewidth='speed': lw = |crt|/vmax * lw_gain + lw_min
    lw_min=0.3,           # thin strokes antialias to grey -> the 'soft' look
    color='dimgray',      # keep the colour DARK: a light line loses contrast against the dark
                          # (fast-current) end of the Greys raster, halo or not -- weak flow is
                          # de-emphasised by opacity (see fade), not by lightening every line
    arrowsize=1.4,
    arrowstyle='->',      # '->' thin open head | '-|>' filled triangle
    head_lw=1.0,          # stroke weight of the arrowheads. matplotlib only forwards a
                          # SCALAR linewidth to the arrow patches, so with
                          # linewidth='speed' the open heads would otherwise be drawn at
                          # the 1.0 default and look thinner than the lines they cap.
    stroke=True,          # white halo on lines and heads, for contrast over dark Greys
    fade=None,            # None (uniform ink) | 'alpha' (see-through) | 'lightness' (pale)
    fade_vmax=None,       # kn at which the ink is FULLY drawn (None -> vmax, the raster cap)
    fade_gamma=1.0,       # ramp exponent: 1 linear, 2 = weak currents fade much faster
    fade_min=0.06,        # ink floor at zero speed (0 would erase slack water completely)
    stroke_alpha=None,    # halo opacity; None = opaque. Attenuate it whenever fade is on.
    vmax=1.5,             # raster cap [kn] (3 kn washes the Med field out to white)
    raster_smooth=0.0,    # gaussian sigma [source cells] on the raster (0 = raw)
    min_speed=0.05,       # kn: zero the flow below this so lines stop in slack water
    # --- mode='particles' only (ignored by the streamline renderer) ---
    n_part=3000,          # particles in the cloud. Judge this on the WHOLE map, never on a
                          # zoom: what reads as clean comets at 2x turns into a LIC-like
                          # texture at full frame and starts competing with the routes.
    substeps=8,           # integration steps per frame == points in one streak
    step_frac=0.020,      # DISPLAY RATE: median-speed travel per frame, as a fraction of the
                          # map width. This is what makes the motion visible at all; it is
                          # not physical time (see the particle section).
    life=40,              # frames a particle lives before being respawned elsewhere
    seed=20250325,        # RNG seed; drawn in the PARENT process only
    p_smooth=4.0,         # gaussian sigma [SOURCE cells] on u,v before advection
    p_color=None,         # None -> spec['color']
    p_lw=0.9,             # streak width at the head
    p_lw_tail=0.1,       # width at the tail, as a fraction of p_lw
    p_alpha=0.8,          # opacity at the head
    p_taper=1.4,          # tail fade exponent: higher = shorter-looking, sharper comet
                          # (the figure is ~1000 px wide against the 3292 px of the reference
                          #  recording, so a streak set as a FRACTION OF THE MAP needs to be
                          #  ~2x longer here than it looks there before the taper is visible)
)

# Named alternatives, all measured on 12 consecutive frames (mean consecutive-frame
# pixel change over the map area, normalised by ink coverage):
#   speed-thin      speed-scaled line width + thin open arrowheads, soft strokes
#   speed-bold      the same with heavier lines and arrowheads
#   speed-long      the same with longer, more flowing tails (maxlength 0.20)
#   smooth-raster   speed-thin + a smoothed magnitude raster (NOT the raw field)
#   calm            uniform-width lines, filled heads; least measured flicker
#   texture         many short thin lines, no heads; LIC-like
#   speed-fade      speed-thin + ink intensity ~ |crt|: slack water recedes, jets dominate
#   particles       NOT streamlines: a drifting particle cloud, comet streaks, Windy-like
#   particles-dense the same, heavier: more particles, longer and more opaque streaks
#   particles-long  fewer particles, longer trails -- more 'flowing', less 'swarming'
#   auto            the old matplotlib-seeded look (what VISIR-2 drew before this registry)
STREAM_PRESETS = {
    'speed-thin':    {},
    # Ink intensity proportional to |crt|. Numbers set by a 15-variant sweep: saturating at
    # 0.6 kn (1.5 kn leaves the Med domain almost blank, since ordinary circulation is
    # 0.2-0.4 kn), a 0.12 floor so ordinary circulation stays readable, a 0.35 halo (an
    # opaque one ghosts white through the faded lines), and heavier strokes/heads to buy back
    # the opacity the fade takes off the anchors the eye tracks.
    'speed-fade':    dict(fade='alpha', fade_vmax=0.6, fade_min=0.12, stroke_alpha=0.35,
                          lw_gain=2.2, lw_min=0.35, head_lw=1.3, arrowsize=1.5),
    # A drifting cloud instead of fixed lines. The fade is on by default with a high floor
    # (0.18): unlike a streamline, a slow particle is ALREADY de-emphasised by its own short
    # streak, so the speed dimming only has to finish the job. The halo is faint because a
    # streak is thin and short, and an opaque one would double its ink.
    'particles':     dict(mode='particles', fade='alpha', fade_vmax=0.6, fade_min=0.18,
                          stroke=True, stroke_alpha=0.20),
    'particles-dense': dict(mode='particles', n_part=5000, step_frac=0.022, p_lw=1.2,
                            p_alpha=0.95, p_taper=1.3, fade='alpha', fade_vmax=0.6,
                            fade_min=0.30, stroke=True, stroke_alpha=0.25),
    'particles-long': dict(mode='particles', n_part=2500, step_frac=0.032, substeps=10,
                           p_taper=1.7, fade='alpha', fade_vmax=0.6, fade_min=0.20,
                           stroke=True, stroke_alpha=0.20),
    'smooth-raster': dict(raster_smooth=3.0, vmax=1.2),
    'calm':          dict(seeds=(22, 10), maxlength=0.12, linewidth=1.1,
                          arrowsize=1.0, arrowstyle='-|>'),
    'speed-long':    dict(maxlength=0.20, minlength=0.02),
    'speed-bold':    dict(lw_gain=2.4, lw_min=0.5, head_lw=1.4, arrowsize=1.6),
    'texture':       dict(regrid=(200, 85), seeds=(56, 26), smooth=1.0, maxlength=0.07,
                          minlength=0.005, linewidth=0.6, arrowsize=0, stroke=False),
    'auto':          dict(seeds=None, smooth=0, density=0.96, broken=True,
                          maxlength=4.0, minlength=0.1, linewidth=0.6, arrowsize=1.0,
                          arrowstyle='-|>', stroke=False, vmax=3, min_speed=0,
                          head_lw=0),
}

# Streamline presets only -- a shell map has no time axis to advect a cloud through... except
# that each isochrone band of a shell IS one time (~1 h apart), which is why the shell path
# CAN use the particle renderer too (envParticles._UVStatic). Kept as a lookup so a caller
# can ask whether a preset needs a time-dependent source.
PARTICLE_PRESETS = tuple(k for k, v in STREAM_PRESETS.items() if v.get('mode') == 'particles')


def resolve_stream_kw(stream_kw=None):
    """Merge a preset name or a partial dict of overrides over STREAM_DEFAULTS.

    Same per-key merge idea as resolve_route_styles: callers override single knobs
    (stream_kw={'maxlength': 0.2}) or name a preset (stream_kw='calm').
    """
    if isinstance(stream_kw, str):
        if stream_kw not in STREAM_PRESETS:
            raise KeyError(f'unknown stream preset {stream_kw!r}; '
                           f'known: {list(STREAM_PRESETS)}')
        stream_kw = STREAM_PRESETS[stream_kw]
    return {**STREAM_DEFAULTS, **(stream_kw or {})}


# --- wind / wave direction arrows ---------------------------------------------------------
# `frac` and `ref` replace a hardcoded `scale`, which is NOT portable between domains:
# measured on this exact code path (Mercator GeoAxes, transform=PlateCarree), cartopy passes
# the vector components through UNCHANGED and matplotlib's scale_units='xy' then draws an
# arrow of `magnitude / scale` in axes DATA units, i.e. Mercator metres. So one `scale` value
# is a fixed arrow LENGTH, whose relative size triples when the domain narrows: scale=3e-4 at
# 30 kn is 3.2 % of the map width on a 28-degree Mediterranean bbox but 9.8 % on a 9-degree
# Tyrrhenian one. quiver_scale() therefore derives `scale` from the axes extent instead, so
# `frac` (arrow length at magnitude `ref`, as a fraction of the map width) is what stays put.
#
# `n_arrows` does the same job for the SPACING: a fixed source-grid stride is meaningless
# across fields and domains (a 1/24-degree wave grid and a 0.1-degree wind grid on the same
# bbox differ by 2.4x), so the stride is derived from a target arrow count instead. `step`
# overrides it when a caller really means "every Nth source cell".
shrink_fact = .7
QUIVER_DEFAULTS = dict(
    step=None,            # explicit source-grid stride; None -> derived from n_arrows
    n_arrows=40,          # target number of arrows across the x axis
    ref=30.0,             # magnitude drawn at `frac` of the map width
    frac=0.032,           # == the prototype's scale=3.0e-4 at ref=30 on bbox (2, 30, 35, 45)
    width=.00315*shrink_fact,
    headlength=5 * shrink_fact, headwidth=7 * shrink_fact, headaxislength=3 * shrink_fact,
    color='k', edgecolor='white', linewidth=.5,
)

QUIVER_PRESETS = {
    # magnitude-proportional arrows: U10M/V10M are a real velocity, so arrow length carries
    # information the grayscale raster also carries -- redundancy that reads well.
    'wind': dict(n_arrows=40, ref=30.0, frac=0.032),
    # Hs_u/Hs_v as stored are Cartesian_decomposition(theta), i.e. UNIT direction vectors
    # (both in make_wave_nc and in _build_source_ds) -- the wave HEIGHT is a separate variable.
    # The two wave call sites therefore multiply the unit direction by SWH before drawing, so
    # arrow length is proportional to Hs, exactly as the wind arrows are proportional to |U10|.
    # ref=None -> the caller passes the Hs raster cap (vmax, 6 m), so a 6 m sea draws at `frac`
    # of the map width and everything below it scales down from there.
    'wave': dict(n_arrows=20, ref=None, frac=0.033,) 
                #  width=.004,
                #  headlength=5, headwidth=6, headaxislength=3),
}


def resolve_quiver_kw(field, quiver_kw=None):
    """Merge caller overrides over QUIVER_PRESETS[field] over QUIVER_DEFAULTS, key by key."""
    field = 'wave' if 'wave' in field.lower() else 'wind'
    return {**QUIVER_DEFAULTS, **QUIVER_PRESETS.get(field, {}), **(quiver_kw or {})}


def quiver_scale(ax, ref, frac):
    """`scale` for quiver(scale_units='xy') that draws `ref` as `frac` of the map width.

    `ref` must be a number: a preset may leave it None to mean "the field's raster cap", in
    which case the caller substitutes its own vmax (see quiver_ref).
    """
    x0, x1 = ax.get_xlim()
    return ref / max(frac * abs(x1 - x0), 1e-12)


def quiver_ref(spec, vmax):
    """Resolve a quiver spec whose `ref` is None to the field's raster cap.

    Keeps the arrow scale tied to the colorbar: a value at the top of the raster range draws
    at `frac` of the map width, so raster and arrows always tell the same story even if vmax
    is changed.
    """
    return spec if spec.get('ref') is not None else {**spec, 'ref': float(vmax)}


def quiver_step(spec, nx):
    """Source-grid stride giving ~spec['n_arrows'] arrows across `nx` columns."""
    if spec.get('step'):
        return max(1, int(spec['step']))
    return max(1, int(np.ceil(nx / max(1, int(spec['n_arrows'])))))


def quiver_draw_kw(ax, spec):
    """The matplotlib kwargs for ax.quiver, from a resolved quiver spec."""
    return dict(scale=quiver_scale(ax, spec['ref'], spec['frac']), scale_units='xy',
                width=spec['width'], headlength=spec['headlength'],
                headwidth=spec['headwidth'], headaxislength=spec['headaxislength'],
                color=spec['color'], edgecolor=spec['edgecolor'],
                linewidth=spec['linewidth'])
