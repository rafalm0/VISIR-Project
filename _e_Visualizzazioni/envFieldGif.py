"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Gif-like env-field-along-route plots for the _e_Visualizzazioni module.

Unlike the *shell* maps (single corridor-clipped frame per field, drawn from the
produced curr.nc/wave.nc/wind.nc), these plots sample the *raw time-dependent*
environmental field at successive times **along the route** and save one PNG frame per
time. The least-CO2 route is the reference clock; every route is drawn up to its
closest-in-time waypoint (solid past / faded future + a white position marker).

This module is the HIGH-LEVEL layer and the public entry point: the per-time plot
functions, the route drawing and the parallel frame render. The two current renderers and
the shared plumbing live next door, and are shared with the shell maps so both look alike:

    envFieldCore.py    units, colormap, source reader, time interp, grid/mask helpers
    envFieldStyle.py   STREAM_/QUIVER_ defaults and presets -- every knob, one place
    envStreamlines.py  mode='streamlines': fixed-anchor streamlines
    envParticles.py    mode='particles' : the drifting particle cloud (comet streaks)

Everything those modules export is re-exported here, so existing
`from _e_Visualizzazioni.envFieldGif import ...` imports keep working unchanged.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from tqdm import tqdm
from multiprocessing import Pool

from Utilita.console_logger import eprint, myprint, myWprint, get_now_time
from _d_Tracce.voyageplan import read_voyageplan
from _e_Visualizzazioni.mapBase import (init_Mercator_ax, clip_geoms_to_bbox,
                                        plot_forbidden_area, forbidden_legend_handle)
from _e_Visualizzazioni.netCDF_generator import get_extremes
from _e_Visualizzazioni.horizons import frame_note_lines, draw_frame_note

# Re-exported so the old flat-module imports keep working.
from _e_Visualizzazioni.envFieldCore import ms2kts, CMAP, _crop, _default_times, _fmt_title_time, _interp, _prep_uv, _build_source_ds
from _e_Visualizzazioni.envFieldStyle import STREAM_DEFAULTS, STREAM_PRESETS, resolve_stream_kw, QUIVER_PRESETS, resolve_quiver_kw, quiver_step, quiver_ref, quiver_draw_kw
from _e_Visualizzazioni.envStreamlines import draw_streamlines
from _e_Visualizzazioni.envParticles import advect_particles, draw_particles

# NOTE: mapPlot is imported LAZILY inside the functions below, NOT here. It forms an import
# cycle (mapPlot is only fully initialised in the specific order MAIN_Visualizzazioni imports
# it), so importing it at module load makes envFieldGif's import order-dependent and fragile.
# Importing it inside the functions defers the lookup until MAIN has already populated
# sys.modules. The four envField*/env* siblings above have no such problem: by design they
# import nothing from mapPlot or from here.

# One layer for the env field: the magnitude raster and the streamline/particle/quiver
# overlay share it, so the overlay can never paint over the land polygons (zorder 5, added
# after the field) or over the routes (6) and the departure star (10). The raster is added
# first, so insertion order keeps the overlay on top of it within the layer.
_FIELD_ZORDER = 1

# canonical objective colours/linestyles (kept identical to MAIN_Visualizzazioni)
_COLORS = {'CO2t': 'g', 'time': 'r', 'dist': 'DodgerBlue'}
_LINESTYLES = {'CO2t': 'solid', 'time': 'dashed', 'dist': 'dotted'}

# Per-route matplotlib kwargs, keyed on the VISIR-2 optimisation objectives. Same colours and
# linestyles as every other map plot; having them as a dict of kwargs (rather than the two
# parallel colors/linestyle dicts) is what makes `linewidth` settable per route.
DEFAULT_ROUTE_STYLES = {
    'dist': dict(color='DodgerBlue', linestyle='dotted', linewidth=2.5),
    'time': dict(color='r',          linestyle='dashed', linewidth=2.5),
    'CO2t': dict(color='g',          linestyle='solid',  linewidth=2.5),
}


# same objective-from-filename rule used in MAIN_Visualizzazioni
def _optim_obj(path):
    return 'time' if 'time_' in path else ('CO2t' if 'CO2t_' in path else 'dist')


def resolve_route_styles(route_styles=None, colors=None, linestyle_dict=None):
    """Per-route matplotlib kwargs: caller overrides merged over DEFAULT_ROUTE_STYLES.

    Merging per key means a caller can override a single property (e.g. only the linewidth
    of the least-time route) without restating the whole style dict. `colors` and
    `linestyle_dict` are the legacy per-objective dicts MAIN_Visualizzazioni passes; an
    explicit `route_styles` entry wins over them.

    ALL three objectives are always returned, whether or not the run has a route for each,
    so the legend (mapPlot.route_legend_handles, fixed order dist -> time -> CO2t) never
    trips over a missing key.
    """
    out = {}
    for obj, base in DEFAULT_ROUTE_STYLES.items():
        style = dict(base)
        if colors and obj in colors:
            style['color'] = colors[obj]
        if linestyle_dict and obj in linestyle_dict:
            style['linestyle'] = linestyle_dict[obj]
        style.update((route_styles or {}).get(obj, {}))
        out[obj] = style
    return out


def _legend_dicts(route_styles):
    """The (colors, linestyle_dict) pair mapPlot.route_legend_handles expects."""
    return ({o: s['color'] for o, s in route_styles.items()},
            {o: s['linestyle'] for o, s in route_styles.items()})


def _prepare_coast(shoreline, bbox):
    """Clip the shoreline to the bbox ONCE and return the local geometry list.

    plot_map adds the whole (global 10m) shoreline as a lazy cartopy feature, so all that
    geometry is rasterised at savefig time on *every* frame (~27 s/frame). Clipping to the
    map extent once leaves only a handful of local polygons, cutting per-frame savefig to
    well under a second. `shoreline` is the cartopy ShapelyFeature built by MAIN (honours
    namelist.mapOptions.shoreline_path); we pull its geometries out and clip them.

    The clipping itself lives in mapBase.clip_geoms_to_bbox, shared with the bundle /
    isolines / shell maps, which had the same pathology on their first figure.
    """
    from _e_Visualizzazioni.mapPlot import load_shoreline
    geoms = None
    if shoreline is not None and hasattr(shoreline, 'geometries'):
        try:
            geoms = list(shoreline.geometries())
        except Exception:
            geoms = None
    if geoms is None:
        gdf = load_shoreline(resolution=3, as_shape=False)
        geoms = list(gdf.geometry) if gdf is not None else []

    return clip_geoms_to_bbox(geoms, bbox)


def plot_crt_at_time(ax, ds, time_str, vmin=0, vmax=None, transform=None, stream_kw=None,
                     particles=None):
    """Surface-current magnitude (Greys) + streamlines OR particle streaks at a single time.

    The raster is drawn here; which renderer draws on top of it is `spec['mode']`
    (envStreamlines.draw_streamlines / envParticles.draw_particles). The shell plot
    (mapPlot.plot_env_field_shells) dispatches on the very same seam, so shell and gif
    frames look alike.

    stream_kw : preset name or partial override dict, see resolve_stream_kw /
                STREAM_PRESETS. vmax defaults to the resolved spec's own value (1.5 kn).
    particles : mode='particles' only -- this frame's precomputed trails, the dict that
                advect_particles put in its `frames` list. The whole run has to be advected
                in one serial pass (a particle's position depends on the previous frame,
                and the frames are rendered by independent processes), so make_env_field_gif
                does that once and hands each frame its own entry. If it is omitted the
                cloud is advected for this single frame instead, which is correct but shows
                no motion -- fine for a static map, useless for an animation.
    """
    from _e_Visualizzazioni.mapPlot import add_map_colorbar
    transform = ccrs.PlateCarree() if transform is None else transform
    spec = resolve_stream_kw(stream_kw)
    vmax = spec['vmax'] if vmax is None else vmax

    d = _interp(ds, time_str)
    lon, lat = ds.lon.values, ds.lat.values
    uo = d['uo'].values * ms2kts
    vo = d['vo'].values * ms2kts
    water = np.isfinite(uo)

    # --- magnitude raster, on the native source grid
    mag = np.hypot(uo, vo)
    if spec['raster_smooth']:
        _, _, mag = _prep_uv(uo, vo, spec['raster_smooth'], 0)
        mag = np.where(water, mag, np.nan)
    LON, LAT = np.meshgrid(lon, lat)
    pc = ax.pcolormesh(LON, LAT, mag, cmap=CMAP, vmin=vmin, vmax=vmax,
                       transform=transform, zorder=_FIELD_ZORDER, shading='auto')
    add_map_colorbar(ax, pc, 'crt [kts]')

    if spec['mode'] == 'particles':
        if particles is None:
            particles = advect_particles(ds, [time_str], stream_kw)[0][0]
        return draw_particles(ax, particles, spec, transform, zorder=_FIELD_ZORDER)
    # the renderers take knots; the source cube is m/s
    return draw_streamlines(ax, d[['uo', 'vo']] * ms2kts, lon, lat, water, spec, vmax,
                            zorder=_FIELD_ZORDER)


def plot_wind_at_time(ax, ds, time_str, vmin=0, vmax=30, transform=None, quiver_kw=None):
    """10 m wind magnitude (Greys) + magnitude-proportional quiver at a single time.

    Arrow length and spacing come from envFieldStyle (QUIVER_PRESETS['wind']), expressed as
    a fraction of the map width and a target arrow count, so the same numbers work on a
    Mediterranean-wide and on a Tyrrhenian-sized domain.
    """
    from _e_Visualizzazioni.mapPlot import add_map_colorbar
    transform = ccrs.PlateCarree() if transform is None else transform
    d = _interp(ds, time_str)
    lon, lat = ds.lon.values, ds.lat.values
    u = d['U10M'].values * ms2kts
    v = d['V10M'].values * ms2kts
    mag = np.hypot(u, v)
    LON, LAT = np.meshgrid(lon, lat)
    pc = ax.pcolormesh(LON, LAT, mag, cmap=CMAP, vmin=vmin, vmax=vmax,
                       transform=transform, zorder=_FIELD_ZORDER, shading='auto')
    add_map_colorbar(ax, pc, 'Wind [kts]')

    qspec = resolve_quiver_kw('wind', quiver_kw)
    s = quiver_step(qspec, len(lon))
    ax.quiver(LON[::s, ::s], LAT[::s, ::s], u[::s, ::s], v[::s, ::s],
              transform=transform, zorder=_FIELD_ZORDER, **quiver_draw_kw(ax, qspec))


def plot_wave_at_time(ax, ds, time_str, vmin=0, vmax=6, transform=None, quiver_kw=None):
    """Significant wave height (Greys) + Hs-proportional direction quiver at a single time.

    Direction components Hs_u/Hs_v are pre-computed on the source Dataset (see
    _build_source_ds) so they interpolate linearly in time without angular-wraparound
    issues -- but as stored they are UNIT vectors, carrying direction only. They are
    multiplied by `wave_height` here so the arrow LENGTH is proportional to Hs, matching how
    the wind arrows are proportional to the wind speed. The reference length comes from the
    raster cap (`vmax`) via quiver_ref, so arrows and colorbar stay consistent.
    """
    from _e_Visualizzazioni.mapPlot import add_map_colorbar
    transform = ccrs.PlateCarree() if transform is None else transform
    d = _interp(ds, time_str)
    lon, lat = ds.lon.values, ds.lat.values
    swh = d['wave_height'].values
    # unit direction * Hs -> arrow length proportional to the significant wave height
    hu = d['Hs_u'].values * swh
    hv = d['Hs_v'].values * swh
    LON, LAT = np.meshgrid(lon, lat)
    pc = ax.pcolormesh(LON, LAT, swh, cmap=CMAP, vmin=vmin, vmax=vmax,
                       transform=transform, zorder=_FIELD_ZORDER, shading='auto')
    add_map_colorbar(ax, pc, 'Hs [m]')

    qspec = quiver_ref(resolve_quiver_kw('wave', quiver_kw), vmax)
    s = quiver_step(qspec, len(lon))
    ax.quiver(LON[::s, ::s], LAT[::s, ::s], hu[::s, ::s], hv[::s, ::s],
              transform=transform, zorder=_FIELD_ZORDER, **quiver_draw_kw(ax, qspec))


def plot_route_at_time(ax, df, t_str, transform=None, marker=True, star=True, **style):
    """Draw a VISIR route up to its closest-in-time waypoint.

    Voyageplan columns lat/lon/ISO_date: solid line to the current waypoint, faded line
    after, white-filled position marker. `style` holds the matplotlib line kwargs for this
    route (color / linestyle / linewidth, see DEFAULT_ROUTE_STYLES); the marker inherits
    its edge from `color`.

    `star` draws the yellow departure star at the first waypoint, identical to the bundle,
    isoline and shell map plots (all three routes share the departure, so the stars simply
    coincide -- exactly as they do in MAIN_Visualizzazioni's own route loops).
    """
    transform = ccrs.PlateCarree() if transform is None else transform
    ts = pd.to_datetime(df['ISO_date'], utc=True)
    t = pd.to_datetime(t_str, utc=True)
    idx = int((ts - t).abs().values.argmin())

    lon = np.asarray(df['lon'], dtype=float)
    lat = np.asarray(df['lat'], dtype=float)

    kw = dict(transform=ccrs.Geodetic(), **style)
    ax.plot(lon[:idx + 1], lat[:idx + 1], alpha=1.0, zorder=6, **kw)
    ax.plot(lon[idx:], lat[idx:], alpha=0.4, zorder=6, **kw)
    if marker:
        ax.scatter(lon[idx], lat[idx], facecolor='white', edgecolor=style.get('color', 'k'),
                   linewidths=2.0, s=150, transform=transform, zorder=7)
    if star:
        ax.scatter(lon[0], lat[0], color='yellow', edgecolor='k', marker='*', s=500,
                   transform=transform, zorder=10)


_PLOT_FN = {'current': plot_crt_at_time, 'curr': plot_crt_at_time,
            'wave': plot_wave_at_time, 'wind': plot_wind_at_time}


def run_and_collect(fun, param_tuple_list, nproc, desc=None):
    with Pool(nproc) as pool:
        proc = [pool.apply_async(fun, args=pt) for pt in param_tuple_list]
        results = []
        for p in tqdm(proc, desc=desc, colour='GREEN', file=sys.stdout):
            try:
                results.append(p.get())
            except Exception as e:
                print(f'error:\n{str(e)}')
                results.append(None)
        return sum(r is not None for r in results)


def render_gif_frame(i, t, ds, plot_fn, routes, route_styles,
                     coast_geoms, bbox, figsize, transform, title, outDir, field_name,
                     plot_kw=None, forbidden_geoms=None, frame_note=None):
    """Render and save a single frame. Runs in a worker process.

    `forbidden_geoms` arrives pre-built, exactly as `coast_geoms` does: reading the
    shapefile here would re-read it once per frame per worker and print the
    declared-but-missing warning just as often.

    `frame_note` is this frame's persistence note (a list of lines, or empty), decided in
    the parent for the same reason: the horizons are one comparison per run, not per frame
    per worker.
    """
    try:
        fig, ax, gl = init_Mercator_ax(*bbox, figsize=figsize)
        plot_fn(ax, ds, t, transform=transform, **(plot_kw or {}))
        for obj, df in routes.items():
            plot_route_at_time(ax, df, t, transform=transform, **route_styles[obj])
        if coast_geoms:
            ax.add_geometries(coast_geoms, crs=ccrs.PlateCarree(),
                              facecolor='antiquewhite', edgecolor='k',
                              linewidth=.8, zorder=5)
        # Over the field it excludes, under the routes (zorder 6 in plot_route_at_time)
        forbidden_drawn = plot_forbidden_area(forbidden_geoms, ax)
        # fixed loc (NOT 'best': legend='best' re-tests every pcolormesh/streamplot vertex
        # per frame -> ~27 s/frame, and it gets worse as artists accumulate)
        from _e_Visualizzazioni.mapPlot import route_legend_handles
        handles = route_legend_handles(*_legend_dicts(route_styles))
        if forbidden_drawn:
            handles = handles + [forbidden_legend_handle()]
        ax.legend(handles=handles, fontsize=16, loc='upper right')
        stamp = _fmt_title_time(t)
        ax.set_title(f'{title} — {stamp}' if title else stamp, fontsize=20)
        # lower-left: the legend above is pinned to 'upper right'
        draw_frame_note(ax, frame_note)
        plt.tight_layout()
        plt.savefig(f'{outDir}/{i:04d}.png')
        plt.close(fig)
        return i                                  # success marker
    except Exception as e:
        eprint(f'gif: error on {field_name} frame {i} (t={t}): {str(e)}')
        plt.close('all')
        return None


def make_gif_frames_parallel(times, ds, plot_fn, routes, route_styles,
                             coast_geoms, bbox, figsize, transform, title,
                             outDir, field_name, nproc, plot_kw=None,
                             forbidden_geoms=None, frame_notes=None):
    """`plot_kw` is one dict for every frame, or a LIST of one dict per frame.

    The per-frame form exists for mode='particles', where each frame carries its own
    precomputed trails; everything else passes the same dict to all frames.

    `forbidden_geoms` is the same list for every frame -- the polygons do not move -- and
    rides the tuple rather than `plot_kw`, which belongs to the field renderer.

    `frame_notes`, by contrast, IS one entry per frame (empty where the frame has nothing
    to report), so it rides the tuple the way the per-frame `plot_kw` does.
    """
    per_frame = isinstance(plot_kw, (list, tuple))
    if per_frame and len(plot_kw) != len(times):
        raise ValueError(f'plot_kw has {len(plot_kw)} entries for {len(times)} frames')
    if frame_notes is not None and len(frame_notes) != len(times):
        raise ValueError(f'frame_notes has {len(frame_notes)} entries for {len(times)} frames')
    param_tuple_list = [
        (i, t, ds, plot_fn, routes, route_styles, coast_geoms,
         bbox, figsize, transform, title, outDir, field_name,
         plot_kw[i] if per_frame else plot_kw, forbidden_geoms,
         frame_notes[i] if frame_notes is not None else None)
        for i, t in enumerate(times)
    ]
    return run_and_collect(
        render_gif_frame, param_tuple_list, nproc,
        desc=get_now_time() + f' [INFO] {field_name} gif',
    )


def make_env_field_gif(folder, field, bbox, shoreline, colors=None, linestyle_dict=None,
                       transform=None, times=None, title='', figsize=(10, 7),
                       stream_kw=None, route_styles=None, nproc=8, src_file='',
                       var_names=None, forbidden=None, horizons=None):
    """Save one PNG frame per timestamp of the raw <field> along the routes in `folder`.

    folder            : a __product/_d_Tracce/<...> run folder (siblings the voyageplans)
    field             : 'current' | 'wave' | 'wind'
    bbox              : (lon_min, lon_max, lat_min, lat_max)
    shoreline         : pre-loaded cartopy ShapelyFeature (as in MAIN_Visualizzazioni)
    times             : list of ISO strings; if None, one frame per least-CO2 waypoint plus
                        the minimal extra times for the other routes to finish
    stream_kw         : field='current' only -- renderer/style, either a preset name
                        ('particles-long', 'speed-fade', 'speed-thin', 'calm', ...) or a
                        partial dict of overrides merged over STREAM_DEFAULTS. Ignored for
                        wave/wind. A particle preset switches to the drifting comet-streak
                        renderer; the cloud is advected here, once, before the worker pool.
    src_file          : the user-supplied forcing file for THIS field, relative to
                        __data/envFields/<field>/ (the Campi namelist key
                        forcing_fileNames.<field>). Empty -> the operational daily feed.
                        Must be the same string makeNetCDF is given for the field, or the
                        gif and the shell map would be drawn from different data.
    var_names         : the namelist's forcing_varNames mapping; None keeps the
                        historical hardcoded variable spellings.
    horizons          : this folder's `horizons.HorizonInfo` for THIS field, resolved by
                        MAIN_Visualizzazioni. Supplies the routing horizon (the smaller of
                        the forcing coverage and `Ntau x Dtau`) that a frame's note is
                        measured against; None leaves the route note off.
    forbidden         : the Grafi namelist's forbidden-area polygons, already resolved by
                        MAIN_Visualizzazioni (mapBase.forbidden_area_geometries). Resolved
                        there and not here so the declared-but-missing warning is printed
                        once per run instead of once per frame per worker.
    Frames are written to <_e_Visualizzazioni run folder>/<field>_gif/NNNN.png
    """

    colors = _COLORS if colors is None else colors
    linestyle_dict = _LINESTYLES if linestyle_dict is None else linestyle_dict
    route_styles = resolve_route_styles(route_styles, colors, linestyle_dict)
    field_key = field.lower()

    # --- routes: read once, classify by objective, pick the CO2 reference clock ---
    routes = {}
    for vp in glob.glob(folder + '/*voyageplan.json'):
        try:
            d = read_voyageplan(vp)
            routes[_optim_obj(vp)] = pd.DataFrame(
                {'ISO_date': d['ISO_date'], 'lat': d['lat'], 'lon': d['lon']})
        except Exception as e:
            eprint(f'gif: could not read voyageplan {vp}: {str(e)}')
    if not routes:
        eprint(f'gif: no voyageplan found in {folder}, skipping {field_key} gif.')
        return

    ref_obj = 'CO2t' if 'CO2t' in routes else ('time' if 'time' in routes else next(iter(routes)))
    if times is None:
        times = _default_times(routes, ref_obj)

    # --- source field (same feed as the shell plots) ---
    # Load enough days to cover the FULL span of the requested frame times (+1 day buffer).
    # get_extremes' `nHours // 24` truncates (a ~30 h voyage -> 1 day), so late frames would
    # fall past the loaded data and get clamped to the last timestamp -> identical frames.
    # n_days steers the operational feed only: a user-supplied `src_file` is read whole.
    _, startDate, nHours, _ = get_extremes(folder)
    last_t = pd.to_datetime(pd.Series(times), utc=True).max().tz_convert(None).to_pydatetime()
    span_h = max(nHours, (last_t - startDate).total_seconds() / 3600.0)
    n_days = max(1, int(np.ceil(span_h / 24.0)) + 1)
    ds = _build_source_ds(field_key, startDate, n_days, src_file=src_file,
                          var_names=var_names)
    if ds is None:
        eprint(f'gif: no {field_key} source field available, skipping.')
        return
    ds = _crop(ds, bbox)       # crop to the map extent once (huge speedup vs. full source grid)

    plot_fn = _PLOT_FN[field_key]
    field_name = 'current' if field_key in ('current', 'curr') else field_key
    outDir = folder.replace('/_d_Tracce/', '/_e_Visualizzazioni/') + f'/{field_name}_gif'
    os.makedirs(outDir, exist_ok=True)
    # Drop stale frames: a shorter re-run would otherwise leave the previous run's
    # higher-numbered PNGs behind, and they read as part of this sequence.
    for stale in glob.glob(os.path.join(outDir, '[0-9]' * 4 + '.png')):
        os.remove(stale)

    # Persistence policy: the env field is time-interpolated within the netCDF coverage; a
    # requested (route) time OUTSIDE that coverage is held constant at the nearest available
    # timestamp (see _interp) rather than extrapolated. That persistence therefore kicks in
    # ONLY when the netCDF coverage is smaller than requested — warn when it does.
    req_dt = pd.to_datetime(pd.Series(times), utc=True).dt.tz_convert(None)
    cov_min = pd.Timestamp(ds.time.values.min())
    cov_max = pd.Timestamp(ds.time.values.max())
    n_persist = int(((req_dt < cov_min) | (req_dt > cov_max)).sum())
    if n_persist:
        myWprint(f'{field_name} gif: netCDF time coverage [{cov_min} .. {cov_max}] is smaller than '
                 f'requested; env field will be persisted (held constant) for {n_persist}/{len(times)} '
                 f'frame(s) outside coverage.')

    # Per-frame notes, decided here in the parent (one comparison per frame, not per
    # worker). Two DIFFERENT statements, which is why they are worded apart: the ROUTE was
    # computed on a frozen field past `horizons.effective_last`, while the FIELD DRAWN is
    # frozen only past this source's own coverage. The gif loads more days than the route
    # ever saw, so the first routinely fires without the second.
    frame_notes = [frame_note_lines(horizons, t, cov_min=cov_min, cov_max=cov_max)
                   for t in req_dt]
    if not any(frame_notes):
        frame_notes = None

    coast_geoms = _prepare_coast(shoreline, bbox)   # clip coastline once (per-frame speedup)

    # These frames are only saved (never shown), so render under the non-interactive Agg
    # backend. The interactive backend the pipeline runs under (e.g. MacOSX) is dramatically
    # slower per frame AND leaks state (each successive frame gets slower). Restore afterwards.
    prev_backend = plt.get_backend()
    switch_backend = prev_backend.lower() != 'agg'
    if switch_backend:
        plt.switch_backend('Agg')

    plot_kw = {'stream_kw': stream_kw} if field_name == 'current' else None
    if field_name == 'current' and resolve_stream_kw(stream_kw)['mode'] == 'particles':
        # Serial pass, in the parent: frame k+1's positions follow from frame k, and the
        # workers share no state. Each frame then gets its own trails (a few hundred kB).
        myprint(f'advecting particle cloud over {len(times)} frames ...')
        frames, dt_h = advect_particles(ds, times, stream_kw, bbox)
        step_h = ((pd.to_datetime(times[1]) - pd.to_datetime(times[0])).total_seconds() / 3600
                  if len(times) > 1 else float('nan'))
        # myWprint(f'particles: the cloud is advected {dt_h:.1f} h per frame (display rate set '
                #  f'by step_frac), while a frame really steps {step_h:.1f} h of field time. '
                #  f'Streak length shows relative SPEED, never a distance covered in frame '
                #  f'time.')
        plot_kw = [{'stream_kw': stream_kw, 'particles': f} for f in frames]

    n_ok = 0
    try:
        n_ok = make_gif_frames_parallel(times, ds, plot_fn, routes, route_styles,
                                        coast_geoms, bbox, figsize, transform, title,
                                        outDir, field_name, nproc, plot_kw=plot_kw,
                                        forbidden_geoms=forbidden, frame_notes=frame_notes)
    finally:
        if switch_backend:
            plt.switch_backend(prev_backend)

    myprint(f'Saved {n_ok}/{len(times)} {field_name} gif frames to {outDir}')
    return outDir
