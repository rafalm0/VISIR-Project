"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Forcing / simulation horizons, and the annotations that state them on a figure.

VISIR-2 holds the environmental field CONSTANT once a route sails past the last field it
has ("persistence hypothesis"). `_d_Tracce` says so on the console and in `warning.txt`
(`OPT_simulation.py`, `get_trackMetrics.py`), but the figures did not, so a route leg drawn
on a frozen field looked exactly like one drawn on real data.

Two independent horizons cap the forcing, and EITHER can be the binding one:

  * the forcing horizon  -- the last timestamp the source netCDF actually carries;
  * the simulation horizon -- `timeGrid.Ntau * timeGrid.Dtau`, what the namelist asked for.

Whichever is smaller is where persistence begins. Both directions occur in practice: the
shipped adri/tyrr jobs ask for 20 h of a 48 h forcing (simulation binding), while a long
voyage on forecast data -- Pacific crossings needing 10+ days against an 8-9 day forecast,
or the shipped Alboran benchmark asking `Ntau*Dtau = 60 h` of a 54 h forcing -- is capped by
the forcing instead. `_c_Pesi/envField_tInterp.py` quietly truncates its `tauGrid` to the
forcing in that case, so the weight arrays end early with no diagnostic at all; that silent
narrowing is the second thing this module reports.

The forcing horizon is read from the RAW SOURCE netCDF, through
`_b_Campi.readEnvFields.load_envField_times` -- the time-axis-only twin of the reader the
shell maps and the gif frames draw from, so the number on the figure is the coverage those
renderers really see. It is deliberately NOT read from the Campi or Pesi `.npz`: the Pesi
file's own `times` array over-promises when the forcing was short (the Alboran product has
241 timestamps against 217 weight columns), which is the very failure being reported.
"""

import datetime
import math
import os
from collections import namedtuple

from Utilita.console_logger import myWprint, warn_once
from _b_Campi.readEnvFields import load_envField_times
from _e_Visualizzazioni.netCDF_generator import get_extremes, forcing_was_used

# Every map puts its legend at 'upper right' (fixed on purpose -- legend='best' re-tests
# every field vertex per frame), and the graticule draws at zorder 30, so a box goes
# upper-left and above both.
_BOX_ZORDER = 40
_BOX_STYLE = dict(boxstyle='round,pad=0.45', facecolor='white', edgecolor='dimgray', alpha=0.85)

# `route_h` is `get_extremes`' ceil-rounded span, so a bare `route_h > effective_h` would
# fire on a 19.2 h route against a 20.0 h horizon. Only used as a fallback -- see `exceeded`.
_EXCEED_TOL_H = 0.5

_FIELDS = ('wave', 'current', 'wind')

HorizonInfo = namedtuple('HorizonInfo', [
    't0',              # departure (tz-naive datetime), == get_extremes' refDate
    'forcing_last',    # last timestamp of the raw source (datetime), None if unknown
    'forcing_h',       # hours from t0 to forcing_last, None if unknown
    'forcing_field',   # which forcing sets forcing_h ('wave' | 'current' | 'wind')
    'sim_h',           # Ntau * Dtau / 60, None if the namelist did not say
    'effective_last',  # t0 + effective_h: THE "latest available timestamp"
    'effective_h',     # min(forcing_h, sim_h)
    'binding',         # 'forcing' | 'simulation' -- which one produced effective_h
    'route_h',         # longest route's span, hours (ceil-rounded)
    'exceeded',        # did persistence actually engage on this run?
])

# Keyed on (folder, field): the isolines, shell, gif and linechart branches each ask
# independently, and the source time axis must be opened once per run, not four times.
_cache = {}


def _sim_horizon_h(tracce_namelist):
    """`Ntau * Dtau / 60` hours, or None when the namelist cannot supply it.

    `Dtau` is in minutes. The logged namelist may have been read as module 'Tracce' or, when
    only `_namelist_Pesi.yaml` survived, as 'Pesi'; both carry `timeGrid`. A namelist read
    with `yaml.BaseLoader` hands over strings, hence the float()s.
    """
    try:
        time_grid = tracce_namelist.timeGrid
        return float(time_grid.Ntau) * float(time_grid.Dtau) / 60.0
    except Exception:
        return None


def _used_fields(folder):
    """The forcings these routes were actually computed with."""
    used = []
    for field in _FIELDS:
        try:
            if forcing_was_used(folder, field):
                used = used + [field]
        except Exception:
            continue
    return used


def _forcing_horizon(folder, campi_namelist, fields, t0, span_h):
    """(last timestamp, field) of the EARLIEST-ending forcing among `fields`.

    The earliest end is the binding one: the route is frozen as soon as any forcing it uses
    runs out. `span_h` sizes the read window and must cover the simulation horizon as well
    as the voyage -- sized on the voyage alone, a forcing that stops short of a long `Ntau`
    would be reported as ending where OUR read stopped instead of where the data does.
    """
    n_days = max(1, int(math.ceil(span_h / 24.0)) + 1)
    earliest, earliest_field = None, None
    for field in fields:
        try:
            src_file = campi_namelist.forcing_fileNames.get(field, '')
        except Exception:
            src_file = ''
        try:
            times = load_envField_times(field, t0, n_days, netCDF_path=src_file)
        except Exception:
            times = None
        if not times:
            continue
        last = times[-1]
        if earliest is None or last < earliest:
            earliest, earliest_field = last, field
    return earliest, earliest_field


def _persistence_engaged(folder):
    """Whether `_d_Tracce` recorded that it clamped, or None when it left no record.

    `warning.txt` is written by the code that actually applied the clamp
    (`OPT_simulation.py`, `get_trackMetrics.py`), which makes it ground truth and better
    than re-deriving the comparison from a ceil-rounded voyage span. Absent file means the
    run stayed inside the horizon (cf. Validazioni/test_track_metrics.py).
    """
    path = os.path.join(folder, 'warning.txt')
    if not os.path.exists(path):
        return False
    try:
        return 'persisting conditions' in open(path, encoding='utf-8').read()
    except Exception:
        return None


def compute_horizons(folder, campi_namelist, tracce_namelist, field=None):
    """Horizons for one `__product/_d_Tracce/` run folder, or None if not determinable.

    `field` names one forcing, for the per-field figures (shell map, gif frames); None asks
    for the binding forcing across every one the route used, for the figures that show no
    field at all (isolines, line charts).

    Never raises: a figure must not be lost to its annotation.
    """
    key = (folder, field)
    if key in _cache:
        return _cache[key]
    info = None
    try:
        info = _build(folder, campi_namelist, tracce_namelist, field)
    except Exception as e:
        myWprint(f'Could not determine the forcing/simulation horizons for {folder}: {str(e)}')
    _cache[key] = info
    if info is not None:
        _report(info, folder, field)
    return info


def _build(folder, campi_namelist, tracce_namelist, field):
    _limits, t0, route_h, _envDate = get_extremes(folder)
    route_h = float(route_h)
    sim_h = _sim_horizon_h(tracce_namelist)

    fields = [field] if field else _used_fields(folder)
    span_h = max(route_h, sim_h or 0.0)
    forcing_last, forcing_field = _forcing_horizon(folder, campi_namelist, fields, t0, span_h)
    forcing_h = ((forcing_last - t0).total_seconds() / 3600.0) if forcing_last else None

    candidates = [(h, name) for h, name in ((forcing_h, 'forcing'), (sim_h, 'simulation'))
                  if h is not None]
    if not candidates:
        return None
    effective_h, binding = min(candidates)
    effective_last = t0 + datetime.timedelta(hours=effective_h)

    # `warning.txt` decides, because it was written by the code that actually clamped --
    # but it is opened in append mode and never cleared, so a folder re-routed with a
    # larger Ntau keeps the old line forever. The comparison is therefore used as a veto
    # (the voyage no longer reaches the horizon, so the record must be stale) rather than
    # as the test: on its own it cannot decide, `route_h` being ceil-rounded.
    engaged = _persistence_engaged(folder)
    if engaged is None:
        exceeded = route_h > effective_h + _EXCEED_TOL_H
    else:
        exceeded = bool(engaged) and route_h + _EXCEED_TOL_H >= effective_h

    return HorizonInfo(t0=t0, forcing_last=forcing_last, forcing_h=forcing_h,
                       forcing_field=forcing_field, sim_h=sim_h,
                       effective_last=effective_last, effective_h=effective_h,
                       binding=binding, route_h=route_h, exceeded=exceeded)


def _report(info, folder, field):
    """Console warnings, once per (folder, field) -- this runs only on a cache miss.

    Two separate things can be wrong, and they are independent: the route outran the fields
    it had, and/or the simulation horizon the namelist asked for was never available. The
    second is a configuration problem worth saying even on a voyage that finished in time,
    because `_c_Pesi` truncates its tauGrid to the forcing without a word.
    """
    # No prefix when no single field was asked for: saying 'forcing:' there reads as if the
    # forcing were the binding horizon, which it usually is not.
    prefix = f'{field}: ' if field else ''
    if info.exceeded:
        myWprint(f'{prefix}route ({info.route_h:.1f} h) outlives the {info.binding} horizon '
                 f'({info.effective_h:.1f} h) -- fields are persisted (held constant) beyond '
                 f'{info.effective_last.strftime("%Y-%m-%d %H:%M")}.')
    if info.forcing_h is not None and info.sim_h is not None and info.forcing_h < info.sim_h:
        warn_once(f'persistence_horizon_{folder}_{field or "all"}',
                  f'{prefix}the {info.forcing_field} forcing ends at {info.forcing_h:.1f} h, '
                  f'short of the {info.sim_h:.1f} h simulation horizon asked for by '
                  f'timeGrid (Ntau x Dtau); the edge weights were silently truncated there.')


def horizon_box_lines(info):
    """The annotation text, following the lines specified in TODO.md.

        forcing horizon:    68.0 hours (wave)
        simulation horizon: 20.0 hours
        latest available timestamp 2022-01-09 23:00 (20.0 h)

    Every reading is hours from departure, so it can be compared directly with the isochrone
    labels, which are too. No leading `+` -- an elapsed time cannot be negative, so the sign
    carried no information (TODO.md sketched one; dropped on request). Which of the two
    horizons bound the route is not spelt out either: the third line is by construction the
    smaller of them.
    """
    if info is None:
        return []
    forcing_txt = f'{info.forcing_h:.1f} hours' if info.forcing_h is not None else 'unknown'
    if info.forcing_field and info.forcing_h is not None:
        forcing_txt += f' ({info.forcing_field})'
    sim_txt = f'{info.sim_h:.1f} hours' if info.sim_h is not None else 'unknown'
    return [
        f'forcing horizon:    {forcing_txt}',
        f'simulation horizon: {sim_txt}',
        f'latest available timestamp {info.effective_last.strftime("%Y-%m-%d %H:%M")} '
        f'({info.effective_h:.1f} h)',
    ]


def draw_horizon_box(ax, info, loc='lower left'):
    """Draw the horizon box on any axes -- map, isolines or line chart. Returns whether it drew.

    Lower-left by default. Every map here pins its legend to 'upper right' (deliberately:
    legend='best' re-tests every field vertex per frame) and that legend is wide enough to
    reach the opposite corner -- an upper-left box cleared it on the tyrrhenian shell map but
    sat underneath it on the isolines figure (7x9) and on the adriatic shell map, which
    carries a fourth `forbidden area` entry. The line charts do use loc='best', which does
    not account for a bare Text, so they get the same corner rather than a second guess.

    Callers gate on `info.exceeded`: on a run whose route fits inside both horizons there is
    no persistence to report and the figure stays exactly as it was.
    """
    lines = horizon_box_lines(info)
    if not lines:
        return False
    x, ha = (0.02, 'left') if 'left' in loc else (0.98, 'right')
    y, va = (0.98, 'top') if 'upper' in loc else (0.02, 'bottom')
    ax.text(x, y, '\n'.join(lines), transform=ax.transAxes, ha=ha, va=va,
            fontsize=11, family='monospace', zorder=_BOX_ZORDER, bbox=_BOX_STYLE)
    return True


def frame_note_lines(info, frame_time, cov_min=None, cov_max=None):
    """The note for ONE gif frame: the two conditions, worded apart. [] when nothing to say.

    They are genuinely different statements and a frame can trip either or both. The gif
    loads `ceil(span/24)+1` days of the source, which normally reaches FURTHER than the
    route ever saw, so a frame can show a real field over a stretch of route that was
    computed on a frozen one -- the first line without the second. The reverse happens once
    the source itself runs out.
    """
    lines = []
    if info is not None and frame_time > info.effective_last:
        lines = lines + [
            f'route: fields persisted beyond {info.binding} horizon {info.effective_h:.1f} h',
            f'last used {info.effective_last.strftime("%Y-%m-%d %H:%M")}',
        ]
    if cov_max is not None and frame_time > cov_max:
        lines = lines + [f'field shown: held constant, source ends '
                         f'{cov_max.strftime("%Y-%m-%d %H:%M")}']
    elif cov_min is not None and frame_time < cov_min:
        lines = lines + [f'field shown: held constant, source starts '
                         f'{cov_min.strftime("%Y-%m-%d %H:%M")}']
    return lines


def draw_frame_note(ax, lines):
    """Draw a gif frame's note, lower-left (the legend owns upper-right)."""
    if not lines:
        return False
    ax.text(0.02, 0.02, '\n'.join(lines), transform=ax.transAxes, ha='left', va='bottom',
            fontsize=10, family='monospace', zorder=_BOX_ZORDER, bbox=_BOX_STYLE)
    return True


def reset_cache():
    """Forget every computed horizon (for tests, and between jobs in one process)."""
    _cache.clear()
