"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import logging
import sys
from collections import Counter
from datetime import datetime, timedelta
from sys import stderr, stdout

from prettytable import PrettyTable

from Utilita.pathDefinition import get_path

tmp_console_log_fname = '_tmp_console_log.txt'

if sys.platform == 'win32':                     # pragma: no cover - platform
    # A Windows console prints any character (it uses the UTF-16 console API),
    # but a REDIRECTED stdout/stderr falls back to the ANSI code page, where a
    # path or a message outside cp1252 raises UnicodeEncodeError and kills the
    # run. `errors='replace'` keeps a stray character from ever doing that.
    # Unix already defaults to UTF-8, so this is left untouched there.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding='utf-8', errors='replace')
        except (AttributeError, OSError, ValueError):
            pass                                # not a real text stream
    del _stream


# --------------------------------------------------------------------------- #
# Underlying stdlib logger.
# myprint/eprint/myWprint still write to stdout/stderr + the tmp log file so
# every existing caller behaves exactly the same; in addition each emit now
# goes through `logging` so pytest's caplog and any external handler can see
# the same stream. (A.4 of TODO_improvements.md.)
# --------------------------------------------------------------------------- #

logger = logging.getLogger('visir')
if not logger.handlers:
    # Default: no extra handler — rely on the existing print() side-effect for
    # users running interactively. pytest plugs in its own handler via caplog.
    logger.addHandler(logging.NullHandler())
logger.setLevel(logging.DEBUG)


def append_console_outrow_to_log(console_row):
    visir_base_path = get_path('Docs').replace('Docs/', '')
    try:
        # encoding: the tmp log is UTF-8 on every platform. Without it Python
        # uses the locale encoding, which on Windows is the ANSI code page
        # (cp1252 here) -- and a path or a message carrying any character it
        # cannot map raises UnicodeEncodeError, which is a ValueError and so
        # escaped the OSError guard below and killed the pipeline stage.
        with open(f'{visir_base_path}{tmp_console_log_fname}', 'a',
                  encoding='utf-8') as fout:
            fout.write(f'{console_row}\n')
    except (OSError, ValueError):
        # The tmp log is best-effort. Log once via the stdlib logger so the
        # failure is observable, then move on.
        warn_once('console_log_write', f'cannot write to {tmp_console_log_fname}')


def myprint_(msg, disable_prints=False):
    if disable_prints: return
    # flush: stdout is block-buffered under redirection while stderr is not,
    # which used to print the [ERROR] line above the [INFO] line it follows.
    print(msg, flush=True)
    append_console_outrow_to_log(msg)
    logger.info(msg)

def myprint(msg, disable_prints=False):
    if disable_prints: return
    msg = get_now_time() + ' [INFO]\t' + msg
    myprint_(msg)


def myEprint_(*args, **kwargs):
    kwargs.setdefault('flush', True)
    print(*args, file=stderr, **kwargs)
    append_console_outrow_to_log(*args)
    logger.error(' '.join(str(a) for a in args))


def eprint(msg, disable_prints=False):
    if disable_prints: return
    msg = get_now_time() + ' [ERROR]\t' + msg
    myEprint_(msg)


def myWprint(msg, disable_prints=False):
    if disable_prints: return
    msg = get_now_time() + ' [WARNING]\t' + msg
    print(msg, flush=True)
    append_console_outrow_to_log(msg)
    logger.warning(msg)


def subblock_print(msg, disable_prints=False):
    msg = get_now_time() + ' [INFO]\t\t' + msg
    myprint_(msg, disable_prints=disable_prints)


def block_print(msg, disable_prints=False):
    msg = get_now_time() + ' [INFO]\t' + msg.center(60, '-')
    myprint_(msg, disable_prints=disable_prints)


def get_now_time():
    now = datetime.now()

    return now.strftime("%H:%M:%S")


def pretty_print_dataframe(df, subblock=True):
    table_to_print = PrettyTable()
    for c in df.columns:
        table_to_print.add_column(c, df.loc[:, c].values)
    if subblock:
        subblock_print('\n' + str(table_to_print))
    else:
        print(table_to_print)


# --------------------------------------------------------------------------- #
# Warning aggregator (A.1 of TODO_improvements.md, hardening plan §1.1)
#
# A loop that swallows 10,000 NaN-edge errors should NOT spam 10,000 lines
# into the console — but it must also not be invisible. `warn_once(key, msg)`
# emits the message the first time `key` is seen and only increments a
# counter on subsequent hits. Call `flush_warning_summary()` at the end of
# a pipeline stage (or after pytest finishes) to print the totals.
# --------------------------------------------------------------------------- #

_warning_counts: Counter = Counter()


def warn_once(key: str, msg: str = '') -> None:
    """Emit a warning the first time `key` is seen; otherwise just count it.

    Used at every site where the codebase previously silently swallowed
    an exception. The key groups occurrences so the summary at the end
    of the run shows "NaN edges skipped: 4127" instead of 4127 lines.
    """
    if _warning_counts[key] == 0:
        myWprint(msg if msg else key)
    _warning_counts[key] += 1


def flush_warning_summary() -> None:
    """Print aggregated warn_once counts and reset. Call at the end of a
    pipeline stage to see how many silent failures actually fired."""
    if not _warning_counts:
        return
    myWprint('--- Warning summary ---')
    for key, n in _warning_counts.most_common():
        myWprint(f'  {key}: {n} occurrences')
    _warning_counts.clear()


def get_warning_counts() -> dict:
    """Return a snapshot of the current warn_once counts (for tests)."""
    return dict(_warning_counts)


def reset_warning_counts() -> None:
    """Clear the warn_once counter without emitting a summary (for tests)."""
    _warning_counts.clear()


# --------------------------------------------------------------------------- #
# Input-file announcer
#
# A run used to say which STAGE was executing but never which files it actually
# read, so a run that silently consumed a leftover artifact produced a log
# identical to a correct one -- the failure mode behind defects 1-5 and 7 of the
# benchmark investigation. `log_input_file` emits one indented [INFO] line
# naming the file and its time coverage at every point where a forcing netCDF or
# an intermediate product is read.
#
# De-duplication is on by default and keyed on the resolved path: Visualizzazioni
# reads each forcing twice per route folder (once for the shell .nc, once for the
# gif), and repeating the line adds no information. The question the log answers
# is "which files were used", not "how many times was each open() called".
# --------------------------------------------------------------------------- #

_announced_input_files: set = set()

# How many trailing path components a logged filename keeps. The operational
# feed's names repeat across the per-day folders (20230607/, 20230608/, ...),
# so the bare basename would be ambiguous.
_PATH_PARTS = 2


def short_path(path, parts: int = _PATH_PARTS) -> str:
    """The last `parts` components of `path`, e.g. '20230607/wave_file.nc'."""
    chunks = [c for c in str(path).replace('\\', '/').split('/') if c]
    return '/'.join(chunks[-parts:]) if chunks else str(path)


def _to_datetime(value):
    """`value` as a `datetime`, or None when it is not a timestamp.

    The tree hands us three shapes: `datetime` objects (what
    `Utilita.netCDF_utils.get_netCDF_timestamps` returns), ISO strings like
    '2023-06-07T00:00:00Z' (the `times` key of every Campi and Pesi .npz), and
    numpy datetime64 -- which stringifies with nanosecond precision, rejected by
    `fromisoformat` before 3.11, hence the [:19] retry.

    Kept separate from `_one_timestamp` because `_window_cells` needs the
    instant itself, to add a horizon to it and print the END of a window.
    """
    if isinstance(value, datetime):
        return value
    text = str(value).replace('Z', '').strip()
    for candidate in (text, text[:19]):
        try:
            return datetime.fromisoformat(candidate)
        except ValueError:
            continue
    return None


def _one_timestamp(value) -> str:
    """Render one timestamp, whatever shape it arrived in.

    Anything unrecognised falls back to str() -- a logging helper must never be
    able to break a run.
    """
    moment = _to_datetime(value)
    return moment.strftime('%Y-%m-%d %H:%M') if moment is not None else str(value)


def format_time_coverage(times) -> str:
    """'2023-06-07 00:00 -> 2023-06-11 00:00, 97 steps' for a sequence of timestamps.

    Returns '' when there is nothing to say, so the caller can simply omit the
    bracket rather than testing first.
    """
    if times is None:
        return ''
    try:
        n = len(times)
    except TypeError:
        return ''
    if n == 0:
        return ''
    try:
        first, last = _one_timestamp(times[0]), _one_timestamp(times[-1])
    except Exception:
        return ''
    if n == 1:
        return f'{first}, 1 step'
    return f'{first} -> {last}, {n} steps'


def log_input_file(label, path, times=None, note='', dedup=True,
                   disable_prints=False) -> bool:
    """Announce that `path` is being read. Returns whether it actually printed.

    `label` names the kind of input ('wave', 'curr from Campi', 'edge weights').
    `times` is any sequence of timestamps; see `format_time_coverage`. `note` is
    appended verbatim for anything extra worth one line. With `dedup`, a path
    already announced in this process stays silent.
    """
    key = str(path)
    if dedup:
        if key in _announced_input_files:
            return False
        _announced_input_files.add(key)
    coverage = format_time_coverage(times)
    msg = f'Read {label}: {short_path(path)}'
    if coverage:
        msg += f'  [{coverage}]'
    if note:
        msg += f'  {note}'
    subblock_print(msg, disable_prints=disable_prints)
    return True


def reset_input_file_log() -> None:
    """Forget which files have been announced (for tests)."""
    _announced_input_files.clear()


# --------------------------------------------------------------------------- #
# Time budget -- "what was asked for" against "what the stage actually has"
#
# VISIR-2 narrows the time window in three places:
# `_b_Campi`'s operational branch never checks `startTime + n_days` against the
# netCDFs it opened, `_c_Pesi/envField_tInterp.py` clips its tauGrid to the last
# available Campi timestamp silently, and `_d_Tracce` only reports the shortfall
# after a route has already sailed past it. A run that quietly delivered half
# the forcing asked for produced a log indistinguishable from a correct one.
#
# `log_time_budget` states both windows, at WARNING when the request was not met
# and INFO when it was. A met request is ONE line -- repeating the same two
# numbers either side of a '|' was what made the first version of this row
# unreadable -- and a shortfall opens into an aligned `asked`/`have` pair, so the
# gap is SEEN in the columns rather than computed from two '+Nh' offsets. Every
# window carries its END instant: "until when do I actually have data" is the
# question being asked, and the reader should not have to add 44 hours to 03:00
# to answer it.
# --------------------------------------------------------------------------- #

#: Below this many hours a shortfall is float noise, not a real gap.
_TIME_BUDGET_TOL_H = 1e-6

#: Indent of the `asked`/`have` rows, under the verdict line they belong to.
_BUDGET_INDENT = '    '


def _hours(value):
    """`value` as a float number of hours, or None if it is not a number."""
    if value is None:
        return None
    try:
        hours = float(value)
    except (TypeError, ValueError):
        return None
    return hours if hours == hours else None        # NaN is not a horizon


def _window_cells(start, hours, steps):
    """One time window as three formatted cells: span, horizon, step count.

    ('2022-01-09 03:00 -> 2022-01-11 16:00', '60.0h', '121 steps'), any of which
    may be ''. The end instant is computed here rather than left to the reader;
    when `start` is missing or unparseable the span degrades to '' and the
    horizon still carries the number.
    """
    horizon = '' if hours is None else f'{hours:.1f}h'
    count = '' if steps is None else f'{steps} steps'
    begin = _to_datetime(start) if start is not None else None
    if begin is None:
        return '', horizon, count
    span = _one_timestamp(begin)
    if hours is not None:
        span += f' -> {_one_timestamp(begin + timedelta(hours=hours))}'
    return span, horizon, count


def _aligned_budget_rows(rows):
    """The indented `asked` / `have` lines, columns padded so the two line up.

    `rows` is [(word, (span, horizon, count)), ...]. The alignment IS the
    message: the shortfall is meant to be read off the columns.
    """
    if not rows:
        return []
    widths = [max(len(cells[i]) for _, cells in rows) for i in range(3)]
    lines = []
    for word, (span, horizon, count) in rows:
        line = f'{_BUDGET_INDENT}{word:<5} {span:<{widths[0]}}   {horizon:>{widths[1]}}'
        if widths[2]:
            line += f'   {count:>{widths[2]}}'
        lines.append(line.rstrip())
    return lines


def log_time_budget(label, req_start=None, req_h=None, got_start=None, got_h=None,
                    got_steps=None, req_steps=None,
                    tol_h=_TIME_BUDGET_TOL_H, disable_prints=False) -> bool:
    """The time window requested, and the one actually available.

    Met -- one [INFO] line naming the window that exists::

        Time budget wave: OK, 2022-01-09 03:00 -> 2022-01-11 00:00 (44.0h, 81 steps)

    Short -- a [WARNING] verdict followed by the two windows, column-aligned::

        Time budget wave: SHORT by 16.0h
            asked 2022-01-09 03:00 -> 2022-01-11 16:00   60.0h   121 steps
            have  2022-01-09 03:00 -> 2022-01-11 00:00   44.0h    81 steps

    `req_h` / `got_h` are hours from `req_start` / `got_start`. A `got_start`
    that drifted from `req_start` is itself worth seeing (the Campi operational
    branch discards `startTime`'s hour); the two aligned rows show it, and the
    met one-liner appends it. Returns whether the request was met, so a caller
    or a test can assert on it rather than parsing the rows back.

    Never raises. A logging helper must not be able to break a run, so an
    unparseable argument degrades to a shorter block -- the same contract
    `format_time_coverage` keeps by returning '' instead of throwing. An unknown
    `got_h` counts as a shortfall: "we could not tell" is not "the request was met".

    ASCII only, deliberately. The rows are echoed into the tmp console log, which
    on Windows opens in the ANSI code page; a non-ASCII character there used to
    kill every `_b_Campi` run (see `test_the_budget_row_stays_ascii`).
    """
    try:
        head = f'Time budget {label}:' if label else 'Time budget:'
    except Exception:                       # a label whose __str__ raises
        head = 'Time budget:'

    try:
        req = _hours(req_h)
        got = _hours(got_h)

        if got is not None and req is not None and got >= req - tol_h:
            span, horizon, count = _window_cells(
                got_start if got_start is not None else req_start, got, got_steps)
            detail = ', '.join(cell for cell in (horizon, count) if cell)
            msg = f'{head} OK'
            if span:
                msg += f', {span}'
                if detail:
                    msg += f' ({detail})'
            elif detail:
                msg += f', {detail}'
            if (req_start is not None and got_start is not None
                    and _one_timestamp(got_start) != _one_timestamp(req_start)):
                msg += f'; requested start {_one_timestamp(req_start)}'
            subblock_print(msg, disable_prints=disable_prints)
            return True

        if got is None:
            verdict = f'{head} NO DATA WRITTEN' if req is not None else f'{head} unavailable'
        elif req is None:
            verdict = f'{head} HORIZON UNKNOWN'
        else:
            verdict = f'{head} SHORT by {req - got:.1f}h'

        rows = []
        if req is not None:
            rows.append(('asked', _window_cells(req_start, req, req_steps)))
        if got is not None:
            rows.append(('have', _window_cells(got_start, got, got_steps)))
        lines = _aligned_budget_rows(rows)
    except Exception:
        verdict, lines = f'{head} unavailable', []

    myWprint(verdict, disable_prints=disable_prints)
    for line in lines:
        myWprint(line, disable_prints=disable_prints)
    return False


# --------------------------------------------------------------------------- #
# Coverage registry
#
# `_b_Campi` writes one .npz per source FILE, so no single call site knows the
# run's coverage: the per-file lines say "24 steps" twice where the question is
# whether the two together cover the `n_days` asked for. Each writer records
# what it persisted; `MAIN_Campi` reports the union once, after the loops.
# --------------------------------------------------------------------------- #

_time_coverage: dict = {}


def record_time_coverage(label, times) -> None:
    """Merge `times` into what `label` is known to cover. Never raises.

    Keeps the earliest first stamp, the latest last stamp and a step count, not
    the stamps themselves -- Campi runs this once per forcing file and the rows
    only ever report the envelope.
    """
    try:
        if times is None or len(times) == 0:
            return
        first, last = _one_timestamp(times[0]), _one_timestamp(times[-1])
        entry = _time_coverage.get(label)
        if entry is None:
            _time_coverage[label] = {'first': first, 'last': last, 'steps': len(times)}
        else:
            entry['first'] = min(entry['first'], first)
            entry['last'] = max(entry['last'], last)
            entry['steps'] += len(times)
    except Exception:
        return


def get_time_coverage(label=None):
    """The recorded envelope for `label`, or the whole registry when omitted."""
    if label is None:
        return dict(_time_coverage)
    return _time_coverage.get(label)


def reset_time_coverage() -> None:
    """Forget every recorded coverage. Called per RUN, not per process --
    Validazioni invokes the MAINs repeatedly inside one pytest session."""
    _time_coverage.clear()


# --------------------------------------------------------------------------- #
# Reporting the registry
#
# `report_time_budget` is what the registry is FOR: `_b_Campi` records one
# envelope per forcing as it writes, and this states each against what the
# namelist asked for, once, after the loops. It lives beside the registry and
# the formatter it uses rather than in `MAIN_Campi`, which only calls it.
# --------------------------------------------------------------------------- #

#: Namelist forcing flag -> the label `_b_Campi/edge_*.py` records coverage under.
_FORCING_LABELS = (('wave', 'wave'), ('current', 'curr'), ('wind', 'wind'))


def report_time_budget(namelist, disable_prints=False):
    """One row per enabled forcing: the window requested vs the one on disk.

    `startTime` is optional for Campi (it only crops the forcing) and `n_days`
    is what turns it into a window, so a namelist supplying neither gets no row
    rather than a row full of blanks. Both are strings straight from the YAML --
    `check_ISO8601` has already pinned `startTime` to `YYYY-MM-DDThh:mm:ssZ`, and
    `log_time_budget` renders that spelling itself, so nothing is parsed here.
    """
    n_days = getattr(namelist, 'n_days', None)
    if n_days is None:
        return
    try:
        requested_h = float(n_days) * 24.0
    except (TypeError, ValueError):
        return
    start = getattr(namelist, 'startTime', None) or None

    for flag, label in _FORCING_LABELS:
        if not namelist.forcing.get(flag):
            continue
        covered = get_time_coverage(label)
        if covered is None:
            # The forcing was asked for and nothing was written: the `codes`
            # tally below says which file failed, this says the window is empty.
            log_time_budget(label, start, requested_h, disable_prints=disable_prints)
            continue
        log_time_budget(label, start, requested_h,
                        got_start=covered['first'], got_h=_span_h(covered),
                        got_steps=covered['steps'], disable_prints=disable_prints)


def _span_h(covered):
    """Hours of forcing the recorded stamps represent, or None.

    One sampling interval longer than `last - first`, deliberately. Two daily
    files of hourly data are 48 stamps running 00:00 to 23:00, i.e. a 47 h
    SPAN -- but they are the two full days `n_days: 2` asked for, and reporting
    them as 1 h short would cry wolf on every well-formed run. The window a
    series of N samples covers is [first, last + dt), so the interval is added
    back. A single stamp has no measurable dt and stays its bare self: one
    timestamp genuinely does not cover a day.
    """
    try:
        fmt = '%Y-%m-%d %H:%M'
        first = datetime.strptime(covered['first'], fmt)
        last = datetime.strptime(covered['last'], fmt)
        steps = int(covered['steps'])
    except (ValueError, TypeError, KeyError):
        return None
    span_h = (last - first).total_seconds() / 3600.0
    if steps < 2:
        return span_h
    return span_h + span_h / (steps - 1)
