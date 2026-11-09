"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


In-process registry of benchmark verdicts.

`Validazioni/analytic_results.py` and `Validazioni/benchmark_results.py`
historically *printed* their PASSED / NOT PASSED decision and returned
`None`, so nothing upstream could tell a good benchmark from a bad one --
the verdict existed only as console text. Worse, a benchmark whose route
computation crashed produced no verdict at all, because the broad
`except Exception` arms in `_d_Tracce/MAIN_Tracce.py` swallow the failure
and let `Main` return normally. Under pytest all three outcomes -- passed,
failed, and never-ran -- were indistinguishable, and every one reported
PASSED.

This module gives those functions somewhere to record the decision:

    record_verdict(...)     # producer side, called by show_*_results
    pop_verdicts()          # consumer side: read + clear (one pytest case)
    peek_verdicts()         # read without clearing (end-of-run summary)
    clear_verdicts()
    format_verdicts(vs)     # human-readable block for assertion messages

A registry rather than a return value because `show_*_results` is invoked
from `_d_Tracce/OPT_simulation.py:opt_simulation`, three layers below
`MAIN_Tracce.Main`, which itself loops over Plevels x departure delays x
dates. A single return value cannot represent N routes; the registry
captures every one of them with no change to any function signature.
"""

import threading
from collections import namedtuple


Verdict = namedtuple(
    'Verdict',
    'kind job_id metric value threshold passed reason'
)
Verdict.__doc__ = """One benchmark comparison outcome.

kind      -- 'analytic' or 'benchmark'
job_id    -- which benchmark produced it, e.g. 'VISIR2_current_wind', 'wave'
metric    -- name of the compared quantity, e.g. 'deltaT*'
value     -- the computed percentage difference (may be nan)
threshold -- tolerance in percent the value was checked against
passed    -- True only when the comparison ran AND was within tolerance
reason    -- short explanation, always set when `passed` is False
"""


_verdicts = []
_LOCK = threading.Lock()


def record_verdict(kind, job_id, metric, value, threshold, passed, reason=''):
    """Record one comparison outcome. Never raises: a bookkeeping failure
    must not take down a pipeline run."""
    entry = Verdict(kind=kind, job_id=job_id, metric=metric, value=value,
                    threshold=threshold, passed=bool(passed), reason=reason)
    with _LOCK:
        _verdicts.append(entry)
    return entry


def pop_verdicts():
    """Return every verdict recorded so far and reset the registry.

    This is what a pytest case calls after running its stage, so verdicts
    never leak between cases.
    """
    with _LOCK:
        out = list(_verdicts)
        _verdicts.clear()
    return out


def peek_verdicts():
    """Return the verdicts without clearing them (end-of-run summaries)."""
    with _LOCK:
        return list(_verdicts)


def clear_verdicts():
    """Drop every recorded verdict."""
    with _LOCK:
        _verdicts.clear()


def format_verdicts(verdicts):
    """Render verdicts as one indented line each, for assertion messages."""
    lines = []
    for v in verdicts:
        mark = 'PASSED' if v.passed else 'FAILED'
        try:
            value_str = f'{float(v.value):+.4f}%'
        except (TypeError, ValueError):
            value_str = repr(v.value)
        line = (f'  [{mark}] {v.kind}/{v.job_id}: '
                f'{v.metric} = {value_str} (tolerance +/-{v.threshold}%)')
        if v.reason:
            line += f' -- {v.reason}'
        lines.append(line)
    return '\n'.join(lines)


def summarize_verdicts(verdicts=None):
    """Return (n_passed, n_failed) over `verdicts` (default: the registry)."""
    verdicts = peek_verdicts() if verdicts is None else verdicts
    n_passed = sum(1 for v in verdicts if v.passed)
    return n_passed, len(verdicts) - n_passed
