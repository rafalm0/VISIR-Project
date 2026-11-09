"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Shared helpers for the `profiling: 1` instrumentation of every pipeline stage.

Each module ends its run by appending ONE row to a `Performance*.csv` whose columns are
its own -- Grafi times graph construction, Campi times each forcing, Pesi times the
interpolation and the vessel response, Tracce times the Dijkstra runs. Only the columns
differ; the *saving* was copy-pasted verbatim four times and none of the copies checked
that the row it built actually matched the header it declared. That is how Campi shipped
a 12-column header against a 16-value row and reported nothing but
`Error saving profiling for Campi` for as long as the feature has existed.

Entry points
------------
    peak_rss_MB()                                   # process high-water RSS, in MiB
    graph_counts(graph_dir)                         # (n_nodes, n_edges) from the graph npz
    save_performance_row(module, path, cols, row)   # append one row, or explain why not
"""

import os
import sys

import numpy as np
import pandas as pd

from Utilita.console_logger import eprint, myWprint


# --------------------------------------------------------------------------- #
# Peak resident memory
# --------------------------------------------------------------------------- #

try:  # unix only; Windows keeps the NaN the modules printed before.
    import resource as _resource
except ImportError:  # pragma: no cover - platform dependent
    _resource = None


def peak_rss_MB() -> float:
    """Peak resident set size of this process so far, in MiB.

    `ru_maxrss` is a process-wide HIGH-WATER MARK: it never decreases, so the value
    reported after a stage is "the most memory this run has ever held", not "the memory
    that stage used". Callers should label it as a peak.

    The unit is platform-dependent and this is the single reason the conversion lives in
    one place: `ru_maxrss` is **bytes on macOS** but **kilobytes on Linux**. The
    commented-out one-liner this replaces divided by 1024**2 unconditionally, so it would
    have under-reported by 1024x on every Linux box.

    Returns NaN where `resource` is unavailable, so a caller never has to guard.
    """
    if _resource is None:
        return float('nan')
    try:
        raw = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        return float('nan')
    return raw / 1024.0 ** 2 if sys.platform == 'darwin' else raw / 1024.0


# --------------------------------------------------------------------------- #
# Graph size, read back from the _a_Grafi product
# --------------------------------------------------------------------------- #

#: `edgeCenters.npz` does not have one fixed key set. `_a_Grafi/proc_edges.py` writes
#: `lon`/`lat` for the analytic graphs and `x`/`y` for every real projected one, and the
#: legacy SicilyCanal product predates both and carries no `edges` array at all. Any of
#: these is as long as the edge list, so the count is whichever turns up first.
_EDGE_COUNT_KEYS = ('edges', 'x', 'y', 'lat', 'lon')


def _npz_len(path, keys):
    """Length of the first of `keys` present in the npz at `path`; NaN if none is."""
    try:
        with np.load(path) as archive:
            for key in keys:
                if key in archive:
                    return len(archive[key])
            myWprint(f'profiling: none of {list(keys)} in {os.path.basename(path)}; '
                     f'it holds {list(archive.keys())}')
    except Exception as e:
        myWprint(f'profiling: cannot read {os.path.basename(path)}: {e}')
    return np.nan


def graph_counts(graph_dir):
    """`(n_nodes, n_edges)` for the built graph in `graph_dir`.

    Either count is NaN rather than an exception when its archive cannot be read: a
    missing profiling number must not abort a pipeline run.
    """
    graph_dir = graph_dir.rstrip('/')
    n_nodes = _npz_len(f'{graph_dir}/node_location.npz', ('node',))
    n_edges = _npz_len(f'{graph_dir}/edgeCenters.npz', _EDGE_COUNT_KEYS)
    return n_nodes, n_edges


# --------------------------------------------------------------------------- #
# The one row-appender
# --------------------------------------------------------------------------- #

def save_performance_row(module, perf_file, col_names, perf_data, disable_prints=False):
    """Append one profiling row to `perf_file`, creating the file if needed.

    Returns True when the row landed. A profiling failure is reported and swallowed --
    it is diagnostic output and must never take a pipeline run down with it.

    Two guards none of the four hand-written copies had:

    1. the row must be as long as the header. Pandas' own message ("12 columns passed,
       passed data had 16 columns") says nothing about which module or which schema, and
       it is the failure that hid the Campi SOL-per-file bug;
    2. an existing file whose header differs is not concatenated into. `to_csv` was being
       called with `header=col_names`, which RELABELS whatever columns survive a concat,
       so an old file with a different schema silently produced mislabelled data. The old
       file is moved aside instead.

    Keep the `Performance` filename prefix: `Utilita/compare_products.py` skips these
    files by it, so they never count as a product difference.
    """
    try:
        col_names = list(col_names)
        perf_data = list(perf_data)
        if len(perf_data) != len(col_names):
            eprint(f'Error saving profiling for {module}:\n'
                   f'\t\t\t\t{len(col_names)} columns declared but {len(perf_data)} values '
                   f'collected.\n\t\t\t\tcolumns: {col_names}',
                   disable_prints=disable_prints)
            return False

        os.makedirs(os.path.dirname(perf_file) or '.', exist_ok=True)
        row = pd.DataFrame([perf_data], columns=col_names)

        if os.path.isfile(perf_file):
            previous = pd.read_csv(perf_file)
            if list(previous.columns) == col_names:
                row = pd.concat([previous, row], ignore_index=True)
            else:
                stale = perf_file + '.old'
                os.replace(perf_file, stale)
                myWprint(f'profiling: {os.path.basename(perf_file)} had a different header '
                         f'({list(previous.columns)}); moved it to '
                         f'{os.path.basename(stale)} and started a new file',
                         disable_prints=disable_prints)

        row.to_csv(perf_file, index=False)
        return True
    except Exception as e:
        eprint(f'Error saving profiling for {module}:\n{str(e)}', disable_prints=disable_prints)
        return False
