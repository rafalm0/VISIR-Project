"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for Utilita.profiling.

The profiling feature had never produced a single Performance*.csv: Campi declared 12
columns against a row whose length grew with n_days, Pesi indexed a key its npz does not
have, and Tracce read a graph it had just deleted. Every one of those was swallowed by a
`try/except -> eprint`. The length assertion below is the one check that would have
caught two of the three.
"""
import logging
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

from Utilita.profiling import graph_counts, peak_rss_MB, save_performance_row

COLS = ['n_nodes', 'n_edges', 'elapsed', 'peak_RSS_MB']
ROW = [2768, 114836, 1.5, 812.4]


# --------------------------------------------------------------------------- #
# peak_rss_MB
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(
    sys.platform == 'win32',
    reason='resource is Unix-only, so peak_rss_MB is NaN there by design; the '
           'Windows behaviour is pinned by the next case instead')
def test_peak_rss_is_a_positive_number_on_this_platform():
    """resource exists on macOS and Linux, which is what the pipeline runs on."""
    value = peak_rss_MB()
    assert isinstance(value, float)
    assert value > 0
    # A Python process holding numpy/pandas is megabytes, not gigabytes -- this is the
    # guard against the unit bug in the code this replaced, which divided the Linux
    # KiB value by 1024**2 and under-reported by 1024x.
    assert 1 < value < 100_000


def test_peak_rss_is_nan_when_resource_is_unavailable(monkeypatch):
    """Windows has no `resource`; the helper must degrade, not raise."""
    import Utilita.profiling as prof
    monkeypatch.setattr(prof, '_resource', None)
    assert math.isnan(prof.peak_rss_MB())


def test_peak_rss_is_nan_rather_than_raising_when_the_call_fails(monkeypatch):
    import Utilita.profiling as prof

    class _Boom:
        RUSAGE_SELF = 0
        def getrusage(self, _):
            raise OSError('nope')

    monkeypatch.setattr(prof, '_resource', _Boom())
    assert math.isnan(prof.peak_rss_MB())


# --------------------------------------------------------------------------- #
# graph_counts -- the three npz layouts that exist in __product/_a_Grafi
# --------------------------------------------------------------------------- #

def _write_graph(dirpath, edge_keys):
    os.makedirs(dirpath, exist_ok=True)
    np.savez(f'{dirpath}/node_location.npz', node=np.arange(7))
    np.savez(f'{dirpath}/edgeCenters.npz', **edge_keys)


@pytest.mark.parametrize('layout,keys', [
    # every real projected graph, written by _a_Grafi/proc_edges.py's else-branch
    ('projected', dict(edges=np.zeros((5, 2)), x=np.zeros(5), y=np.zeros(5))),
    # the analytic graphs, written by its if-branch
    ('analytic', dict(edges=np.zeros((5, 2)), lon=np.zeros(5), lat=np.zeros(5))),
    # the legacy SicilyCanal product, which predates both and has no `edges` at all
    ('legacy', dict(lat=np.zeros(5), lon=np.zeros(5))),
])
def test_graph_counts_handles_every_edgeCenters_layout(tmp_path, layout, keys):
    _write_graph(str(tmp_path / layout), keys)
    n_nodes, n_edges = graph_counts(str(tmp_path / layout))
    assert (n_nodes, n_edges) == (7, 5)


def test_graph_counts_is_nan_rather_than_raising_when_the_archive_is_missing(tmp_path):
    n_nodes, n_edges = graph_counts(str(tmp_path / 'absent'))
    assert math.isnan(n_nodes) and math.isnan(n_edges)


def test_graph_counts_is_nan_when_no_known_key_is_present(tmp_path):
    _write_graph(str(tmp_path / 'odd'), dict(something_else=np.zeros(5)))
    _, n_edges = graph_counts(str(tmp_path / 'odd'))
    assert math.isnan(n_edges)


# --------------------------------------------------------------------------- #
# save_performance_row
# --------------------------------------------------------------------------- #

def test_first_call_creates_the_file_with_the_declared_header(tmp_path):
    target = str(tmp_path / 'Performance.csv')
    assert save_performance_row('Campi', target, COLS, ROW) is True
    df = pd.read_csv(target)
    assert list(df.columns) == COLS
    assert len(df) == 1


def test_second_call_appends_rather_than_overwrites(tmp_path):
    target = str(tmp_path / 'Performance.csv')
    save_performance_row('Campi', target, COLS, ROW)
    save_performance_row('Campi', target, COLS, [1, 2, 3.0, 4.0])
    df = pd.read_csv(target)
    assert len(df) == 2
    assert df['n_nodes'].tolist() == [2768, 1]


def test_missing_parent_directory_is_created(tmp_path):
    target = str(tmp_path / 'deep' / 'nested' / 'Performance.csv')
    assert save_performance_row('Pesi', target, COLS, ROW) is True
    assert os.path.isfile(target)


def test_a_row_shorter_than_the_header_is_refused_and_explained(tmp_path, caplog):
    """The Campi bug: 12 columns declared, a row whose length tracked n_days.

    Asserted through `caplog`, as `test_logging.py` does for `eprint`: `console_logger`
    binds `stderr` at import time, so the stream capture fixtures do not see it.
    """
    target = str(tmp_path / 'Performance.csv')
    with caplog.at_level(logging.ERROR, logger='visir'):
        assert save_performance_row('Campi', target, COLS, ROW[:2]) is False
    err = '\n'.join(r.getMessage() for r in caplog.records)
    assert '4 columns declared but 2 values' in err
    assert 'Campi' in err
    assert not os.path.isfile(target)


def test_a_row_longer_than_the_header_is_refused(tmp_path):
    target = str(tmp_path / 'Performance.csv')
    assert save_performance_row('Campi', target, COLS, ROW + [9.9]) is False
    assert not os.path.isfile(target)


def test_a_failure_is_reported_but_never_raised(tmp_path, monkeypatch):
    """Profiling is diagnostic output; it must not take a pipeline run down."""
    import Utilita.profiling as prof

    def _boom(*a, **k):
        raise OSError('disk full')

    monkeypatch.setattr(prof.pd.DataFrame, 'to_csv', _boom)
    assert save_performance_row('Tracce', str(tmp_path / 'Performance.csv'), COLS, ROW) is False


def test_an_existing_file_with_another_header_is_moved_aside_not_merged(tmp_path):
    """`to_csv(header=col_names)` used to RELABEL whatever survived a concat, so an old
    schema silently became mislabelled data instead of an error."""
    target = str(tmp_path / 'Performance.csv')
    pd.DataFrame([[1, 2]], columns=['old_a', 'old_b']).to_csv(target, index=False)

    assert save_performance_row('Campi', target, COLS, ROW) is True

    df = pd.read_csv(target)
    assert list(df.columns) == COLS
    assert len(df) == 1                      # the old row was not folded in
    assert not df.isna().any().any()         # and produced no NaN union
    assert os.path.isfile(target + '.old')   # but was not destroyed either
    assert list(pd.read_csv(target + '.old').columns) == ['old_a', 'old_b']
