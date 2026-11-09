"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for Utilita/compare_products.py.

Pin the discriminations the product comparator exists to make: floating-point round-off
vs. real drift vs. a changed computation; structural change (integer arrays, key sets,
non-finite patterns, route topology) as never-noise; and row order as never-meaningful,
since `_a_Grafi` does not promise a stable edge order.

All tests are pure and deterministic: every product is synthesised into `tmp_path`, so
there is no dependency on `__product/`, no network and no benchmark data.
"""
import json
import os

import numpy as np
import pytest

from Utilita.compare_products import (
    CLOSE,
    DIFFERENT,
    FP_NOISE,
    IDENTICAL,
    ONLY_IN_1,
    ONLY_IN_2,
    PROVENANCE,
    SKIPPED,
    STRUCTURAL,
    alignment,
    classify,
    compare_arrays,
    compare_csv,
    compare_edgelist,
    compare_grafi,
    compare_json,
    compare_npz,
    compare_products,
    compare_text,
    compare_tracce,
    compare_trees,
    compare_yaml,
    detect_stage,
    format_report,
    is_same,
    make_tol,
    summarize,
    verdict,
)


def _status(diffs, key=None, path=None):
    """The statuses of the diffs matching `key` / `path`, as a set."""
    sel = [d for d in diffs
           if (key is None or d.key == key) and (path is None or d.path == path)]
    return {d.status for d in sel}


def _worst(diffs):
    """The single worst status present, using the module's own severity order."""
    from Utilita.compare_products import STATUS_ORDER
    for s in STATUS_ORDER:
        if any(d.status == s for d in diffs):
            return s
    return IDENTICAL


# --------------------------------------------------------------------------- #
# compare_arrays -- the noise / drift / break classifier
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('factor, expected', [
    (0.0, IDENTICAL),      # bit-for-bit
    (1e-15, FP_NOISE),     # round-off
    (1e-9, CLOSE),         # small drift, still under the default rtol of 1e-6
    (1e-3, DIFFERENT),     # the computation changed
])
def test_compare_arrays_classifies_relative_perturbation(factor, expected):
    # This is the whole purpose of the module: one perturbation knob, four verdicts.
    a = np.linspace(1.0, 100.0, 500)
    b = a * (1 + factor)
    assert compare_arrays(a, b).status == expected


def test_compare_arrays_reports_worst_offender_and_counts():
    a = np.ones(10)
    b = a.copy()
    b[7] = 1.5
    d = compare_arrays(a, b)
    assert d.status == DIFFERENT
    assert d.n_diff == 1 and d.n_total == 10
    assert d.max_abs == pytest.approx(0.5)
    assert '[7]' in d.detail


def test_compare_arrays_integer_difference_is_structural_never_noise():
    # Node/edge ids cannot round off, so a single changed element is a real symptom.
    a = np.arange(20)
    b = a.copy()
    b[3] += 1
    d = compare_arrays(a, b, key='edges')
    assert d.status == STRUCTURAL
    assert 'cannot be round-off' in d.detail


def test_compare_arrays_string_difference_is_structural():
    a = np.array(['2022-01-09T00:00:00Z', '2022-01-09T01:00:00Z'])
    b = np.array(['2022-01-09T00:00:00Z', '2022-01-09T02:00:00Z'])
    assert compare_arrays(a, b, key='times').status == STRUCTURAL


def test_compare_arrays_shape_mismatch_is_structural():
    d = compare_arrays(np.zeros(5), np.zeros(6))
    assert d.status == STRUCTURAL
    assert 'shape' in d.detail


def test_compare_arrays_dtype_kind_mismatch_is_structural():
    d = compare_arrays(np.zeros(4, dtype=int), np.zeros(4, dtype=float))
    assert d.status == STRUCTURAL
    assert 'dtype' in d.detail


def test_compare_arrays_new_nan_is_structural():
    # A NaN that appeared is a failed solve, not round-off. `abs(nan) > thresh` being
    # False is exactly how a broken run once got announced as PASSED.
    a = np.ones(6)
    b = a.copy()
    b[2] = np.nan
    d = compare_arrays(a, b)
    assert d.status == STRUCTURAL
    assert 'non-finite' in d.detail


def test_compare_arrays_matching_nan_pattern_is_identical():
    a = np.array([1.0, np.nan, 3.0])
    assert compare_arrays(a, a.copy()).status == IDENTICAL


def test_compare_arrays_inf_sign_flip_is_structural():
    a = np.array([1.0, np.inf])
    b = np.array([1.0, -np.inf])
    assert compare_arrays(a, b).status == STRUCTURAL


def test_compare_arrays_empty_is_identical():
    assert compare_arrays(np.zeros(0), np.zeros(0)).status == IDENTICAL


def test_compare_arrays_tolerances_are_configurable():
    a = np.ones(5)
    b = a * (1 + 1e-9)
    assert compare_arrays(a, b, tol=make_tol(noise_rtol=1e-8)).status == FP_NOISE
    assert compare_arrays(a, b, tol=make_tol(rtol=1e-12)).status == DIFFERENT


# --------------------------------------------------------------------------- #
# alignment -- row order is not the contract
# --------------------------------------------------------------------------- #

def test_alignment_matches_permuted_rows():
    k1 = np.array([[0, 1], [1, 2], [2, 3]])
    k2 = k1[[2, 0, 1]]
    p1, p2, only1, only2, dup1, dup2 = alignment(k1, k2)
    assert (only1, only2, dup1, dup2) == (0, 0, 0, 0)
    assert np.array_equal(k1[p1], k2[p2])


def test_alignment_reports_rows_present_on_one_side_only():
    k1 = np.array([[0, 1], [1, 2]])
    k2 = np.array([[1, 2], [9, 9]])
    _p1, _p2, only1, only2, _d1, _d2 = alignment(k1, k2)
    assert (only1, only2) == (1, 1)


# --------------------------------------------------------------------------- #
# compare_npz
# --------------------------------------------------------------------------- #

def _write_npz(path, **arrays):
    np.savez(path, **arrays)
    return str(path)


def test_compare_npz_permuted_rows_identical_only_when_aligned(tmp_path):
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    payload = np.array([10.0, 20.0, 30.0, 40.0])
    perm = np.array([2, 0, 3, 1])
    p1 = _write_npz(tmp_path / 'a.npz', edges=edges, edges_lengths=payload)
    p2 = _write_npz(tmp_path / 'b.npz', edges=edges[perm], edges_lengths=payload[perm])

    aligned = compare_npz(p1, p2, align_on='edges')
    assert _worst(aligned) == IDENTICAL

    # Without alignment the very same product looks completely rewritten. This is the
    # false alarm the comparator exists to avoid.
    naive = compare_npz(p1, p2)
    assert _worst(naive) in (STRUCTURAL, DIFFERENT)


def test_compare_npz_asymmetric_key_sets_is_structural_not_keyerror(tmp_path):
    # SicilyCanal_nu02_inv047_T03.npz carries only ['edges','lat','lon'] while the other
    # five graphs also carry the planar ['x','y'] axes.
    edges = np.array([[0, 1], [1, 2]])
    p1 = _write_npz(tmp_path / 'a.npz', edges=edges, lat=np.zeros(2), lon=np.zeros(2))
    p2 = _write_npz(tmp_path / 'b.npz', edges=edges, lat=np.zeros(2), lon=np.zeros(2),
                    x=np.zeros(2), y=np.zeros(2))
    diffs = compare_npz(p1, p2, align_on='edges')
    assert STRUCTURAL in _status(diffs, key='<keys>')
    assert "'x'" in diffs[0].detail and "'y'" in diffs[0].detail


def test_compare_npz_external_alignment_arrays(tmp_path):
    # edgeLengths.npz stores no key of its own; it borrows the <G>.npz edges array.
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    lengths = np.array([1.0, 2.0, 3.0])
    perm = np.array([1, 2, 0])
    p1 = _write_npz(tmp_path / 'l1.npz', edges_lengths=lengths)
    p2 = _write_npz(tmp_path / 'l2.npz', edges_lengths=lengths[perm])
    diffs = compare_npz(p1, p2, align_arrays=(edges, edges[perm]))
    assert _worst(diffs) == IDENTICAL


def test_compare_npz_zero_dim_placeholders_are_handled(tmp_path):
    # _c_Pesi writes scalar int 0 for every forcing that is switched off.
    p1 = _write_npz(tmp_path / 'a.npz', edges=np.array([[0, 1]]),
                    wind_parall=np.array(0), stokes_relTime=np.array('None'))
    p2 = _write_npz(tmp_path / 'b.npz', edges=np.array([[0, 1]]),
                    wind_parall=np.array(0), stokes_relTime=np.array('None'))
    assert _worst(compare_npz(p1, p2, align_on='edges')) == IDENTICAL


# --------------------------------------------------------------------------- #
# compare_edgelist
# --------------------------------------------------------------------------- #

def test_compare_edgelist_is_order_insensitive(tmp_path):
    p1 = tmp_path / 'a.weighted_edgelist'
    p2 = tmp_path / 'b.weighted_edgelist'
    p1.write_text('0 1 3.5\n1 2 4.5\n')
    p2.write_text('1 2 4.5\n0 1 3.5\n')
    assert _worst(compare_edgelist(str(p1), str(p2))) == IDENTICAL


def test_compare_edgelist_missing_edge_is_structural(tmp_path):
    p1 = tmp_path / 'a.weighted_edgelist'
    p2 = tmp_path / 'b.weighted_edgelist'
    p1.write_text('0 1 3.5\n1 2 4.5\n')
    p2.write_text('0 1 3.5\n')
    assert STRUCTURAL in _status(compare_edgelist(str(p1), str(p2)))


def test_compare_edgelist_weight_noise_is_fp_noise(tmp_path):
    p1 = tmp_path / 'a.weighted_edgelist'
    p2 = tmp_path / 'b.weighted_edgelist'
    p1.write_text('0 1 3.5\n')
    p2.write_text('0 1 3.5000000000000004\n')
    assert _worst(compare_edgelist(str(p1), str(p2))) == FP_NOISE


# --------------------------------------------------------------------------- #
# compare_csv
# --------------------------------------------------------------------------- #

def _write_csv(path, text):
    path.write_text(text)
    return str(path)


def test_compare_csv_aligns_on_index_column(tmp_path):
    p1 = _write_csv(tmp_path / 'a.csv', 'Name,Duration\ntime_,10.0\ndist_,12.0\n')
    p2 = _write_csv(tmp_path / 'b.csv', 'Name,Duration\ndist_,12.0\ntime_,10.0\n')
    assert _worst(compare_csv(p1, p2, index_col='Name')) == IDENTICAL


def test_compare_csv_ignores_declared_columns(tmp_path):
    p1 = _write_csv(tmp_path / 'a.csv', 'Name,r-time,Duration\ntime_,2022-01-01,10.0\n')
    p2 = _write_csv(tmp_path / 'b.csv', 'Name,r-time,Duration\ntime_,2026-09-09,10.0\n')
    assert _worst(compare_csv(p1, p2, index_col='Name')) == STRUCTURAL
    assert _worst(compare_csv(p1, p2, index_col='Name',
                              ignore_cols=('r-time',))) == IDENTICAL


def test_compare_csv_numeric_drift_is_classified_not_flagged_exact(tmp_path):
    p1 = _write_csv(tmp_path / 'a.csv', 'Name,Duration\ntime_,10.0\n')
    p2 = _write_csv(tmp_path / 'b.csv', 'Name,Duration\ntime_,10.000000000000002\n')
    assert _worst(compare_csv(p1, p2, index_col='Name')) == FP_NOISE


def test_compare_csv_missing_row_is_structural(tmp_path):
    p1 = _write_csv(tmp_path / 'a.csv', 'Name,Duration\ntime_,10.0\ndist_,12.0\n')
    p2 = _write_csv(tmp_path / 'b.csv', 'Name,Duration\ntime_,10.0\n')
    assert STRUCTURAL in _status(compare_csv(p1, p2, index_col='Name'), key='Name')


# --------------------------------------------------------------------------- #
# compare_yaml
# --------------------------------------------------------------------------- #

def test_compare_yaml_reads_munch_tagged_namelists(tmp_path):
    # The copied namelists under __product/ are yaml.dump'ed Munch objects, which
    # yaml.safe_load refuses outright.
    body = '!munch.Munch\nSint: \'0\'\nforcing: !munch.Munch\n  wave: 1\n'
    p1 = tmp_path / 'a.yaml'
    p2 = tmp_path / 'b.yaml'
    p1.write_text(body)
    p2.write_text(body)
    diffs = compare_yaml(str(p1), str(p2))
    assert _worst(diffs) == IDENTICAL
    assert not any('unreadable' in d.detail for d in diffs)


def test_compare_yaml_ignores_volatile_keys(tmp_path):
    p1 = tmp_path / 'a_log.yaml'
    p2 = tmp_path / 'b_log.yaml'
    p1.write_text('Computation_time:\n  Total: 0.5\nMetrics:\n  Duration: 10.0\n')
    p2.write_text('Computation_time:\n  Total: 9.9\nMetrics:\n  Duration: 10.0\n')
    assert _worst(compare_yaml(str(p1), str(p2))) == DIFFERENT
    assert _worst(compare_yaml(str(p1), str(p2),
                               ignore_keys=('Computation_time',))) == IDENTICAL


def test_compare_yaml_missing_key_is_structural(tmp_path):
    p1 = tmp_path / 'a.yaml'
    p2 = tmp_path / 'b.yaml'
    p1.write_text('a: 1\nb: 2\n')
    p2.write_text('a: 1\n')
    assert STRUCTURAL in _status(compare_yaml(str(p1), str(p2)))


# `refDatetimes` as `_d_Tracce/log.py` writes it: one wall-clock run stamp next to three
# bulletin stamps of the forcing actually consumed. Telling them apart is the whole point.
_REFDATETIMES = ('refDatetimes:\n'
                 '  r-time: %s\n'
                 '  b-time-wave: %s\n'
                 '  b-time-crt: 2022-01-09 00:00\n'
                 'Metrics:\n'
                 '  Duration: 10.0\n')


def test_compare_yaml_run_timestamp_is_skipped_not_structural(tmp_path):
    # Two runs of the same configuration are minutes or days apart. `r-time` is a
    # string leaf, so before VOLATILE_KEYS it fell through to exact equality and made
    # every re-run of an unchanged pipeline exit 1.
    p1 = tmp_path / 'time_log.yaml'
    p2 = tmp_path / 'time_log_2.yaml'
    p1.write_text(_REFDATETIMES % ('2026-09-23 16:29', '2022-01-09 00:00'))
    p2.write_text(_REFDATETIMES % ('2026-09-22 12:42', '2022-01-09 00:00'))
    diffs = compare_yaml(str(p1), str(p2))
    assert _status(diffs, key='refDatetimes.r-time') == {SKIPPED}
    assert STRUCTURAL not in _status(diffs)
    assert is_same(diffs)


def test_compare_yaml_bulletin_times_are_still_compared(tmp_path):
    # `b-time-wave` names the forcing file the run consumed: same config, same value.
    # It differs from `r-time` only by a prefix, so this pins exact-key matching.
    p1 = tmp_path / 'time_log.yaml'
    p2 = tmp_path / 'time_log_2.yaml'
    p1.write_text(_REFDATETIMES % ('2026-09-23 16:29', '2022-01-09 00:00'))
    p2.write_text(_REFDATETIMES % ('2026-09-22 12:42', '2022-01-08 12:00'))
    diffs = compare_yaml(str(p1), str(p2))
    assert STRUCTURAL in _status(diffs, key='refDatetimes.b-time-wave')
    assert not is_same(diffs)


def test_compare_yaml_bdates_r_date_is_skipped_but_b_dates_are_not(tmp_path):
    # `_c_Pesi/saveEdgeWeight.py` writes <fields>_bdates.yaml: `r_date` is the run
    # stamp, the four `*_b_date` siblings are inputs.
    body = ("r_date: '%s'\n"
            "wave_b_date: '%s'\n"
            'crt_b_date: None\n')
    p1 = tmp_path / 'a_bdates.yaml'
    p2 = tmp_path / 'b_bdates.yaml'
    p1.write_text(body % ('2026-09-23T16:29:34Z', '2013122600'))
    p2.write_text(body % ('2026-09-22T12:42:01Z', '2013122612'))
    diffs = compare_yaml(str(p1), str(p2))
    assert _status(diffs, key='r_date') == {SKIPPED}
    assert STRUCTURAL in _status(diffs, key='wave_b_date')


def test_compare_yaml_absolute_outdir_is_skipped(tmp_path):
    # `outDir` is the run directory as an absolute path, so it embeds the checkout
    # location. `subDir` holds the configured part and must stay compared.
    body = ('!munch.Munch\noutDir: %s\nsubDir: case/vessel/dep/\ngraph: Tyrrhenian\n')
    p1 = tmp_path / 'a.yaml'
    p2 = tmp_path / 'b.yaml'
    p1.write_text(body % '/Users/x/Dropbox/VISIR-2-v7/__product/_d_Tracce/case/')
    p2.write_text(body % '/Users/x/CMCC Dropbox/VISIR-2-v7/__product/_d_Tracce/case/')
    diffs = compare_yaml(str(p1), str(p2))
    assert _status(diffs, key='outDir') == {SKIPPED}
    assert is_same(diffs)


# --------------------------------------------------------------------------- #
# compare_json -- the Dijkstra tie-break detector
# --------------------------------------------------------------------------- #

def _voyageplan(node_ids, duration=1.0):
    return [{'waypoint_ID': i, 'node_ID': n, 'cumTime': i * duration, 'Hs': None}
            for i, n in enumerate(node_ids)]


def test_compare_json_changed_route_is_structural_even_with_equal_metrics(tmp_path):
    # A tie-break flip: identical durations, different path. No tolerance can see this.
    p1 = tmp_path / 'time_voyageplan.json'
    p2 = tmp_path / 'other_voyageplan.json'
    p1.write_text(json.dumps(_voyageplan([10, 11, 12, 13])))
    p2.write_text(json.dumps(_voyageplan([10, 11, 99, 13])))
    diffs = compare_json(str(p1), str(p2), seq_key='node_ID', index_col='waypoint_ID')
    assert STRUCTURAL in _status(diffs, key='node_ID')
    assert 'tie-break' in diffs[0].detail


def test_compare_json_same_route_reports_sequence_identical(tmp_path):
    p1 = tmp_path / 'a.json'
    p2 = tmp_path / 'b.json'
    p1.write_text(json.dumps(_voyageplan([10, 11, 12])))
    p2.write_text(json.dumps(_voyageplan([10, 11, 12])))
    diffs = compare_json(str(p1), str(p2), seq_key='node_ID', index_col='waypoint_ID')
    assert _worst(diffs) == IDENTICAL
    assert IDENTICAL in _status(diffs, key='node_ID')


def test_compare_json_same_route_numeric_drift_is_classified(tmp_path):
    p1 = tmp_path / 'a.json'
    p2 = tmp_path / 'b.json'
    p1.write_text(json.dumps(_voyageplan([10, 11, 12], duration=1.0)))
    p2.write_text(json.dumps(_voyageplan([10, 11, 12], duration=1.0 + 1e-15)))
    diffs = compare_json(str(p1), str(p2), seq_key='node_ID', index_col='waypoint_ID')
    assert _worst(diffs) == FP_NOISE


# --------------------------------------------------------------------------- #
# compare_text
# --------------------------------------------------------------------------- #

def test_compare_text_reports_first_differing_line(tmp_path):
    p1 = tmp_path / '_metadata'
    p2 = tmp_path / '_metadata2'
    p1.write_text('number of nodes: 2768\nnumber of edges: 114836')
    p2.write_text('number of nodes: 2874\nnumber of edges: 114836')
    d = compare_text(str(p1), str(p2))[0]
    assert d.status == STRUCTURAL
    assert '2768' in d.detail and '2874' in d.detail


# --------------------------------------------------------------------------- #
# classify / compare_trees -- what is bookkeeping and what is provenance
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('rel, expected', [
    ('_console_log_Tyrrhenian.txt', 'skip'),
    ('Performance.csv', 'skip'),
    ('warning.txt', 'skip'),
    ('.DS_Store', 'skip'),
    ('_namelist_Grafi_Tyrrhenian.yaml', 'provenance'),
    ('waves_20220109T000000_20220109T230000_Sint0_b2022010900.yaml', 'provenance'),
    ('Fcu-wa_20220109T030000_20220109T230000_30_Sint0_Pesi.yaml', 'provenance'),
    ('time_log.yaml', 'compare'),
    ('OPT.msg.yaml', 'compare'),
])
def test_classify_routes_paths(rel, expected):
    assert classify(rel) == expected


def test_compare_trees_skips_console_logs_and_flags_namelists(tmp_path):
    d1, d2 = tmp_path / 'one', tmp_path / 'two'
    for d in (d1, d2):
        d.mkdir()
        np.savez(d / 'edgeLengths.npz', edges_lengths=np.ones(3))
    (d1 / '_console_log_alpha.txt').write_text('run A')
    (d2 / '_console_log_beta.txt').write_text('run B')
    (d1 / '_namelist_Grafi_x.yaml').write_text('nu: 4\n')
    (d2 / '_namelist_Grafi_x.yaml').write_text('nu: 5\n')

    diffs = compare_trees(str(d1), str(d2))
    # differently named console logs must not surface as ONLY_IN_*
    assert not any(d.status in (ONLY_IN_1, ONLY_IN_2) for d in diffs)
    assert SKIPPED in _status(diffs, path='_console_log_alpha.txt')
    assert PROVENANCE in _status(diffs, path='_namelist_Grafi_x.yaml')
    # a namelist difference is reported loudly but does not make the products differ
    assert is_same(diffs)


def test_compare_trees_namelist_path_difference_is_not_provenance(tmp_path):
    # A namelist copy is provenance, so every non-IDENTICAL diff in it is re-labelled
    # PROVENANCE. A volatile key must escape that remap, or the fix would only move the
    # false positive from the STRUCTURAL section into the PROVENANCE one.
    d1, d2 = tmp_path / 'one', tmp_path / 'two'
    for d in (d1, d2):
        d.mkdir()
    body = 'outDir: %s\nsubDir: %s\nnu: 4\n'
    (d1 / '_namelist_Pesi.yaml').write_text(body % ('/a/__product/_d_Tracce/c/', 'c/'))
    (d2 / '_namelist_Pesi.yaml').write_text(body % ('/b/__product/_d_Tracce/c/', 'c/'))
    diffs = compare_trees(str(d1), str(d2))
    assert _status(diffs, key='outDir') == {SKIPPED}
    assert PROVENANCE not in _status(diffs)
    assert is_same(diffs)

    # ... while a genuinely different configuration still reaches PROVENANCE
    (d2 / '_namelist_Pesi.yaml').write_text(body % ('/b/__product/_d_Tracce/c/', 'other/'))
    diffs = compare_trees(str(d1), str(d2))
    assert PROVENANCE in _status(diffs, key='subDir')


def test_compare_trees_reports_unmatched_product_files(tmp_path):
    d1, d2 = tmp_path / 'one', tmp_path / 'two'
    d1.mkdir()
    d2.mkdir()
    np.savez(d1 / 'extra.npz', a=np.ones(2))
    np.savez(d2 / 'other.npz', a=np.ones(2))
    diffs = compare_trees(str(d1), str(d2))
    assert ONLY_IN_1 in _status(diffs, path='extra.npz')
    assert ONLY_IN_2 in _status(diffs, path='other.npz')
    assert not is_same(diffs)


def test_compare_trees_rejects_a_missing_directory(tmp_path):
    diffs = compare_trees(str(tmp_path / 'nope'), str(tmp_path))
    assert STRUCTURAL in _status(diffs)


# --------------------------------------------------------------------------- #
# per-stage functions and stage detection
# --------------------------------------------------------------------------- #

def _make_grafi(root, name='Demo_nu04_inv012_T06', perm=None, length_bump=0.0):
    """A minimal but faithful _a_Grafi product."""
    root.mkdir(parents=True)
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    lengths = np.array([1.0, 2.0, 3.0, 4.0])
    orient = np.array([10.0, 20.0, 30.0, 40.0])
    order = np.arange(len(edges)) if perm is None else np.asarray(perm)
    np.savez(root / ('%s.npz' % name), edges=edges[order],
             lat=np.zeros(3), lon=np.zeros(3))
    np.savez(root / 'node_location.npz', node=np.arange(5), lat=np.zeros(5),
             lon=np.zeros(5))
    np.savez(root / 'edgeCenters.npz', edges=edges[order], x=np.zeros(4), y=np.zeros(4))
    np.savez(root / 'edge_orientation.npz', edges=edges[order],
             orientation_yx=orient[order])
    np.savez(root / 'edgeLengths.npz', edges_lengths=lengths[order] + length_bump)
    (root / '_metadata').write_text('number of nodes: 5\nnumber of edges: 4')
    (root / ('%s.weighted_edgelist' % name)).write_text(
        ''.join('%d %d %s\n' % (e[0], e[1], lengths[i])
                for i, e in zip(order, edges[order])))
    (root / '_console_log_demo.txt').write_text('whatever')
    return root


def test_compare_grafi_permuted_product_is_identical(tmp_path):
    d1 = _make_grafi(tmp_path / 'a')
    d2 = _make_grafi(tmp_path / 'b', perm=[3, 1, 0, 2])
    diffs = compare_grafi(str(d1), str(d2))
    assert is_same(diffs), format_report(diffs, verbose=True)


def test_compare_grafi_detects_a_length_change_through_the_permutation(tmp_path):
    d1 = _make_grafi(tmp_path / 'a')
    d2 = _make_grafi(tmp_path / 'b', perm=[3, 1, 0, 2], length_bump=0.5)
    diffs = compare_grafi(str(d1), str(d2))
    assert DIFFERENT in _status(diffs, key='edges_lengths')
    assert not is_same(diffs)


def test_compare_tracce_route_flip(tmp_path):
    d1, d2 = tmp_path / 'a', tmp_path / 'b'
    for d, ids in ((d1, [1, 2, 3]), (d2, [1, 9, 3])):
        d.mkdir()
        (d / 'time_voyageplan.json').write_text(json.dumps(_voyageplan(ids)))
        (d / 'SimulationStatus.csv').write_text('Done,Failed,Tot\n1,0,1\n')
    diffs = compare_tracce(str(d1), str(d2))
    assert STRUCTURAL in _status(diffs, key='node_ID')
    assert not is_same(diffs)


# the lookup loop has no per-tag logic, so one ordinary tag plus the one the
# skip test depends on covers it
@pytest.mark.parametrize('tag, expected', [
    ('_a_Grafi', 'Grafi'),
    ('_e_Visualizzazioni', 'Visualizzazioni'),
])
def test_detect_stage_from_path(tmp_path, tag, expected):
    d = tmp_path / '__product' / tag / 'Demo'
    d.mkdir(parents=True)
    assert detect_stage(str(d)) == expected


def test_detect_stage_from_artifacts_when_the_path_says_nothing(tmp_path):
    d = _make_grafi(tmp_path / 'anonymous')
    assert detect_stage(str(d)) == 'Grafi'


def test_detect_stage_recognises_pesi_from_sh_delay(tmp_path):
    d = tmp_path / 'anon'
    d.mkdir()
    np.savez(d / 'w.npz', sh_delay=np.zeros((2, 3)), edges=np.array([[0, 1], [1, 2]]))
    assert detect_stage(str(d)) == 'Pesi'


def test_compare_products_skips_visualizzazioni(tmp_path):
    d = tmp_path / '__product' / '_e_Visualizzazioni' / 'Demo'
    d.mkdir(parents=True)
    diffs = compare_products(str(d), str(d))
    assert [x.status for x in diffs] == [SKIPPED]
    assert is_same(diffs)


def test_compare_products_dispatches_to_the_stage_function(tmp_path):
    base = tmp_path / '__product' / '_a_Grafi'
    d1 = _make_grafi(base / 'a')
    d2 = _make_grafi(base / 'b', perm=[2, 3, 0, 1])
    assert is_same(compare_products(str(d1), str(d2)))


# --------------------------------------------------------------------------- #
# verdict / summary / report
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize('factor, phrase', [
    (0.0, 'bit-for-bit identical'),
    (1e-15, 'round-off'),
    (1e-9, 'SMALL DRIFT'),
    (1e-3, 'REAL DIFFERENCES'),
])
def test_verdict_wording(factor, phrase):
    a = np.linspace(1.0, 10.0, 20)
    assert phrase in verdict([compare_arrays(a, a * (1 + factor))])


def test_summarize_counts_every_status():
    a = np.ones(3)
    diffs = [compare_arrays(a, a), compare_arrays(a, a * (1 + 1e-3))]
    counts = summarize(diffs)
    assert counts[IDENTICAL] == 1 and counts[DIFFERENT] == 1
    assert counts[STRUCTURAL] == 0


def test_format_report_collapses_identical_unless_verbose():
    a = np.ones(3)
    diffs = [compare_arrays(a, a, path='x.npz', key='v')]
    assert 'use verbose=True' in format_report(diffs)
    assert 'x.npz' in format_report(diffs, verbose=True)


def test_format_report_lists_structural_first():
    a = np.ones(3)
    diffs = [compare_arrays(a, a * (1 + 1e-3), path='b.npz', key='drift'),
             compare_arrays(np.zeros(2), np.zeros(3), path='a.npz', key='shape')]
    body = format_report(diffs)
    assert body.index('a.npz') < body.index('b.npz')
