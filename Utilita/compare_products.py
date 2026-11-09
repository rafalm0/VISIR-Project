"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Compare two VISIR-2 `__product/` directories and tell floating-point round-off apart
from a real change.

A plain `diff`/`cmp` on a `.npz` answers "the bytes differ" and stops, which is useless:
every recompiled floating-point pipeline differs in the last bits. This module answers
the question that matters instead -- *is this round-off, or is it a symptom?* -- and it
is built around three discriminations:

1. **Noise vs. drift vs. break.** A relative delta of 1e-15 is round-off; 1e-3 is a
   changed algorithm. They get different verdicts (`FP_NOISE` / `CLOSE` / `DIFFERENT`),
   not one boolean.
2. **Structural change is never noise.** Integer arrays (`edges`, `node`), key sets,
   shapes, dtypes and non-finite patterns cannot round off. Any difference there is
   `STRUCTURAL` -- a real symptom, full stop.
3. **Row order is not the contract.** `_a_Grafi` writes every edge in both directions and
   nothing pins the row order, so per-edge arrays are aligned *by the `edges` key*, never
   by row index. Without that, a pure reordering would look like a total rewrite.

For `_d_Tracce` there is a fourth check: the route's `node_ID` sequence is compared as a
discrete object, separately from the metrics. A tie-break flip in the time-dependent
Dijkstra shows up as an identical duration on a different path -- which is exactly the
failure mode a tolerance-only comparison cannot see.

Cutting across all of it: some keys are production bookkeeping, not product. A run
timestamp and an absolute output path differ between two runs of the *same* configuration
by construction, so `VOLATILE_KEYS` reports them as `SKIPPED` and they can never flip the
verdict. The lookalikes beside them -- the `b-time-*` / `*_b_date` bulletin stamps naming
the forcing actually consumed, and the relative `subDir` -- are inputs, and stay compared.

Entry points
------------
    compare_products(dir1, dir2)   # auto-detects the stage and dispatches
    compare_grafi(dir1, dir2)      # __product/_a_Grafi/<G>/
    compare_campi(dir1, dir2)      # __product/_b_Campi/<G>/
    compare_pesi(dir1, dir2)       # __product/_c_Pesi/<G>/
    compare_tracce(dir1, dir2)     # __product/_d_Tracce/<G>/.../<departure>/

Each returns a `list[Diff]`; `is_same(diffs)` collapses it to a boolean and
`format_report(diffs)` renders it. See the `__main__` block at the end of this file for
worked examples, or run the module directly with two directories.

`_e_Visualizzazioni` is deliberately not covered yet: it is reported as `SKIPPED` so the
omission is visible rather than silent.

Files that every run rewrites regardless of the science -- console logs, `Performance*.csv`
timings, and the append-mode `error.txt` / `warning.txt` -- are `SKIPPED`. Copied namelists
are compared but reported as `PROVENANCE`: if the two runs were configured differently the
whole comparison is apples-to-oranges, and that is the first thing the reader must see.
"""

import argparse
import hashlib
import json
import os
import sys
from collections import namedtuple

import numpy as np
import pandas as pd
import yaml

# --------------------------------------------------------------------------- #
# Verdict vocabulary
# --------------------------------------------------------------------------- #

STRUCTURAL = 'STRUCTURAL'   # key set / shape / dtype / integer / NaN pattern / route
ONLY_IN_1 = 'ONLY_IN_1'     # file present on the first side only
ONLY_IN_2 = 'ONLY_IN_2'     # file present on the second side only
DIFFERENT = 'DIFFERENT'     # float delta beyond rtol
CLOSE = 'CLOSE'             # above the noise floor but within rtol
PROVENANCE = 'PROVENANCE'   # a copied namelist differs: the runs were configured differently
FP_NOISE = 'FP_NOISE'       # within noise_rtol: consistent with round-off
IDENTICAL = 'IDENTICAL'     # bit-for-bit equal
SKIPPED = 'SKIPPED'         # bookkeeping, unsupported, or out of scope

# Worst first. This is the order `format_report` groups by.
STATUS_ORDER = (STRUCTURAL, ONLY_IN_1, ONLY_IN_2, DIFFERENT, CLOSE,
                PROVENANCE, FP_NOISE, IDENTICAL, SKIPPED)

#: Statuses that make `is_same` False. `PROVENANCE` is *not* one of them -- a namelist
#: difference is reported loudly but is a fact about the inputs, not about the outputs.
REGRESSION_STATUSES = (STRUCTURAL, ONLY_IN_1, ONLY_IN_2, DIFFERENT, CLOSE)

#: One comparison outcome. `path` is relative to the two product directories.
Diff = namedtuple('Diff', 'status kind path key detail max_abs max_rel n_diff n_total')
Diff.__new__.__defaults__ = ('', '', 0.0, 0.0, 0, 0)

#: Tolerances. `noise_rtol` is the round-off floor, `rtol` the "still small" ceiling.
Tol = namedtuple('Tol', 'rtol atol noise_rtol top')

DEFAULT_RTOL = 1e-6
DEFAULT_ATOL = 1e-12
DEFAULT_NOISE_RTOL = 1e-12
DEFAULT_TOP = 5


def make_tol(rtol=DEFAULT_RTOL, atol=DEFAULT_ATOL, noise_rtol=DEFAULT_NOISE_RTOL,
             top=DEFAULT_TOP):
    """Build a `Tol`. Defaults sit well below the benchmark thresholds already in the
    repo (1.5% in `Validazioni/benchmark_results.py`, 3% in `analytic_results.py`):
    this tool detects change, it does not grade it."""
    return Tol(float(rtol), float(atol), float(noise_rtol), int(top))


def _tol(tol):
    return make_tol() if tol is None else tol


def _diff(status, kind, path, key='', detail='', max_abs=0.0, max_rel=0.0,
          n_diff=0, n_total=0):
    return Diff(status, kind, path, key, detail, float(max_abs), float(max_rel),
                int(n_diff), int(n_total))


# --------------------------------------------------------------------------- #
# Layer 2 -- array comparison, the core of the noise/symptom discrimination
# --------------------------------------------------------------------------- #

def _examples(a, b, rd, top):
    """Render the `top` worst offenders as 'index: v1 vs v2 (rel ...)' strings."""
    flat = np.ravel(rd)
    if flat.size == 0:
        return ''
    k = int(min(top, flat.size))
    if flat.size > k:
        cand = np.argpartition(flat, -k)[-k:]
        cand = cand[np.argsort(flat[cand])[::-1]]
    else:
        cand = np.argsort(flat)[::-1]
    out = []
    for f in cand:
        if flat[f] <= 0:
            break
        ix = np.unravel_index(f, np.shape(a))
        out.append('%s: %.12g vs %.12g (rel %.2e)'
                   % (list(ix), np.ravel(a)[f], np.ravel(b)[f], flat[f]))
    return '; '.join(out)


def compare_arrays(a, b, path='', key='', kind='array', tol=None):
    """Compare two arrays and classify the difference.

    The classification, in order:

    * different shape or dtype *kind*                       -> STRUCTURAL
    * non-float dtype (int, bool, str, object) and unequal   -> STRUCTURAL
      -- `edges`, `node` and `times` cannot round off, so any inequality there is real
    * different non-finite pattern, or unequal non-finite values -> STRUCTURAL
      -- a NaN that appeared is a failed solve. This mirrors the finiteness rule of
      `Validazioni/benchmark_results.py`, where `abs(nan) > thresh` being False once
      announced a broken run as PASSED
    * max relative delta <= noise_rtol                       -> FP_NOISE
    * max relative delta <= rtol                             -> CLOSE
    * otherwise                                              -> DIFFERENT
    """
    t = _tol(tol)
    a = np.asarray(a)
    b = np.asarray(b)

    if a.shape != b.shape:
        return _diff(STRUCTURAL, kind, path, key,
                     'shape %s vs %s' % (a.shape, b.shape))
    if a.dtype.kind != b.dtype.kind:
        return _diff(STRUCTURAL, kind, path, key,
                     'dtype %s vs %s' % (a.dtype.str, b.dtype.str))

    n_total = int(a.size)
    if n_total == 0:
        return _diff(IDENTICAL, kind, path, key, 'both empty', n_total=0)

    if a.dtype.kind not in 'fc':
        eq = np.asarray(a == b)
        if eq.all():
            return _diff(IDENTICAL, kind, path, key, n_total=n_total)
        n_diff = int(np.count_nonzero(~eq))
        where = np.argwhere(~eq)[:t.top]
        ex = '; '.join('%s: %r vs %r' % (list(ix), a[tuple(ix)], b[tuple(ix)])
                       for ix in where)
        return _diff(STRUCTURAL, kind, path, key,
                     '%d/%d elements differ exactly (dtype %s, cannot be round-off)%s'
                     % (n_diff, n_total, a.dtype.str, ' -- ' + ex if ex else ''),
                     n_diff=n_diff, n_total=n_total)

    if a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True):
        return _diff(IDENTICAL, kind, path, key, n_total=n_total)

    fin_a = np.isfinite(a)
    fin_b = np.isfinite(b)
    if not np.array_equal(fin_a, fin_b):
        n_diff = int(np.count_nonzero(fin_a != fin_b))
        return _diff(STRUCTURAL, kind, path, key,
                     'non-finite pattern differs in %d/%d elements '
                     '(%d non-finite vs %d) -- a NaN/inf that appeared or vanished is a '
                     'failed solve, never round-off'
                     % (n_diff, n_total, int(np.count_nonzero(~fin_a)),
                        int(np.count_nonzero(~fin_b))),
                     n_diff=n_diff, n_total=n_total)
    if (~fin_a).any() and not np.array_equal(a[~fin_a], b[~fin_b], equal_nan=True):
        return _diff(STRUCTURAL, kind, path, key,
                     'non-finite values differ (nan vs inf, or +inf vs -inf)',
                     n_total=n_total)

    ad = np.zeros(a.shape, dtype=float)
    rd = np.zeros(a.shape, dtype=float)
    if fin_a.all():
        np.abs(a - b, out=ad)
        denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), t.atol)
        np.divide(ad, denom, out=rd)
    else:
        ad[fin_a] = np.abs(a[fin_a] - b[fin_a])
        denom = np.maximum(np.maximum(np.abs(a[fin_a]), np.abs(b[fin_a])), t.atol)
        rd[fin_a] = ad[fin_a] / denom

    n_diff = int(np.count_nonzero(ad))
    if n_diff == 0:
        return _diff(IDENTICAL, kind, path, key, n_total=n_total)

    max_abs = float(ad.max())
    max_rel = float(rd.max())
    if max_rel <= t.noise_rtol:
        status = FP_NOISE
    elif max_rel <= t.rtol:
        status = CLOSE
    else:
        status = DIFFERENT

    detail = ('%d/%d elements, max|d|=%.3e, max rel=%.3e' % (n_diff, n_total, max_abs, max_rel))
    ex = _examples(a, b, rd, t.top)
    if ex:
        detail += ' -- ' + ex
    return _diff(status, kind, path, key, detail, max_abs, max_rel, n_diff, n_total)


# --------------------------------------------------------------------------- #
# Order-insensitive alignment (edges / nodes)
# --------------------------------------------------------------------------- #

def _row_index(arr):
    """Map each row of `arr` (1-D scalars or 2-D rows) to its first row index."""
    a = np.asarray(arr)
    keys = a.tolist() if a.ndim == 1 else [tuple(r) for r in a.tolist()]
    idx = {}
    dup = 0
    for i, k in enumerate(keys):
        if k in idx:
            dup += 1
        else:
            idx[k] = i
    return idx, dup


def alignment(key1, key2):
    """Return `(perm1, perm2, only1, only2, dup1, dup2)` aligning two key arrays.

    `perm1`/`perm2` index the rows the two sides have in common, in the first side's
    order, so per-edge payloads can be compared regardless of the row order the writer
    happened to produce.
    """
    i1, dup1 = _row_index(key1)
    i2, dup2 = _row_index(key2)
    common = [k for k in i1 if k in i2]
    p1 = np.array([i1[k] for k in common], dtype=int)
    p2 = np.array([i2[k] for k in common], dtype=int)
    return p1, p2, len(i1) - len(common), len(i2) - len(common), dup1, dup2


# --------------------------------------------------------------------------- #
# Layer 3 -- per-format comparators
# --------------------------------------------------------------------------- #

def compare_npz(path1, path2, rel='', align_on=None, align_arrays=None, ignore_keys=(),
                tol=None, note=''):
    """Compare two `.npz` archives key by key.

    `align_on` names an integer key (`'edges'`, `'node'`) whose rows identify the payload
    rows; every array whose leading axis matches it is reordered into a common order
    before comparison. `align_arrays` supplies that key from *outside* the file, as a pair
    of arrays -- needed for `edgeLengths.npz`, which stores only `edges_lengths` and is
    positionally tied to the `edges` array of the sibling `<G>.npz`. Key sets are *not*
    assumed uniform: `SicilyCanal_nu02_inv047_T03.npz` carries only
    `['edges', 'lat', 'lon']` while the other five graphs also have `x`/`y`.
    """
    rel = rel or os.path.basename(path1)
    diffs = []
    with np.load(path1) as d1, np.load(path2) as d2:
        k1, k2 = set(d1.files), set(d2.files)
        if k1 != k2:
            detail = 'key sets differ: only in 1 %s, only in 2 %s' % (
                sorted(k1 - k2) or '[]', sorted(k2 - k1) or '[]')
            if note:
                detail += ' -- ' + note
            diffs.append(_diff(STRUCTURAL, 'npz', rel, '<keys>', detail))

        common = sorted((k1 & k2) - set(ignore_keys))

        p1 = p2 = None
        n1_align = n2_align = 0
        if align_arrays is not None:
            a1, a2 = np.asarray(align_arrays[0]), np.asarray(align_arrays[1])
            align_on = align_on or '<external>'
        elif align_on and align_on in common:
            a1, a2 = d1[align_on], d2[align_on]
        else:
            a1 = a2 = None
        if a1 is not None and a2 is not None:
            if a1.ndim >= 1 and a2.ndim >= 1:
                p1, p2, only1, only2, dup1, dup2 = alignment(a1, a2)
                n1_align, n2_align = len(a1), len(a2)
                if only1 or only2:
                    diffs.append(_diff(
                        STRUCTURAL, 'npz', rel, align_on,
                        '%d %s rows only in 1, %d only in 2 (%d matched)'
                        % (only1, align_on, only2, len(p1))))
                if dup1 or dup2:
                    diffs.append(_diff(
                        STRUCTURAL, 'npz', rel, align_on,
                        'duplicate %s rows: %d in 1, %d in 2' % (align_on, dup1, dup2)))

        for k in common:
            a, b = d1[k], d2[k]
            if p1 is not None and a.ndim >= 1 and b.ndim >= 1 \
                    and a.shape[0] == n1_align and b.shape[0] == n2_align:
                a, b = a[p1], b[p2]
            diffs.append(compare_arrays(a, b, rel, k, 'npz', tol))
    return diffs


def compare_edgelist(path1, path2, rel='', tol=None):
    """Compare two networkx `.weighted_edgelist` files (`tail head weight` per line).

    Parsed into `{(tail, head): weight}`, so it is order-insensitive by construction.
    """
    rel = rel or os.path.basename(path1)

    def _read(p):
        out = {}
        with open(p, encoding='utf-8') as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                out[(parts[0], parts[1])] = float(parts[2])
        return out

    e1, e2 = _read(path1), _read(path2)
    diffs = []
    k1, k2 = set(e1), set(e2)
    if k1 != k2:
        diffs.append(_diff(STRUCTURAL, 'edgelist', rel, '<edges>',
                           '%d edges only in 1, %d only in 2 (%d common)'
                           % (len(k1 - k2), len(k2 - k1), len(k1 & k2))))
    common = sorted(k1 & k2)
    if common:
        a = np.array([e1[k] for k in common])
        b = np.array([e2[k] for k in common])
        diffs.append(compare_arrays(a, b, rel, 'weight', 'edgelist', tol))
    elif not diffs:
        diffs.append(_diff(IDENTICAL, 'edgelist', rel, '<edges>', 'both empty'))
    return diffs


def _compare_frames(df1, df2, rel, index_col=None, ignore_cols=(), tol=None, kind='csv'):
    """Column-wise comparison of two tables, optionally aligned on an index column."""
    diffs = []
    c1, c2 = list(df1.columns), list(df2.columns)
    if set(c1) != set(c2):
        diffs.append(_diff(STRUCTURAL, kind, rel, '<columns>',
                           'only in 1 %s, only in 2 %s'
                           % (sorted(set(c1) - set(c2)) or '[]',
                              sorted(set(c2) - set(c1)) or '[]')))
    common = [c for c in c1 if c in set(c2) and c not in set(ignore_cols)]

    if index_col and index_col in c1 and index_col in c2:
        s1 = df1.set_index(index_col)
        s2 = df2.set_index(index_col)
        i1, i2 = set(s1.index), set(s2.index)
        if i1 != i2:
            diffs.append(_diff(STRUCTURAL, kind, rel, index_col,
                               '%d rows only in 1, %d only in 2 (%d common)'
                               % (len(i1 - i2), len(i2 - i1), len(i1 & i2))))
        keep = [i for i in s1.index if i in i2]
        df1 = s1.loc[keep].reset_index()
        df2 = s2.loc[keep].reset_index()
    elif len(df1) != len(df2):
        diffs.append(_diff(STRUCTURAL, kind, rel, '<rows>',
                           'row count %d vs %d and no index column to align on'
                           % (len(df1), len(df2))))
        return diffs

    for col in common:
        a, b = df1[col], df2[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            diffs.append(compare_arrays(a.to_numpy(dtype=float),
                                        b.to_numpy(dtype=float), rel, col, kind, tol))
        else:
            eq = (a.to_numpy() == b.to_numpy()) | (a.isna().to_numpy() & b.isna().to_numpy())
            if eq.all():
                diffs.append(_diff(IDENTICAL, kind, rel, col, n_total=len(a)))
            else:
                n_diff = int((~eq).sum())
                first = int(np.argmax(~eq))
                diffs.append(_diff(
                    STRUCTURAL, kind, rel, col,
                    '%d/%d values differ exactly (non-numeric column) -- row %d: %r vs %r'
                    % (n_diff, len(a), first, a.iloc[first], b.iloc[first]),
                    n_diff=n_diff, n_total=len(a)))
    return diffs


def compare_csv(path1, path2, rel='', index_col=None, ignore_cols=(), tol=None):
    """Compare two CSV tables. `index_col` aligns rows (`Name` for `Solutions.csv`,
    `nodeID` for `IsolinesTable.csv`) so append order does not matter."""
    rel = rel or os.path.basename(path1)
    try:
        df1 = pd.read_csv(path1)
        df2 = pd.read_csv(path2)
    except Exception as exc:                      # empty or malformed CSV
        return [_diff(STRUCTURAL, 'csv', rel, '', 'unreadable: %s' % exc)]
    return _compare_frames(df1, df2, rel, index_col, ignore_cols, tol, 'csv')


#: Keys whose value is a wall clock stamp or a machine-specific absolute path: they
#: differ between two runs of the same configuration by construction, so a difference
#: there is bookkeeping, never a regression. The file-level counterpart is
#: `_SKIP_REASONS`; like it, a hit is reported as SKIPPED rather than hidden.
#: Matched on the *bare* key, at any depth, by exact equality -- the bulletin stamps
#: `b-time-wave` / `wave_b_date` sit right beside these and stay compared.
VOLATILE_KEYS = {
    'r-time': 'run timestamp (_d_Tracce/log.py) -- wall clock, not a product',
    'r_date': 'run timestamp (_c_Pesi/saveEdgeWeight.py) -- wall clock, not a product',
    'outDir': 'absolute path of the run directory -- machine specific; `subDir` carries '
              'the configured part and is still compared',
    'pesiCPUtimes': 'per-stage wall-clock seconds copied into the namelist',
}


def _compare_obj(o1, o2, rel, key, tol, ignore_keys, kind, out):
    """Recursive comparison of nested dict/list/scalar structures."""
    if isinstance(o1, dict) and isinstance(o2, dict):
        k1, k2 = set(o1), set(o2)
        if k1 != k2:
            out.append(_diff(STRUCTURAL, kind, rel, key or '<root>',
                             'keys only in 1 %s, only in 2 %s'
                             % (sorted(map(str, k1 - k2)) or '[]',
                                sorted(map(str, k2 - k1)) or '[]')))
        for k in sorted(k1 & k2, key=str):
            if k in ignore_keys:
                continue
            sub = '%s.%s' % (key, k) if key else str(k)
            if k in VOLATILE_KEYS:
                out.append(_diff(SKIPPED, kind, rel, sub, VOLATILE_KEYS[k], n_total=1))
                continue
            _compare_obj(o1[k], o2[k], rel, sub, tol, ignore_keys, kind, out)
        return
    if isinstance(o1, list) and isinstance(o2, list):
        if len(o1) != len(o2):
            out.append(_diff(STRUCTURAL, kind, rel, key or '<root>',
                             'list length %d vs %d' % (len(o1), len(o2))))
            return
        for i, (x, y) in enumerate(zip(o1, o2)):
            _compare_obj(x, y, rel, '%s[%d]' % (key, i), tol, ignore_keys, kind, out)
        return
    if o1 is None and o2 is None:
        out.append(_diff(IDENTICAL, kind, rel, key, n_total=1))
        return
    if isinstance(o1, bool) or isinstance(o2, bool):
        out.append(_diff(IDENTICAL if o1 == o2 else STRUCTURAL, kind, rel, key,
                         '' if o1 == o2 else '%r vs %r' % (o1, o2), n_total=1))
        return
    if isinstance(o1, (int, float)) and isinstance(o2, (int, float)):
        out.append(compare_arrays(np.array([float(o1)]), np.array([float(o2)]),
                                  rel, key, kind, tol))
        return
    out.append(_diff(IDENTICAL if o1 == o2 else STRUCTURAL, kind, rel, key,
                     '' if o1 == o2 else '%r vs %r' % (o1, o2), n_total=1))


class _TolerantLoader(yaml.SafeLoader):
    """`SafeLoader` that also accepts the tags `yaml.dump` emits for the `Munch` objects
    the namelists are held in (`!munch.Munch`). Unknown tags are constructed as the plain
    mapping / sequence / scalar underneath, which is all a comparison needs."""


def _construct_unknown(loader, tag_suffix, node):
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_TolerantLoader.add_multi_constructor('', _construct_unknown)


def load_yaml(path):
    """Load a VISIR-2 YAML product or namelist copy, tags and all."""
    with open(path, encoding='utf-8') as fh:
        return yaml.load(fh, Loader=_TolerantLoader)


def compare_yaml(path1, path2, rel='', ignore_keys=(), tol=None):
    """Compare two YAML documents. `ignore_keys` drops volatile branches -- most
    importantly `Computation_time`, the wall clock stamped into every `<obj>_log.yaml`."""
    rel = rel or os.path.basename(path1)
    try:
        o1 = load_yaml(path1)
        o2 = load_yaml(path2)
    except Exception as exc:
        return [_diff(STRUCTURAL, 'yaml', rel, '', 'unreadable: %s' % exc)]
    out = []
    _compare_obj(o1, o2, rel, '', tol, set(ignore_keys), 'yaml', out)
    return out or [_diff(IDENTICAL, 'yaml', rel, '<root>', 'both empty')]


def compare_json(path1, path2, rel='', seq_key=None, index_col=None, ignore_keys=(),
                 tol=None):
    """Compare two JSON documents.

    A list of records (a voyage plan, `Solutions.json`) is compared as a table, so the
    report has one row per field instead of one per waypoint per field. `seq_key` names a
    field whose *sequence* is compared as a discrete object first: for
    `<obj>_voyageplan.json` that is `node_ID`, and a changed sequence is STRUCTURAL even
    when every metric matches to the last bit -- the signature of a Dijkstra tie-break flip.
    """
    rel = rel or os.path.basename(path1)
    try:
        with open(path1, encoding='utf-8') as fh:
            o1 = json.load(fh)
        with open(path2, encoding='utf-8') as fh:
            o2 = json.load(fh)
    except Exception as exc:
        return [_diff(STRUCTURAL, 'json', rel, '', 'unreadable: %s' % exc)]

    diffs = []
    records = (isinstance(o1, list) and isinstance(o2, list)
               and all(isinstance(x, dict) for x in o1)
               and all(isinstance(x, dict) for x in o2))
    if records and seq_key:
        s1 = [r.get(seq_key) for r in o1]
        s2 = [r.get(seq_key) for r in o2]
        if s1 != s2:
            n = min(len(s1), len(s2))
            first = next((i for i in range(n) if s1[i] != s2[i]), n)
            diffs.append(_diff(
                STRUCTURAL, 'json', rel, seq_key,
                'route sequence differs (%d vs %d waypoints, first at index %d: %r vs %r)'
                ' -- a different path, not a numeric shift: suspect a Dijkstra tie-break '
                'flip from an upstream weight change'
                % (len(s1), len(s2), first,
                   s1[first] if first < len(s1) else None,
                   s2[first] if first < len(s2) else None)))
            return diffs
        diffs.append(_diff(IDENTICAL, 'json', rel, seq_key,
                           'route sequence identical (%d waypoints)' % len(s1),
                           n_total=len(s1)))
    if records:
        diffs.extend(_compare_frames(pd.DataFrame(o1), pd.DataFrame(o2), rel,
                                     index_col, ignore_keys, tol, 'json'))
        return diffs
    out = []
    _compare_obj(o1, o2, rel, '', tol, set(ignore_keys), 'json', out)
    return diffs + (out or [_diff(IDENTICAL, 'json', rel, '<root>', 'both empty')])


def compare_text(path1, path2, rel=''):
    """Exact text comparison -- used for `_metadata`, whose `number of nodes` /
    `number of edges` lines are the cheapest meaningful graph fingerprint."""
    rel = rel or os.path.basename(path1)
    with open(path1, encoding='utf-8') as fh:
        t1 = fh.read().splitlines()
    with open(path2, encoding='utf-8') as fh:
        t2 = fh.read().splitlines()
    if t1 == t2:
        return [_diff(IDENTICAL, 'text', rel, '', n_total=len(t1))]
    n = min(len(t1), len(t2))
    first = next((i for i in range(n) if t1[i] != t2[i]), n)
    return [_diff(STRUCTURAL, 'text', rel, '',
                  '%d vs %d lines; first difference at line %d: %r vs %r'
                  % (len(t1), len(t2), first + 1,
                     t1[first] if first < len(t1) else '',
                     t2[first] if first < len(t2) else ''))]


def compare_binary(path1, path2, rel=''):
    """Size + SHA256 fallback for anything without a structured comparator."""
    rel = rel or os.path.basename(path1)

    def _h(p):
        h = hashlib.sha256()
        with open(p, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest(), os.path.getsize(p)

    h1, s1 = _h(path1)
    h2, s2 = _h(path2)
    if h1 == h2:
        return [_diff(IDENTICAL, 'binary', rel, '', 'sha256 %s' % h1[:12])]
    return [_diff(STRUCTURAL, 'binary', rel, '',
                  'bytes differ (%d vs %d bytes, sha256 %s vs %s) -- no structured '
                  'comparator for this file type' % (s1, s2, h1[:12], h2[:12]))]


#: extensions we deliberately do not compare, with the reason shown in the report
_UNSUPPORTED = {
    '.xml': 'dicttoxml render of the .json already compared',
    '.png': '_e_Visualizzazioni image (out of scope)',
    '.gif': '_e_Visualizzazioni image (out of scope)',
    '.nc': '_e_Visualizzazioni netCDF (out of scope)',
}


def compare_files(path1, path2, rel='', tol=None, **opts):
    """Dispatch on file extension. Unknown extensions fall back to a byte hash."""
    rel = rel or os.path.basename(path1)
    ext = os.path.splitext(path1)[1].lower()
    if ext in _UNSUPPORTED:
        return [_diff(SKIPPED, ext.lstrip('.') or 'file', rel, '', _UNSUPPORTED[ext])]
    if ext == '.npz':
        return compare_npz(path1, path2, rel, tol=tol, **opts)
    if ext == '.weighted_edgelist':
        return compare_edgelist(path1, path2, rel, tol=tol)
    if ext == '.csv':
        return compare_csv(path1, path2, rel, tol=tol, **opts)
    if ext == '.json':
        return compare_json(path1, path2, rel, tol=tol, **opts)
    if ext in ('.yaml', '.yml'):
        return compare_yaml(path1, path2, rel, tol=tol, **opts)
    if ext in ('', '.txt', '.log'):
        return compare_text(path1, path2, rel)
    return compare_binary(path1, path2, rel)


# --------------------------------------------------------------------------- #
# Layer 4 -- directory walk and routing
# --------------------------------------------------------------------------- #

#: rewritten every run regardless of the science, so a difference means nothing
_SKIP_REASONS = (
    ('_console_log', 'console log, rewritten every run'),
    ('_tmp_console_log', 'console log, rewritten every run'),
    ('Performance', 'wall-clock timings, not a scientific product'),
    ('error.txt', 'append-mode run log'),
    ('warning.txt', 'append-mode run log'),
    ('.DS_Store', 'filesystem metadata'),
)


def _skip_reason(rel):
    base = os.path.basename(rel)
    if base.startswith('.'):
        return 'dotfile'
    for prefix, reason in _SKIP_REASONS:
        if base.startswith(prefix):
            return reason
    return None


def _is_provenance(rel):
    """A copied namelist. Every `.yaml` under `__product/` is one, except the
    `<obj>_log.yaml` / `<runType>.msg.yaml` products written by `_d_Tracce/log.py`."""
    base = os.path.basename(rel)
    if not base.lower().endswith(('.yaml', '.yml')):
        return False
    return not (base.endswith('_log.yaml') or base.endswith('.msg.yaml'))


def classify(rel):
    """Return `'skip'`, `'provenance'` or `'compare'` for a relative path."""
    if _skip_reason(rel) is not None:
        return 'skip'
    if _is_provenance(rel):
        return 'provenance'
    return 'compare'


def _walk(root):
    out = set()
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            out.add(os.path.relpath(os.path.join(dirpath, fn), root))
    return out


def compare_trees(dir1, dir2, file_opts=None, tol=None):
    """Walk both directories, pair files by relative path and compare each pair.

    `file_opts` is an optional callable `rel_path -> dict` supplying per-file keyword
    arguments (`align_on`, `index_col`, `seq_key`, `ignore_keys`, ...). It is how the
    per-stage functions inject their knowledge of the layout.
    """
    for d in (dir1, dir2):
        if not os.path.isdir(d):
            return [_diff(STRUCTURAL, 'dir', d, '', 'not a directory')]

    r1, r2 = _walk(dir1), _walk(dir2)
    diffs = []

    for rel in sorted(r1 - r2):
        reason = _skip_reason(rel)
        diffs.append(_diff(SKIPPED, 'file', rel, '', reason) if reason
                     else _diff(ONLY_IN_1, 'file', rel, '', 'present only in dir1'))
    for rel in sorted(r2 - r1):
        reason = _skip_reason(rel)
        diffs.append(_diff(SKIPPED, 'file', rel, '', reason) if reason
                     else _diff(ONLY_IN_2, 'file', rel, '', 'present only in dir2'))

    for rel in sorted(r1 & r2):
        cls = classify(rel)
        if cls == 'skip':
            diffs.append(_diff(SKIPPED, 'file', rel, '', _skip_reason(rel)))
            continue
        opts = dict(file_opts(rel)) if file_opts else {}
        try:
            sub = compare_files(os.path.join(dir1, rel), os.path.join(dir2, rel),
                                rel=rel, tol=tol, **opts)
        except Exception as exc:                  # never let one bad file stop the sweep
            sub = [_diff(STRUCTURAL, 'file', rel, '',
                         'comparison raised %s: %s' % (type(exc).__name__, exc))]
        if cls == 'provenance':
            # SKIPPED is a decision, not an outcome: a volatile key inside a namelist
            # copy must not be re-labelled into the PROVENANCE section it was meant to
            # stay out of.
            sub = [d if d.status in (IDENTICAL, SKIPPED)
                   else d._replace(status=PROVENANCE) for d in sub]
        diffs.extend(sub)
    return diffs


# --------------------------------------------------------------------------- #
# Layer 5 -- one function per pipeline stage
# --------------------------------------------------------------------------- #

#: `_a_Grafi/utils_Grafi.py:127` rewrites edge_orientation.npz with a different key set
#: than `_a_Grafi/graph_postproc_save.py:66` wrote, so the two sides can legitimately
#: disagree on keys when only one has been read back through `get_graph_info`.
_ORIENTATION_NOTE = ('known writer inconsistency: _a_Grafi/graph_postproc_save.py writes '
                     "['edges', 'orientation_yx'] while _a_Grafi/utils_Grafi.py rewrites "
                     "the file as ['orientation', 'orientation_yx'] on read-back")


def _graph_edges(directory):
    """The `edges` array of the `<G>.npz` in `directory`, or None.

    `edgeLengths.npz` stores only `edges_lengths`; its rows are positionally tied to this
    array, so it can only be aligned by borrowing it.
    """
    if not os.path.isdir(directory):
        return None
    for name in sorted(os.listdir(directory)):
        if not name.endswith('.npz') or name in ('node_location.npz', 'edgeCenters.npz',
                                                 'edgeLengths.npz', 'edge_orientation.npz'):
            continue
        try:
            with np.load(os.path.join(directory, name)) as d:
                if 'edges' in d.files:
                    return d['edges']
        except Exception:
            continue
    return None


def _make_grafi_opts(edges1, edges2):
    def _grafi_opts(rel):
        base = os.path.basename(rel)
        if not base.endswith('.npz'):
            return {}
        if base == 'node_location.npz':
            return {'align_on': 'node'}
        if base == 'edge_orientation.npz':
            return {'align_on': 'edges', 'note': _ORIENTATION_NOTE}
        if base == 'edgeLengths.npz':
            if edges1 is not None and edges2 is not None:
                return {'align_on': 'edges (from <G>.npz)',
                        'align_arrays': (edges1, edges2)}
            return {}
        return {'align_on': 'edges'}
    return _grafi_opts


def compare_grafi(product_dir1, product_dir2, tol=None):
    """Compare two `__product/_a_Grafi/<graph>/` directories.

    Every per-edge array (`<G>.npz`, `edgeCenters.npz`, `edgeLengths.npz`,
    `edge_orientation.npz`) is aligned on `edges` and `node_location.npz` on `node`, so a
    pure reordering -- which the writer does not promise to avoid -- reads as IDENTICAL
    instead of as a total rewrite. `edgeLengths.npz` carries no key of its own, so it
    borrows the `edges` array of the sibling `<G>.npz`.
    """
    opts = _make_grafi_opts(_graph_edges(product_dir1), _graph_edges(product_dir2))
    return compare_trees(product_dir1, product_dir2, opts, tol)


def _campi_opts(rel):
    return {'align_on': 'edges'} if rel.endswith('.npz') else {}


def compare_campi(product_dir1, product_dir2, tol=None):
    """Compare two `__product/_b_Campi/<graph>/` directories.

    Field arrays are `[n_edges, n_timesteps]`, aligned on `edges`; the `times` axis is
    compared as a string array, so a shifted time axis is STRUCTURAL. Filenames embed the
    forcing bulletin, so runs that consumed different bulletins show up as ONLY_IN_*.
    """
    return compare_trees(product_dir1, product_dir2, _campi_opts, tol)


def _pesi_opts(rel):
    return {'align_on': 'edges'} if rel.endswith('.npz') else {}


def compare_pesi(product_dir1, product_dir2, tol=None):
    """Compare two `__product/_c_Pesi/<graph>/<vessel>/[<load>/]<k>/` directories.

    The scientific payload is `sh_delay` and `sh_CO2t` (the per-edge crossing time and CO2
    that become the `time` / `CO2t` edge attributes of the routing graph), both
    `[n_edges, n_tau]` and aligned on `edges`. The 0-d integer placeholders written when a
    forcing is switched off (`wind_*`, `stokes_*`) pass through unharmed.
    """
    return compare_trees(product_dir1, product_dir2, _pesi_opts, tol)


#: wall clock, not physics
_TRACCE_YAML_IGNORE = ('Computation_time',)
#: the run timestamp; the b-time-* bulletin stamps are NOT volatile and stay compared
_SOLUTIONS_IGNORE = ('r-time',)


def _tracce_opts(rel):
    base = os.path.basename(rel)
    if base == 'Solutions.csv':
        return {'index_col': 'Name', 'ignore_cols': _SOLUTIONS_IGNORE}
    if base == 'Solutions.json':
        return {'index_col': 'Name', 'ignore_keys': _SOLUTIONS_IGNORE}
    if base == 'IsolinesTable.csv':
        return {'index_col': 'nodeID'}
    if base.endswith('_voyageplan.json'):
        return {'seq_key': 'node_ID', 'index_col': 'waypoint_ID'}
    if base.endswith('_log.yaml'):
        return {'ignore_keys': _TRACCE_YAML_IGNORE}
    return {}


def compare_tracce(product_dir1, product_dir2, tol=None):
    """Compare two `__product/_d_Tracce/.../<departure>/` directories.

    `Solutions.csv` is aligned on `Name` and `IsolinesTable.csv` on `nodeID`, so append
    order is irrelevant. For each `<obj>_voyageplan.json` the `node_ID` sequence is checked
    first, as a discrete object: an identical duration on a different path is a Dijkstra
    tie-break flip, and no tolerance would ever reveal it.
    """
    return compare_trees(product_dir1, product_dir2, _tracce_opts, tol)


_STAGE_TAGS = (('_a_Grafi', 'Grafi'), ('_b_Campi', 'Campi'), ('_c_Pesi', 'Pesi'),
               ('_d_Tracce', 'Tracce'), ('_e_Visualizzazioni', 'Visualizzazioni'))

STAGE_FUNCTIONS = {'Grafi': compare_grafi, 'Campi': compare_campi,
                   'Pesi': compare_pesi, 'Tracce': compare_tracce}


def detect_stage(path):
    """Infer the pipeline stage from the path, then from the artifacts on disk."""
    ap = os.path.abspath(path)
    for tag, stage in _STAGE_TAGS:
        if tag in ap.split(os.sep):
            return stage

    names = _walk(path) if os.path.isdir(path) else set()
    bases = {os.path.basename(n) for n in names}
    if 'node_location.npz' in bases and any(b.endswith('.weighted_edgelist') for b in bases):
        return 'Grafi'
    if 'Solutions.csv' in bases or any(b.endswith('_voyageplan.json') for b in bases):
        return 'Tracce'
    for rel in sorted(names):
        if not rel.endswith('.npz'):
            continue
        try:
            with np.load(os.path.join(path, rel)) as d:
                keys = set(d.files)
        except Exception:
            continue
        if 'sh_delay' in keys:
            return 'Pesi'
        if keys & {'Hs', 'w_parall', 'wind_parall'}:
            return 'Campi'
    return None


def compare_products(product_dir1, product_dir2, stage=None, tol=None):
    """Compare two VISIR-2 product directories, auto-detecting the pipeline stage.

    Parameters
    ----------
    product_dir1, product_dir2 : str
        The two directories holding the files to compare -- typically the same stage
        output built from two different commits.
    stage : str, optional
        Force the stage (`'Grafi'`, `'Campi'`, `'Pesi'`, `'Tracce'`) instead of detecting it.
    tol : Tol, optional
        Tolerances; see `make_tol`.

    Returns
    -------
    list[Diff]
    """
    stage = stage or detect_stage(product_dir1) or detect_stage(product_dir2)
    if stage == 'Visualizzazioni':
        return [_diff(SKIPPED, 'stage', os.path.basename(os.path.normpath(product_dir1)),
                      '', '_e_Visualizzazioni is not covered by this comparator yet')]
    fun = STAGE_FUNCTIONS.get(stage)
    if fun is None:
        return ([_diff(SKIPPED, 'stage', '', '',
                       'stage not recognised -- falling back to a generic tree compare')]
                + compare_trees(product_dir1, product_dir2, None, tol))
    return fun(product_dir1, product_dir2, tol)


# --------------------------------------------------------------------------- #
# Layer 6 -- verdict and reporting
# --------------------------------------------------------------------------- #

def summarize(diffs):
    """Return `{status: count}` covering every status, zeros included."""
    counts = {s: 0 for s in STATUS_ORDER}
    for d in diffs:
        counts[d.status] = counts.get(d.status, 0) + 1
    return counts


def is_same(diffs):
    """True when nothing is worse than FP_NOISE -- i.e. the two products agree to
    within floating-point round-off. A PROVENANCE difference does not flip this."""
    return not any(d.status in REGRESSION_STATUSES for d in diffs)


def verdict(diffs):
    """One sentence: what the caller actually wants to know."""
    counts = summarize(diffs)
    if counts[STRUCTURAL] or counts[ONLY_IN_1] or counts[ONLY_IN_2]:
        return ('REAL DIFFERENCES: structural changes found (key sets, shapes, integer '
                'arrays, non-finite patterns or route topology). These cannot be '
                'floating-point noise.')
    if counts[DIFFERENT]:
        return ('REAL DIFFERENCES: numeric deltas above the tolerance. Too large for '
                'round-off -- the computation changed.')
    if counts[CLOSE]:
        return ('SMALL DRIFT: deltas above the round-off floor but within tolerance. '
                'Consistent with a reordered summation or a changed library, not with a '
                'rewritten algorithm -- worth a look.')
    if counts[FP_NOISE]:
        return 'SAME: all differences are consistent with floating-point round-off.'
    return 'SAME: bit-for-bit identical.'


def format_report(diffs, verbose=False, title=''):
    """Render `diffs` as a report string, grouped worst-first."""
    lines = []
    if title:
        lines.append(title)
        lines.append('-' * max(len(title), 60))

    by_status = {s: [d for d in diffs if d.status == s] for s in STATUS_ORDER}
    for status in STATUS_ORDER:
        group = by_status[status]
        if not group:
            continue
        if status in (IDENTICAL, SKIPPED) and not verbose:
            lines.append('  [%-10s] %d entries (use verbose=True to list)'
                         % (status, len(group)))
            continue
        if status == PROVENANCE:
            lines.append('')
            lines.append('PROVENANCE -- the two runs were configured differently:')
        for d in group:
            head = '  [%-10s] %-8s %s' % (d.status, d.kind, d.path)
            if d.key:
                head += ' :: ' + d.key
            if d.detail:
                head += ' -- ' + d.detail
            lines.append(head)

    counts = summarize(diffs)
    lines.append('')
    lines.append('  '.join('%s=%d' % (s, counts[s]) for s in STATUS_ORDER if counts[s]))
    lines.append(verdict(diffs))
    return '\n'.join(lines)


# --------------------------------------------------------------------------- #
# CLI / usage examples
# --------------------------------------------------------------------------- #

_EXAMPLES = """
Examples
--------
  # 1. The intended workflow: snapshot a product, rebuild it from another commit,
  #    then ask whether anything really moved.
  #      cp -r __product/_a_Grafi/Tyrrhenian_nu04_inv012_T06 /tmp/base_tyrr
  #      git checkout <other-commit> && python _a_Grafi/MAIN_Grafi.py --job Tyrrhenian
  python Utilita/compare_products.py \\
      __product/_a_Grafi/Tyrrhenian_nu04_inv012_T06 /tmp/base_tyrr

  # 2. Sanity check -- a directory against itself must be all IDENTICAL, exit 0.
  python Utilita/compare_products.py \\
      __product/_a_Grafi/Tyrrhenian_nu04_inv012_T06 \\
      __product/_a_Grafi/Tyrrhenian_nu04_inv012_T06

  # 3. Negative control -- two genuinely different graphs must come back STRUCTURAL.
  python Utilita/compare_products.py \\
      __product/_a_Grafi/Tyrrhenian_nu04_inv012_T06 \\
      __product/_a_Grafi/Aegean_nu05_inv015_T06

  # 4. Routing output, where a tie-break flip hides: the node_ID sequence is checked
  #    before any tolerance is applied.
  python Utilita/compare_products.py --verbose \\
      __product/_d_Tracce/wave_analytic_nu05_inv060_T00/cycloid /tmp/base_cycloid

  # 5. Loosen the round-off floor when comparing across compilers/BLAS versions.
  python Utilita/compare_products.py --noise-rtol 1e-10 dir1 dir2

As a library
------------
  from Utilita.compare_products import compare_products, is_same, format_report
  diffs = compare_products(product_dir1, product_dir2)
  print(format_report(diffs))
  assert is_same(diffs)
"""


def main(argv=None):
    """CLI entry point. Exits non-zero when the products are not the same, so this is
    usable as a gate in a development script."""
    from Utilita.console_logger import block_print, myprint, eprint, myWprint

    parser = argparse.ArgumentParser(
        prog='compare_products',
        description='Compare two VISIR-2 __product/ directories and tell '
                    'floating-point round-off apart from a real change.',
        epilog=_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('product_dir1', nargs='?', help='first product directory')
    parser.add_argument('product_dir2', nargs='?', help='second product directory')
    parser.add_argument('--stage', default=None,
                        choices=sorted(STAGE_FUNCTIONS), help='force the pipeline stage')
    parser.add_argument('--rtol', type=float, default=DEFAULT_RTOL,
                        help='relative tolerance above which a delta is DIFFERENT '
                             '(default %(default)s)')
    parser.add_argument('--atol', type=float, default=DEFAULT_ATOL,
                        help='floor on the relative-delta denominator (default %(default)s)')
    parser.add_argument('--noise-rtol', type=float, default=DEFAULT_NOISE_RTOL,
                        dest='noise_rtol',
                        help='relative tolerance below which a delta is round-off '
                             '(default %(default)s)')
    parser.add_argument('--top', type=int, default=DEFAULT_TOP,
                        help='worst offenders to show per array (default %(default)s)')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='list the IDENTICAL and SKIPPED entries too')
    ns = parser.parse_args(argv)

    if not ns.product_dir1 or not ns.product_dir2:
        parser.print_help()
        return 0

    tol = make_tol(ns.rtol, ns.atol, ns.noise_rtol, ns.top)
    stage = ns.stage or detect_stage(ns.product_dir1) or detect_stage(ns.product_dir2)
    block_print('comparing VISIR-2 products')
    myprint('stage : %s' % (stage or 'not recognised (generic tree compare)'))
    myprint('dir 1 : %s' % ns.product_dir1)
    myprint('dir 2 : %s' % ns.product_dir2)

    diffs = compare_products(ns.product_dir1, ns.product_dir2, stage=stage, tol=tol)
    print(format_report(diffs, verbose=ns.verbose))

    if any(d.status == PROVENANCE for d in diffs):
        myWprint('the copied namelists differ: check the PROVENANCE section before '
                 'reading anything into the numbers')
    if is_same(diffs):
        myprint('products are the same to within floating-point round-off')
        return 0
    eprint('products differ: see the report above')
    return 1


if __name__ == '__main__':
    sys.exit(main())
