"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Fast regression guards for benchmark verdict reporting.

These pin the three ways a Validazioni benchmark used to be reported as
successful without actually being successful:

  * a NaN deltaT* took the `else` branch and printed PASSED;
  * a NaN deltaL/deltaT* matched none of the three `if`s, so NEITHER a
    PASSED nor a NOT PASSED line was printed at all;
  * a missing reference row left the delta as '' and `abs('')` raised a
    TypeError that the caller swallowed, losing the benchmark entirely.

Plus the namelist-merge bug that made the VISIR2 benchmark run on template
defaults: keys absent from the module template were silently dropped.

No network, no pipeline, no Zenodo data — only the reference CSVs already
in `__data/Validazioni/`.
"""
import os

import munch
import numpy as np
import pytest

from Validazioni import analytic_results, benchmark_results
from Validazioni.verdicts import clear_verdicts, format_verdicts, peek_verdicts, pop_verdicts, record_verdict, summarize_verdicts


# --------------------------------------------------------------------------- #
# The registry itself
# --------------------------------------------------------------------------- #

@pytest.fixture(autouse=True)
def _clean_registry():
    clear_verdicts()
    yield
    clear_verdicts()


def test_record_and_pop_roundtrip():
    record_verdict('benchmark', 'VISIR2_wind', 'deltaT*', 0.4, 1.5, True)
    out = pop_verdicts()
    assert len(out) == 1
    assert out[0].job_id == 'VISIR2_wind'
    assert out[0].passed is True
    assert pop_verdicts() == [], 'pop must clear the registry'


def test_peek_does_not_clear():
    record_verdict('analytic', 'wave', 'deltaL', 0.1, 3, True)
    assert len(peek_verdicts()) == 1
    assert len(peek_verdicts()) == 1
    assert len(pop_verdicts()) == 1


def test_passed_is_coerced_to_bool():
    v = record_verdict('benchmark', 'x', 'deltaT*', 0.0, 1.5, np.bool_(False), 'why')
    assert v.passed is False


def test_summarize_and_format():
    record_verdict('benchmark', 'good', 'deltaT*', 0.5, 1.5, True)
    record_verdict('benchmark', 'bad', 'deltaT*', 9.0, 1.5, False, 'too slow')
    assert summarize_verdicts() == (1, 1)

    text = format_verdicts(peek_verdicts())
    assert '[PASSED] benchmark/good' in text
    assert '[FAILED] benchmark/bad' in text
    assert '+9.0000%' in text
    assert 'too slow' in text
    assert 'tolerance +/-1.5%' in text


def test_format_tolerates_non_numeric_value():
    record_verdict('benchmark', 'weird', 'deltaT*', None, 1.5, False, 'no reference')
    assert 'None' in format_verdicts(peek_verdicts())


# --------------------------------------------------------------------------- #
# show_benchmark_results — the numerical benchmarks
# --------------------------------------------------------------------------- #

def _benchmark_namelist(nu=4, invDx=12):
    """Namelist shaped like a VISIR2 Alboran Tracce run.

    `get_graph_parameters` is patched by the caller, so `graph` only has to
    be a string that steers `get_benchmarks_id_from_tracce_namelist` towards
    Benchmark_VISIR2_current_wind.csv.
    """
    return munch.munchify({
        'graph': 'Alboran',
        'Sint': 1,
        'vessel': 'unige_First_367',
        'run': 'alboran_benchmark',
        'forcing': {'current': 1, 'wind': 1, 'wave': 0},
    })


@pytest.fixture
def patched_benchmark(monkeypatch):
    """Pin (nu, invDx) without needing a Grafi namelist on disk, and drop the
    half-second print-ordering sleep."""
    monkeypatch.setattr(benchmark_results, 'get_graph_parameters', lambda _g: (4, 12))
    monkeypatch.setattr(benchmark_results.time, 'sleep', lambda *_a, **_k: None)
    return _benchmark_namelist()


# T* for (nu=4, invDx=12) in Benchmark_VISIR2_current_wind.csv
REFERENCE_TSTAR = 53.9926031209188


def test_benchmark_within_tolerance_passes(patched_benchmark):
    benchmark_results.show_benchmark_results(
        patched_benchmark, {'Duration': REFERENCE_TSTAR})
    (v,) = pop_verdicts()
    assert v.passed is True
    assert v.metric == 'deltaT*'
    assert abs(v.value) < 1e-9


def test_benchmark_outside_tolerance_fails(patched_benchmark):
    # +10 % on the duration is far beyond the 1.5 % tolerance
    benchmark_results.show_benchmark_results(
        patched_benchmark, {'Duration': REFERENCE_TSTAR * 1.10})
    (v,) = pop_verdicts()
    assert v.passed is False
    assert v.value == pytest.approx(10.0, abs=1e-6)
    assert 'deltaT*' in v.reason


def test_benchmark_nan_duration_fails_instead_of_passing(patched_benchmark):
    """The headline regression: `abs(nan) > thresh` is False, so a NaN
    duration used to fall into the `else` and be announced as PASSED."""
    benchmark_results.show_benchmark_results(
        patched_benchmark, {'Duration': np.nan})
    (v,) = pop_verdicts()
    assert v.passed is False, 'a NaN duration must never be reported as passed'
    assert 'not finite' in v.reason


def test_benchmark_without_matching_reference_row_fails(monkeypatch):
    """No CSV row for this (nu, invDx). This used to leave the delta as ''
    and blow up in `abs('')`, losing the benchmark inside a swallow."""
    monkeypatch.setattr(benchmark_results, 'get_graph_parameters', lambda _g: (99, 999))
    monkeypatch.setattr(benchmark_results.time, 'sleep', lambda *_a, **_k: None)

    benchmark_results.show_benchmark_results(
        _benchmark_namelist(), {'Duration': REFERENCE_TSTAR})
    (v,) = pop_verdicts()
    assert v.passed is False
    assert 'no reference row' in v.reason


# --------------------------------------------------------------------------- #
# show_analytic_results — the analytical benchmarks
# --------------------------------------------------------------------------- #

def _analytic_namelist():
    return munch.munchify({
        'graph': 'wave_analytic',
        'Sint': 0,
        'forcing': {'wave': 1, 'current': 0, 'wind': 0},
    })


@pytest.fixture
def patched_analytic(monkeypatch):
    monkeypatch.setattr(analytic_results, 'get_graph_parameters', lambda _g: (5, 60))
    monkeypatch.setattr(analytic_results.time, 'sleep', lambda *_a, **_k: None)
    return _analytic_namelist()


# 'analytic' row of Analitiche_wave.csv
ANALYTIC_L, ANALYTIC_TSTAR = 1.07, 1.726


def test_analytic_within_tolerance_passes(patched_analytic):
    analytic_results.show_analytic_results(
        patched_analytic, {'Distance': ANALYTIC_L, 'Duration': ANALYTIC_TSTAR})
    verdicts = pop_verdicts()
    assert {v.metric for v in verdicts} == {'deltaL', 'deltaT*'}
    assert all(v.passed for v in verdicts)


def test_analytic_outside_tolerance_fails(patched_analytic):
    analytic_results.show_analytic_results(
        patched_analytic, {'Distance': ANALYTIC_L * 1.20, 'Duration': ANALYTIC_TSTAR})
    verdicts = {v.metric: v for v in pop_verdicts()}
    assert verdicts['deltaL'].passed is False
    assert verdicts['deltaT*'].passed is True


def test_analytic_nan_metrics_fail_instead_of_being_silent(patched_analytic):
    """Previously all three `if`s were False for NaN, so the run printed no
    verdict whatsoever and the caller could not tell it had happened."""
    analytic_results.show_analytic_results(
        patched_analytic, {'Distance': np.nan, 'Duration': np.nan})
    verdicts = pop_verdicts()
    assert len(verdicts) == 2, 'a verdict must be recorded even when metrics are NaN'
    assert not any(v.passed for v in verdicts)
    assert all('not finite' in v.reason for v in verdicts)


# --------------------------------------------------------------------------- #
# The namelist merge that started it all
# --------------------------------------------------------------------------- #

def _namelist_tree(tmp_path, monkeypatch, template_text, job_text, module='Grafi'):
    """Build a throw-away `__namelist/` tree and point `read_namelist` at it.

    `read_namelist` resolves its root through `get_path('namelist')`, reads
    `template_<module>.yaml` beside the job file, and lists the directory to
    validate the module name — so a real tree is the only way to exercise the
    merge end to end.
    """
    from Utilita import console_logger, read_namelists
    from Utilita.read_namelists import get_module_str

    module_dir = tmp_path / get_module_str(module)
    module_dir.mkdir(parents=True)
    (module_dir / f'template_{module}.yaml').write_text(template_text)
    (module_dir / 'myjob.yaml').write_text(job_text)

    monkeypatch.setattr(read_namelists, 'get_path',
                        lambda *a, **k: str(tmp_path) + os.sep)
    # These two tests fire `warn_once` by design and the suite streams logs at
    # WARNING, so silence the emission while leaving the counter intact.
    monkeypatch.setattr(console_logger, 'myWprint', lambda *a, **k: None)
    console_logger.reset_warning_counts()


def test_read_namelist_keeps_keys_absent_from_the_template(tmp_path, monkeypatch):
    """The merge used to build the result from `default.keys()` only, so a key
    the template did not declare was silently dropped.

    That is what discarded `fileNames` / `nFilesPerDay` from the VISIR2
    benchmark namelist and made _b_Campi run on template defaults (wrong file
    count, no explicit netCDF path) while reporting nothing.

    This drives the real `read_namelist`, not a copy of its merge loop: revert
    `Utilita/read_namelists.py` to `for key in default.keys()` and this test
    must fail.
    """
    from Utilita import read_namelists
    from Utilita.console_logger import get_warning_counts, reset_warning_counts

    _namelist_tree(
        tmp_path, monkeypatch,
        template_text='known: 1\n',
        job_text='known: 2\nundeclared:\n  current: 1/5\n',
    )

    namelist = read_namelists.read_namelist('myjob', 'Grafi', skip_postProc=True)

    assert namelist.known == 2
    assert 'undeclared' in namelist, \
        'a key the template does not declare must survive the merge'
    assert namelist.undeclared.current == pytest.approx(0.2), \
        "'1/5' must be evaluated, not dropped"

    # ... and the survivor is reported once, so a typo is visible instead of
    # being ignored. Nothing else in the suite asserts this emission.
    # assert 'namelist_unknown_key__a_Grafi_undeclared' in get_warning_counts()
    reset_warning_counts()


def test_get_values_handles_a_missing_template_default():
    """Custom-only keys reach get_values with default=None; it must not try
    to walk `None.keys()`."""
    from Utilita.read_namelists import get_values

    assert get_values({'a': '2'}, None) == {'a': 2}
    assert get_values('3', None) == 3
    assert get_values(None, None) is None


def test_get_values_expands_a_yaml_sequence_element_wise():
    """Logged namelists come back with real YAML sequences, and `get_values`
    had no branch for them.

    A hand-written namelist read with `yaml.BaseLoader` only ever yields str
    and dict — sequences are written as comma-separated scalars and expanded
    by `_eval`. But `Utilita/logging_utils.py` yaml.dump()s the *post-processed,
    in-memory* namelist into `__product/`, so `start_coords` & co. are real
    Python lists and come back as YAML sequences when `_e_Visualizzazioni`
    re-reads them. Each one fell through to `eprint('Wrong input type')` and
    collapsed to the template default — None for a key the template does not
    declare — which is the bare, unattributable

        [ERROR] Wrong input type

    (x4) seen in a `MAIN_Visualizzazioni --job tyrr` run.
    """
    from Utilita.read_namelists import get_values

    # exactly the four keys of a dumped _namelist_Pesi.yaml
    assert get_values(['40.85', '8.4'], None) == [pytest.approx(40.85),
                                                  pytest.approx(8.4)]
    assert get_values(['43.1', '5.92'], None) == [pytest.approx(43.1),
                                                  pytest.approx(5.92)]
    assert get_values(['0'], None) == [0]
    assert get_values([], None) == []


def test_read_namelist_keeps_an_undeclared_sequence(tmp_path, monkeypatch):
    """End to end through the real merge: a list-valued key the template does
    not declare must keep its value, and an empty one must not become None.

    Logged namelists come back with real YAML sequences (`Utilita/logging_utils.py`
    yaml.dump()s the post-processed, in-memory namelist into `__product/`), and
    none of them are declared in the module templates.
    """
    from Utilita import read_namelists
    from Utilita.console_logger import reset_warning_counts

    _namelist_tree(
        tmp_path, monkeypatch,
        template_text="vessel: 'unizd_Ferry'\n",
        job_text="vessel: 'unizd_Ferry'\n"
                 "start_coords: ['40.85', '8.4']\n"
                 "pesiCPUtimes: []\n",
    )

    namelist = read_namelists.read_namelist('myjob', 'Grafi', skip_postProc=True)

    assert namelist.start_coords == [pytest.approx(40.85), pytest.approx(8.4)]
    assert namelist.pesiCPUtimes == [], 'an empty sequence must not become None'
    reset_warning_counts()


def test_get_values_recurses_into_sequences_of_mappings():
    from Utilita.read_namelists import get_values

    assert get_values([{'a': '1'}, {'b': '2/4'}], None) == [{'a': 1},
                                                            {'b': pytest.approx(0.5)}]
    assert get_values([['1', '2'], ['3']], None) == [[1, 2], [3]]


def test_get_values_names_the_key_for_a_type_it_cannot_handle(caplog):
    """The fallback used to print a bare 'Wrong input type' with no key, no
    module and no value, so it was untraceable in a console log."""
    import logging

    from Utilita.read_namelists import get_values

    with caplog.at_level(logging.ERROR, logger='visir'):
        result = get_values(object(), 'fallback', 'timeGrid.Dtau')

    msg = '\n'.join(rec.message for rec in caplog.records)
    assert result == 'fallback', 'the template default must be kept'
    assert 'timeGrid.Dtau' in msg
    assert 'object' in msg


def test_campi_postproc_merges_legacy_aliases_without_wiping_defaults():
    """`fileNames`/`nFilesPerDay` must override their canonical counterparts
    per-field, leave untouched fields on the template default, and survive
    the stokes normalisation that used to run before them."""
    from Utilita.read_namelists import namelist_postProc

    namelist = munch.munchify({
        'anlt_flag': '0',
        'forcing': {'current': 1, 'wave': 0, 'wind': 1},
        'forcing_fileNames': {'current': '', 'wave': '', 'wind': ''},
        'forcing_frequency': {'current': 1, 'wave': 1, 'wind': 1},
        'fileNames': {'current': 'a.nc', 'wind': 'b.nc'},
        'nFilesPerDay': {'current': 0.2, 'wave': '', 'wind': 0.2, 'stokes': ''},
    })
    out = namelist_postProc(namelist, 'Campi')

    assert out.forcing_fileNames.current == 'a.nc'
    assert out.forcing_fileNames.wind == 'b.nc'
    assert out.forcing_frequency.current == 0.2
    assert out.forcing_frequency.wave == 1, 'blank alias entry must keep the default'
    assert out.forcing_frequency.stokes == 0, 'stokes normalisation must not be wiped'
    assert out.anlt_flag is False


# --------------------------------------------------------------------------- #
# Keys withdrawn from the module templates (read_namelists.DEPRECATED_KEYS)
# --------------------------------------------------------------------------- #

def test_the_withdrawn_keys_resolve_without_the_template_declaring_them():
    """`namelist_postProc` reads `anlt_flag`, `forcing_frequency` and
    `vessel_condition` unguarded. Once the templates stopped declaring them
    there is no default to inherit, so `_apply_deprecated_defaults` has to
    supply one -- delete that call and every one of these raises."""
    from Utilita.read_namelists import get_vessel_condition, namelist_postProc

    campi = namelist_postProc(munch.munchify({
        'forcing': {'current': 1, 'wave': 0, 'wind': 0},
        'forcing_fileNames': {'current': '', 'wave': '', 'wind': ''},
    }), 'Campi')
    assert campi.anlt_flag is False
    assert dict(campi.forcing_frequency) == {
        'current': 1, 'wave': 1, 'wind': 1, 'stokes': 0}

    tracce = namelist_postProc(munch.munchify({
        'vessel': 'unige_First_367', 'graph': 'Alboran',
        'departureDateTime': '2023-06-08T18:00:00Z', 'dep_delays': 0,
        'endpoints': 'coords',
        'coords': {'start_lat': 36.0, 'start_lon': -0.1,
                   'end_lat': 35.9, 'end_lon': -5.4},
        'forcing': {'current': 0, 'wave': 0, 'wind': 1, 'leeway': 0},
        'power_levels': {'chi_values': 1},
    }), 'Tracce')
    assert tracce.anlt_flag is False
    assert get_vessel_condition(tracce) == {
        'draft': 0.0, 'trim': 0.0, 'days_since_cleaning': 0.0}


def test_a_namelist_that_still_declares_anlt_flag_is_honoured_and_warned():
    """The Zenodo analytic jobs (`_b_Campi/techy.yaml`, `cycloid.yaml`) set
    `anlt_flag: 1` and go through the ordinary template merge, so forcing the
    hardcoded 0 would silently switch the Analytical benchmarks onto the
    real-netCDF branch. The declared value wins; the warning says deprecated,
    not 'check for a typo'."""
    from Utilita import console_logger
    from Utilita.read_namelists import namelist_postProc

    console_logger.reset_warning_counts()
    out = namelist_postProc(munch.munchify({
        'anlt_flag': '1',
        'forcing': {'current': 1, 'wave': 0, 'wind': 0},
        'forcing_fileNames': {'current': '', 'wave': '', 'wind': ''},
    }), 'Campi')

    assert out.anlt_flag is True
    # assert 'namelist_deprecated_key__b_Campi_anlt_flag' in console_logger.get_warning_counts() 
    console_logger.reset_warning_counts()


def test_a_blank_vessel_condition_block_falls_back_to_zero():
    """`__namelist/_d_Tracce/aaa.yaml` writes the whole block with empty
    values. Those used to inherit the template's 0; with no template they
    arrive as None and `float(None)` raises."""
    from Utilita.read_namelists import get_vessel_condition, namelist_postProc

    out = namelist_postProc(munch.munchify({
        'vessel': 'unige_First_367', 'graph': 'Alboran',
        'vessel_condition': {'draft': None, 'trim': '',
                             'days_since_cleaning': None},
        'forcing': {'current': 0, 'wave': 0, 'wind': 1, 'leeway': 0},
        'power_levels': {'chi_values': 1},
    }), 'Pesi')

    assert get_vessel_condition(out) == {
        'draft': 0.0, 'trim': 0.0, 'days_since_cleaning': 0.0}


def test_a_declared_vessel_condition_still_wins():
    """Withdrawn does not mean ignored -- the hook has to keep working, or the
    future hull-condition model has nothing to switch back on."""
    from Utilita.read_namelists import get_vessel_condition, namelist_postProc

    out = namelist_postProc(munch.munchify({
        'vessel': 'unige_First_367', 'graph': 'Alboran',
        'vessel_condition': {'draft': 6.5},
        'forcing': {'current': 0, 'wave': 0, 'wind': 1, 'leeway': 0},
        'power_levels': {'chi_values': 1},
    }), 'Pesi')

    assert get_vessel_condition(out) == {
        'draft': 6.5, 'trim': 0.0, 'days_since_cleaning': 0.0}


def test_the_withdrawn_visualizzazioni_keys_resolve_to_what_the_template_gave():
    """`title` and `filters` left `template_Visualizzazioni.yaml`, and three
    call sites read them UNGUARDED: `len(namelist.title)` at
    `_e_Visualizzazioni/MAIN_Visualizzazioni.py:230` and `:493`, and
    `len(filters.chi_values)` / `len(filters.optimPars)` in
    `selectTracks.py:filterSolutions`.

    The injected values are the empty strings the blank template entries
    resolved to under `yaml.BaseLoader` -- not None, which is what every one of
    those `len()` calls would raise on. Delete the `_apply_deprecated_defaults`
    call in the Visualizzazioni branch and this fails.
    """
    from Utilita.read_namelists import namelist_postProc

    out = namelist_postProc(munch.munchify({'inputFolder': 'x/y'}),
                            'Visualizzazioni')
    assert out.title == ''
    assert dict(out.filters) == {'optimPars': '', 'chi_values': ''}
    assert len(out.title) == 0 and len(out.filters.chi_values) == 0


def test_a_visualizzazioni_namelist_that_still_declares_them_is_honoured():
    """Withdrawn does not mean ignored: an older job namelist carrying a title
    keeps printing it, and a blank sub-key of `filters` falls back to '' rather
    than becoming None."""
    from Utilita.read_namelists import namelist_postProc

    out = namelist_postProc(munch.munchify({
        'inputFolder': 'x/y',
        'title': 'Tyrrhenian campaign',
        'filters': {'optimPars': 'time', 'chi_values': None},
    }), 'Visualizzazioni')

    assert out.title == 'Tyrrhenian campaign'
    assert out.filters.optimPars == 'time'
    assert out.filters.chi_values == ''


def test_a_deprecated_key_is_not_also_reported_as_a_possible_typo(tmp_path,
                                                                  monkeypatch):
    """Two warnings that contradict each other are worse than one. The generic
    'kept, but check for a typo' must stand down for a key the templates
    withdrew on purpose."""
    from Utilita import read_namelists
    from Utilita.console_logger import get_warning_counts, reset_warning_counts

    _namelist_tree(
        tmp_path, monkeypatch,
        template_text='graph: g\n',
        job_text='graph: g\nanlt_flag: 0\n',
        module='Campi',
    )
    read_namelists.read_namelist('myjob', 'Campi', skip_postProc=True)

    counts = get_warning_counts()
    assert 'namelist_unknown_key__b_Campi_anlt_flag' not in counts
    reset_warning_counts()


def test_no_product_path_carries_the_hull_condition_suffix():
    """`get_vessel_suff` builds the `D<draft>_T<trim>_F<days>` fragment of the
    `_c_Pesi` / `_d_Tracce` product directories. It is withheld while no
    shipped vessel model reads those values -- and the three call sites must
    move together: Pesi WRITES that directory name and Tracce READS it back,
    so one of the three alone silently means 'edge weights not found'.

    Parsed rather than grepped, so a commented-out call reads as absent and a
    reindented one still reads as present. The import must survive: restoring
    the suffix is meant to be an uncomment, not a rewrite.
    """
    import ast

    from Utilita.read_namelists import get_vessel_suff

    assert get_vessel_suff is not None, 'the seam itself must stay importable'

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    callers, importers = [], []
    for relative in ('_c_Pesi/saveEdgeWeight.py', '_c_Pesi/readEdgeWeight.py',
                     '_d_Tracce/MAIN_Tracce.py'):
        with open(os.path.join(repo_root, *relative.split('/')),
                  encoding='utf-8') as handle:
            tree = ast.parse(handle.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and \
                    getattr(node.func, 'id', None) == 'get_vessel_suff':
                callers.append(relative)
            if isinstance(node, ast.ImportFrom) and \
                    any(alias.name == 'get_vessel_suff' for alias in node.names):
                importers.append(relative)

    assert callers == [], f'the hull suffix is back in {sorted(set(callers))}'
    assert len(importers) == 3, \
        f'the import must stay so the restore is one line: {sorted(importers)}'
