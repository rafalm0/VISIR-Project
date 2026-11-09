"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Tests for `Utilita/product_log.py` -- the closing rows of every pipeline run.

The feature these back: every `MAIN_*.py` opened with `Starting <Module> job:
<job>...` and closed on whatever its last stage happened to print, so nothing
said the run was over and nothing said where the products went. The closing
rows say both -- and, because every MAIN swallows its own failures and returns
normally either way, they say NO PRODUCTS WRITTEN rather than naming a folder
when the stage wrote nothing.

`fresh_output_files` moved here from `test_validazioni_jobs.py`, which now
imports it back. That file's cases only run under `-m integration` (~20 min),
so the rule needs unit cover in its own right.
"""

import os
import time

import pytest

from Utilita.product_log import (
    BOOKKEEPING_PREFIXES,
    fresh_output_files,
    get_job,
    get_product_dirs,
    has_fresh_output,
    job_epilogue,
    log_job_done,
    log_job_start,
    record_product_dir,
    reset_job_log,
)


@pytest.fixture(autouse=True)
def _isolate_job_log():
    reset_job_log()
    yield
    reset_job_log()


def _product_dir(tmp_path, name='out.npz', content=b'x'):
    """A recorded product folder holding one fresh, non-empty output file."""
    folder = tmp_path / '__product' / '_d_Tracce' / 'Tyrrhenian_nu04_inv012_T06'
    folder.mkdir(parents=True)
    (folder / name).write_bytes(content)
    record_product_dir(str(folder))
    return folder


# --------------------------------------------------------------------------- #
# log_job_start / log_job_done
# --------------------------------------------------------------------------- #

def test_the_start_line_is_unchanged_from_the_myprint_it_replaced(capsys):
    """Six MAINs printed this line by hand; the helper only adds the registry
    entry, so the console text must not have moved a byte."""
    log_job_start('Tracce', 'tyrr_cuwa')
    out = capsys.readouterr().out
    assert out.endswith('[INFO]\tStarting Tracce job: tyrr_cuwa...\n')
    assert get_job() == {'module': 'Tracce', 'jobName': 'tyrr_cuwa'}


def test_a_run_that_produced_something_names_the_folder(tmp_path, capsys):
    """A rule closing the run, the sentence, then the folder on its own row."""
    folder = _product_dir(tmp_path)
    log_job_start('Tracce', 'tyrr_cuwa')
    capsys.readouterr()

    assert log_job_done() is True
    rows = capsys.readouterr().out.strip().splitlines()
    assert len(rows) == 3
    assert rows[0].endswith('[INFO]\t' + '-' * 60)
    assert rows[1].endswith('[INFO]\tGenerated products can be found in:')
    assert rows[2].endswith(f'[INFO]\t\t{os.path.abspath(folder)}')


def test_the_path_is_absolute_and_on_its_own_indented_row(tmp_path, capsys):
    """The requested shape: the path is a newline of its own, one level deeper
    than the sentence introducing it (`subblock_print`'s extra tab)."""
    folder = _product_dir(tmp_path)
    log_job_start('Tracce', 'tyrr_cuwa')
    capsys.readouterr()

    log_job_done()
    path_row = capsys.readouterr().out.strip().splitlines()[2]
    assert path_row.endswith(f'[INFO]\t\t{os.path.abspath(folder)}')
    assert os.path.isabs(path_row.split('\t')[-1])


def test_several_recorded_folders_collapse_to_their_common_ancestor(tmp_path, capsys):
    """Tracce records one folder, but a MAIN that recorded several must report
    the folder containing them all, not the last one it happened to write."""
    root = tmp_path / '__product' / '_d_Tracce' / 'Tyrrhenian'
    for leaf in ('20220109_0300', '20220109_0600'):
        (root / leaf).mkdir(parents=True)
        (root / leaf / 'out.npz').write_bytes(b'x')
        record_product_dir(str(root / leaf))
    log_job_start('Tracce', 'tyrr_cuwa')
    capsys.readouterr()

    log_job_done()
    assert os.path.abspath(root) in capsys.readouterr().out


# --- "Done" is not asserted on trust --------------------------------------- #

def test_a_folder_with_no_fresh_output_says_so_at_warning(tmp_path, capsys):
    folder = tmp_path / 'empty'
    folder.mkdir()
    record_product_dir(str(folder))
    log_job_start('Campi', 'tyrr_cuwa')
    capsys.readouterr()

    assert log_job_done() is False
    out = capsys.readouterr().out
    assert '[WARNING]' in out
    assert 'Campi job: tyrr_cuwa -- NO PRODUCTS WRITTEN' in out
    assert 'products can be found' not in out


def test_bookkeeping_files_alone_do_not_count_as_products(tmp_path, capsys):
    """A console log and a copied namelist are rewritten even when the stage
    produced nothing -- which is exactly how a silently-empty Campi run used to
    look successful."""
    folder = tmp_path / 'out'
    folder.mkdir()
    (folder / '_console_log_tyrr.txt').write_text('x')
    (folder / '_namelist_Campi_tyrr.yaml').write_text('x')
    record_product_dir(str(folder))
    log_job_start('Campi', 'tyrr_cuwa')
    capsys.readouterr()

    assert log_job_done() is False
    assert 'NO PRODUCTS WRITTEN' in capsys.readouterr().out


def test_an_output_file_left_by_an_earlier_run_does_not_count(tmp_path, capsys):
    """Freshness, not existence: a stale product is precisely the failure mode
    the benchmark investigation was about."""
    folder = tmp_path / 'out'
    folder.mkdir()
    stale = folder / 'out.npz'
    stale.write_bytes(b'x')
    os.utime(stale, (time.time() - 3600, time.time() - 3600))
    record_product_dir(str(folder))
    log_job_start('Pesi', 'tyrr_cuwa')
    capsys.readouterr()

    assert log_job_done() is False
    assert 'NO PRODUCTS WRITTEN' in capsys.readouterr().out


def test_a_job_that_recorded_no_folder_at_all_says_nothing_was_written(tmp_path, capsys):
    """The namelist failed to load: the banner printed, no folder was ever
    computed. That is a failed run, not a silent one."""
    log_job_start('Tracce', 'no_such_job')
    capsys.readouterr()

    assert log_job_done() is False
    assert 'Tracce job: no_such_job -- NO PRODUCTS WRITTEN' in capsys.readouterr().out


# --- silence --------------------------------------------------------------- #

def test_a_cancelled_picker_closes_nothing(capsys):
    """`user_choice == -1` returns before the banner, so no job was ever
    started and there is nothing to close."""
    assert log_job_done() is False
    assert capsys.readouterr().out == ''


def test_disable_prints_suppresses_every_closing_row(tmp_path, capsys):
    """Validazioni drives the MAINs with disable_prints=True; a benchmark run
    must stay as quiet as it was before."""
    _product_dir(tmp_path)
    log_job_start('Tracce', 'tyrr_cuwa', disable_prints=True)
    log_job_done(disable_prints=True)
    assert capsys.readouterr().out == ''


def test_the_closing_rows_stay_ascii(tmp_path):
    """Same guard as the time-budget rows: they are echoed into the tmp console
    log, which on Windows opens in the ANSI code page -- and an absolute path
    is the most likely place for a stray character to enter."""
    import contextlib
    import io as _io

    _product_dir(tmp_path)
    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        log_job_start('Tracce', 'tyrr_cuwa')
        log_job_done()
    buf.getvalue().encode('ascii')          # raises if it regresses


# --------------------------------------------------------------------------- #
# job_epilogue -- the reason this is a decorator and not a line at the end
# --------------------------------------------------------------------------- #

def test_the_epilogue_fires_on_an_early_return(tmp_path, capsys):
    """Every entry function has four or more early returns after the banner; a
    line before the LAST one would be skipped on exactly the failing runs."""
    @job_epilogue
    def Main(jobName='', disable_prints=False):
        log_job_start('Grafi', jobName, disable_prints=disable_prints)
        return 3                                     # report_namelist_error()

    assert Main(jobName='bad') == 3
    assert 'Grafi job: bad -- NO PRODUCTS WRITTEN' in capsys.readouterr().out


def test_the_epilogue_fires_on_an_exception_and_reraises_it(capsys):
    """`MAIN_Pesi.Main` can die on an UnboundLocalError before any return; the
    run still deserves its closing row, and the traceback must survive."""
    @job_epilogue
    def Main(jobName='', disable_prints=False):
        log_job_start('Pesi', jobName, disable_prints=disable_prints)
        raise UnboundLocalError('nave')

    with pytest.raises(UnboundLocalError):
        Main(jobName='tyrr_cuwa')
    assert 'Pesi job: tyrr_cuwa -- NO PRODUCTS WRITTEN' in capsys.readouterr().out


def test_the_epilogue_honours_disable_prints_from_the_call(tmp_path, capsys):
    @job_epilogue
    def Main(jobName='', disable_prints=False):
        log_job_start('Tracce', jobName, disable_prints=disable_prints)
        _product_dir(tmp_path)

    Main(jobName='tyrr_cuwa', disable_prints=True)
    assert capsys.readouterr().out == ''


def test_a_function_without_disable_prints_still_gets_its_rows(tmp_path, capsys):
    """`MAIN_Visualizzazioni.MAIN(jobName='', inDir=None)` has no such
    parameter, and must not be silenced by that."""
    folders = []

    @job_epilogue
    def MAIN(jobName='', inDir=None):
        log_job_start('Visualizzazioni', jobName)
        folders.append(_product_dir(tmp_path))

    MAIN(jobName='vis_tyrr')
    out = capsys.readouterr().out
    assert 'Generated products can be found in:' in out
    assert os.path.abspath(folders[0]) in out


def test_the_decorator_keeps_the_wrapped_signature(tmp_path):
    """`_wants_silence` binds the call against the signature, and Validazioni
    introspects the MAINs -- `functools.wraps` alone would not keep it."""
    import inspect

    @job_epilogue
    def Main(jobName='', disable_prints=False, is_benchmark=False):
        return None

    assert Main.__name__ == 'Main'
    assert list(inspect.signature(Main).parameters) == [
        'jobName', 'disable_prints', 'is_benchmark']


# --------------------------------------------------------------------------- #
# the freshness rule itself -- shared with Validazioni/test_validazioni_jobs.py
# --------------------------------------------------------------------------- #

def test_fresh_output_files_finds_a_new_non_empty_file(tmp_path):
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'out.npz').write_bytes(b'x')
    found = fresh_output_files(str(tmp_path), time.time() - 5)
    assert [os.path.basename(p) for p in found] == ['out.npz']


def test_an_empty_file_is_not_output(tmp_path):
    (tmp_path / 'out.npz').write_bytes(b'')
    assert fresh_output_files(str(tmp_path), time.time() - 5) == []


@pytest.mark.parametrize('name', ['_console_log_x.txt', '_namelist_Campi.yaml',
                                  '_metadata.json', '.hidden'])
def test_bookkeeping_names_are_skipped(tmp_path, name):
    (tmp_path / name).write_text('x')
    assert fresh_output_files(str(tmp_path), time.time() - 5) == []
    assert name.startswith(BOOKKEEPING_PREFIXES)


def test_the_scan_allows_one_second_of_mtime_slack(tmp_path):
    """Some filesystems store mtime at second granularity, so a file written
    microseconds into the run can stamp just before it started."""
    out = tmp_path / 'out.npz'
    out.write_bytes(b'x')
    started = os.stat(out).st_mtime + 0.9
    assert has_fresh_output(str(tmp_path), started) is True


def test_has_fresh_output_is_false_for_a_missing_directory(tmp_path):
    """It runs from a `finally`; a folder the stage never created must give a
    verdict, not an exception."""
    assert has_fresh_output(str(tmp_path / 'never_created'), time.time()) is False


def test_recording_nothing_records_nothing():
    record_product_dir('')
    record_product_dir(None)
    assert get_product_dirs() == []
