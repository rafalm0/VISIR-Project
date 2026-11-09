"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Unit tests for the warn_once / flush_warning_summary aggregator and the
stdlib-logging integration introduced for A.1 + A.4.
"""
import datetime
import logging

import numpy as np
import pytest

from Utilita import console_logger
from Utilita.console_logger import (
    eprint,
    flush_warning_summary,
    format_time_coverage,
    get_time_coverage,
    get_warning_counts,
    log_input_file,
    log_time_budget,
    myWprint,
    myprint,
    record_time_coverage,
    report_time_budget,
    reset_input_file_log,
    reset_time_coverage,
    reset_warning_counts,
    warn_once,
)


@pytest.fixture(autouse=True)
def _isolate_warning_counter():
    reset_warning_counts()
    yield
    reset_warning_counts()


def test_warn_once_emits_only_first_occurrence(capsys):
    warn_once('nan_edge', 'edge weight is NaN')
    warn_once('nan_edge', 'edge weight is NaN')
    warn_once('nan_edge', 'edge weight is NaN')
    captured = capsys.readouterr().out
    # The human-readable message must appear exactly once even though we
    # called the function three times. The counter records all three.
    assert captured.count('edge weight is NaN') == 1
    assert get_warning_counts() == {'nan_edge': 3}


def test_warn_once_groups_by_key(capsys):
    warn_once('persistence_horizon', 'forcing horizon exceeded')
    warn_once('nan_edge', 'edge weight is NaN')
    warn_once('persistence_horizon', 'forcing horizon exceeded')
    out = capsys.readouterr().out
    assert out.count('forcing horizon exceeded') == 1
    assert out.count('edge weight is NaN') == 1
    assert get_warning_counts() == {'persistence_horizon': 2, 'nan_edge': 1}


def test_flush_warning_summary_prints_totals_and_clears(capsys):
    warn_once('key_a', 'first')
    warn_once('key_b', 'second')
    warn_once('key_a', 'first')
    capsys.readouterr()  # discard the first-occurrence emissions
    flush_warning_summary()
    out = capsys.readouterr().out
    assert 'Warning summary' in out
    assert 'key_a: 2 occurrences' in out
    assert 'key_b: 1 occurrences' in out
    # counter must be reset after flush
    assert get_warning_counts() == {}


def test_flush_warning_summary_noop_when_empty(capsys):
    flush_warning_summary()
    out = capsys.readouterr().out
    assert 'Warning summary' not in out


def test_caplog_captures_myprint_info(caplog):
    with caplog.at_level(logging.INFO, logger='visir'):
        myprint('hello caplog')
    assert any('hello caplog' in rec.message for rec in caplog.records)
    assert any(rec.levelno == logging.INFO for rec in caplog.records)


def test_caplog_captures_eprint_as_error(caplog):
    with caplog.at_level(logging.ERROR, logger='visir'):
        eprint('an error occurred')
    assert any('an error occurred' in rec.message for rec in caplog.records)
    assert any(rec.levelno == logging.ERROR for rec in caplog.records)


def test_caplog_captures_myWprint_as_warning(caplog):
    with caplog.at_level(logging.WARNING, logger='visir'):
        myWprint('this is a warning')
    assert any('this is a warning' in rec.message for rec in caplog.records)
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)




# --------------------------------------------------------------------------- #
# log_input_file / format_time_coverage
#
# The feature these back: a run used to name the STAGE but never the files it
# read, so consuming a stale artifact produced a log identical to a correct run.
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _isolate_input_file_log():
    reset_input_file_log()
    yield
    reset_input_file_log()


def test_coverage_from_datetime_objects():
    """The shape Utilita.netCDF_utils.get_netCDF_timestamps returns."""
    times = [datetime.datetime(2023, 6, 7, 0, 0), datetime.datetime(2023, 6, 9, 12, 0),
             datetime.datetime(2023, 6, 11, 0, 0)]
    assert format_time_coverage(times) == '2023-06-07 00:00 -> 2023-06-11 00:00, 3 steps'


def test_coverage_from_iso_strings():
    """The shape stored as the `times` key of every Campi and Pesi .npz."""
    times = np.array(['2023-06-07T00:00:00Z', '2023-06-11T06:00:00Z'])
    assert format_time_coverage(times) == '2023-06-07 00:00 -> 2023-06-11 06:00, 2 steps'


def test_coverage_from_datetime64():
    """numpy stringifies datetime64[ns] with nanoseconds, which fromisoformat
    rejects before 3.11 — the [:19] retry is what makes this pass."""
    times = np.array(['2023-06-07', '2023-06-11'], dtype='datetime64[ns]')
    assert format_time_coverage(times) == '2023-06-07 00:00 -> 2023-06-11 00:00, 2 steps'


def test_coverage_single_step_is_not_a_range():
    assert format_time_coverage(['2023-06-07T00:00:00Z']) == '2023-06-07 00:00, 1 step'


@pytest.mark.parametrize('times', [None, [], 3])
def test_coverage_is_empty_when_there_is_nothing_to_say(times):
    """Returns '' rather than raising, so the caller just omits the bracket."""
    assert format_time_coverage(times) == ''


def test_unparseable_timestamps_degrade_instead_of_raising(capsys):
    """A logging helper must never be able to break a run."""
    assert format_time_coverage(['junk', 'junkier']) == 'junk -> junkier, 2 steps'
    log_input_file('wave', '/data/20230607/f.nc', times=object())
    assert 'f.nc' in capsys.readouterr().out


def test_log_input_file_names_file_and_coverage(capsys):
    log_input_file('curr', '/x/__data/envFields/current/20230607/rfvl.nc',
                   ['2023-06-07T00:00:00Z', '2023-06-11T00:00:00Z'])
    out = capsys.readouterr().out
    # parent dir kept: the operational feed repeats filenames across day folders
    assert '20230607/rfvl.nc' in out
    assert '2023-06-07 00:00 -> 2023-06-11 00:00, 2 steps' in out
    assert '[INFO]' in out


def test_same_file_announced_once_but_a_different_one_still_prints(capsys):
    """Visualizzazioni reads each forcing twice per route folder (shell, then
    gif); the repeat carries no new information."""
    assert log_input_file('wave', '/d/20230607/a.nc') is True
    assert log_input_file('wave', '/d/20230607/a.nc') is False
    assert log_input_file('wave', '/d/20230608/b.nc') is True
    out = capsys.readouterr().out
    assert out.count('20230607/a.nc') == 1
    assert out.count('20230608/b.nc') == 1


def test_dedup_can_be_turned_off(capsys):
    log_input_file('wave', '/d/20230607/a.nc', dedup=False)
    log_input_file('wave', '/d/20230607/a.nc', dedup=False)
    assert capsys.readouterr().out.count('20230607/a.nc') == 2


def test_reset_input_file_log_allows_reannouncing(capsys):
    log_input_file('wave', '/d/20230607/a.nc')
    reset_input_file_log()
    assert log_input_file('wave', '/d/20230607/a.nc') is True


def test_disable_prints_suppresses_the_line(capsys):
    log_input_file('wave', '/d/20230607/a.nc', disable_prints=True)
    assert capsys.readouterr().out == ''


def test_note_is_appended(capsys):
    log_input_file('edge weights', '/d/vessel/w.npz', note='(reused from disk)')
    assert '(reused from disk)' in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# Encoding — the console log is UTF-8 on every platform
# --------------------------------------------------------------------------- #

def test_the_coverage_line_stays_ascii():
    """It used to carry U+2192, and the log it is written to is a text file.

    On Windows an undeclared text file is opened in the ANSI code page, which
    has no arrow, so every `_b_Campi` run that announced a forcing died with
    `UnicodeEncodeError`. The durable property is not the spelling of the
    separator but that the line survives a narrow codec, so assert that.
    """
    times = [datetime.datetime(2023, 6, 7), datetime.datetime(2023, 6, 11)]
    format_time_coverage(times).encode('ascii')          # raises if it regresses


def test_the_console_log_is_utf8_whatever_the_locale(tmp_path, monkeypatch):
    """A message outside the platform's ANSI code page must not stop a run.

    `append_console_outrow_to_log` opened the file with no `encoding=`, so on
    Windows it wrote cp1252 -- and `UnicodeEncodeError` is a `ValueError`,
    which slipped past the `except OSError` guard and propagated out of what
    is meant to be a best-effort log write. `Č`, `ı` and `Α` are all outside
    cp1252, and a repository path may legitimately contain any of them.
    """
    (tmp_path / '__data').mkdir()        # the marker `get_path` sniffs for
    monkeypatch.chdir(tmp_path)
    row = 'Read wave: Čedo/ı/Α/f.nc  [2023-06-07 00:00 -> 2023-06-11 00:00, 2 steps]'

    console_logger.append_console_outrow_to_log(row)

    log = tmp_path / console_logger.tmp_console_log_fname
    assert log.read_text(encoding='utf-8').splitlines()[-1] == row


# --------------------------------------------------------------------------- #
# log_time_budget / the coverage registry
#
# The feature these back: VISIR-2 narrows the time window in three places and
# used to say nothing. `_b_Campi`'s daily-feed branch never checked
# `startTime + n_days` against the netCDFs it opened, `_c_Pesi` clipped its
# tauGrid to the last available Campi stamp silently, and `_d_Tracce` reported
# the shortfall only after a route had already sailed past it -- so a run that
# delivered half the forcing asked for logged exactly like a complete one.
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _isolate_time_coverage():
    reset_time_coverage()
    yield
    reset_time_coverage()


def test_a_met_request_is_one_info_line_naming_the_window(capsys):
    """One line, not two halves of a comparison: when the request was met the
    only thing worth saying is which window exists, END INSTANT INCLUDED -- the
    reader should never have to add 48 h to 00:00 themselves."""
    met = log_time_budget('wave', '2022-01-09T00:00:00Z', 48.0,
                          got_start='2022-01-09T00:00:00Z', got_h=48.0, got_steps=49)
    out = capsys.readouterr().out
    assert met is True
    assert '[INFO]' in out and '[WARNING]' not in out
    assert ('Time budget wave: OK, 2022-01-09 00:00 -> 2022-01-11 00:00 '
            '(48.0h, 49 steps)') in out
    assert len(out.strip().splitlines()) == 1


def test_a_short_request_is_a_warning_and_states_the_gap(capsys):
    """The whole point: a shortfall must be spottable by level, not by reading."""
    met = log_time_budget('wind', '2022-01-09T00:00:00Z', 48.0,
                          got_start='2022-01-09T00:00:00Z', got_h=23.0, got_steps=24)
    out = capsys.readouterr().out
    assert met is False
    assert '[WARNING]' in out
    assert 'Time budget wind: SHORT by 25.0h' in out
    assert 'asked 2022-01-09 00:00 -> 2022-01-11 00:00' in out
    assert 'have  2022-01-09 00:00 -> 2022-01-09 23:00' in out


def test_the_asked_and_have_columns_line_up(capsys):
    """The alignment IS the message: the gap is meant to be read off the
    columns, not computed from two '+Nh' offsets."""
    log_time_budget('wave', '2022-01-09T00:00:00Z', 60.0, req_steps=121,
                    got_start='2022-01-09T00:00:00Z', got_h=44.0, got_steps=81)
    rows = [ln for ln in capsys.readouterr().out.splitlines()
            if 'asked ' in ln or 'have  ' in ln]
    assert len(rows) == 2
    asked, have = rows
    assert asked.index('60.0h') == have.index('44.0h')
    assert asked.rstrip().index('121 steps') + 1 == have.rstrip().index('81 steps')


def test_the_alboran_shape_reports_both_step_counts(capsys):
    """The shipped case that already truncates: 60 h of a 54 h forcing, so the
    Pesi product carries 241 timestamps against 217 weight columns."""
    met = log_time_budget('edge weights', datetime.datetime(2023, 6, 8, 18), 60.0,
                          got_start=datetime.datetime(2023, 6, 8, 18), got_h=54.0,
                          got_steps=217, req_steps=241)
    out = capsys.readouterr().out
    assert met is False
    assert 'Time budget edge weights: SHORT by 6.0h' in out
    assert 'asked 2023-06-08 18:00 -> 2023-06-11 06:00   60.0h   241 steps' in out
    assert 'have  2023-06-08 18:00 -> 2023-06-11 00:00   54.0h   217 steps' in out


def test_the_pesi_and_tracce_rows_are_told_apart(capsys):
    """Both used to pass label='' and printed byte-identical rows a few lines
    apart in the same Tracce log -- the edge-weight grid and the routing horizon
    are different things and a reader could not tell which was which."""
    log_time_budget('edge weights', '2022-01-09T03:00:00Z', 44.0,
                    got_start='2022-01-09T03:00:00Z', got_h=44.0, got_steps=81)
    log_time_budget('routing', '2022-01-09T03:00:00Z', 44.0,
                    got_start='2022-01-09T03:00:00Z', got_h=44.0, got_steps=81)
    out = capsys.readouterr().out
    assert 'Time budget edge weights:' in out and 'Time budget routing:' in out


def test_a_drifted_start_is_stated_rather_than_implied(capsys):
    """Campi's operational branch discards `startTime`'s hour, so a start that
    moved is itself a finding. The old row showed it by silently GROWING a
    second timestamp, which no reader could be expected to notice; now the met
    line says so, and a short block shows both starts in the aligned column."""
    log_time_budget('wave', '2022-01-09T00:00:00Z', 24.0,
                    got_start='2022-01-09T00:00:00Z', got_h=24.0)
    assert 'requested start' not in capsys.readouterr().out

    log_time_budget('curr', '2022-08-24T00:00:00Z', 24.0,
                    got_start='2022-08-24T00:30:00Z', got_h=24.0)
    out = capsys.readouterr().out
    assert 'OK, 2022-08-24 00:30 -> 2022-08-25 00:30' in out
    assert 'requested start 2022-08-24 00:00' in out

    log_time_budget('wave', '2022-01-09T03:00:00Z', 24.0,
                    got_start='2022-01-09T00:00:00Z', got_h=12.0)
    out = capsys.readouterr().out
    assert 'asked 2022-01-09 03:00' in out and 'have  2022-01-09 00:00' in out


def test_an_unknown_coverage_counts_as_short(capsys):
    """'we could not tell' is not 'the request was met'."""
    met = log_time_budget('curr', '2022-01-09T00:00:00Z', 48.0)
    out = capsys.readouterr().out
    assert met is False
    assert 'Time budget curr: NO DATA WRITTEN' in out and '[WARNING]' in out
    assert 'asked 2022-01-09 00:00 -> 2022-01-11 00:00' in out


@pytest.mark.parametrize('bad', [object(), float('nan'), 'not-a-number'])
def test_unparseable_arguments_degrade_instead_of_raising(bad, capsys):
    """A logging helper must never be able to break a run."""
    assert log_time_budget('wave', bad, bad, got_h=bad) is False
    assert 'Time budget wave: unavailable' in capsys.readouterr().out


def test_a_tiny_float_shortfall_is_not_a_shortfall(capsys):
    """`Ntau * Dtau / 60` is float arithmetic; 20.0 vs 19.999999999 is noise."""
    assert log_time_budget('wave', None, 20.0, got_h=20.0 - 1e-12) is True


def test_disable_prints_suppresses_every_line_of_the_block(capsys):
    """A shortfall is three lines now; Validazioni passes disable_prints=True and
    must still see none of them."""
    log_time_budget('wave', '2022-01-09T00:00:00Z', 48.0, got_h=1.0, got_steps=2,
                    req_steps=49, disable_prints=True)
    assert capsys.readouterr().out == ''


def test_the_budget_row_stays_ascii():
    """Same guard as the coverage line: the rows are echoed into the tmp console
    log, which on Windows opens in the ANSI code page."""
    import io as _io
    import contextlib
    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        log_time_budget('wave', '2022-01-09T00:00:00Z', 48.0,
                        got_start='2022-01-10T00:00:00Z', got_h=23.0, got_steps=24)
    buf.getvalue().encode('ascii')          # raises if it regresses


def test_caplog_sees_a_shortfall_as_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger='visir'):
        log_time_budget('wind', '2022-01-09T00:00:00Z', 48.0, got_h=1.0)
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


# --- the registry ---------------------------------------------------------- #

def test_coverage_accumulates_across_files():
    """Campi writes one .npz per source FILE, so the envelope is the union: the
    question is never 'did this file cover 24 h' but 'do they cover n_days'."""
    record_time_coverage('wave', ['2022-01-09T00:00:00Z', '2022-01-09T23:00:00Z'])
    record_time_coverage('wave', ['2022-01-10T00:00:00Z', '2022-01-10T23:00:00Z'])
    assert get_time_coverage('wave') == {'first': '2022-01-09 00:00',
                                         'last': '2022-01-10 23:00', 'steps': 4}


def test_files_recorded_out_of_order_still_give_the_envelope():
    record_time_coverage('wave', ['2022-01-10T00:00:00Z', '2022-01-10T23:00:00Z'])
    record_time_coverage('wave', ['2022-01-09T00:00:00Z', '2022-01-09T23:00:00Z'])
    covered = get_time_coverage('wave')
    assert (covered['first'], covered['last']) == ('2022-01-09 00:00', '2022-01-10 23:00')


def test_an_unrecorded_forcing_is_None_not_an_empty_envelope():
    """`MAIN_Campi` distinguishes 'nothing was written' from 'a short window'."""
    assert get_time_coverage('wave') is None


@pytest.mark.parametrize('times', [None, [], object()])
def test_recording_nothing_records_nothing(times):
    record_time_coverage('wave', times)
    assert get_time_coverage('wave') is None


def test_reset_clears_the_registry():
    """Called per RUN from initialize_logging: Validazioni invokes the MAINs
    repeatedly in one pytest session, and a stale envelope would report the
    PREVIOUS job's coverage as this one's."""
    record_time_coverage('wave', ['2022-01-09T00:00:00Z'])
    reset_time_coverage()
    assert get_time_coverage() == {}


def test_initialize_logging_resets_the_registry():
    """The wiring, not just the helper -- this is what makes it per-run."""
    from Utilita.logging_utils import initialize_logging
    record_time_coverage('wave', ['2022-01-09T00:00:00Z'])
    initialize_logging()
    assert get_time_coverage() == {}


# --------------------------------------------------------------------------- #
# console_logger.report_time_budget
#
# The registry is keyed on the label each `edge_*.py` writer records under
# ('wave', 'curr', 'wind'), but the namelist spells the middle one 'current'.
# Nothing else would catch that mapping going stale, and a wrong key degrades
# silently into "nothing was written" rather than into an error.
# --------------------------------------------------------------------------- #

def _campi_namelist(**forcing):
    from munch import munchify
    base = {'current': 0, 'wave': 0, 'wind': 0}
    base.update(forcing)
    return munchify({'startTime': '2022-01-09T00:00:00Z', 'n_days': 2,
                     'forcing': base})


def test_each_enabled_forcing_gets_its_own_row(capsys):
    for label in ('wave', 'curr', 'wind'):
        record_time_coverage(label, ['2022-01-09T00:00:00Z', '2022-01-10T23:00:00Z'])

    report_time_budget(_campi_namelist(wave=1, current=1, wind=1))

    out = capsys.readouterr().out
    assert ('Time budget wave:' in out and 'Time budget curr:' in out
            and 'Time budget wind:' in out)


def test_a_disabled_forcing_gets_no_row(capsys):
    record_time_coverage('wave', ['2022-01-09T00:00:00Z', '2022-01-10T23:00:00Z'])

    report_time_budget(_campi_namelist(wave=1))

    out = capsys.readouterr().out
    assert 'Time budget wave:' in out
    assert 'Time budget curr:' not in out and 'Time budget wind:' not in out


def test_the_namelist_flag_current_reads_the_curr_registry_key(capsys):
    """`forcing.current` in the YAML, `record_time_coverage('curr', ...)` in
    `edge_Currents.py` -- the one place those two spellings have to agree."""
    # 2 daily files of hourly data: 48 stamps, 00:00 to 23:00 on the second day.
    stamps = ['2022-01-09T00:00:00Z'] + ['2022-01-09T12:00:00Z'] * 46 + ['2022-01-10T23:00:00Z']
    record_time_coverage('curr', stamps)

    report_time_budget(_campi_namelist(current=1))

    out = capsys.readouterr().out
    assert 'Time budget curr:' in out
    assert 'NO DATA WRITTEN' not in out      # the key was found
    assert '[WARNING]' not in out            # 48 hourly stamps ARE the 2 days asked for


def test_a_forcing_that_wrote_nothing_says_so(capsys):
    """Asked for, never persisted: the row must not stay silent just because
    the registry has no entry."""

    report_time_budget(_campi_namelist(wave=1))

    out = capsys.readouterr().out
    assert ('Time budget wave: NO DATA WRITTEN' in out and '[WARNING]' in out)


def test_a_namelist_without_n_days_gets_no_rows(capsys):
    """`n_days` is what turns `startTime` into a window; without it there is no
    request to compare against, so a row would be all blanks."""
    from munch import munchify
    record_time_coverage('wave', ['2022-01-09T00:00:00Z'])

    report_time_budget(munchify({'startTime': '2022-01-09T00:00:00Z',
                                 'forcing': {'wave': 1, 'current': 0, 'wind': 0}}))

    assert capsys.readouterr().out == ''
