"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


D.5 — Pin the improved error messages from `Utilita/read_namelists.py`.

Before D.5, a broken or missing namelist surfaced as `Exception: Error
reading job namelist:` followed by a near-useless `str(e)`. The
improvements:

  * `get_namelist_with_extension` now raises `FileNotFoundError` (with
    the expected full path attached on `.filename`) when the YAML is not
    on disk. Callers can therefore distinguish a typo from a parse error.
  * `_load_yaml_with_helpful_errors` (the new helper used by both
    `read_namelist` and `read_default_namelist`) catches `yaml.YAMLError`
    and re-raises as `NamelistParseError` carrying the file path, line
    and column of the offending token plus the YAML scanner's `problem`
    string.
"""
import logging
import os
import re

import pytest

from Utilita.exceptions import (NamelistNotFoundError, NamelistParseError,
                                VisirError)
from Utilita.read_namelists import (
    _load_yaml_with_helpful_errors,
    get_namelist_with_extension,
    list_jobNames,
    report_namelist_error,
)


# --------------------------------------------------------------------------- #
# _load_yaml_with_helpful_errors — file-not-found path
# --------------------------------------------------------------------------- #

def test_yaml_loader_raises_FileNotFoundError_with_path(tmp_path):
    bogus = tmp_path / 'does_not_exist.yaml'
    with pytest.raises(FileNotFoundError) as info:
        _load_yaml_with_helpful_errors(str(bogus))
    # The exception path string contains the bogus file
    assert 'does_not_exist.yaml' in str(info.value)


# --------------------------------------------------------------------------- #
# _load_yaml_with_helpful_errors — parse error path
# --------------------------------------------------------------------------- #

def test_yaml_loader_reports_path_line_column_on_parse_error(tmp_path):
    bad = tmp_path / 'broken.yaml'
    # Valid line, then a line with unbalanced brackets — yaml.YAMLError fires
    bad.write_text('good_key: 1\nbad_key: [unterminated\n')

    with pytest.raises(NamelistParseError) as info:
        _load_yaml_with_helpful_errors(str(bad))

    msg = str(info.value)
    # The improved error message must contain:
    #   1. the file path (so user knows which file)
    #   2. a "line:col" coordinate (so user knows where)
    assert str(bad) in msg
    assert re.search(r':\d+:\d+', msg), (
        f'expected a line:col coordinate in the message, got: {msg!r}'
    )


def test_yaml_loader_chains_original_yaml_error(tmp_path):
    bad = tmp_path / 'broken.yaml'
    bad.write_text('key: [\n')  # parser error
    with pytest.raises(NamelistParseError) as info:
        _load_yaml_with_helpful_errors(str(bad))
    # The original yaml.YAMLError should be preserved on __cause__ so the
    # traceback reads as: "NamelistParseError: ... — caused by yaml.parser..."
    import yaml as _yaml
    assert isinstance(info.value.__cause__, _yaml.YAMLError)


def test_yaml_loader_succeeds_on_valid_file(tmp_path):
    good = tmp_path / 'ok.yaml'
    good.write_text('one: 1\ntwo:\n  nested: 2\n')
    out = _load_yaml_with_helpful_errors(str(good))
    # munch.munchify lets us use attribute access
    assert out.one == '1'
    assert out.two.nested == '2'


# --------------------------------------------------------------------------- #
# get_namelist_with_extension — file-not-found path
# --------------------------------------------------------------------------- #

def test_get_namelist_with_extension_raises_FileNotFoundError_with_path(tmp_path):
    # 'Grafi' resolves to subdir '_a_Grafi' via get_module_str.
    (tmp_path / '_a_Grafi').mkdir()
    with pytest.raises(FileNotFoundError) as info:
        get_namelist_with_extension(str(tmp_path), 'Grafi', 'totally_made_up_job')
    msg = str(info.value)
    # Message must name the file and the search directory
    assert 'totally_made_up_job' in msg
    assert '_a_Grafi' in msg
    # .filename attribute set so the caller can do `e.filename`
    assert info.value.filename is not None
    assert 'totally_made_up_job' in info.value.filename


# --------------------------------------------------------------------------- #
# NamelistNotFoundError — the message must survive str()
#
# The regression this pins: `get_namelist_with_extension` used to raise a plain
# FileNotFoundError built from a message string and then set `.filename` on it.
# `OSError.__str__` reformats itself as "[Errno {errno}] {strerror}: {filename}"
# as soon as `.filename` is present, and both are None for a single-argument
# constructor — so every MAIN_* printed
#     [ERROR] Error reading job namelist:
#     [Errno None] None: '/…/__namelist//_a_Grafi/aaaaa.yaml'
# while the real text sat unread in `args[0]`. The test above passed anyway,
# because the job name also appears inside `.filename`.
# --------------------------------------------------------------------------- #

def _raise_missing(tmp_path, job, module='Grafi', subdir='_a_Grafi'):
    if subdir is not None:
        (tmp_path / subdir).mkdir(exist_ok=True)
    with pytest.raises(NamelistNotFoundError) as info:
        get_namelist_with_extension(str(tmp_path), module, job)
    return info.value


def test_missing_namelist_message_is_not_swallowed_by_OSError_str(tmp_path):
    msg = str(_raise_missing(tmp_path, 'aaaaa'))
    assert '[Errno' not in msg, f'OSError.__str__ ate the message: {msg!r}'
    assert 'not found' in msg
    assert "'aaaaa'" in msg
    assert '_a_Grafi' in msg
    assert 'searched' in msg


def test_missing_namelist_error_stays_catchable_as_FileNotFoundError(tmp_path):
    exc = _raise_missing(tmp_path, 'aaaaa')
    # Validazioni/MAIN_Validazioni.py catches FileNotFoundError and reads
    # .filename; the pipeline's broad `except Exception` arms must also still
    # see it. VisirError makes it catchable with the rest of the taxonomy.
    assert isinstance(exc, FileNotFoundError)
    assert isinstance(exc, VisirError)
    assert exc.filename and exc.filename.endswith('aaaaa.yaml')
    assert exc.module == 'Grafi'
    assert exc.job_name == 'aaaaa'


def test_missing_namelist_message_has_no_doubled_separator(tmp_path):
    # get_path('namelist') already ends in '/', and every caller appended
    # another one: paths used to print as '__namelist//_a_Grafi/…'.
    assert '//' not in str(_raise_missing(tmp_path, 'aaaaa'))


def test_missing_namelist_suggests_the_closest_job(tmp_path):
    (tmp_path / '_a_Grafi').mkdir()
    (tmp_path / '_a_Grafi' / 'Aegean.yaml').write_text('a: 1\n')
    (tmp_path / '_a_Grafi' / 'template_Grafi.yaml').write_text('a: 1\n')

    exc = _raise_missing(tmp_path, 'Aegan')
    assert exc.suggestion == 'Aegean'
    assert 'did you mean: Aegean' in str(exc)


def test_missing_namelist_omits_suggestion_when_nothing_is_close(tmp_path):
    (tmp_path / '_a_Grafi').mkdir()
    (tmp_path / '_a_Grafi' / 'Aegean.yaml').write_text('a: 1\n')

    exc = _raise_missing(tmp_path, 'zzzzzzzz')
    assert exc.suggestion is None
    assert 'did you mean' not in str(exc)
    # ... but the user is still told how to see the list
    assert 'omit --job' in str(exc)


def test_missing_namelist_reports_a_directory_holding_only_the_template(tmp_path):
    # __namelist/_c_Pesi/ is in exactly this state in the repo today.
    (tmp_path / '_c_Pesi').mkdir()
    (tmp_path / '_c_Pesi' / 'template_Pesi.yaml').write_text('a: 1\n')

    msg = str(_raise_missing(tmp_path, 'aaaaa', module='Pesi', subdir=None))
    assert 'no namelists installed' in msg
    assert 'omit --job' not in msg


def test_missing_namelist_reports_an_absent_directory(tmp_path):
    msg = str(_raise_missing(tmp_path, 'aaaaa', subdir=None))
    assert 'directory does not exist' in msg


# --------------------------------------------------------------------------- #
# list_jobNames — shared by the picker and the "did you mean" hint
# --------------------------------------------------------------------------- #

def test_list_jobNames_excludes_template_and_dotfiles(tmp_path):
    sub = tmp_path / '_a_Grafi'
    sub.mkdir()
    for fname in ('Tyrrhenian.yaml', 'Aegean.yml', 'template_Grafi.yaml', '.DS_Store'):
        (sub / fname).write_text('a: 1\n')

    assert list_jobNames('Grafi', namelistDir=str(tmp_path)) == ['Aegean', 'Tyrrhenian']


def test_list_jobNames_is_empty_for_a_missing_directory(tmp_path):
    assert list_jobNames('Grafi', namelistDir=str(tmp_path / 'nope')) == []


def test_prompt_jobNames_offers_the_same_names(monkeypatch, capfd, in_fixture_repo):
    """The picker and the error hint must never disagree about what exists.

    Under the fixture repository root, because `prompt_jobNames` takes no
    directory argument -- it resolves `__namelist/_a_Grafi/` through
    `get_path`, and on a fresh clone that holds nothing but the template, so
    the picker returned an empty list and `names[choice]` raised.
    """
    import Utilita.utils as utils

    monkeypatch.setattr('builtins.input', lambda *_: '0')
    choice, names = utils.prompt_jobNames('Grafi')

    from Utilita.read_namelists import list_jobNames as _list
    assert names == _list('Grafi')
    assert names[choice] in names
    capfd.readouterr()


# --------------------------------------------------------------------------- #
# report_namelist_error — the single reporting path for every MAIN_*
#
# `eprint` writes through `Utilita.console_logger.stderr`, bound by
# `from sys import stderr` at import time, so neither capsys nor capfd sees it.
# The A.4 `visir` logger mirror is the supported capture point (see
# Validazioni/test_logging.py).
# --------------------------------------------------------------------------- #

@pytest.fixture
def visir_errors(caplog):
    """Text of everything eprint()ed during the test."""
    class _Sink:
        def text(self):
            return '\n'.join(rec.message for rec in caplog.records
                              if rec.levelno >= logging.ERROR)

    with caplog.at_level(logging.ERROR, logger='visir'):
        yield _Sink()


def test_report_namelist_error_prints_the_missing_namelist_message(tmp_path, visir_errors):
    exc = _raise_missing(tmp_path, 'aaaaa')
    code = report_namelist_error(exc, 'aaaaa', 'Grafi')

    err = visir_errors.text()
    assert code != 0
    assert "Namelist 'aaaaa' not found for module Grafi." in err
    assert 'Traceback' not in err


def test_report_namelist_error_names_the_job_that_referenced_it(tmp_path, visir_errors):
    exc = _raise_missing(tmp_path, 'NoSuchGraph')
    report_namelist_error(exc, 'NoSuchGraph', 'Grafi',
                          referenced_by="Campi job 'alboran_cw'")

    assert ("Campi job 'alboran_cw' references Grafi namelist 'NoSuchGraph'"
            in visir_errors.text())


def test_report_namelist_error_keeps_the_parse_error_coordinates(tmp_path, visir_errors):
    bad = tmp_path / 'broken.yaml'
    bad.write_text('key: [\n')
    with pytest.raises(NamelistParseError) as info:
        _load_yaml_with_helpful_errors(str(bad))

    code = report_namelist_error(info.value, 'broken', 'Campi')
    err = visir_errors.text()
    assert code != 0
    assert 'Cannot parse the Campi namelist' in err
    assert re.search(r':\d+:\d+', err)


def test_report_namelist_error_keeps_the_traceback_for_a_real_bug(visir_errors):
    try:
        raise ValueError('something genuinely broken')
    except ValueError as e:
        code = report_namelist_error(e, 'somejob', 'Grafi')

    err = visir_errors.text()
    assert code != 0
    assert 'something genuinely broken' in err
    # A bug must not be disguised as a typo'd job name.
    assert 'Traceback' in err


def test_report_namelist_error_handles_a_plain_FileNotFoundError(visir_errors):
    exc = FileNotFoundError(2, 'No such file or directory')
    exc.filename = '/somewhere/Navi/Ghost.yaml'
    code = report_namelist_error(exc, 'Ghost', 'Navi')

    err = visir_errors.text()
    assert code != 0
    assert "Namelist 'Ghost' not found for module Navi." in err
    assert '/somewhere/Navi/Ghost.yaml' in err


# --------------------------------------------------------------------------- #
# End to end through an entry point
# --------------------------------------------------------------------------- #

def test_MAIN_Grafi_reports_a_missing_job_and_returns_nonzero(visir_errors):
    from _a_Grafi.MAIN_Grafi import Main

    code = Main(jobName='definitely_not_a_job')

    assert code, 'a missing namelist must produce a non-zero exit code'
    err = visir_errors.text()
    assert "Namelist 'definitely_not_a_job' not found for module Grafi." in err
    assert '[Errno' not in err


def test_get_namelist_with_extension_returns_yaml_when_present(tmp_path):
    sub = tmp_path / '_a_Grafi'
    sub.mkdir()
    nl = sub / 'tiny.yaml'
    nl.write_text('foo: 1\n')
    path, ext = get_namelist_with_extension(str(tmp_path), 'Grafi', 'tiny')
    assert os.path.abspath(path) == os.path.abspath(str(nl))
    assert ext == '.yaml'


# --------------------------------------------------------------------------- #
# find_logged_tracce_namelist — which logged namelist _e_Visualizzazioni re-reads
#
# `MAIN_Visualizzazioni` used to build the path as a bare `_namelist_Tracce`
# prefix, with the glob that would resolve it commented out on the next line.
# `Utilita/logging_utils.py` copies the file under its job name
# (`_namelist_Tracce_<job>.yaml`), so `os.path.exists` was always False and every
# run silently fell through to `_namelist_Pesi.yaml` — which, unlike the Tracce
# copy, is a `yaml.dump` of the post-processed in-memory namelist and therefore
# carries real YAML sequences. That fallback is what surfaced the four
# `[ERROR] Wrong input type` lines (see Validazioni/test_verdicts.py).
# --------------------------------------------------------------------------- #

def test_find_logged_tracce_namelist_resolves_the_job_suffixed_file(tmp_path):
    from Utilita.logging_utils import find_logged_tracce_namelist

    logged = tmp_path / '_namelist_Tracce_tyrr_cuwa.yaml'
    logged.write_text('graph: Tyrrhenian\n')
    # the bare prefix the old code looked for does not exist ...
    assert not (tmp_path / '_namelist_Tracce').exists()
    # ... but the real file must still be found
    assert find_logged_tracce_namelist(str(tmp_path)) == str(logged)


def test_find_logged_tracce_namelist_accepts_the_yml_spelling(tmp_path):
    from Utilita.logging_utils import find_logged_tracce_namelist

    logged = tmp_path / '_namelist_Tracce_aegean.yml'
    logged.write_text('graph: Aegean\n')
    assert find_logged_tracce_namelist(str(tmp_path)) == str(logged)


def test_find_logged_tracce_namelist_is_deterministic_with_several_matches(tmp_path):
    from Utilita.logging_utils import find_logged_tracce_namelist

    for name in ('_namelist_Tracce_zulu.yaml', '_namelist_Tracce_alpha.yaml'):
        (tmp_path / name).write_text('graph: X\n')
    assert find_logged_tracce_namelist(str(tmp_path)).endswith('_alpha.yaml')


def test_find_logged_tracce_namelist_returns_a_missing_prefix_without_raising(tmp_path):
    """`glob.glob(...)[0]` — the commented-out line, restored as written — would
    IndexError here. The caller needs a path it can hand to os.path.exists and
    name in its "not found" message."""
    from Utilita.logging_utils import find_logged_tracce_namelist

    resolved = find_logged_tracce_namelist(str(tmp_path))
    assert resolved.endswith('_namelist_Tracce')
    assert not os.path.exists(resolved)


def test_find_logged_tracce_namelist_ignores_other_logged_namelists(tmp_path):
    from Utilita.logging_utils import find_logged_tracce_namelist

    for name in ('_namelist_Pesi.yaml', '_namelist_Campi.yaml',
                 '_namelist_Grafi_Tyrrhenian.yaml'):
        (tmp_path / name).write_text('graph: X\n')
    assert not os.path.exists(find_logged_tracce_namelist(str(tmp_path)))


def test_myWprint_second_positional_argument_silences_the_warning(caplog):
    """Why the silent fallback was invisible for so long.

    `myWprint(msg, disable_prints=False)` — the two call sites in
    MAIN_Visualizzazioni passed the path as the second positional argument, so
    it bound to `disable_prints`, was truthy, and the warning never printed.
    """
    from Utilita.console_logger import myWprint

    with caplog.at_level(logging.WARNING, logger='visir'):
        myWprint('not found:', '/some/path.yaml')   # the old, swallowed form
        swallowed = list(caplog.records)
        myWprint('not found: /some/path.yaml')      # the fixed form
        emitted = list(caplog.records)

    assert swallowed == [], 'a path in the disable_prints slot suppresses the warning'
    assert any('/some/path.yaml' in rec.message for rec in emitted)


# --------------------------------------------------------------------------- #
# check_ISO8601 — the single gate on namelist dates
#
# The templates document one spelling, `YYYY-MM-DDThh:mm:ssZ`, for
# `_b_Campi.startTime`, `_c_Pesi.ATD` and `_d_Tracce.departureDateTime` (alias
# `ETD`), but six mutually inconsistent parsers consumed it downstream, so a
# malformed value failed differently in each module -- and some spellings did
# not fail at all. `__namelist/_b_Campi/adri_time_format_bug.yaml` carries
# `2022-0109T00:00:00Z`, which `Utilita/utils.py:str2datetime` accepts
# SILENTLY (it strips separators and slices by position, recovering the "right"
# date) while `_b_Campi/readEnvFields.py` dies much later on
# `int('20220109T')`. `2022-01-09T00:00:00Zs` and `2022-01-09T00:00:00` used to
# run to completion.
#
# These cases are hermetic: the YAML is built under tmp_path, never read from
# `__namelist/` (see Validazioni/test_suite_is_hermetic.py).
# --------------------------------------------------------------------------- #

BAD_DATES = [
    ('2022-0109T00:00:00Z', 'date part must be YYYY-MM-DD'),      # the repro
    ('2022/01/09T00:00:00Z', 'date part must be YYYY-MM-DD'),
    ('09-01-2022T00:00:00Z', 'date part must be YYYY-MM-DD'),
    ('2022-01-09 00:00:00Z', "use 'T' between the date and the time"),
    ('2022-01-09', "use 'T' between the date and the time"),
    ('2022-01-09T00:00:00', "missing trailing 'Z'"),
    ('2022-01-09T00:00:00+02:00', "missing trailing 'Z'"),
    ('2022-01-09T00:00:00Zs', "unexpected characters after the trailing 'Z'"),
    ('2022-01-09T00:00Z', 'time part must be hh:mm:ssZ'),
    ('2022-01-09T00:00:00.000Z', 'time part must be hh:mm:ssZ'),
    ('2022-01-09t00:00:00z', "'T' and 'Z' must be upper case"),
    ('  2022-01-09T00:00:00Z', 'leading/trailing whitespace'),
    ('2022-13-09T00:00:00Z', 'not a real date/time'),
    ('2022-01-09T25:00:00Z', 'not a real date/time'),
    ('2022-02-30T00:00:00Z', 'day is out of range for month'),
]


@pytest.mark.parametrize('value,expected_hint', BAD_DATES)
def test_check_ISO8601_rejects_with_a_specific_hint(value, expected_hint):
    from Utilita.read_namelists import check_ISO8601

    with pytest.raises(NamelistParseError) as info:
        check_ISO8601(value, 'startTime')

    msg = str(info.value)
    assert "key 'startTime' is not a valid ISO 8601 timestamp." in msg
    assert repr(value) in msg, 'the offending value must be quoted back'
    assert 'YYYY-MM-DDThh:mm:ssZ' in msg, 'the message must show the expected form'
    assert expected_hint in msg, f'unhelpful hint for {value!r}: {msg!r}'


@pytest.mark.parametrize('value', ['20220109', '2022-1-9'])
def test_check_ISO8601_rejects_a_value_eval_turned_into_a_number(value):
    """`get_values` -> `_eval` runs eval() on every scalar, so a date-shaped
    value can change TYPE before anything sees it: '20220109' becomes the int
    20220109 and '2022-1-9' the int 2012 (a subtraction). Neither is a date,
    and `isinstance(value, str)` is the only thing standing between them and
    a strftime deep in the pipeline."""
    from Utilita.read_namelists import _eval, check_ISO8601

    evaluated = _eval(value)
    assert not isinstance(evaluated, str), 'precondition: _eval must have coerced it'

    with pytest.raises(NamelistParseError) as info:
        check_ISO8601(evaluated, 'startTime')
    assert 'quote the value' in str(info.value)


def test_check_ISO8601_accepts_the_canonical_spelling():
    from Utilita.read_namelists import check_ISO8601

    assert check_ISO8601('2022-01-09T00:00:00Z', 'startTime') == '2022-01-09T00:00:00Z'


@pytest.mark.parametrize('empty', [None, ''])
def test_check_ISO8601_lets_an_optional_date_be_absent(empty):
    """`_b_Campi.startTime` only crops the forcing; a namelist may omit it."""
    from Utilita.read_namelists import check_ISO8601

    assert check_ISO8601(empty, 'startTime', required=False) == empty


@pytest.mark.parametrize('empty', [None, ''])
def test_check_ISO8601_reports_a_required_date_left_blank(empty):
    """An absent `ATD` used to inherit '' from the template and die at
    `_c_Pesi/MAIN_Pesi.py` with a raw `ValueError` from strptime."""
    from Utilita.read_namelists import check_ISO8601

    with pytest.raises(NamelistParseError) as info:
        check_ISO8601(empty, 'ATD', required=True)
    msg = str(info.value)
    assert "key 'ATD' is required but has no value." in msg
    assert 'YYYY-MM-DDThh:mm:ssZ' in msg


# --------------------------------------------------------------------------- #
# ... and the same check reached through read_namelist / the entry point
# --------------------------------------------------------------------------- #

def _date_namelist(tmp_path, monkeypatch, module, job_text, template_text=''):
    """Build a throw-away `__namelist/<module>/` holding `myjob.yaml`.

    `read_namelist` resolves its root through `get_path('namelist')`, reads
    `template_<module>.yaml` beside the job file and lists the directory to
    validate the module name, so a real tree is the only way to drive it.
    """
    from Utilita import read_namelists
    from Utilita.read_namelists import get_module_str

    module_dir = tmp_path / get_module_str(module)
    module_dir.mkdir(parents=True)
    (module_dir / f'template_{module}.yaml').write_text(template_text)
    (module_dir / 'myjob.yaml').write_text(job_text)
    monkeypatch.setattr(read_namelists, 'get_path',
                        lambda *a, **k: str(tmp_path) + os.sep)
    return module_dir


def test_read_namelist_rejects_a_malformed_Campi_startTime(tmp_path, monkeypatch):
    from Utilita.read_namelists import read_namelist

    _date_namelist(tmp_path, monkeypatch, 'Campi',
                   job_text='startTime: 2022-0109T00:00:00Z\n',
                   template_text='startTime:\n')

    with pytest.raises(NamelistParseError) as info:
        read_namelist('myjob', 'Campi')
    assert "key 'startTime'" in str(info.value)


def test_read_namelist_accepts_a_Campi_namelist_without_a_startTime(tmp_path, monkeypatch):
    from Utilita.read_namelists import read_namelist

    _date_namelist(tmp_path, monkeypatch, 'Campi',
                   job_text='graph: g\n', template_text='graph:\nstartTime:\n')

    # Must not raise: startTime is optional, and postProc is not what is under
    # test here.
    namelist = read_namelist('myjob', 'Campi', skip_postProc=True)
    assert namelist.startTime in (None, '')


def test_read_namelist_names_ETD_when_that_is_the_spelling_in_the_file(tmp_path, monkeypatch):
    """Every shipped Tracce namelist writes `ETD`, which
    `read_namelists.py` aliases onto the template's `departureDateTime`.
    Reporting the alias would send the user grepping for a key that is not in
    their file."""
    from Utilita.read_namelists import read_namelist

    _date_namelist(tmp_path, monkeypatch, 'Tracce',
                   job_text='ETD: 2022-01-09T00:00:00\n',
                   template_text='departureDateTime:\n')

    with pytest.raises(NamelistParseError) as info:
        read_namelist('myjob', 'Tracce')
    msg = str(info.value)
    assert "key 'ETD'" in msg
    assert 'departureDateTime' not in msg


def test_read_namelist_rejects_a_malformed_Pesi_ATD(tmp_path, monkeypatch):
    """`_c_Pesi/MAIN_Pesi.py` parses ATD with a strict strptime immediately
    after the load, but OUTSIDE the try/except that reports namelist errors --
    so a bad value used to surface as a raw ValueError traceback."""
    from Utilita.read_namelists import read_namelist

    _date_namelist(tmp_path, monkeypatch, 'Pesi',
                   job_text='ATD: 2023-0608T18:00:00Z\n', template_text='ATD:\n')

    with pytest.raises(NamelistParseError) as info:
        read_namelist('myjob', 'Pesi')
    assert "key 'ATD' is not a valid ISO 8601 timestamp." in str(info.value)


def test_read_namelist_reports_a_Pesi_ATD_that_was_never_set(tmp_path, monkeypatch):
    from Utilita.read_namelists import read_namelist

    _date_namelist(tmp_path, monkeypatch, 'Pesi',
                   job_text='graph: g\n', template_text='graph:\nATD:\n')

    with pytest.raises(NamelistParseError) as info:
        read_namelist('myjob', 'Pesi')
    assert "key 'ATD' is required but has no value." in str(info.value)


def test_a_logged_namelist_is_not_date_validated(tmp_path, monkeypatch):
    """`_e_Visualizzazioni` re-reads `_namelist_Pesi.yaml`, which is a
    `yaml.dump` of the POST-processed namelist -- by then `ATD` is a datetime,
    so it dumps as `2023-06-08 18:00:00`: no 'T', no 'Z'. Validating that path
    would break every Visualizzazioni run."""
    import munch

    from Utilita.read_namelists import read_namelist

    _date_namelist(tmp_path, monkeypatch, 'Pesi',
                   job_text='graph: g\n', template_text='graph:\nATD:\n')

    logged = munch.munchify({'graph': 'g', 'ATD': '2023-06-08 18:00:00'})
    namelist = read_namelist(None, 'Pesi', logged_namelist=logged,
                             skip_postProc=True)
    assert namelist.ATD == '2023-06-08 18:00:00'


def test_MAIN_Campi_stops_on_a_bad_date_without_a_traceback(tmp_path, monkeypatch,
                                                            visir_errors):
    """A user typo must produce a message and a non-zero exit code, not a
    crash: `report_namelist_error` keeps the traceback for genuine bugs only."""
    from _b_Campi.MAIN_Campi import MAIN

    _date_namelist(tmp_path, monkeypatch, 'Campi',
                   job_text='startTime: 2022-0109T00:00:00Z\n',
                   template_text='startTime:\n')

    code = MAIN(jobName='myjob')

    assert code, 'a malformed date must produce a non-zero exit code'
    err = visir_errors.text()
    assert "key 'startTime' is not a valid ISO 8601 timestamp." in err
    assert 'problem  : date part must be YYYY-MM-DD' in err
    assert 'Traceback' not in err


def test_MAIN_Campi_rejects_a_malformed_date_CLI_override(tmp_path, monkeypatch,
                                                          visir_errors):
    """`--date` overwrites startTime AFTER read_namelist has validated it."""
    from _b_Campi.MAIN_Campi import MAIN

    # The full set of keys `namelist_postProc` touches for Campi, so the
    # namelist load succeeds and the run reaches the `--date` check.
    _date_namelist(
        tmp_path, monkeypatch, 'Campi',
        job_text='startTime: 2022-01-09T00:00:00Z\ngraph: g\n',
        template_text=('startTime:\ngraph:\n'
                       'forcing:\n  current: 0\n  wave: 0\n  wind: 0\n'
                       'forcing_fileNames:\n  current:\n  wave:\n  wind:\n'))

    code = MAIN(jobName='myjob', date='2022-01-09')

    assert code, 'a malformed --date must produce a non-zero exit code'
    assert "key '--date' is not a valid ISO 8601 timestamp." in visir_errors.text()
