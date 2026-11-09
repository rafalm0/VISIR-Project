"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Every text file VISIR-2 opens is UTF-8, and this is what says so.

A text `open()` with no `encoding=` uses the LOCALE encoding. On Linux and
macOS that is UTF-8, so the omission is invisible; on Windows it is the ANSI
code page (cp1252 on a Western install), and the two diverge on any character
outside Latin-1. The symptoms are not subtle:

  * `Utilita/console_logger.py` wrote the tmp console log without an encoding,
    so `_b_Campi` died with `UnicodeEncodeError` on the arrow that
    `format_time_coverage` used to put between two timestamps -- and because
    `UnicodeEncodeError` is a `ValueError`, it slipped past the `except OSError`
    that was meant to make that write best-effort;
  * `Validazioni/test_pathDefinition.py` swept every `.py` in the repository
    with a bare `read_text()`, which cannot decode `Docs/Manual/src/
    manual_markdown.py`'s BULLET_GLYPH under cp1252.

Neither needed a non-ASCII *source* file to bite: a repository checked out
under a path containing `Č` or `ı`, or a namelist with an accent in a comment,
reaches the same code.

Scope, and why it is asymmetric. Production code is checked whatever the mode,
because it reads and writes files the user supplies. `Validazioni/` is checked
for READS only: a test that reads a repository file has the same exposure, but
the ~40 `write_text()` calls in `test_compare_products.py` and
`test_namelist_errors.py` write ASCII literals they authored themselves, and
constraining those buys nothing.

Binary modes are exempt, as is the one call that must stay locale-agnostic,
`subprocess`-style. Companion guards: `test_suite_is_hermetic.py` (what the
suite may read) and `test_gui_sources.py` (what the GUI may fetch).
"""

import ast
import os
import warnings
from functools import lru_cache

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Checked for every text mode -- these open the user's files.
_PRODUCTION = ('Utilita', '_a_Grafi', '_b_Campi', '_c_Pesi', '_d_Tracce',
               '_e_Visualizzazioni', 'Navi', 'GUI', 'Docs')

#: Checked for reads only. See the module docstring.
_READ_ONLY = ('Validazioni',)

#: Nothing is excluded: the standalone research scripts that used to live under
#: `Navi/UniZD/` were removed for the v7 release.
_EXCLUDED = ()

_CALLS = ('open', 'read_text', 'write_text')

#: `open` is not always the builtin. These attribute owners open something
#: that is not a text file and take no `encoding`.
_NOT_A_TEXT_FILE = ('webbrowser', 'Image', 'gzip', 'zipfile', 'tarfile',
                    'netCDF4', 'Dataset')


def _keyword(node, name):
    return next((kw for kw in node.keywords if kw.arg == name), None)


def _mode(node):
    """The literal mode of an `open()` call, or `None` if it is computed."""
    declared = _keyword(node, 'mode')
    if declared is not None:
        return declared.value.value if isinstance(declared.value, ast.Constant) else None
    if len(node.args) >= 2:
        second = node.args[1]
        return second.value if isinstance(second, ast.Constant) else None
    return 'r'


def _offenders(source, path, reads_only):
    """`['<path>:<line>: <call>']` for each text call that names no encoding."""
    with warnings.catch_warnings():
        # A few swept files spell a regex without `r''`, and `ast.parse`
        # reports that as a DeprecationWarning. It is a real defect, but it is
        # not this guard's, and the suite's baseline is zero warnings.
        warnings.simplefilter('ignore', DeprecationWarning)
        tree = ast.parse(source, path)

    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
            owner = func.value
            if isinstance(owner, ast.Name) and owner.id in _NOT_A_TEXT_FILE:
                continue
        else:
            continue
        if name not in _CALLS:
            continue

        if name == 'open':
            mode = _mode(node)
            if mode is None or 'b' in mode:
                continue            # computed, or binary: not our business
            reading = '+' in mode or not set('wax') & set(mode)
        else:
            mode = name
            reading = name == 'read_text'

        if reads_only and not reading:
            continue
        if _keyword(node, 'encoding') is not None:
            continue
        out.append(f'{path}:{node.lineno}: {name}(..., mode={mode!r})')
    return out


@lru_cache(maxsize=1)
def _sources():
    """`[(relative path, source, reads_only)]`, read once for the module."""
    out = []
    for directories, reads_only in ((_PRODUCTION, False), (_READ_ONLY, True)):
        for directory in directories:
            for root, dirs, names in os.walk(os.path.join(_REPO_ROOT, directory)):
                dirs[:] = [d for d in dirs if d != '__pycache__']
                for name in sorted(names):
                    if not name.endswith('.py'):
                        continue
                    full = os.path.join(root, name)
                    relative = os.path.relpath(full, _REPO_ROOT)
                    if relative.startswith(_EXCLUDED):
                        continue
                    out.append((relative,
                                open(full, encoding='utf-8').read(),
                                reads_only))
    return out


def test_every_text_file_is_opened_as_utf8():
    """One case over the whole tree; a failure names every site."""
    offenders = []
    for relative, source, reads_only in _sources():
        offenders += _offenders(source, relative, reads_only)

    assert not offenders, (
        'these open a text file in the LOCALE encoding, so what they read or '
        "write depends on the machine -- pass encoding='utf-8':\n  "
        + '\n  '.join(offenders))


def test_the_scan_still_matches_something():
    """Anti-vacuity: a guard that cannot be made to fail proves nothing."""
    assert _offenders("with open(p) as fh:\n    fh.read()\n", 'x.py', False)
    assert _offenders("t = path.read_text()\n", 'x.py', False)
    assert _offenders("path.write_text('x')\n", 'x.py', False)
    assert _offenders("with open(p, 'a+') as fh:\n    fh.write(m)\n", 'x.py', False)

    # ...and the exemptions really do exempt
    assert not _offenders("with open(p, encoding='utf-8') as fh:\n    fh.read()\n",
                          'x.py', False)
    assert not _offenders("with open(p, 'rb') as fh:\n    fh.read()\n", 'x.py', False)
    assert not _offenders("d = netCDF4.Dataset(f)\nimg = Image.open(f)\n", 'x.py', False)
    assert not _offenders("webbrowser.open(url)\n", 'x.py', False)
    # a test may write its own ASCII literal without ceremony
    assert not _offenders("path.write_text('x')\n", 'x.py', True)
    assert _offenders("t = path.read_text()\n", 'x.py', True)


@pytest.mark.parametrize('directory', _PRODUCTION + _READ_ONLY)
def test_the_sweep_actually_reaches_every_directory(directory):
    """A typo in `_PRODUCTION` would make the guard above pass by sweeping air."""
    swept = {relative.split(os.sep)[0] for relative, _src, _ro in _sources()}
    assert directory in swept
