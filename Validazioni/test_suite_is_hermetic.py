"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

`pytest -m "not integration"` must give the same answer on every checkout.

`.gitignore` excludes `__data`, `__namelist*` and `__product*`, so what a user
gets from Zenodo has no job namelist, no bathymetry or forcing netCDF and no
product tree. Five test modules used to read those anyway, and three of the
namelists they named (`_a_Grafi/SicilyCanal.yaml`, `_a_Grafi/Alboran.yaml`,
`_c_Pesi/MIT_test.yaml`) exist only while a Zenodo benchmark run is in
progress, because the harness unpacks them and deletes them again on teardown.
The result was 20 failures on a fresh clone and a suite whose verdict moved
with whatever happened to be lying on the developer's disk.

This module is the standing guard. It greps the test sources rather than
running them, because a test that reads an absent file is usually a FAILURE
and a test that sweeps an empty directory is usually a silent PASS -- and the
second is the one nothing else would catch.

Reading a TRACKED path is legitimate and stays allowed: the six
`template_*.yaml`, the `__namelist/Navi/` vessel namelists,
`__data/constants.yaml`, `__data/harbours/harbours_DB.csv` and
`__data/Validazioni/*.csv` are all force-added to git. Everything else must
come from `Validazioni/fixtures/` or be built in a `tmp_path`.
"""

import os
import subprocess
from pathlib import PurePath

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TESTS = os.path.join(_REPO_ROOT, 'Validazioni')

#: The pattern that actually creates the dependency: a path built from the
#: REPOSITORY ROOT into one of the three gitignored directories. Co-occurrence
#: on one line is the test, which is what separates it from the legitimate
#: `tmp_path / '__data'` of a builder -- a tmp tree never mentions the root.
_ROOT_NAMES = ('_REPO_ROOT', 'repo_root', 'REPO_ROOT')
_GITIGNORED = ('__data', '__namelist', '__product')

#: Substrings that make such a line legitimate, because the file it names is
#: force-added to git and therefore present on any checkout.
_ALLOWED = (
    'template_',                    # the six module templates
    "'Navi'", '__namelist/Navi',    # the vessel namelists
    'constants.yaml',
    'harbours_DB.csv',
    '__data/Validazioni',
)

#: Modules exempt by design: the builder writes repository-shaped trees,
#: `test_pathDefinition.py` asserts on the shape of `get_path`'s output --
#: which is these very strings -- and this module quotes the pattern it
#: forbids.
_EXEMPT = {'test_suite_is_hermetic.py', 'test_pathDefinition.py'}


def _offending_lines(text: str) -> list[str]:
    """Lines that join the repository root to a gitignored directory.

    The allowlist is matched over a TWO-LINE window, because an
    `os.path.join(_REPO_ROOT, '__namelist', MODULE_DIRS[module],` wraps and
    puts `template_{module}.yaml` on the next line -- checking one line at a
    time reported every legitimate template read.
    """
    out = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('#'):
            continue
        if not any(name in line for name in _ROOT_NAMES):
            continue
        if not any(name in line for name in _GITIGNORED):
            continue
        window = ' '.join(lines[index:index + 2])
        if any(allowed in window for allowed in _ALLOWED):
            continue
        out.append(f'{index + 1}: {stripped}')
    return out


def _sources():
    for name in sorted(os.listdir(_TESTS)):
        # `test_*.py` only -- `pytest.ini`'s own `python_files`. The harness
        # modules beside them (`utils_Validazioni.py`, `job_dictionaries.py`)
        # install namelists into `__namelist/` as their whole job.
        if not name.startswith('test_') or not name.endswith('.py'):
            continue
        if name in _EXEMPT:
            continue
        with open(os.path.join(_TESTS, name), encoding='utf-8') as handle:
            yield name, handle.read()


def test_no_test_module_reads_an_untracked_repo_path():
    """The rule: a test may read git, a fixture or its own tmp_path. Nothing else."""
    offenders = {name: hits for name, text in _sources()
                 if (hits := _offending_lines(text))}
    assert not offenders, (
        'these read a gitignored directory, so their verdict depends on the '
        'developer\'s disk -- use Validazioni/fixtures/namelists/ or a '
        f'tmp_path instead:\n{offenders}')


def test_the_scan_still_matches_something():
    """Anti-vacuity: a grep that has quietly stopped working proves nothing."""
    assert _offending_lines(
        "p = os.path.join(_REPO_ROOT, '__namelist/_a_Grafi/Tyrrhenian.yaml')\n")
    assert _offending_lines("g = glob.glob(_REPO_ROOT + '/__product/_d_Tracce/*')\n")
    # ...and the allowlist really does excuse the tracked ones.
    assert not _offending_lines(
        "p = os.path.join(_REPO_ROOT, '__namelist', d, 'template_Grafi.yaml')\n")
    assert not _offending_lines("p = os.path.join(_REPO_ROOT, '__data/constants.yaml')\n")
    # a tmp tree is not the repository root, and a comment is not code
    assert not _offending_lines("root = tmp_path / '__namelist' / '_a_Grafi'\n")
    assert not _offending_lines("# see _REPO_ROOT + '__namelist/_a_Grafi/x.yaml'\n")


def test_every_swept_namelist_ships_with_the_source():
    """Whatever the sweeps read must travel with the code, not with a machine.

    Two halves, and the first needs no `git`: every path `fixture_namelists()`
    hands out is either under `Validazioni/fixtures/` or one of the
    force-added files under `__namelist/`. That is the property a user of the
    Zenodo tarball depends on, and a tarball has no `.git` to consult.

    The second half runs only where git is available and is a strictly extra
    check, never a skip: a fixture added locally and never committed looks
    exactly like success on the machine that added it.
    """
    from Validazioni.synthetic_namelists import FIXTURES, fixture_namelists

    swept = fixture_namelists()
    assert len(swept) > 20, f'nothing to sweep: {swept}'

    fixtures = str(FIXTURES)
    tracked_namelist = os.path.join(_REPO_ROOT, '__namelist')
    stray = []
    for path in swept:
        if path.startswith(fixtures):
            continue
        name = os.path.basename(path)
        parent = os.path.basename(os.path.dirname(path))
        if path.startswith(tracked_namelist) and (
                name.startswith('template_') or parent in ('Navi', 'legacy')):
            continue
        stray.append(path)
    assert not stray, (
        'swept namelist(s) that a fresh checkout would not have -- move them '
        f'into Validazioni/fixtures/namelists/: {stray}')

    # `git ls-files` always prints forward slashes, whatever the platform, so
    # the disk side has to be spelled the same way or every fixture reads as
    # untracked on Windows.
    on_disk = {PurePath(os.path.relpath(os.path.join(root, name),
                                        _REPO_ROOT)).as_posix()
               for root, _dirs, names in os.walk(FIXTURES)
               for name in names if name.endswith(('.yaml', '.yml'))}
    assert on_disk, 'no fixture namelists at all'

    if not os.path.isdir(os.path.join(_REPO_ROOT, '.git')):
        return                      # a source tarball; the check above stands
    try:
        listed = subprocess.run(
            ['git', 'ls-files', '--', 'Validazioni/fixtures'],
            cwd=_REPO_ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return                      # no usable git binary
    if listed.returncode != 0:
        return

    untracked = on_disk - set(listed.stdout.split())
    assert not untracked, (
        'fixture namelist(s) not in git, so a fresh clone would not have them: '
        f'{sorted(untracked)}')
