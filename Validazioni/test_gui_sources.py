"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

The GUI must keep working with the network cable out.

This is a property of the repository's source text, not of any one front end,
which is why it has outlived two of them. The harbour map draws its land from
the shoreline shapefile on disk and asks a tile server for nothing; the moment
somebody reaches for OSM tiles or a plotly `scattergeo` (which fetches
`world_50m.json` from `cdn.plot.ly`), the map goes blank on a machine with no
internet and nothing in Python notices.

The sweep still covers `.js`, `.html` and `.css` as well as `.py` and `.yaml`,
so a front end that grows those files again is covered from the first commit.

Two things are checked, and the second is what keeps the first honest: a
grep that cannot be made to fire proves nothing, so
`test_the_cdn_grep_would_actually_catch_one` feeds it a file it must reject.
"""

import ast
import os
import re


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI_DIR = os.path.join(REPO_ROOT, 'GUI')

#: Hosts that would put the GUI back on the network.
CDN_HOSTS = ('cdn.jsdelivr.net', 'cdnjs.cloudflare.com', 'code.jquery.com',
             'netdna.bootstrapcdn.com', 'tile.openstreetmap.org',
             'api.mapbox.com', 'cdn.plot.ly', 'd3js.org',
             'basemaps.cartocdn.com', 'unpkg.com', 'fonts.googleapis.com',
             'fonts.gstatic.com')

SOURCE_SUFFIXES = ('.py', '.yaml', '.js', '.html', '.css')

#: The only absolute URLs allowed to remain, and why. Neither is fetched by the
#: running GUI: both are text, one in a licence header and one in a message
#: telling the user where to go and download the shoreline by hand.
#:
#: The list is short on purpose. Whatever is added here has to be justified in
#: the comment beside it, because an entry is a hole in the grep above.
ALLOWED_URLS = {
    'https://www.gnu.org/licenses/',                   # the GPL header
    'https://www.naturalearthdata.com/downloads/',     # printed in the shoreline note
}


def _without_prose(path: str) -> str:
    """`path` with its comments and docstrings blanked out.

    Both are full of CDN host names on purpose -- they are the record of what
    the GUI used to fetch and why it stopped. Only *live* code is searched.
    Ordinary string literals are kept: a `<script src>` hidden in one is
    exactly the kind of regression this is looking for.
    """
    with open(path, encoding='utf-8') as handle:
        text = handle.read()

    if not path.endswith('.py'):
        text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)      # JS/CSS blocks
        return ''.join(re.sub(r'(^|\s)//.*$', ' ', line)
                       for line in text.splitlines(True))

    lines = text.splitlines(True)
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef,
                                 ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        first = (node.body or [None])[0]
        if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)):
            for index in range(first.lineno - 1, first.end_lineno):
                lines[index] = '\n'
    return ''.join(line.split('#', 1)[0] for line in lines)


def _gui_sources():
    for folder, _dirs, files in os.walk(GUI_DIR):
        if '__pycache__' in folder:
            continue
        for name in sorted(files):
            if name.endswith(SOURCE_SUFFIXES):
                yield os.path.join(folder, name)


def test_no_gui_source_file_names_a_cdn_host():
    """Catches a new map, chart or widget reintroducing a remote asset."""
    offenders = {}
    for path in _gui_sources():
        code = _without_prose(path)
        hit = [host for host in CDN_HOSTS if host in code]
        if hit:
            offenders[os.path.relpath(path, REPO_ROOT)] = hit
    assert not offenders, offenders


def test_the_only_absolute_urls_left_are_the_ones_that_are_allowed():
    """A whitelist, so a host nobody has thought of is caught too.

    `CDN_HOSTS` only knows the providers that have actually been used here.
    This one fires on any `http(s)://` in live code, which is the assertion
    that survives somebody choosing a new one.
    """
    found = {}
    for path in _gui_sources():
        for url in re.findall(r'https?://[^\s\'"`)>]+', _without_prose(path)):
            url = url.rstrip('.,;')
            if url in ALLOWED_URLS:
                continue
            found.setdefault(os.path.relpath(path, REPO_ROOT), []).append(url)
    assert not found, found


def test_the_cdn_grep_would_actually_catch_one(tmp_path):
    """A stripper that blanks too much would make the tests above vacuous."""
    live = tmp_path / 'live.py'
    live.write_text('"""A docstring naming cdn.jsdelivr.net."""\n'
                    '# and a comment naming cdn.plot.ly\n'
                    'URL = "https://api.mapbox.com/x"\n', encoding='utf-8')
    code = _without_prose(str(live))
    assert 'api.mapbox.com' in code
    assert 'cdn.jsdelivr.net' not in code and 'cdn.plot.ly' not in code

    script = tmp_path / 'live.js'
    script.write_text('/* a block comment naming unpkg.com */\n'
                      '// a line comment naming d3js.org\n'
                      'const SRC = "https://cdn.jsdelivr.net/x";\n',
                      encoding='utf-8')
    js = _without_prose(str(script))
    assert 'cdn.jsdelivr.net' in js
    assert 'unpkg.com' not in js and 'd3js.org' not in js


def test_every_gui_module_is_imported_under_one_absolute_name():
    """`GUI/core` must always be reached as `GUI.core.x`, never as `core.x`.

    Under `streamlit run` a bare sibling import creates a SECOND module object
    from the one the tests import, with its own caches and dataclasses that
    fail `isinstance` against each other. `core` is a far more collidable
    top-level name than the `namelist_results` it replaced, so the guard
    matters more now, not less.

    There is no exception any more. `HarbourSelection.py` used to be one --
    `streamlit run` puts the script's own directory on `sys.path`, so its
    `from utils import *` resolved -- but since the page moved into the package
    it says `from GUI.core.utils import *` like everything else. That is why
    `utils` and `HarbourSelection` are now themselves in `package_modules`: the
    directory `streamlit run` adds to `sys.path` is `GUI/core` itself, so every
    name in it is bare-importable and every one of them is a collision waiting
    to happen.
    """
    package_modules = {os.path.splitext(name)[0]
                       for name in os.listdir(os.path.join(GUI_DIR, 'core'))
                       if name.endswith('.py')}
    offenders = {}
    for path in _gui_sources():
        if not path.endswith('.py'):
            continue
        rel = os.path.relpath(path, REPO_ROOT)
        for node in ast.walk(ast.parse(open(path, encoding='utf-8').read())):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    offenders.setdefault(rel, []).append(f'relative level {node.level}')
                elif (node.module or '').split('.')[0] in package_modules:
                    offenders.setdefault(rel, []).append(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split('.')[0] in package_modules:
                        offenders.setdefault(rel, []).append(alias.name)
    assert not offenders, offenders
