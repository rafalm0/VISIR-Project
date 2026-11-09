"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


E.7 — unit tests for Utilita/pathDefinition.py.

Pin:
  * the new `navi_models` and `navi_namelist` keys (the centralised
    replacement for the historical `get_path('Navi').replace('__product/', '')`
    pattern),
  * the existing keys (`namelist`, `data`, `graph`, `navi`, `campi`,
    `pesi`, `tracce`, `visualizzazioni`, `coast`, `harb`, `docs`,
    `wave`, `curr`, `wind`) still return the expected sub-paths,
  * a grep-style guard test that no production file (excluding documented
    out-of-scope exclusions) reaches for the repo root via
    `.replace('__product/', '')` ever again.
"""
import os
import re
from pathlib import Path

import pytest

from Utilita.pathDefinition import _resolve_repo_root, get_path


REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Internal helper
# --------------------------------------------------------------------------- #


def test_resolve_repo_root_contains_data_dir():
    root = _resolve_repo_root()
    assert os.path.exists(root + '__data'), (
        f'_resolve_repo_root must point to a directory containing __data; got {root!r}'
    )


# --------------------------------------------------------------------------- #
# New keys
# --------------------------------------------------------------------------- #

def test_navi_models_points_to_source_tree():
    p = get_path('navi_models')
    # source tree, NOT __product/
    assert p.endswith('/Navi/')
    assert '__product' not in p


def test_navi_models_alias_navi_source():
    # `navi_source` is an alias of `navi_models`
    assert get_path('navi_source') == get_path('navi_models')


def test_navi_namelist_points_to_namelist_subdir():
    p = get_path('navi_namelist')
    assert p.endswith('/__namelist/Navi/')


def test_navi_models_and_navi_are_distinct():
    # `navi` (product) must NOT collide with `navi_models` (source).
    assert get_path('navi') != get_path('navi_models')
    assert '__product/Navi' in get_path('navi')
    assert '__product' not in get_path('navi_models')


# --------------------------------------------------------------------------- #
# Existing keys still work
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    'key, fragment',
    [
        ('namelist',         '/__namelist/'),
        ('data',             '/__data/'),
        ('coast',            '/__data/coastline/'),
        ('harb',             '/__data/harbours/'),
        ('docs',             '/Docs/'),
        ('graph',            '/__product/_a_Grafi/'),
        ('campi',            '/__product/_b_Campi/'),
        ('pesi',             '/__product/_c_Pesi/'),
        ('tracce',           '/__product/_d_Tracce/'),
        ('visualizzazioni',  '/__product/_e_Visualizzazioni/'),
        ('wave',             '/__data/envFields/wave/'),
        ('curr',             '/__data/envFields/current/'),
        ('wind',             '/__data/envFields/wind/'),
    ],
)
def test_get_path_existing_keys(key, fragment):
    # Use substring match because the product modules (campi/pesi/tracce/
    # visualizzazioni) append an empty `%s/` when graph_name is omitted,
    # resulting in a harmless trailing `//`. We don't change that
    # historical behaviour as part of E.7.
    p = get_path(key)
    assert fragment in p, f"get_path({key!r}) = {p!r}, expected fragment {fragment!r}"


def test_get_path_case_insensitive():
    assert get_path('NAMELIST') == get_path('namelist') == get_path('Namelist')


def test_get_path_graph_name_threaded():
    p_no = get_path('campi')
    p_yes = get_path('campi', graph_name='AdriaticSea_nu04_inv012_T07')
    assert p_yes.endswith('AdriaticSea_nu04_inv012_T07/')
    assert p_yes != p_no


# --------------------------------------------------------------------------- #
# Grep guard — no production code may reach for the repo root via .replace
# --------------------------------------------------------------------------- #

# Documented out-of-scope exclusions (see _dev_log_E7_human.md):
#   - Validazioni/job_dictionaries.py — string literals are Zenodo file names
#   - tests themselves
# (Navi/UniZD/, Utilita/outputDownload.py and Utilita/RegressionAnalysis.py were
#  removed for the v7 release, so they no longer need an exclusion.)
_GREP_EXCLUDED_DIRS = ()
_GREP_EXCLUDED_FILES = (
    'Utilita/pathDefinition.py',  # the canonical implementation + comments
    'Validazioni/job_dictionaries.py',
)
_REPLACE_PRODUCT_RE = re.compile(r"\.replace\(\s*['\"]__product")


def _python_sources_to_check():
    for path in REPO_ROOT.rglob('*.py'):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel.startswith('Validazioni/test_'):
            continue
        if any(rel.startswith(d) for d in _GREP_EXCLUDED_DIRS):
            continue
        if rel in _GREP_EXCLUDED_FILES:
            continue
        yield path


def test_no_production_file_uses_replace_product_hack():
    offenders = []
    for path in _python_sources_to_check():
        # encoding: the sources are UTF-8, and two of the swept files carry a
        # byte cp1252 cannot decode (`Docs/Manual/src/manual_markdown.py`'s
        # BULLET_GLYPH and `GUI/core/HarbourSelection.py`'s emoji), so the platform
        # default made this raise on Windows instead of grepping.
        text = path.read_text(encoding='utf-8')
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.lstrip()
            if stripped.startswith('#'):
                continue
            if _REPLACE_PRODUCT_RE.search(line):
                offenders.append(f'{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}')
    assert not offenders, (
        'Production code is bypassing pathDefinition via .replace("__product/", "...") — '
        'use get_path("navi_models") / get_path("navi_namelist") instead.\n  '
        + '\n  '.join(offenders)
    )
