"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os

rDir = os.path.abspath(os.path.join(os.getcwd(), os.pardir)) + '/'


def _resolve_repo_root():
    """Return the VISIR-2 repository root (the directory that contains
    `__data/`) with a trailing slash.

    Honours the historical sniff: prefer the current working directory if
    it already contains `__data/`; otherwise go one level up (for users
    running a module directly from inside its package directory, e.g.
    `python _a_Grafi/MAIN_Grafi.py`).
    """
    root = os.path.abspath(os.getcwd()) + '/'
    if not os.path.exists(root + '__data'):
        root = os.path.abspath(os.path.join(os.getcwd(), os.pardir)) + '/'
    return root


def get_path(module, graph_name=None):
    rDir = _resolve_repo_root()
    product_dir = rDir + '__product/'
    graph_name = graph_name if graph_name is not None else ''
    cf = module.casefold()

    # ------------------------------------------------------------------ #
    # Order matters: a substring check `'namelist' in 'navi_namelist'`
    # is True, so the more-specific multi-word keys (E.7) must come
    # BEFORE the generic ones that they would otherwise mask.
    # ------------------------------------------------------------------ #

    # E.7 — the source-tree Navi/ directory that holds LUT/, AI_models/,
    # Bspline_models/. Distinct from `navi` (which still
    # returns the product-tree __product/Navi/). The eight historical
    # call sites that computed this via
    #     get_path('Navi').replace('__product/', '')
    # now use this key (the `.replace` hack broke if the repo root
    # itself happened to contain the substring '__product/').
    if 'navi_models' in cf or 'navi_source' in cf:
        return rDir + 'Navi/'
    # Companion: <root>/__namelist/Navi/ — used by Navi/bspline_identify.py
    # (was: get_path('Navi').replace('__product', '__namelist')).
    if 'navi_namelist' in cf:
        return rDir + '__namelist/Navi/'

    if 'namelist' in cf:
        return rDir + '__namelist/'
    if 'data' in cf:
        return rDir + '__data/'
    if 'coast' in cf:
        return rDir + '__data/coastline/'
    if 'harb' in cf:
        return rDir + '__data/harbours/'
    if 'docs' in cf:
        return rDir + 'Docs/'

    if 'graph' in cf:
        return product_dir + '_a_Grafi/'
    if 'navi' in cf:
        return product_dir + 'Navi/'
    if 'campi' in cf:
        return product_dir + '_b_Campi/%s/' % graph_name
    if 'pesi' in cf:
        return product_dir + '_c_Pesi/%s/' % graph_name
    if 'tracce' in cf:
        return product_dir + '_d_Tracce/%s/' % graph_name
    if 'visualizzazioni' in cf:
        return product_dir + '_e_Visualizzazioni/%s/' % graph_name
    if 'wave' in cf:
        return rDir + '__data/envFields/wave/'
    if 'curr' in cf:
        return rDir + '__data/envFields/current/'
    if 'wind' in cf:
        return rDir + '__data/envFields/wind/'
