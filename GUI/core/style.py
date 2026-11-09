"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Map appearance, read from `GUI/core/map_style.yaml`.

Which land and sea the harbour map draws comes from here, so changing how it
looks never means editing Python. The file is merged over the defaults below
key by key, at any depth: a user file that sets only `basemap.land` keeps every
other default, and a missing or unreadable file leaves the GUI fully working on
the defaults alone.

`DEFAULTS` still declares the `editor`, `isolines` and `routes` blocks although
nothing reads them since the v7 release withdrew the front ends that did -- see
the notes at the foot of `GUI/core/map_style.yaml`, and keep the two in step, which
`Validazioni/test_gui_basemap.py` asserts.

Front-end-free on purpose -- the caller owns the caching, and the tests read
this without a runtime.
"""

from __future__ import annotations

import os
from typing import Any, Mapping

__all__ = ['DEFAULTS', 'STYLE_FILE', 'load_style', 'merge', 'rgba',
           'route_style']

#: The file the user edits. Shipped with the repository, beside this module.
STYLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'map_style.yaml')

DEFAULTS: dict[str, Any] = {
    'basemap': {
        'tiles': 'none',
        'shoreline': 'shoreline/ne_10m_land/ne_10m_land.shp',
        'land': '#3a4048',
        'land_edge': '#7f8c99',
        'ocean': '#1b2530',
        'simplify': 0.005,
        'vertex_budget': 40000,
        'harbour': '#8b98a5',
        'harbour_focus': '#d41159',
        'harbour_selected': '#f39c12',
    },
    'editor': {
        'own_box': '#2ecc71',
        'own_box_fill': 0.12,
        'graph_box': '#2193b0',
        'graph_box_fill': 0.10,
        'forbidden': '#e74c3c',
        'forbidden_fill': 0.30,
        'departure': '#f39c12',
        'arrival': '#2c3e50',
        'waypoint': '#2193b0',
        'grid': '#9fb3c8',
        'grid_opacity': 0.35,
        'grid_radius': 1.2,
        'grid_max_nodes': 2000,
    },
    'isolines': {
        'show': True,
        'labels': True,
        'opacity': 0.5,
        'weight': 1.2,
        'size': 11,
        'halo': '#10161f',
    },
    'routes': {
        'dist': {'colour': '#1E90FF', 'dash': '1, 6', 'plotly_dash': 'dot',
                 'label': 'Least distance (GDT)'},
        'time': {'colour': '#FF0000', 'dash': '10, 6', 'plotly_dash': 'dash',
                 'label': 'Least duration'},
        'CO2t': {'colour': '#008000', 'dash': '', 'plotly_dash': 'solid',
                 'label': 'Least CO2'},
    },
}


def merge(base: Mapping[str, Any], override: Any) -> dict:
    """`override` laid over `base`, recursively; `base` is never mutated.

    A key the user did not write keeps its default, at any depth -- which is
    what lets `map_style.yaml` be trimmed down to the one line someone wanted
    to change.
    """
    out = {key: dict(value) if isinstance(value, dict) else value
           for key, value in base.items()}
    if not isinstance(override, Mapping):
        return out
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = merge(out[key], value)
        elif value is not None:
            out[key] = value
    return out


def load_style(path: str | None = None) -> dict:
    """The merged style. Never raises: a broken file falls back to `DEFAULTS`.

    Falling back rather than reporting is deliberate. This decides what colour
    a rectangle is; a typo in it must not be able to stop the GUI from opening,
    and the user can see the colours did not change.
    """
    target = STYLE_FILE if path is None else path
    try:
        import yaml

        with open(target, encoding='utf-8') as handle:
            written = yaml.safe_load(handle)
    except Exception:
        return merge(DEFAULTS, {})
    return merge(DEFAULTS, written)


def _to_rgb(colour: str) -> tuple[int, int, int] | None:
    value = str(colour or '').strip().lstrip('#')
    if len(value) == 3 and all(c in '0123456789abcdefABCDEF' for c in value):
        value = ''.join(c * 2 for c in value)
    if len(value) == 6:
        try:
            return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))   # type: ignore[return-value]
        except ValueError:
            return None
    return None


def rgba(colour: str, alpha: float) -> str:
    """`'#2ecc71', 0.12` -> `'rgba(46, 204, 113, 0.12)'`; passes through the rest."""
    rgb = _to_rgb(colour)
    if rgb is None:
        return str(colour)
    return f'rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {alpha})'


def route_style(style: Mapping[str, Any], objective: str) -> dict:
    """The colour/dash/label for one objective, with a grey fallback."""
    routes = style.get('routes') or {}
    entry = routes.get(objective)
    if not isinstance(entry, Mapping):
        return {'colour': '#888888', 'dash': '', 'plotly_dash': 'solid',
                'label': str(objective)}
    return {'colour': entry.get('colour', '#888888'),
            'dash': entry.get('dash', ''),
            'plotly_dash': entry.get('plotly_dash', 'solid'),
            'label': entry.get('label', str(objective))}
