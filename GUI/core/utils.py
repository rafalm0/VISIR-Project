"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
import shutil
import time
import datetime
import streamlit as st
from Utilita.pathDefinition import get_path
import pandas as pd
import numpy as np
import plotly.graph_objs as go


# Load data from CSV file
@st.cache_data
def load_data():
    basepath = get_path('data')
    df = pd.read_csv(f'{basepath}/harbours/harbours_DB.csv')
    lon_mask = df.lon > 180
    df.loc[lon_mask, 'lon'] = df.lon[lon_mask] % 180 - 180
    xlm, ylm = (110, -100), (13.9, 62.1)
    subdf = df#[((df.lon>110) | (df.lon < -100)) & (df.lat > 13.9) & (df.lat < 55)]
    subdf = subdf.sort_values(by='name_HR', ascending=True)
    return subdf

lon_pm180 = lambda lon_in: lon_in if lon_in <= 180 else -180 + (lon_in % 180)

def rnum(n, ndec=2):
    return np.round(n, ndec)


def _basemap_style():
    """The `basemap` block of `GUI/core/map_style.yaml`, defaults merged in.

    Read through `GUI/core/style.py` rather than with `yaml.safe_load` here, so
    a missing or broken file falls back to `style.DEFAULTS` instead of stopping
    the app.
    """
    try:
        from GUI.core.style import load_style

        return load_style().get('basemap') or {}
    except Exception:
        return {}




def harbour_label(code, name):
    """`[ITPTO] Porto Torres` -- one string that is searchable both ways.

    This label IS the search. Streamlit's selectbox filters its options by
    substring in the browser, on every keystroke and with no rerun, so putting
    the code in the label is the whole of "find a port by its code" -- and it
    is the only search on this page that can be live. `st.text_input` commits
    on Enter or on blur (its `onChange` only marks the widget dirty), so a
    server-side search box is always a keypress behind.
    """
    return f'[{code}] {name}'


#: Longitude offsets at which the sea rectangle is repeated. Mapbox draws a
#: copy of the world either side of the one you are looking at, so a single
#: -180..180 rectangle leaves those copies white as soon as you pan across the
#: antimeridian -- which the Pacific harbours make easy to do.
_WORLD_COPIES = (-360.0, 0.0, 360.0)


def _sea_layer(ocean):
    """A layer that paints the sea, under everything else.

    `mapbox_style="white-bg"` is the only built-in that asks for no tile
    server, and its background is white -- which reads as land, not sea, once
    a coastline is drawn over it. There is no built-in "coloured-bg", so the
    sea is drawn: one rectangle, per world copy, below the land.

    Deliberately a geojson layer rather than a Mapbox style OBJECT with a
    `background` layer. The style object is the tidier answer and plotly does
    pass a plain dict straight to mapbox-gl, but it is a mechanism this app
    has never used, it renders inside a third-party component nobody here can
    step through, and if mapbox-gl rejects it the whole canvas goes -- taking
    the markers and every click with it. A geojson fill layer is what already
    draws the land, so it is known to work in exactly this bundle.
    """
    return {'sourcetype': 'geojson', 'below': 'traces', 'type': 'fill',
            'color': ocean,
            'source': {'type': 'FeatureCollection', 'features': [
                {'type': 'Feature', 'properties': {},
                 'geometry': {'type': 'Polygon', 'coordinates': [[
                     [-180.0 + shift, -90.0], [180.0 + shift, -90.0],
                     [180.0 + shift, 90.0], [-180.0 + shift, 90.0],
                     [-180.0 + shift, -90.0]]]}}
                for shift in _WORLD_COPIES]}}


#: The view the map OPENS at. It is declared identically on every rerun and
#: never recomputed, and that is what lets the user keep their own zoom:
#: `plotly_events` is given a stable `key`, so the figure is updated in place
#: rather than re-mounted, and plotly only moves the camera when the declared
#: centre or zoom actually differs from the last render. Framing the map on
#: whatever was just picked would move it on every selection -- which is the
#: opposite of leaving the user where they were.
OPENING_VIEW = {'lat': 25.5, 'lon': 0.0, 'zoom': 0.6}


@st.cache_data(show_spinner=False)
def world_land_layer():
    """`(mapbox layers, note)` drawing the world's coastline from disk.

    Returned as plotly `layout.mapbox.layers` entries, which is how a mapbox
    figure shows geometry without a tile server. The shapefile is the one
    `_a_Grafi` and `_e_Visualizzazioni` already use, read and simplified by
    `GUI/core/basemap.py`.

    `vertex_budget` is passed explicitly and is much larger than
    `basemap.MAX_VERTICES`: that default is sized for a map drawn once at its
    own domain's scale, and this one is the whole world with a port at the far
    end of a zoom. A plotly layer is static, so whatever detail is left out
    here can never come back -- see the table in `GUI/core/map_style.yaml`.

    Never raises and never blocks: `land_geojson` returns an empty `Land` with
    a note when `__data/shoreline/` or geopandas is absent, and the map is then
    what it was before -- markers on a plain background, but still usable.
    """
    try:
        from GUI.core.basemap import land_geojson
    except Exception as exc:
        return [], f'no coastline drawn ({exc})'

    settings = _basemap_style()
    land = land_geojson(settings.get('shoreline',
                                     'shoreline/ne_10m_land/ne_10m_land.shp'),
                        (-89.0, 89.0, -180.0, 180.0),
                        simplify=float(settings.get('simplify', 0.005) or 0.0),
                        pad=0.0,
                        max_vertices=int(settings.get('vertex_budget', 40000)))
    if not land:
        return [], land.note
    # ONE layer, filled and outlined, not a `fill` layer plus a `line` layer
    # over the same geometry: `source` is serialised into the figure once per
    # layer, so two layers put the whole coastline on the wire twice -- 1.4 MB
    # per rerun at the detail configured above, against 0.7 MB for this.
    return [
        {'sourcetype': 'geojson', 'source': land.geojson, 'below': 'traces',
         'type': 'fill', 'color': settings.get('land', '#3a4048'),
         'fill': {'outlinecolor': settings.get('land_edge', '#7f8c99')}},
    ], ''


#: The three marker traces, in the order `show_map_plotly` adds them. A click
#: arrives from `plotly_events` as a `curveNumber` plus a `pointIndex`, so the
#: page can only turn one back into a harbour if the order is fixed -- which is
#: why all three are added even when empty. They used to be added only when
#: non-empty, and the page compensated with `idx = pidx if cidx == 0 else ...`,
#: which was already wrong for one of the two traces and would have been wrong
#: for all three.
TRACE_ALL, TRACE_FOCUS, TRACE_SELECTED = 0, 1, 2


def _marker_text(frame):
    """Hover text, one entry per row of `frame`."""
    return [f'[{hc}] {nn}<br>({rnum(la)}˚N, {rnum(lon_pm180(lo))}˚E)'
            for nn, hc, la, lo in
            zip(frame.name_HR, frame.harb_code, frame.lat, frame.lon)]


def show_map_plotly(fig, lat1, lon1, lat2, lon2, ports_data=[],
                    selected_port_data=[], selected_port_data_idx=[],
                    focus_idx=(), routes_dir='', use_curr=False):
    """Draw the harbour map: every port, the selection, the port just picked.

    `focus_idx` holds POSITIONS in `ports_data` -- in practice none or one,
    the port just picked from the dropdown. It is drawn magenta over the
    orange so a new arrival is findable among a dozen already-chosen ports.
    It does NOT move the map: see `OPENING_VIEW`.
    """
    settings = _basemap_style()

    if len(ports_data) > 0:
        ports_data.loc[ports_data.lon < 0, 'lon'] = \
            ports_data.loc[ports_data.lon < 0, 'lon'] % 180 + 180
        df = ports_data
    else:
        df = pd.DataFrame(columns=['lon', 'lat', 'name_HR', 'harb_code'])

    # TRACE_ALL -- every port in the database.
    fig.add_trace(go.Scattermapbox(
        mode="markers",
        lon=df.lon, lat=df.lat,
        marker=dict(size=8, color=settings.get('harbour', '#8b98a5')),
        hoverinfo="text", text=_marker_text(df), showlegend=False,
    ))

    # TRACE_FOCUS -- the port just picked, over the top of everything else.
    focused = df.iloc[list(focus_idx)] if len(df) and len(focus_idx) else df.iloc[:0]
    fig.add_trace(go.Scattermapbox(
        mode="markers",
        lon=focused.lon, lat=focused.lat,
        marker=dict(size=13, color=settings.get('harbour_focus', '#d41159')),
        hoverinfo="text", text=_marker_text(focused), showlegend=False,
    ))

    # TRACE_SELECTED -- the ports already in the list, on top of everything.
    if len(selected_port_data) > 0:
        chosen = pd.DataFrame(selected_port_data)
        chosen.loc[chosen['Longitude'] < 0, 'Longitude'] = \
            chosen.loc[chosen['Longitude'] < 0, 'Longitude'] % 180 + 180
        sel_lon, sel_lat = chosen['Longitude'], chosen['Latitude']
        sel_text = [f'[{hc}] {nn}<br>({rnum(la)}˚N, {rnum(lon_pm180(lo))}˚E)'
                    for nn, hc, la, lo in zip(chosen['Port name'], chosen['Port code'],
                                              chosen['Latitude'], chosen['Longitude'])]
    else:
        sel_lon, sel_lat, sel_text = [], [], []
    fig.add_trace(go.Scattermapbox(
        mode="markers",
        lon=sel_lon, lat=sel_lat,
        marker=dict(size=10, color=settings.get('harbour_selected', '#f39c12')),
        hoverinfo="text", text=sel_text, showlegend=False,
    ))

    # `white-bg` asks for no tile server; the sea and then the land are drawn
    # over it, in that order, because layers paint in array order.
    land_layers, land_note = world_land_layer()
    ocean = settings.get('ocean', '#1b2530')
    fig.update_layout(
        mapbox_style='white-bg',
        mapbox_layers=[_sea_layer(ocean)] + list(land_layers),
        mapbox_zoom=OPENING_VIEW['zoom'],
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        mapbox_center={"lat": OPENING_VIEW['lat'], "lon": OPENING_VIEW['lon']},
        paper_bgcolor=ocean,
    )
    if land_note:
        st.caption(land_note)
    return fig
