"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

End-to-end smoke tests for `GUI/core/HarbourSelection.py`, driven through Streamlit's
own `AppTest` harness -- no browser, no server.

The failure these pin: the dropdown's add-a-harbour logic used to run in the
script body, gated by a `first_start` flag that a `st.rerun()` was supposed to
reset. Because `RerunException` derives from `BaseException`, the reset line sat
behind the rerun and never executed, so *every* later rerun -- notably the one
the map's double-click branch fires -- re-processed the selectbox's stale value
and toasted `'<earlier port> already selected!'` while a different port was
being added. The logic now lives in the selectbox's `on_change` callback, which
Streamlit runs only when the widget actually changes.

`plotly_events` is a third-party component, so AppTest cannot deliver a real
map click; `_add_as_the_click_branch_does` reproduces the state mutation that
branch performs.

The page also carries a free-text search box above the dropdown, and the two
are not interchangeable: a selectbox filters its own options as the user types
but never reports the text, so the map cannot know what to light up. The text
box is what makes the magenta match layer possible, and it is why the dropdown
options are `[CODE] Name` -- one string that is searchable by either.
"""

import json
import os

import pytest

streamlit_testing = pytest.importorskip('streamlit.testing.v1',
                                        reason='streamlit.testing.v1 needs streamlit >= 1.28')
AppTest = streamlit_testing.AppTest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(REPO_ROOT, 'GUI', 'core', 'HarbourSelection.py')

# No sys.path surgery here on purpose: the page reaches its helpers as
# `GUI.core.utils`, the same absolute name these tests use, so AppTest and
# `streamlit run` load ONE module object rather than two.


def _run(timeout: int = 120):
    """Render the page and assert it came up clean."""
    app = AppTest.from_file(PAGE, default_timeout=timeout).run()
    assert not app.exception, f'first render raised: {app.exception}'
    return app


def _pick(app, label: str):
    """Choose `label` in the harbour dropdown, as a user would."""
    app.selectbox(key='harbour_select').set_value(label).run()
    assert not app.exception, f'picking {label} raised: {app.exception}'
    return app


def _name_of(label: str) -> str:
    """`'[ITPTO] Porto Torres'` -> `'Porto Torres'`."""
    return label.split('] ', 1)[1]


def _toasts(app):
    return [t.value for t in app.toast]


def _rows_of(frame, code):
    """Positions of the ports whose code is `code` -- test-side only.

    Production has no matcher any more: the browser filters the dropdown and
    the page only ever focuses the ONE row the user picked.
    """
    return list(frame.reset_index(drop=True).index[frame['harb_code'].values == code])


def load_data_frame():
    """The harbour table, read the way `utils.load_data` reads it.

    `load_data` is `@st.cache_data`, which needs a runtime; calling it outside
    one warns on every invocation. The read itself is three lines.
    """
    import pandas as pd

    from Utilita.pathDefinition import get_path

    frame = pd.read_csv(f"{get_path('data')}/harbours/harbours_DB.csv")
    lon_mask = frame.lon > 180
    frame.loc[lon_mask, 'lon'] = frame.lon[lon_mask] % 180 - 180
    return frame.sort_values(by='name_HR', ascending=True)


def _add_as_the_click_branch_does(app, label: str):
    """Append `label`'s port to the selection the way a map double-click does.

    The double-click branch appends to both session-state lists and reruns; the
    lat/lon it stores only feed the map, so a stub is enough here.
    """
    idx = app.selectbox(key='harbour_select').options.index(label)
    app.session_state.selected_points_idx.append(idx)
    app.session_state.selected_points.append(
        {"Latitude": 0.0, "Longitude": 0.0, "Port name": _name_of(label),
         "Port code": 'stub'})
    app.run()
    assert not app.exception, f'the rerun after adding {label} raised: {app.exception}'
    return app


def test_page_renders_with_an_empty_selection():
    app = _run()
    dropdown = app.selectbox(key='harbour_select')
    assert dropdown.value is None
    assert len(dropdown.options) > 1000          # the whole harbours DB
    assert app.session_state.selected_points == []
    assert _toasts(app) == []


def test_dropdown_adds_the_picked_harbour():
    app = _run()
    first = app.selectbox(key='harbour_select').options[0]
    _pick(app, first)
    assert [p['Port name'] for p in app.session_state.selected_points] == [_name_of(first)]
    assert _toasts(app) == []


def test_an_unrelated_rerun_does_not_retoast_the_dropdown_choice():
    """The reported bug: a double-click added its port but toasted the first one."""
    app = _run()
    options = app.selectbox(key='harbour_select').options
    picked, clicked = options[0], options[7]

    _pick(app, picked)
    _add_as_the_click_branch_does(app, clicked)

    assert _toasts(app) == [], f'stale dropdown value re-toasted: {_toasts(app)}'
    assert ([p['Port name'] for p in app.session_state.selected_points]
            == [_name_of(picked), _name_of(clicked)])

    # Still quiet on any number of further reruns.
    app.run()
    assert _toasts(app) == []
    assert len(app.session_state.selected_points) == 2


def test_repicking_an_already_selected_harbour_toasts_that_harbour():
    """The toast itself must keep working -- and name the right port."""
    app = _run()
    options = app.selectbox(key='harbour_select').options
    first, second = options[0], options[1]

    _pick(app, first)
    _pick(app, second)
    _pick(app, first)

    assert any(first in t for t in _toasts(app)), _toasts(app)
    assert len(app.session_state.selected_points) == 2


def test_empty_list_button_clears_the_selection():
    app = _run()
    _pick(app, app.selectbox(key='harbour_select').options[0])
    assert len(app.session_state.selected_points) == 1

    app.button[0].click().run()
    assert not app.exception
    assert app.session_state.selected_points == []
    assert app.session_state.selected_points_idx == []


# --------------------------------------------------------------------------- #
# The map asks for no tiles
# --------------------------------------------------------------------------- #

def test_the_harbour_map_draws_its_own_land_and_fetches_no_tiles():
    """`mapbox_style` was "open-street-map", i.e. OSM raster tiles.

    With no network that map was markers on blank grey: plotly.js ships inside
    the `streamlit_plotly_events` bundle, but the *tiles* are fetched per pan
    from `tile.openstreetmap.org`. `white-bg` asks for none, and both the sea
    and the land are drawn from geometry instead.
    """
    import plotly.graph_objs as go
    from GUI.core import utils

    figure = utils.show_map_plotly(go.Figure(), 30.0, 10.0, 45.0, 20.0)
    assert figure.layout.mapbox.style == 'white-bg'

    layers = list(figure.layout.mapbox.layers or ())
    # Sea first, land over it: layers paint in array order. The land is ONE
    # layer, filled and outlined -- two layers over the same geometry put the
    # whole coastline on the wire twice.
    assert layers[0].sourcetype == 'geojson', 'the sea must be drawn, not fetched'
    if utils.world_land_layer()[0]:            # no shapefile in a fresh clone
        assert [layer.type for layer in layers] == ['fill', 'fill']
        assert layers[1].source['type'] == 'FeatureCollection'
        assert layers[1].source['features']
    else:
        assert len(layers) == 1, 'the sea is drawn even with no shapefile'



def test_the_sea_is_not_white():
    """The sea is the configured ocean colour, not plotly's white background.

    `white-bg` left it white, so the coastline enclosed white on white and the
    map read as one flat sheet with lines drawn on it. There is no built-in
    coloured background, so the sea is a drawn layer under the land.
    """
    import plotly.graph_objs as go
    from GUI.core import utils

    from GUI.core.style import load_style

    ocean = load_style()['basemap']['ocean']
    figure = utils.show_map_plotly(go.Figure(), 30.0, 10.0, 45.0, 20.0)
    sea = list(figure.layout.mapbox.layers)[0]
    assert sea.color == ocean
    assert figure.layout.paper_bgcolor == ocean, 'the margin must match the sea'

    # One rectangle per world copy: mapbox draws a copy of the world either
    # side of the one on screen, and a single -180..180 sheet leaves those
    # white the moment the user pans across the antimeridian -- which the
    # Pacific harbours make easy to do.
    lons = [point[0]
            for feature in sea.source['features']
            for ring in feature['geometry']['coordinates']
            for point in ring]
    assert min(lons) <= -360.0 and max(lons) >= 360.0, (min(lons), max(lons))



def test_the_harbour_map_takes_its_colours_from_map_style_yaml():
    """One style file, so the map and the YAML cannot disagree about the sea."""
    from GUI.core import utils

    from GUI.core.style import load_style

    layers, _note = utils.world_land_layer()
    if not layers:
        return                                        # no shapefile, nothing to compare
    # `world_land_layer` is the LAND alone; the map adds the sea under it.
    basemap = load_style()['basemap']
    assert layers[0]['color'] == basemap['land']
    assert layers[0]['fill']['outlinecolor'] == basemap['land_edge']


def test_the_coastline_is_fine_enough_to_zoom_into():
    """The shipped budget must actually be reaching the browser.

    This map is the whole world and is zoomed to a single port, and a plotly
    layer is static -- so the vertex count decided here is the most detail the
    map will ever have. It was 2999 vertices for the whole planet, at which
    Elba, Ischia and most of the Aegean simply are not drawn.

    Asserted as a band, not a number: the point is that the budget is being
    honoured, and a change to `simplify` is allowed to move the figure.
    """
    from GUI.core import utils

    from GUI.core.style import load_style

    layers, _note = utils.world_land_layer()
    if not layers:
        return                                        # no shapefile
    vertices = sum(len(ring)
                   for feature in layers[0]['source']['features']
                   for polygon in feature['geometry']['coordinates']
                   for ring in polygon)
    budget = load_style()['basemap']['vertex_budget']
    assert 10000 < vertices <= budget, (
        f'{vertices} vertices against a budget of {budget}: either the budget '
        f'is coarsening the coastline away, or `simplify` is now too fine')


# --------------------------------------------------------------------------- #
# Searching by code as well as by name, and what the map does with it
# --------------------------------------------------------------------------- #

def test_a_harbour_label_carries_the_code_and_the_name():
    from GUI.core import utils

    assert utils.harbour_label('ITPTO', 'Porto Torres') == '[ITPTO] Porto Torres'


def test_the_focused_port_is_drawn_magenta_in_its_own_trace():
    """Three traces, always, in `utils.TRACE_*` order.

    A click comes back as a `curveNumber` and a `pointIndex`, so the page can
    only turn one into a harbour if the trace order does not depend on which
    lists happen to be empty.
    """
    import plotly.graph_objs as go
    from GUI.core import utils

    from GUI.core.style import load_style

    frame = load_data_frame()
    rows = _rows_of(frame, 'ITPTO')
    figure = utils.show_map_plotly(go.Figure(), 0, 0, 0, 0,
                                   ports_data=frame, focus_idx=rows)

    assert len(figure.data) == 3, 'the trace order must not depend on the data'
    basemap = load_style()['basemap']
    assert figure.data[utils.TRACE_ALL].marker.color == basemap['harbour']
    assert figure.data[utils.TRACE_FOCUS].marker.color == basemap['harbour_focus']
    assert figure.data[utils.TRACE_SELECTED].marker.color == basemap['harbour_selected']

    focus = figure.data[utils.TRACE_FOCUS]
    assert len(focus.lon) == len(rows) == 1
    assert 'ITPTO' in focus.text[0]
    assert len(figure.data[utils.TRACE_ALL].lon) == len(frame), 'every port stays drawn'


def test_the_dropdown_offers_every_port_for_the_browser_to_filter():
    """The whole database is sent, and the browser narrows it as you type.

    That is what makes the search live: the filtering never reaches Python.
    The server's job is only to label each option so that a code matches as
    readily as a name -- which `test_a_harbour_label_carries_the_code_and_the_name`
    pins and `test_a_port_can_be_found_by_its_code` checks against real data.
    """
    app = _run()
    options = app.selectbox(key='harbour_select').options
    assert len(options) > 1000
    assert all(o.startswith('[') and '] ' in o for o in options[:50]), options[:3]


def test_a_port_can_be_found_by_its_code():
    """The substring the browser matches on has to contain the code."""
    app = _run()
    options = app.selectbox(key='harbour_select').options
    hits = [o for o in options if 'ITPTO' in o]
    assert hits == ['[ITPTO] Porto Torres'], hits


def test_picking_a_port_focuses_it_and_takes_the_map_there():
    """Picking is what the map follows, now that typing never reaches Python."""
    app = _run()
    _pick(app, '[ITPTO] Porto Torres')
    assert [p['Port code'] for p in app.session_state.selected_points] == ['ITPTO']

    row = app.session_state.focus_row
    assert row is not None
    frame = load_data_frame()
    assert frame.iloc[row]['harb_code'] == 'ITPTO'


# --------------------------------------------------------------------------- #
# The map's click, which nothing used to cover at all
#
# `plotly_events` is a third-party component and AppTest cannot render it, so
# the whole click branch went untested -- which is how an infinite rerun loop
# got as far as a user. Stubbing the component closes that.
#
# The click is delivered the way the real component delivers it: by leaving a
# JSON string under its own key in session state. The page reads it there,
# before it draws anything, and NOT from what `plotly_events` returns -- which
# is the whole reason a click no longer costs two renders. The seeded value is
# STICKY on purpose: the real component is keyed, so it never re-mounts and
# keeps handing back the last click it saw. Every test below depends on that
# being modelled honestly, because it is what `suppress_click` exists for.
#
# The stub also counts renders, which is what `test_a_click_costs_one_render`
# reads.
# --------------------------------------------------------------------------- #

MAP_KEY = 'harbour_map'


@pytest.fixture
def clicking(monkeypatch):
    """Drive the page's click branch with a stubbed, counting `plotly_events`."""
    import streamlit_plotly_events

    renders = {'n': 0}

    def _stub(fig, **kw):
        renders['n'] += 1
        return []

    monkeypatch.setattr(streamlit_plotly_events, 'plotly_events', _stub,
                        raising=True)

    class Clicker:
        def __init__(self):
            self.app = _run(timeout=60)

        def _run_clean(self):
            self.app.run()
            assert not self.app.exception, self.app.exception
            return self.app

        def click(self, curve, point):
            """One click on a marker: one component value, one rerun."""
            self.app.session_state[MAP_KEY] = json.dumps(
                [{'curveNumber': curve, 'pointIndex': point}])
            return self._run_clean()

        def rerun(self):
            """A rerun with the component still holding the same click."""
            return self._run_clean()

        @property
        def renders(self):
            return renders['n']

        def reset_renders(self):
            renders['n'] = 0

        @property
        def app_state(self):
            return self.app.session_state

        @property
        def codes(self):
            return [p['Port code'] for p in self.app.session_state.selected_points]

    return Clicker()


def test_a_click_on_the_map_adds_the_port(clicking):
    clicking.click(0, 5)
    assert len(clicking.codes) == 1


def test_clicking_a_chosen_port_removes_it_again(clicking):
    """Add and remove, which is the only way to undo a single port.

    Single click, because a double-click is mapbox's own zoom gesture and
    plotly cannot disable it -- selecting and zooming fought each other.
    """
    clicking.click(0, 5)
    added = clicking.codes
    assert len(added) == 1

    clicking.click(0, 5)
    assert clicking.codes == [], f'{added} should have been removed again'


def test_a_chosen_port_can_be_removed_by_clicking_its_own_marker(clicking):
    """The orange trace is a different `curveNumber`, and must also toggle."""
    from GUI.core.utils import TRACE_SELECTED

    clicking.click(0, 5)
    assert len(clicking.codes) == 1

    clicking.click(TRACE_SELECTED, 0)
    assert clicking.codes == []


def test_a_click_costs_one_render_like_the_dropdown(clicking):
    """The map must not be rebuilt twice for one click. This IS the bug.

    Adding a port from the search bar never reloaded the map and clicking one
    always did, and the asymmetry was entirely this: the dropdown's callback
    runs BEFORE the script body, so one pass drew the page already showing the
    new port, whereas the click was read from `plotly_events`'s return value
    -- which only exists once the map has been rendered -- so the page had to
    throw that render away and go round again. Two renders, and the whole
    figure (~1 MB of markers and coastline) serialised and sent twice.

    Both paths now cost exactly one render, which is what this measures.
    """
    clicking.reset_renders()
    clicking.app.selectbox(key='harbour_select').set_value('[ITPTO] Porto Torres').run()
    assert not clicking.app.exception, clicking.app.exception
    from_dropdown = clicking.renders
    assert from_dropdown == 1, f'dropdown add took {from_dropdown} renders'

    clicking.reset_renders()
    clicking.click(0, 5)
    from_click = clicking.renders
    assert from_click == 1, (
        f'a map click took {from_click} renders against the dropdown\'s '
        f'{from_dropdown} -- the page is rendering stale and re-running')


def test_the_page_never_reruns_itself(clicking):
    """No `st.rerun()` anywhere: it is what the second render was.

    Pinned as source text because the cost is invisible from the outside --
    the page still works with a self-rerun, it just does everything twice.
    Both controls that change the selection without a click (the dropdown and
    Empty list) are callbacks, which Streamlit runs before the script body, so
    neither needs one either.
    """
    page = open(PAGE, encoding='utf-8').read()
    assert 'st.rerun()' not in page, (
        'a self-rerun is back: one interaction now costs two full renders of '
        'a ~1 MB figure')


def test_the_held_click_is_read_from_session_state_not_the_return_value(clicking):
    """Reading it back from `plotly_events` is what forced the second render.

    The stub returns `[]` always, so nothing but the session-state read can
    make this click land.
    """
    clicking.click(0, 5)
    assert len(clicking.codes) == 1, (
        'the click did not land: the page is no longer reading '
        f'session_state[{MAP_KEY!r}]')
    assert clicking.app_state.suppress_click is False, 'flag was not consumed'


def test_picking_from_the_dropdown_does_not_act_on_the_held_click(clicking):
    """The misfire a single-click toggle makes possible, and easy to hit.

    The map keeps reporting the last marker clicked. A rerun caused by the
    dropdown would otherwise read it as a fresh click and silently un-choose
    the port the user clicked a moment ago.
    """
    clicking.click(0, 5)
    chosen = clicking.codes
    assert len(chosen) == 1

    clicking.app.selectbox(key='harbour_select').set_value('[ITPTO] Porto Torres').run()
    assert not clicking.app.exception, clicking.app.exception

    assert clicking.codes == chosen + ['ITPTO'], (
        f'the held click was acted on again: {clicking.codes}')


def test_emptying_the_list_does_not_act_on_the_held_click(clicking):
    """Same hazard, via the other control that reruns the page."""
    clicking.click(0, 5)
    assert len(clicking.codes) == 1

    clicking.app.button[0].click().run()
    assert not clicking.app.exception, clicking.app.exception
    assert clicking.codes == [], 'the held click survived Empty list and re-added'

    # Deliberately no bare `rerun()` here. Streamlit reruns only on a widget
    # change or a component value, and both are covered -- the page itself no
    # longer reruns at all. A rerun with no cause is not a state this page can
    # reach. See the note on reconnects in the click branch for the one
    # exception, which cannot be closed without giving up the user's zoom.


def test_the_two_selection_lists_stay_parallel_through_a_removal(clicking):
    """`selected_points_idx` says which marker is which; the other feeds the
    table. Popping one without the other mislabels every later row."""
    clicking.click(0, 5)
    clicking.click(0, 9)
    clicking.click(0, 5)

    app = clicking.app
    assert len(app.session_state.selected_points) == 1
    assert len(app.session_state.selected_points_idx) == 1


# --------------------------------------------------------------------------- #
# The map must leave the user's own view alone
# --------------------------------------------------------------------------- #

def test_selecting_a_port_does_not_move_the_map():
    """The user zooms to find a port; selecting it must not undo that.

    The declared centre and zoom have to be IDENTICAL whatever is selected,
    because that is the only thing stopping plotly re-centring: it moves the
    camera when the declared view differs from the last render, and the
    component is keyed so there is no re-mount to hide it behind.
    """
    import plotly.graph_objs as go
    from GUI.core import utils

    empty = utils.show_map_plotly(go.Figure(), 0, 0, 0, 0,
                                  ports_data=load_data_frame(), focus_idx=[])
    chosen = utils.show_map_plotly(
        go.Figure(), 0, 0, 0, 0, ports_data=load_data_frame(), focus_idx=[7],
        selected_port_data=[{'Latitude': 40.8, 'Longitude': 8.4,
                             'Port name': 'x', 'Port code': 'y'}])

    assert empty.layout.mapbox.zoom == chosen.layout.mapbox.zoom
    assert empty.layout.mapbox.center.lat == chosen.layout.mapbox.center.lat
    assert empty.layout.mapbox.center.lon == chosen.layout.mapbox.center.lon
    assert chosen.layout.mapbox.zoom == utils.OPENING_VIEW['zoom']


def test_the_map_component_is_keyed_so_it_is_not_remounted():
    """The key is what preserves the zoom; losing it loses the user's view."""
    import re

    page = open(PAGE, encoding='utf-8').read()
    call = re.search(r'plotly_events\([^)]*\)', page, re.S)
    assert call, 'the map is no longer drawn by plotly_events?'
    assert 'key=' in call.group(0), call.group(0)
