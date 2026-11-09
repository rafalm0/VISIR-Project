"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from GUI.core.utils import *
from streamlit_plotly_events import plotly_events
import json

st.set_page_config(layout="wide")

# Initialize session state for the table of selected points
# Set whenever a rerun is NOT a fresh map click -- the dropdown's callback and
# the Empty-list button, which are the only other things on this page that can
# cause one. The map component keeps handing back the last click it saw, so
# without this the held click would be acted on again on each of those reruns.
# See the click branch.
if "suppress_click" not in st.session_state:
    st.session_state.suppress_click = False

# The port most recently added: drawn magenta over the orange and used to
# frame the map, so picking one out of 3288 actually takes you to it.
if "focus_row" not in st.session_state:
    st.session_state.focus_row = None

if "selected_points" not in st.session_state:
    st.session_state.selected_points = []
    st.session_state.selected_points_idx = []

st.markdown('## 🚢 Harbour selection')

# Load CSV data
data = load_data()

#: Label -> position in `data`, so the dropdown can show `[CODE] Name` while
#: the callback still gets the row. Built from `data` itself, never from the
#: filtered view, so a position means the same thing whatever is being shown.
LABELS = [harbour_label(code, name)
          for code, name in zip(data.harb_code, data.name_HR)]
ROW_OF_LABEL = {label: row for row, label in enumerate(LABELS)}

mcol1, mcol2 = st.columns([.6, .4])


def _append_row(row):
    """Put `data.iloc[row]` in the selection. Returns False if it was already in."""
    if row in st.session_state.selected_points_idx:
        return False
    datap = data.iloc[row]
    lat, lon = datap["lat"], datap["lon"]
    name, harb = datap["name_HR"], datap["harb_code"]
    if lat is None or lon is None or name is None:
        return False
    st.session_state.selected_points_idx.append(row)
    st.session_state.selected_points.append(
        {"Latitude": lat, "Longitude": lon, "Port name": name, "Port code": harb})
    st.session_state.focus_row = row
    return True


def _remove_row(row):
    """Take `data.iloc[row]` out of the selection. Returns False if it was not in.

    The two lists are index-parallel and are kept that way: `selected_points`
    feeds the table and `selected_points_idx` is what says which map marker is
    which, so dropping from one without the other silently mislabels every
    later row of the table.
    """
    if row not in st.session_state.selected_points_idx:
        return False
    at = st.session_state.selected_points_idx.index(row)
    st.session_state.selected_points_idx.pop(at)
    st.session_state.selected_points.pop(at)
    if st.session_state.focus_row == row:
        st.session_state.focus_row = None       # nothing left to point at
    return True


def _add_row(row):
    """The DROPDOWN's action: add, or say it is already there.

    Deliberately not a toggle. Picking a name from a list reads as "I want
    this one", so taking it away again would be a trap -- and the dropdown
    keeps its value across reruns, so the same pick can arrive twice without
    the user meaning anything by it.
    """
    if _append_row(row):
        return True
    datap = data.iloc[row]
    st.toast(f'[{datap["harb_code"]}] {datap["name_HR"]} already selected!')
    return False


def _toggle_row(row):
    """The MAP's action: a double-click adds a port, or removes it again.

    A toggle is right here and wrong on the dropdown: the marker under the
    cursor already shows its own state -- orange means chosen -- so the second
    double-click has an obvious meaning, and it is the only way to undo one
    port without emptying the whole list.
    """
    datap = data.iloc[row]
    if _remove_row(row):
        st.toast(f'[{datap["harb_code"]}] {datap["name_HR"]} removed')
        return True
    if _append_row(row):
        st.toast(f'[{datap["harb_code"]}] {datap["name_HR"]} added')
        return True
    return False


def add_port_from_dropdown():
    """Add the harbour just picked in the dropdown to the selection.

    Wired as the selectbox's `on_change`, so it runs only when the user
    actually changes the dropdown. Reading the widget value in the script body
    instead re-processed the stale selection on every unrelated rerun (e.g. the
    one triggered by a map double-click), which toasted 'already selected!' for
    a port the user had picked earlier.

    A `None` arrives whenever the options change under the widget -- editing
    the search box does exactly that -- so it is a no-op, not an error.
    """
    label = st.session_state.harbour_select
    if label is None:
        return
    # This rerun was caused by the dropdown, not by the map -- but the map
    # component is still holding the last click it saw, and a single click is
    # all it takes to toggle a port. Skip that stale read.
    st.session_state.suppress_click = True
    row = ROW_OF_LABEL.get(label)
    if row is not None:
        _add_row(row)


def empty_selection():
    """Clear the whole selection. Wired as the Empty-list button's `on_click`.

    A callback rather than an `if st.button(...)` body so that it runs BEFORE
    the script, like the dropdown's: by the time anything is drawn the list is
    already empty, so the page needs no second pass to show it.
    """
    st.session_state.selected_points = []
    st.session_state.selected_points_idx = []
    st.session_state.focus_row = None
    st.session_state.suppress_click = True     # same reason as the dropdown


def _held_click():
    """The click the map is holding, as `(curveNumber, pointIndex)`, or None.

    Read out of session state rather than taken from what `plotly_events`
    returns, and that is the whole point: session state HAS the click before
    anything is drawn, whereas the return value only arrives once the map has
    been rendered. Acting on it up here is what lets the page be drawn ONCE,
    already showing the port that was clicked.

    The component stores the raw string it sent (`default="[]"`), so this
    parses rather than indexes, and treats anything unexpected as no click.
    """
    raw = st.session_state.get('harbour_map')
    if not raw:
        return None
    try:
        points = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not points:
        return None
    first = points[0]
    return first.get('curveNumber'), first.get('pointIndex')


# --------------------------------------------------------------------------- #
# Act on the map click BEFORE a single element is drawn.
#
# This is what stops a click reloading the map. The click arrives from a
# component, so the page is already being rerun by the time it is seen; the
# only question is whether the state it changes is applied before or after the
# map is built. Applied after -- which is what reading `plotly_events`'s return
# value forces, because the map has to be rendered to produce it -- the page
# has to throw the render away and go round again, and the figure is rebuilt,
# re-serialised and re-sent. Measured: two renders and 1.94 MB over the wire
# for one click, against one render and 0.97 MB for the same port added from
# the dropdown, whose `on_change` callback has always run before the body.
# That asymmetry WAS the bug -- adding from the search bar never reloaded the
# map, clicking always did.
#
# A single click on a marker adds that port, or removes it if it is already
# chosen. Single, not double, because a double-click is mapbox-gl's own
# zoom-in gesture and plotly exposes no way to turn that off -- so selecting
# and zooming fought each other on every pick. A single click is unambiguous
# here in a way it would not be on an ordinary map: plotly emits
# `plotly_click` only when a MARKER is hit, never for a pan or a zoom.
#
# `suppress_click` is the whole of the bookkeeping, and it is needed because
# the component is given a stable `key`. That key is what lets the user keep
# their own zoom -- without one Streamlit re-mounts the map on every figure
# change -- but the price is that the component no longer resets its value to
# `[]`, so it keeps handing back the last click it saw. Every rerun that is
# NOT a fresh click therefore sets the flag on the way in: the dropdown's
# callback and the Empty-list button. Now that the page never reruns itself,
# those are the only two, and both are callbacks, so both have already run by
# the time this is read.
#
# Two facts behind that, both from the component's build rather than its docs:
# it sends `JSON.stringify([{x, y, curveNumber, pointNumber, pointIndex}])`,
# so two clicks on one marker are byte-identical and the payload can never
# distinguish a fresh click from a re-read; and `key=None` is what would make
# it re-mount and forget.
#
# KNOWN GAP, unchanged by the above and still the price of keeping the user's
# zoom: if the websocket drops and the browser reconnects, Streamlit reruns
# the script with the widget state intact, and that rerun is caused by nothing
# this page can hook -- so a click left held from before the drop would be
# acted on once. Closing it means dropping the `key`, which puts the map back
# to re-mounting and losing the view on every selection.
# --------------------------------------------------------------------------- #

if st.session_state.suppress_click:
    st.session_state.suppress_click = False
else:
    _click = _held_click()
    if _click is not None:
        _cidx, _pidx = _click

        # `pointIndex` addresses the trace that was hit, so it only means a
        # row of `data` for TRACE_ALL. The other two carry their own row
        # lists -- which is why the traces are always added and always in this
        # order (`utils.TRACE_*`). These are read from the state the figure
        # was LAST DRAWN from, which is exactly the state still in hand here,
        # nothing having been changed yet this run.
        _rows_of_trace = {
            TRACE_ALL: range(len(data)),
            TRACE_FOCUS: ([st.session_state.focus_row]
                          if st.session_state.focus_row is not None else []),
            TRACE_SELECTED: list(st.session_state.selected_points_idx),
        }
        _rows = _rows_of_trace.get(_cidx)
        if _rows is not None and _pidx is not None and 0 <= _pidx < len(_rows):
            _toggle_row(_rows[_pidx])


# --------------------------------------------------------------------------- #
# Right column: the search, then the selection it feeds
#
# The search sits above the table it fills rather than over the map, because
# searching and reading back what you have chosen are the same task and the
# map is the thing you look at in between.
#
# ONE control, and it is the dropdown, because the dropdown is the only part
# of this page that can search LIVE: Streamlit renders every option into the
# browser and filters them there, on each keystroke, with no rerun. That is
# also why the options are `[CODE] Name` -- one string the browser can match
# against either the code or the name.
#
# There is deliberately no text box beside it. `st.text_input` sends nothing
# until Enter or blur (its `onChange` only marks the widget dirty, verified
# in the Streamlit 1.38 bundle), so a second box could only ever be a
# keystroke behind the list above it.
# --------------------------------------------------------------------------- #

with mcol2:
    st.selectbox('Search and add a port', LABELS,
                 placeholder='Type to search, e.g. Porto Torres or ITPTO',
                 index=None,
                 key='harbour_select',
                 on_change=add_port_from_dropdown,
                 help='The list narrows as you type, and matches the port '
                      'code as well as the name. Picking one adds it to the '
                      'list and marks it on the map.')

    focus_idx = ([st.session_state.focus_row]
                 if st.session_state.focus_row is not None else [])

    if len(st.session_state.selected_points) > 0:
        st.button("🗑️ Empty list",
                  on_click=empty_selection)

    if st.session_state.selected_points:
        sdf = pd.DataFrame(st.session_state.selected_points)
        sdf = sdf[['Port code', 'Port name', 'Latitude', 'Longitude']]
        sdf.columns = ['Port code', 'Port name', 'Latitude [ºN]', 'Longitude [ºE]']
        sdf.loc[:, 'Longitude [ºE]'] = sdf.loc[:, 'Longitude [ºE]'].apply(
            lambda x: x - 360 if x > 180 else x)
        st.dataframe(sdf,
                     use_container_width=True,
                     hide_index=True,
                     height=50 * len(st.session_state.selected_points))
    else:
        st.markdown("**To add ports to the list do one of the following:**")
        st.write('')
        st.write("a) Type a port name or code above and pick it from the list")
        st.write('')
        st.write("b) Zoom in to the area of interest and click on a marker "
                 "(click a chosen port again to remove it)")

# --------------------------------------------------------------------------- #
# Left column: the map
# --------------------------------------------------------------------------- #

with mcol1:
    fig = go.Figure()
    show_map_plotly(fig, 0, 0, 0, 0,
                    ports_data=data,
                    selected_port_data=st.session_state.selected_points,
                    selected_port_data_idx=st.session_state.selected_points_idx,
                    focus_idx=focus_idx)

    # Rendered, and its return value deliberately unused: the click it would
    # hand back is the one already acted on at the top of the script, out of
    # `st.session_state['harbour_map']`, before this figure was built. Reading
    # it here instead is what used to cost the second render.
    #
    # A stable `key` is what leaves the user where they were. Without one
    # Streamlit re-mounts the component on every figure change -- so adding a
    # port reloaded the map and threw away whatever zoom and pan the user had
    # found the port with. With one, the figure is updated in place, and
    # plotly moves the camera only when the DECLARED centre or zoom changes,
    # which `utils.OPENING_VIEW` makes sure never happens.
    #
    # Consuming the click at source would be tidier and is not allowed:
    # `st.session_state['harbour_map'] = '[]'` raises "cannot be modified
    # after the widget with key `harbour_map` is instantiated". Checked, not
    # assumed -- which is why `suppress_click` exists instead.
    plotly_events(fig, click_event=True, key='harbour_map')
