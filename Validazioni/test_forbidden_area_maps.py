"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


The forbidden-area layer on the four PRODUCT maps: bundle, isolines, env-field shell map
and gif frames. The loader itself is covered by `test_plot_graph_forbidden.py`; what is at
stake here is the wiring.

Three properties, and each one is a bug that has a shape:

  * `plot_forbidden_area` must report what it DREW. Every call site legends off that return
    value, so a swatch for a shapefile that turned out to be missing -- a legend entry with
    nothing behind it on the map -- is exactly what the boolean prevents.
  * the layer must land at zorder 4: above the env field it excludes
    (`mapPlot._SHELL_FIELD_ZORDER` = 3, `envFieldGif._FIELD_ZORDER` = 1) and below the land
    and the routes (5, and 6 in the gif frames). At the default patch zorder it would sit
    under the field raster and vanish; above the routes it would wash over the very lines
    the figure exists to show.
  * the geometries must REACH the gif workers. Frames render in a `multiprocessing.Pool`,
    so the polygons travel by pickle inside the per-frame parameter tuple. They are
    deliberately NOT re-read in the worker: that would re-open the shapefile once per frame
    per process and print the declared-but-missing warning just as often, when the user
    asked for one warning.

No data files: the geometry is a hand-built box and the gif's `Pool` is never started.
"""
import inspect
import pickle

import pytest

import cartopy.crs as ccrs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shapely.geometry as sgeom

from _e_Visualizzazioni.mapBase import (FORBIDDEN_ZORDER, forbidden_alpha, forbidden_color,
                                        forbidden_legend_handle, init_Mercator_ax,
                                        plot_forbidden_area)

# A square in the Ligurian Sea, the +/-180 / degrees-north convention every shipped
# forbidden-area file uses. Same geometry as `test_plot_graph_forbidden.SQUARE`.
SQUARE = sgeom.box(9.5, 42.5, 10.5, 43.5)
BBOX = (4.8, 12.6, 40.48, 43.6)          # the shipped Tyrrhenian domain


@pytest.fixture
def ax():
    fig, axes, _ = init_Mercator_ax(*BBOX, figsize=(4, 3))
    yield axes
    plt.close(fig)


# --------------------------------------------------------------------------- #
# plot_forbidden_area
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('geoms', [[], None])
def test_nothing_declared_draws_nothing_and_says_so(geoms, ax):
    """The common case. `forbidden_area_geometries` returns `[]` for a blank key, for a
    missing file and for a file whose geometries are all empty, so every one of those
    reaches this branch."""
    before = len(ax.artists)

    assert plot_forbidden_area(geoms, ax) is False
    assert len(ax.artists) == before


def test_a_polygon_is_drawn_and_reported(ax):
    before = len(ax.artists)

    assert plot_forbidden_area([SQUARE], ax) is True
    assert len(ax.artists) == before + 1


def test_the_layer_sits_above_the_field_and_below_the_routes(ax):
    """The whole point of a fixed zorder. Pinned against the real constants rather than
    against the literal 4, so moving one of them has to move this test too."""
    from _e_Visualizzazioni.envFieldGif import _FIELD_ZORDER as GIF_FIELD_ZORDER
    from _e_Visualizzazioni.mapPlot import _SHELL_FIELD_ZORDER

    plot_forbidden_area([SQUARE], ax)
    artist = ax.artists[-1]

    assert artist.get_zorder() == FORBIDDEN_ZORDER
    assert artist.get_zorder() > _SHELL_FIELD_ZORDER      # shell map raster + its isochrones
    assert artist.get_zorder() > GIF_FIELD_ZORDER         # gif frame raster
    assert artist.get_zorder() < 5                        # land, and the routes of every map


def test_graph_show_can_override_the_layer_and_the_projection(ax):
    """`plot_graph_utils.graph_show` runs its own stack (`zorder_min + 5` = 20) and hands in
    its own projector; both are parameters for its sake alone."""
    assert plot_forbidden_area([SQUARE], ax, zorder=20, crs=ccrs.PlateCarree()) is True
    assert ax.artists[-1].get_zorder() == 20


# --------------------------------------------------------------------------- #
# the legend swatch
# --------------------------------------------------------------------------- #

def test_the_legend_swatch_names_the_layer_it_stands_for():
    """A proxy is mandatory, not tidiness: `add_geometries` returns a FeatureArtist, which
    lands in `ax.artists` and is invisible to `ax.legend()`."""
    handle = forbidden_legend_handle()

    assert handle.get_label() == 'forbidden area'
    assert matplotlib.colors.same_color(handle.get_facecolor()[:3],
                                        matplotlib.colors.to_rgb(forbidden_color))
    assert handle.get_alpha() == forbidden_alpha


# --------------------------------------------------------------------------- #
# the gif: the geometries have to survive the trip to the worker processes
# --------------------------------------------------------------------------- #

def test_every_gif_frame_is_handed_the_polygons(monkeypatch):
    """`run_and_collect` is the seam right before `Pool.apply_async`, so what it is given is
    exactly what each worker gets. Same technique as
    `test_envFieldCore_source_ds.py:165` uses for `src_file`/`var_names`."""
    from _e_Visualizzazioni import envFieldGif as gif_mod

    seen = {}
    monkeypatch.setattr(gif_mod, 'run_and_collect',
                        lambda fun, param_tuple_list, nproc, desc=None:
                        seen.update(tuples=param_tuple_list) or len(param_tuple_list))

    times = ['2023-06-08T18:00:00Z', '2023-06-08T21:00:00Z']
    n_ok = gif_mod.make_gif_frames_parallel(
        times, ds=None, plot_fn=None, routes={}, route_styles={},
        coast_geoms=[], bbox=BBOX, figsize=(4, 3), transform=None, title='',
        outDir='/nowhere', field_name='wave', nproc=1, forbidden_geoms=[SQUARE])

    assert n_ok == len(times)
    assert len(seen['tuples']) == len(times)

    # POSITIONAL tuple, so the index is the contract. Read off the signature rather than
    # written as a literal: a parameter inserted into `render_gif_frame` without a matching
    # entry here (or the reverse) would shift `forbidden_geoms` onto `plot_kw` and be
    # swallowed by the frame's own `except`, reported only as 'error on frame N'.
    params = list(inspect.signature(gif_mod.render_gif_frame).parameters)
    index = params.index('forbidden_geoms')
    for frame_args in seen['tuples']:
        assert len(frame_args) == len(params)
        assert frame_args[index] == [SQUARE]


def test_the_polygons_survive_the_pickle_the_pool_puts_them_through(monkeypatch):
    """`Pool.apply_async` pickles every argument. A geometry that cannot be pickled would
    fail only at runtime, inside the pool, as a swallowed per-frame error."""
    restored = pickle.loads(pickle.dumps([SQUARE]))

    assert len(restored) == 1
    assert restored[0].equals(SQUARE)


def test_make_env_field_gif_forwards_the_polygons(tmp_path, monkeypatch):
    """The parameter exists so `MAIN_Visualizzazioni` can resolve the shapefile once; verify
    it is actually carried down to the frame builder and not dropped on the way."""
    import json

    from _e_Visualizzazioni import envFieldGif as gif_mod

    # a minimal voyageplan, so get_extremes/read_voyageplan get past their own checks
    keys = ('waypoint_ID', 'SOG', 'HDG', 'COG', 'Load', 'cumDist', 'cumTime', 'cumCO2',
            'CO2rate', 'delta', 'Hs', 'Th_wave', 'psi_a', 'gamma_a', 'delta_a', 'wind_dir',
            'psi_i', 'gamma_i', 'delta_i', 'wind_magn', 'w_parallel', 'w_cross', 'crtMagn',
            'psi_w', 'gamma_w', 'delta_w')
    folder = tmp_path / 'run'
    folder.mkdir()
    (folder / 'time_voyageplan.json').write_text(json.dumps(
        [dict({k: 0.0 for k in keys}, lat=lat, lon=lon, ISO_date=iso)
         for lat, lon, iso in [(42.8, 9.8, '2023-06-08T18:00:00Z'),
                               (43.0, 10.2, '2023-06-08T21:00:00Z')]]))

    seen = {}
    # `ds is None` would return before the frames; give it a dataset-shaped stub instead and
    # stop at the frame builder, which is the forwarding we care about.
    monkeypatch.setattr(gif_mod, 'make_gif_frames_parallel',
                        lambda *a, **kw: seen.update(kw) or 0)

    import numpy as np
    import xarray as xr
    stub = xr.Dataset(
        {'VHM0': (('time', 'lat', 'lon'), np.ones((2, 2, 2)))},
        coords={'time': np.array(['2023-06-08T18:00', '2023-06-08T21:00'],
                                 dtype='datetime64[ns]'),
                'lat': [42.8, 43.0], 'lon': [9.8, 10.2]})
    monkeypatch.setattr(gif_mod, '_build_source_ds',
                        lambda *a, **kw: stub)
    # the real one falls back to the Natural Earth / GSHHS shapefiles under __data/, which
    # this suite is not allowed to read (see Validazioni/test_suite_is_hermetic.py)
    monkeypatch.setattr(gif_mod, '_prepare_coast', lambda shoreline, bbox: [])

    gif_mod.make_env_field_gif(str(folder), 'wave', BBOX, None, forbidden=[SQUARE])

    assert seen.get('forbidden_geoms') == [SQUARE]


# --------------------------------------------------------------------------- #
# the monthly bundle
# --------------------------------------------------------------------------- #

def test_the_monthly_bundle_forwards_the_polygons(monkeypatch, tmp_path):
    """`bundles.MAIN` is the one figure whose routes/legend live in another module, so the
    parameter could be added and then quietly never used."""
    from _e_Visualizzazioni import bundles

    seen = {}
    monkeypatch.setattr(bundles, 'plot_bundle', lambda *a, **kw: None)
    monkeypatch.setattr(bundles, 'plot_map', lambda *a, **kw: None)
    monkeypatch.setattr(bundles, 'add_colorbar', lambda *a, **kw: None)
    monkeypatch.setattr(bundles, 'plot_forbidden_area',
                        lambda geoms, ax, **kw: bool(seen.update(geoms=geoms) or geoms))

    bundles.MAIN([], 'title', None, plot_limits=list(BBOX), outDir=None,
                 forbidden=[SQUARE])

    assert seen['geoms'] == [SQUARE]
