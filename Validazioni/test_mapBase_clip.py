"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


Regression tests for the shoreline clipping that keeps the map plots fast.

Reported symptom: `python _e_Visualizzazioni/MAIN_Visualizzazioni.py --job alboran_short`
spent ~21 s in the bundle plot and ~1.5 s in the four isoline plots that followed, and the
bundle looked "significantly slower than isolines". It was not: the bundle is simply the
FIRST map figure MAIN draws, and `MAIN_Visualizzazioni` handed `plot_map` the whole global
10m shoreline (11 MultiPolygons, ~446 k vertices) as an unclipped cartopy ShapelyFeature.
Cartopy projects a feature's geometry in full at first draw and caches the result, so the
first figure of a run paid ~35 s and every later one was free. With `bundle_flag: 0` the
same cost would simply have landed on the first isoline plot instead.

`mapBase.local_shoreline` now clips once, at the single load site, which took the bundle
phase to ~3 s and left every produced PNG byte-identical.

Two properties are worth pinning down, and both are covered below:

  * the clip must be dateline-aware -- a raw `sgeom.box(lon_min, ..., lon_max)` silently
    drops half the world on a Pacific domain, which is the bug `envFieldCore._lon_spans`
    was written for;
  * the clip box must be LARGER than the bbox. A cartopy GeoAxes has a fixed aspect, so
    matplotlib expands the extent past the requested bbox to fill the axes box; clipping at
    exactly the bbox draws the cut edge as a coastline stroke straight across the land.
    That artifact was visible in the gif frames, which clipped at pad=0 before this change.

No data files and no network: the geometries here are hand-built boxes.
"""
import pytest
import shapely.geometry as sgeom

from _e_Visualizzazioni.mapBase import bbox_pad, clip_geoms_to_bbox, local_shoreline


# A tidy stand-in for a shoreline shapefile: one polygon inside the bbox, one far away,
# and one that straddles the bbox edge so it has to actually be cut.
INSIDE = sgeom.box(-5.0, 35.0, -4.0, 36.0)
FAR_AWAY = sgeom.box(100.0, 10.0, 110.0, 20.0)
STRADDLING = sgeom.box(-8.0, 30.0, 0.0, 50.0)

ALBORAN_BBOX = (-7.0, 1.0, 34.1, 38.3)


def test_pad_is_positive_and_scales_with_the_domain():
    """The margin must never be zero, and a wider domain needs a wider margin: the
    aspect-driven extent expansion is proportional to the extent itself."""
    small = bbox_pad((-1.0, 1.0, 40.0, 41.0))
    large = bbox_pad((-30.0, 30.0, 0.0, 40.0))
    assert small >= 2.0
    assert large > small
    assert large <= 20.0, 'the margin is capped so a wide domain does not re-import the world'


def test_far_geometry_is_dropped_and_near_geometry_is_kept():
    kept = clip_geoms_to_bbox([INSIDE, FAR_AWAY], ALBORAN_BBOX)
    assert len(kept) == 1
    assert kept[0].equals(INSIDE), 'a geometry well inside the padded box must pass through uncut'


def test_clipped_geometry_stays_inside_the_padded_box():
    """This is the property that makes the projection cheap: whatever comes back is local."""
    pad = bbox_pad(ALBORAN_BBOX)
    lon_min, lon_max, lat_min, lat_max = ALBORAN_BBOX
    box = sgeom.box(lon_min - pad, lat_min - pad, lon_max + pad, lat_max + pad)
    for geom in clip_geoms_to_bbox([INSIDE, STRADDLING, FAR_AWAY], ALBORAN_BBOX):
        assert box.buffer(1e-9).contains(geom)


def test_the_clip_box_is_larger_than_the_bbox():
    """pad=0 cuts exactly at the frame and the cut edge gets stroked onto the map. The
    default must therefore keep geometry that the bare bbox would have removed."""
    padded = clip_geoms_to_bbox([STRADDLING], ALBORAN_BBOX)
    exact = clip_geoms_to_bbox([STRADDLING], ALBORAN_BBOX, pad=0.0)
    assert padded and exact
    assert padded[0].area > exact[0].area


@pytest.mark.parametrize('lon_min, lon_max', [
    (169.0, -170.0),   # already-wrapped pair, as MAIN_Visualizzazioni can produce
    (110.0, 260.0),    # the 0..360 convention a Pacific graph namelist uses
])
def test_dateline_domains_keep_land_on_both_sides(lon_min, lon_max):
    """A raw sgeom.box over these ranges keeps only the eastern hemisphere, because no
    shapefile polygon has a longitude above 180. Both sides must survive."""
    west_of_dateline = sgeom.box(150.0, 30.0, 160.0, 40.0)     # Asia side
    east_of_dateline = sgeom.box(-160.0, 30.0, -150.0, 40.0)   # America side
    kept = clip_geoms_to_bbox([west_of_dateline, east_of_dateline], (lon_min, lon_max, 29.0, 41.0))
    assert len(kept) == 2, 'the dateline split dropped one side of the domain'


def test_empty_and_degenerate_input_is_tolerated():
    """A map is best-effort: bad geometry must be skipped, never raise."""
    assert clip_geoms_to_bbox([], ALBORAN_BBOX) == []
    assert clip_geoms_to_bbox(None, ALBORAN_BBOX) == []
    assert clip_geoms_to_bbox([None, sgeom.Polygon()], ALBORAN_BBOX) == []


def test_local_shoreline_clips_a_feature_and_keeps_its_style():
    """MAIN builds the feature with fc/ec/zorder and reuses it for every figure of the run,
    so the clipped replacement has to carry the same crs and draw kwargs."""
    ccrs = pytest.importorskip('cartopy.crs')
    ShapelyFeature = pytest.importorskip('cartopy.feature').ShapelyFeature

    feature = ShapelyFeature([INSIDE, FAR_AWAY], ccrs.PlateCarree(),
                             fc='antiquewhite', ec='k', zorder=5)
    local = local_shoreline(feature, ALBORAN_BBOX)

    assert len(list(local.geometries())) == 1, 'the far-away geometry should have been dropped'
    assert local.crs == feature.crs
    assert local.kwargs == feature.kwargs


def test_local_shoreline_returns_the_input_when_it_cannot_help():
    """A slow map beats no map: anything unexpected falls back to the unclipped feature."""
    ccrs = pytest.importorskip('cartopy.crs')
    ShapelyFeature = pytest.importorskip('cartopy.feature').ShapelyFeature

    assert local_shoreline(None, ALBORAN_BBOX) is None
    assert local_shoreline('not a feature', ALBORAN_BBOX) == 'not a feature'

    # a bbox that shares no ground with the data must not silently blank the map
    feature = ShapelyFeature([FAR_AWAY], ccrs.PlateCarree(), fc='antiquewhite')
    assert local_shoreline(feature, ALBORAN_BBOX) is feature
