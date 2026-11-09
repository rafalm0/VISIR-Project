# `__data/shoreline/`

The land polygons every VISIR-2 map draws: the `_e_Visualizzazioni` figures,
and both Streamlit GUIs, which use no tile server at all and so have no other
source of coastline.

Nothing here is tracked by git (`__data/` is gitignored), so a fresh clone has
this file and no shapefile. Until you place one, maps render as open sea and
the namelist GUI says so in a banner at the top of the page.

## What to download

**Natural Earth 10 m physical vectors -- "Land"**

    https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-land/

Unzip it so the shapefile and its siblings sit together:

    __data/shoreline/ne_10m_land/
        ne_10m_land.shp
        ne_10m_land.shx
        ne_10m_land.dbf
        ne_10m_land.prj

All four are needed -- a `.shp` on its own cannot be read. The set is about
7 MB.

## Using a different file

The path is configuration, not code. For the GUIs it is the
`basemap.shoreline` key of `GUI/map_style.yaml`, relative to `__data/`:

    basemap:
      shoreline: shoreline/ne_10m_land/ne_10m_land.shp

Any polygon shapefile geopandas can open will do; it is reprojected to
EPSG:4326 if it declares something else, clipped to the domain and simplified
before it reaches the browser (see `GUI/namelist_results/basemap.py`).
