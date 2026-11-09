"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os.path

from _a_Grafi.coast_intersection import *
from _a_Grafi.utils_Grafi import *
from Utilita.console_logger import subblock_print, block_print, myWprint
from Utilita.profiling import peak_rss_MB
from _a_Grafi.grid import Grid
from _a_Grafi.proc_bathy import resample_bathy
import time
from Utilita.angular_utils import *
from Utilita.utils import project_polygon_coords



def possible_hops(nu, prune_collinear=True, disable_prints=False):
    # define possible movement in positive x-axes
    hops = np.array([(i, j) for i in range(-nu, nu + 1) for j in range(nu + 1)])
    # remove elements along negative y-axes
    keep = ((hops[:, 0] > 0) | (hops[:, 1] != 0))
    hops = hops[keep]
    # sort hops according to distance
    gap = np.linalg.norm(hops, axis=1)
    hops = hops[np.argsort(gap)]
    if prune_collinear:
        subblock_print('Pruning collinear edges...', disable_prints=disable_prints)
        # identify collinear hops
        np.seterr(divide='ignore')
        slope = hops[:, 0] / hops[:, 1]
        val, ind = np.unique(slope, return_index=True)
        # prune collinear hops
        hops = hops[ind]  # = (h_i, h_j)^T
    # print(hops)
    return hops

def edges_definition(namelist, disable_prints=False):
    """Write graph G in single-line adjacency-list format to path. # todo gm check if this description really applies

    Parameters
    ----------
    namelist : Munch containing parameters to be used to define edges and freeNodes

    Examples
    --------
    from _a_Grafi.read_graphNamelist import read_namelist
    namelist = read_namelist('provaGrafo')
    edges, freeNodes = edges_definition(namelist)

    Notes
    -----
    This function assumes a regular, rectangular mesh.
    """

    coords = namelist.extremes
    stp = 1 / namelist.geometry.invDx
    lon_0 = coords.lonMin

    use_bathy = namelist.bathymetry.maxDraught >= 0
    use_bathy = namelist.bathymetry.check_coast and use_bathy
    lon_bathy, lat_bathy, z = None, None, None

    coords = check_and_shrink_graph_coords(namelist, coords, stp, use_bathy)

    nodes = Grid([coords.latMin, coords.latMax],
                 [coords.lonMin, coords.lonMax],
                 stp,
                 lon_0=lon_0)

    ni = nodes.lat.size
    nj = nodes.lon.size

    if namelist.profiling == 1:
        namelist.CPUtimes = []
        time_start = time.perf_counter()

    prune_collinear = namelist.prune_collinear
    hops = possible_hops(namelist.geometry.nu, prune_collinear=prune_collinear, disable_prints=disable_prints)

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start)
        namelist.CPUtimes = namelist.CPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("possible hops: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)
        time_start = time.perf_counter()

    # Check whether to use bathymetry
    if not use_bathy:
        is_sea = np.ones((ni, nj), bool)
    else:
        # load bathy and create sea mask
        block_print('Bathymetry processing', disable_prints=disable_prints)
        z, lat_bathy, lon_bathy, z_t = resample_bathy(namelist, nodes.lat, nodes.lon)
        np.warnings.filterwarnings('ignore')
        is_sea = z_t > namelist.bathymetry.maxDraught
        # fill masked values (land/no-data) as False (not sea) to avoid masked array propagation
        if isinstance(is_sea, np.ma.MaskedArray):
            is_sea = is_sea.filled(False)

        # plt.imshow(z, origin='bottom')
        # plt.show()

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start)
        namelist.CPUtimes = namelist.CPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("bathymetry processing: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)
        time_start = time.perf_counter()

    block_print('Open-sea edges', disable_prints=disable_prints)

    if not is_sea.any():
        raise Exception(f'No nodes in sea with current draught = {namelist.bathymetry.maxDraught} [m]')

    # todo gm here practically a new function starting? comments needed.. Mar check with Lor
    # from now on we will work with indices
    tail = np.array(np.where(is_sea)).T

    head = np.array([tail + k for k in hops])

    # keep heads inside bounding box
    head_inside = np.squeeze(
        np.array([(head.T[0, :] >= 0) & (head.T[0, :] < ni) & (head.T[1, :] >= 0) & (head.T[1, :] < nj)]))    # assuming regular grid

    head_to_sea = is_sea[head.T[0, :] * head_inside, head.T[1, :] * head_inside]

    head_ok = head_inside & head_to_sea
    # try:
        # workaround for new python/numpy version (3.9/1.23.1)
        # head_ok = ~head_ok.mask if np.prod(head_ok.mask.shape) > 1 else head_ok
    # except:
    #     pass

    tail_idx = tail[:, 0] * nj + tail[:, 1]  # conversion into lexicographic format    # assuming regular grid

    edges_head = head.T[0, head_ok] * nj + head.T[1, head_ok]

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start)
        namelist.CPUtimes = namelist.CPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("open sea edges: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)
        time_start = time.perf_counter()

    # incidence list
    block_print('Incidence list', disable_prints=disable_prints)

    tail_rep = [np.sum(k) for k in head_ok]

    edges_tail = np.concatenate([np.tile(idx, n_rep) for idx, n_rep in zip(tail_idx, tail_rep)])

    forbidden_area_polygon = None
    if len(namelist.forbidden_area_polygon) > 0:
        poly_path = get_path('data') + '/' + namelist.forbidden_area_polygon
        if os.path.exists(poly_path):
            projector = ProjectorClass(lon_0=lon_0)
            forbidden_area_polygon = gpd.read_file(poly_path)
            subblock_print(f'forbidden area poly read at: {poly_path}')

            # skip null/empty features (e.g. a geometry deleted in QGIS leaving the feature row behind)
            is_void = forbidden_area_polygon.geometry.isna() | forbidden_area_polygon.geometry.is_empty
            if is_void.any():
                void_ids = list(forbidden_area_polygon.loc[is_void, 'id']) if 'id' in forbidden_area_polygon.columns \
                    else list(forbidden_area_polygon.index[is_void])
                myWprint(f'Skipping {int(is_void.sum())} empty polygon(s) (id: {void_ids}) in {namelist.forbidden_area_polygon}')
                forbidden_area_polygon = forbidden_area_polygon[~is_void]

            if len(forbidden_area_polygon) == 0:
                myWprint(f'No valid polygon left in {namelist.forbidden_area_polygon}. Skipping forbidden area filter.')
                forbidden_area_polygon = None
            else:
                # list comprehension instead of GeoSeries.apply: the latter forwards the
                # convert_dtype argument, deprecated in pandas >= 2.1 and removed in 3.0
                forbidden_area_polygon['geometry'] = [project_polygon_coords(x, projector.projector.transform)
                                                     for x in forbidden_area_polygon.geometry]
        else:
            print(f'[ERROR] Provided forbidden_area_polygon path do not exists in the __data folder. Skipping.')

    # prune edges that intersect the coast
    edges = get_clear_edges(namelist, nj, lon_bathy, lat_bathy, z, nodes, edges_head, edges_tail,
                            use_bathy, lon_0=lon_0, forbidden_area_polygon=forbidden_area_polygon,
                            disable_prints=disable_prints)

    return edges, nodes









