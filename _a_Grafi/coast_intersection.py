"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
import sys
import numpy as np
import geopandas as gpd
from tqdm import tqdm
from Utilita.ProjectorClass import ProjectorClass
from Utilita.console_logger import subblock_print, block_print, myWprint, get_now_time, eprint
from Utilita.profiling import peak_rss_MB
from _a_Grafi.check_intersect import intersection
from _a_Grafi.utils_Grafi import get_extended_graph_name_from_namelist
import datetime
import time
from Utilita.pathDefinition import get_path
from scipy.spatial import KDTree as KDT
from Utilita.angular_utils import *
from Utilita.readConstatsFile import readConstants
from shapely.geometry import LineString, Point


def get_nodes_coords_list(nodes):
    nodes_coords_list = []
    for iy, y in enumerate(nodes.y):
        for ix, x in enumerate(nodes.x):
            nodes_coords_list.append((x, y))
    return nodes_coords_list


def is_close_to(point, distance_conv_factor, polygon, max_distance=10):
    # check and return if point is closer than max_distance to polygon
    # max distance is in nautical miles, distance_conv_factor is NM2m
    # then converted to meters for mercator projection
    distances = [point.distance(pp.boundary) for pp in polygon.geometry if pp is not None and not pp.is_empty]
    if len(distances) == 0:  # no valid polygon: nothing to be close to
        return False
    return min(distances) <= max_distance * distance_conv_factor


def get_forbidden_nodes(nodes_coords_list, forbidden_area_polygon, distance_conv_factor):
    nodes_in_forbidden_area, nodes_near_forbidden_area = [], []

    for nid, (nx, ny) in enumerate(nodes_coords_list):
        points = gpd.points_from_xy([nx], [ny])
        if any([forbidden_area_polygon.contains(point).any() for point in points]):
            nodes_in_forbidden_area.append(nid)

        if is_close_to(points[0], distance_conv_factor, forbidden_area_polygon):
            nodes_near_forbidden_area.append(nid)

    return set(nodes_in_forbidden_area), set(nodes_near_forbidden_area)


def get_neigh_nodes_near_coast_minCoastDist(nodes_coords_list, coast_kdt, edges_head, edges_tail, search_radius_minCoastDist, nodes_near_coast_minCoastDist):
    neigh_nodes_near_coast_minCoastDist = []  # tail XOR head in nodes_near_coast_minCoastDist AND distance > minCoastDist

    is_further_than_minCoastDist = lambda x_, y_: coast_kdt.query([x_, y_], k=1, p=2)[0] > search_radius_minCoastDist

    for eh, et in zip(edges_head, edges_tail):
        # node added to list iif (head XOR tail in nodes_near_coast_minCoastDist) AND (dist(node, coast) > minCoastDist)
        if (eh in nodes_near_coast_minCoastDist) ^ (et in nodes_near_coast_minCoastDist):
            # add only nodes further away than minCoastDist
            xh, yh = nodes_coords_list[eh]
            if is_further_than_minCoastDist(xh, yh):
                neigh_nodes_near_coast_minCoastDist.append(eh)
            xt, yt = nodes_coords_list[et]
            if is_further_than_minCoastDist(xt, yt):
                neigh_nodes_near_coast_minCoastDist.append(et)

    return set(neigh_nodes_near_coast_minCoastDist)

def get_clear_edges(namelist, nj, lon_bathy, lat_bathy, z, nodes, edges_head, edges_tail, use_bathy, lon_0=0,
                    forbidden_area_polygon=None, disable_prints=False):
    """

    Function that prunes edges that intersect the coast

    """
    edges = []

    if namelist.profiling == 1:
        time_start = time.perf_counter()

    if not use_bathy:  # includes ignore bathy
        edges = list(zip(edges_tail, edges_head)) + list(zip(edges_head, edges_tail))
    else:
        subblock_print('Preparing data structures for coast intersection...', disable_prints=disable_prints)
        UKC_mask = z > namelist.bathymetry.maxDraught
        # print('Getting pseudo-coastline...')
        # fill masked values as False (land) for contour reproducibility across mpl versions
        if isinstance(UKC_mask, np.ma.MaskedArray):
            UKC_mask = UKC_mask.filled(False)
        cs = plt.contour(lon_bathy[:], lat_bathy[:], UKC_mask, levels=[0.5])
        plt.close()
        # subblock_print('Projecting bathymetry...', disable_prints=disable_prints)
        projector = ProjectorClass(lon_0=lon_0)
        wgs2mercator = lambda y, x: projector.project(y, x)
        x_bathy = np.array(
            [wgs2mercator(in_lat, in_lon) for in_lat, in_lon in zip([0] * len(lon_bathy), lon_bathy)])[:, 1]
        y_bathy = np.array(
            [wgs2mercator(in_lat, in_lon) for in_lat, in_lon in zip(lat_bathy, [0] * len(lat_bathy))])[:, 0]

        # subblock_print('Done projecting bathymetry.', disable_prints=disable_prints)
        # cs_xy = plt.contour(x_bathy[:], y_bathy[:], UKC_mask, levels=[0.5])

        # use allsegs to get individual coastline segments (cs.collections merges them in mpl>=3.8)
        from matplotlib.path import Path as MplPath
        coast_lines_xy = []
        for seg in cs.allsegs[0]:
            proj_verts = np.array([wgs2mercator(vv[1], vv[0])[::-1] for vv in seg])
            coast_lines_xy.append(MplPath(proj_verts))
        coast_lines_to_use_ = coast_lines_xy  # mercator

        # print('Saving pseudo-coastline...')
        graph_name = get_extended_graph_name_from_namelist(namelist)

        os.makedirs(get_path('graph') + graph_name, exist_ok=True)

        # np.savez(get_path('graph') + '%s/pseudo-coastline' % graph_name, coastline=coast_lines_xy, z=z, x=x_bathy, y=y_bathy)


        if namelist.bathymetry.check_coast and len(coast_lines_to_use_) > 0:
            # DS to speed up pseudo-coastline intersection
            coastP_dict = {}
            full_coast = []

            for cl_id, cl in zip(range(len(coast_lines_to_use_)), coast_lines_to_use_):
                for v in cl.vertices:
                    # create dictionary key
                    idx = get_coastP_dict_key(v)
                    # store coastline path id in dictionary for further retrieval
                    if idx not in coastP_dict:
                        coastP_dict[idx] = [cl_id]
                    else:
                        coastP_dict[idx].append(cl_id)

                    # store vertices in full_coast
                    full_coast.append(v)

            # full_coast = np.array([j for i in coast_lines for j in i.vertices])
            full_coast = np.array(full_coast)
            # save pseudo-coastline MS

            # np.savez(get_path('graph') + '%s/pseudo-coastlineMS' % graph_name, coastline=full_coast, z=z,
            #          lat=lat_bathy,
            #          lon=lon_bathy,
            #          y=y_bathy,
            #          x=x_bathy
            # )

            # Always use KDT in the graph creation
            use_kdt = True
            coast_kdt = KDT(full_coast)

            subblock_print('Search for near-coast nodes...', disable_prints=disable_prints)
            # search for nodes near pseudo-coastline
            const = readConstants()
            NM2m = const['conversion']['NM2m']
            search_radius = 1.5 * namelist.geometry.nu / namelist.geometry.invDx * 60 * NM2m  # assuming regular grid
            nodes_near_coast = coast_proximity(list(nodes.y), list(nodes.x), coast_kdt, search_radius,
                                                    disable_prints=disable_prints)

            nodes_near_coast_minCoastDist = []
            minCoastDist = namelist.bathymetry.minCoastDistance
            search_radius_minCoastDist = 0
            use_minCoastDist = minCoastDist > 0

            if use_minCoastDist:
                subblock_print(f'Using minCoastDistance = {minCoastDist} [nmi]', disable_prints=disable_prints)

                search_radius_minCoastDist = namelist.bathymetry.minCoastDistance * NM2m  # distance is in [m] like the graph coordinates
                nodes_near_coast_minCoastDist = coast_proximity(list(nodes.y), list(nodes.x), coast_kdt, search_radius_minCoastDist,
                                                        disable_prints=disable_prints)

            """
            #plot everything
            xn, yn = [], []
            for yy in nodes.y:
                for xx in nodes.x:
                    xn.append(xx)
                    yn.append(yy)
            
            plt.scatter(xn, yn, c='C0', s=5)
            plt.scatter(np.array(xn)[list(nodes_near_coast)], np.array(yn)[list(nodes_near_coast)], c='C1', s=5)
            plt.scatter(np.array(xn)[list(nodes_near_coast_minCoastDist)], np.array(yn)[list(nodes_near_coast_minCoastDist)], c='r', s=5)
            plt.scatter(full_coast[:,0], full_coast[:,1],s=5, c='k')
            x, y = 5.02e5, 4.929e6
            plt.scatter(x, y, s=3, color='k')
            dist_closest_coast_point, idx_closest_coast_point = coast_kdt.query([x, y])
            xcp, ycp = full_coast[idx_closest_coast_point]
            plt.scatter(xcp, ycp, s=3, color='magenta') 
            """

            edges_to_check = np.zeros(len(edges_tail), dtype=bool)
            allowed_edges_minCoastDist = np.ones(len(edges_tail), dtype=bool)
            allowed_edges_forbidden_area = np.ones(len(edges_tail), dtype=bool)
            nodes_coords_list = get_nodes_coords_list(nodes)
            subblock_print('Search for nodes inside/near minCoastDistance/forbidden areas (if provided)...', disable_prints=disable_prints)
            if forbidden_area_polygon is not None:
                nodes_in_forbidden_area, nodes_near_forbidden_area = get_forbidden_nodes(nodes_coords_list, forbidden_area_polygon, NM2m) if forbidden_area_polygon is not None else []

            neigh_nodes_near_coast_minCoastDist = get_neigh_nodes_near_coast_minCoastDist(nodes_coords_list, coast_kdt, edges_head, edges_tail, search_radius_minCoastDist, nodes_near_coast_minCoastDist)

            # search for edges to check for coast intersection, namely:
            #   edges with tail AND head in nodes_near_coast
            #   OR
            #   edges with tail AND head in neigh_nodes_near_coast_minCoastDist
            # subblock_print('Search for edges to check for coast/forbidden areas intersection', disable_prints=disable_prints)
            for n in tqdm(range(len(edges_tail)), desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout):
                # first set of conditions (before "or") covers search_radius > minCoastDist
                # the second one search_radius <= minCoastDist
                if (edges_tail[n] in nodes_near_coast and edges_head[n] in nodes_near_coast and edges_tail[n] not in nodes_near_coast_minCoastDist and edges_head[n] not in nodes_near_coast_minCoastDist) \
                    or (edges_tail[n] in neigh_nodes_near_coast_minCoastDist and edges_head[n] in neigh_nodes_near_coast_minCoastDist):
                    edges_to_check[n] = True

                if edges_tail[n] in nodes_near_coast_minCoastDist or \
                   edges_head[n] in nodes_near_coast_minCoastDist:
                    allowed_edges_minCoastDist[n] = False

                if forbidden_area_polygon is not None:
                    if edges_tail[n] in nodes_in_forbidden_area or \
                       edges_head[n] in nodes_in_forbidden_area:
                        # discard edge if head/tail is inside forbidden polygon
                        allowed_edges_forbidden_area[n] = False
                        edges_to_check[n] = False
                    elif edges_tail[n] in nodes_near_forbidden_area or edges_head[n] in nodes_near_forbidden_area:
                        # check edge if head/tail is close (10nmi or less) to the forbidden polygon
                        edges_to_check[n] = True

            edges_tail_to_check = edges_tail[edges_to_check]
            edges_head_to_check = edges_head[edges_to_check]


            edges_y = np.array(
                list(zip(nodes.y[edges_tail_to_check // nj],
                         nodes.y[edges_head_to_check // nj])))  # assuming regular grid
            edges_x = np.array(
                list(zip(nodes.x[edges_tail_to_check % nj],
                         nodes.x[edges_head_to_check % nj])))

            # Check if edges intersect pseudo-coastline
            subblock_print('Checking intersection between edges and pseudo-coastline...', disable_prints=disable_prints)
            allowed_edges = coast_intersect(edges_y, edges_x, coast_lines_to_use_, coastP_dict, coast_kdt,
                                           minCoastDist=search_radius_minCoastDist,
                                           forbidden_area_polygon=forbidden_area_polygon,
                                           disable_prints=disable_prints)
            # allowed_edges = allowed_edges & allowed_edges_minCoastDist
            # allowed_edges = coast_intersec(edges_lat, edges_lon, coast_lines)

            # print('Edges list creation...')
            # edges is composed by two subgraphs:
            #   i) edge close to shoreline but not intersecting it
            #  ii) offshore edges not scrutined for intersection
            allowed_edges_final = ~edges_to_check & allowed_edges_minCoastDist & allowed_edges_forbidden_area
            edges = list(zip(edges_tail_to_check[allowed_edges], edges_head_to_check[allowed_edges])) + \
                    list(zip(edges_head_to_check[allowed_edges], edges_tail_to_check[allowed_edges])) + \
                    list(zip(edges_tail[allowed_edges_final], edges_head[allowed_edges_final])) + \
                    list(zip(edges_head[allowed_edges_final], edges_tail[allowed_edges_final]))
        else:
            # print('')
            # print('       !!!     WARNING     !!!')
            subblock_print('Skipping pseaudo-coastline intersection check.', disable_prints=disable_prints)
            if len(coast_lines_to_use_) == 0:
                subblock_print('No coast detected.', disable_prints=disable_prints)
            # print('')
            edges = list(zip(edges_tail, edges_head)) + list(zip(edges_head, edges_tail))

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start)
        namelist.CPUtimes = namelist.CPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("Pseudo-coastline vs. edges intersection: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)

    return edges


def coast_intersect(edges_y, edges_x, coast_lines, coastP_dict, kdt, minCoastDist=0, forbidden_area_polygon=None, disable_prints=False):
    allowed_edges = []

    edges_list = zip(edges_y, edges_x) if disable_prints else tqdm(list(zip(edges_y, edges_x)),desc=get_now_time() + ' [INFO]', colour='GREEN',file=sys.stdout)
    for y, x in edges_list:
        allowed_edges = allowed_edges + [check_edge(y, x, coast_lines, coastP_dict, kdt, minCoastDist=minCoastDist, forbidden_area_polygon=forbidden_area_polygon)]

    return allowed_edges


def get_coastP_dict_key(point):
    return '_'.join(['%.10f' % v for v in point])


def check_edge(edge_y, edge_x, coast, coastP_dict, kdt, minCoastDist=0, forbidden_area_polygon=None):
    """

    returns True if the edges do not intersect any coast point, False otherwise

    """

    if forbidden_area_polygon is not None:
        # check intersection of edge with polygons
        ls = LineString([(edge_x[i], edge_y[i]) for i in range(len(edge_x))])
        if any([pp.intersects(ls) for pp in forbidden_area_polygon.geometry if pp is not None and not pp.is_empty]):
            return False

    # compute edge center and edge length as euclidean_dist(edge_head, edge_tail)
    edgeC = [(edge_x[1] + edge_x[0]) / 2, (edge_y[1] + edge_y[0]) / 2]
    edgeL = np.sqrt((edge_x[1] - edge_x[0]) ** 2 + (edge_y[1] - edge_y[0]) ** 2)
    # get coast points inside the ball centered in edgeC with radius = edgeL (safer than edgeL/2)
    if minCoastDist > 0:
        # account for long edges
        # sample 50 points along the edge and check if are there any coast points closer than <minCoastDist>
        npoints = 50
        ex_list = np.linspace(edge_x[0], edge_x[1], npoints)
        ey_list = np.linspace(edge_y[0], edge_y[1], npoints)
        for ex, ey in zip(ex_list[1:-1], ey_list[1:-1]):
            if len(kdt.query_ball_point((ex, ey), minCoastDist)) > 0:
                return False

    intersecting_points = kdt.data[kdt.query_ball_point(edgeC, edgeL)].tolist()

    sub_coast = []
    sub_coast_ids = set()

    # for each intersecting coast point add to sub_coast_ids the coastline paths it belongs to
    # mapping coast_point : coast_poly
    for p in intersecting_points:
        pkey = get_coastP_dict_key(p)
        if pkey in coastP_dict:
            [sub_coast_ids.add(path_idx) for path_idx in coastP_dict[pkey]]

    [sub_coast.append(coast[path_idx]) for path_idx in sub_coast_ids]

    for k in sub_coast:
        x, y = intersection(edge_x, edge_y, k.vertices[:, 0], k.vertices[:, 1])

        if len(x) != 0:
            return False

    return True


def coast_proximity(nodes_y, nodes_x, coast_kdt, search_radius, disable_prints=False):
    """

    Parameters
    ----------
    nodes_y
    nodes_x
    full_coast
    search_radius
    use_kdt: bool, optional
        whether to use QuadTree to check coast proximity

    Returns
    -------

    """
    # full_coast = np.array([j for i in coast_lines for j in i.vertices])

    # print(full_coast.shape[0], '-----------')
    nodes_near_coast = []

    # print('use kdt')
    nodes_y_list = nodes_y if disable_prints else tqdm(nodes_y, desc=get_now_time() + ' [INFO]', colour='GREEN',
                                                       file=sys.stdout)
    for iy, y in enumerate(nodes_y_list):
        for ix, x in enumerate(nodes_x):
            if len(coast_kdt.query_ball_point([x, y], r=search_radius, p=2)) > 0:
                nodes_near_coast = nodes_near_coast + [iy * len(nodes_x) + ix]

    return set(nodes_near_coast)
