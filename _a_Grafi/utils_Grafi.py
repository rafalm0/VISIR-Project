"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""
import os.path

from Utilita.angular_utils import planarGridDirections
from Utilita.console_logger import subblock_print, myWprint
from Utilita.read_namelists import read_namelist
from _a_Grafi.proc_bathy import resample_bathy, load_bathy
from Utilita.pathDefinition import get_path
import numpy as np
from Utilita.ProjectorClass import ProjectorClass


def get_extended_graph_name_from_namelist(namelist, return_graph_limits=False):
    """
    function that computes and returns product name from graph name
    by adding geometry and bathy info
    """

    aname = namelist.productName
    nu, invDx = \
        str(namelist.geometry.nu).zfill(2), \
        str(int(np.round(namelist.geometry.invDx, 0))).zfill(3)
    maxDraught = int(namelist.bathymetry.maxDraught)
    maxDraught = str(maxDraught).zfill(2) if maxDraught >= 0 else str(maxDraught)
    extended_graph_name = f'{aname}_nu{nu}_inv{invDx}_T{maxDraught}'

    if return_graph_limits:
        graph_limits = [namelist.extremes.lonMin, namelist.extremes.lonMax, namelist.extremes.latMin,
                        namelist.extremes.latMax]
        grafi_prod_root = get_path('graph')
        node_loc_path = f'{grafi_prod_root}/{extended_graph_name}/node_location.npz'
        if os.path.exists(node_loc_path):
            node_loc = np.load(node_loc_path)
            nmin = lambda x: np.nanmin(x)
            nmax = lambda x: np.nanmax(x)
            lonMin, lonMax, latMin, latMax = nmin(node_loc['lon']), nmax(node_loc['lon']), nmin(node_loc['lat']), nmax(node_loc['lat'])
            graph_limits = [lonMin, lonMax, latMin, latMax]

        return extended_graph_name, graph_limits, 1 / float(namelist.geometry.invDx)

    return extended_graph_name


def get_extended_graph_name(graph_name, return_graph_limits=False):
    """
    function that computes and returns product name from graph name
    by adding geometry and bathy info
    """
    namelist = read_namelist(graph_name, 'Grafi')

    return get_extended_graph_name_from_namelist(namelist, return_graph_limits=return_graph_limits)


def get_graph_parameters(graph_name):
    namelist = read_namelist(graph_name, 'Grafi')
    nu, invDx = int(namelist.geometry.nu), int(np.round(namelist.geometry.invDx, 0))
    return nu, invDx

def project_latlon_from_dict(input_dict, lon_0=0):
    """
    Function used to project (lat, lon) WGS84,
    stored in a dictionary, into (y, x) Mercator coordinates.
    (only used to project graph from tits-2019 numerical benchmark)
    """
    projector = ProjectorClass(lon_0=lon_0)
    return np.array([projector.project(in_lat, in_lon) for in_lat, in_lon in zip(input_dict['lat'], input_dict['lon'])])

def load_edge_orientation(extended_graph_name, output_shape=None):
    psi_e = np.load(get_path('graph') + '%s/edge_orientation.npz' % extended_graph_name)[
        # 'orientation']  # From north, clockwise, in latlon
        'orientation_yx']  # From north, clockwise, in Mercator yx
    if output_shape is not None:
        psi_e = (psi_e * np.ones([output_shape[1], 1])).T  # adding temporal dimension
    return psi_e


def get_graph_info(graph_name, lon_0=0):
    graph_info = {}

    extended_graph_name = get_extended_graph_name(graph_name)
    graphDir = get_path('graph') + extended_graph_name + '/'

    graph_info['graph_name'] = graph_name
    graph_info['ext_graph_name'] = extended_graph_name

    nodes_npz = np.load(graphDir + 'node_location.npz')
    graph_info['nodes'] = {dkey: nodes_npz[dkey] for dkey in list(nodes_npz)}

    edges_npz = np.load(graphDir + '%s.npz' % extended_graph_name)
    graph_info['edges'] = {dkey: edges_npz[dkey] for dkey in list(edges_npz)}

    edges_centers_npz = np.load(graphDir + 'edgeCenters.npz')
    graph_info['edges_center'] = {dkey: edges_centers_npz[dkey] for dkey in list(edges_centers_npz)}

    if 'x' not in graph_info['nodes'].keys():
        # subblock_print('Unprojected graph in input. Projecting nodes and edges...')
        # project nodes
        yx_nodes = project_latlon_from_dict(graph_info['nodes'], lon_0=lon_0)
        graph_info['nodes']['y'] = yx_nodes[:, 0]
        graph_info['nodes']['x'] = yx_nodes[:, 1]
        # if 'x' not in graph_info['edges_center'].keys():
        # project edge centers
        yx_edges_center = project_latlon_from_dict(graph_info['edges_center'], lon_0=lon_0)
        graph_info['edges_center']['y'] = yx_edges_center[:, 0]
        graph_info['edges_center']['x'] = yx_edges_center[:, 1]
        # subblock_print('Recomputing and saving edge orientation...')
        # Recompute edges orientation (used for legacy reasons [tits-2019])
        psi_e = np.load(graphDir + 'edge_orientation.npz')['orientation']
        # edges = np.load(graphDir + extended_graph_name+'.npz')
        planar_nodes_coords = np.array([(y, x)
                                        for y, x in
                                        zip(graph_info['nodes']['y'], graph_info['nodes']['x'])])
        orientation_yx = compute_edge_orientation(graph_info['edges']['edges'], planar_nodes_coords)
        graph_info['psi_e'] = orientation_yx
        graph_info['sinPsi_e'] = np.sin(np.deg2rad(graph_info['psi_e']))
        graph_info['cosPsi_e'] = np.cos(np.deg2rad(graph_info['psi_e']))
        # save orientation again for all modules
        np.savez(f'{graphDir}/edge_orientation.npz',
                 orientation=psi_e,
                 orientation_yx=orientation_yx)
    else:
        graph_info['psi_e'] = load_edge_orientation(extended_graph_name)

    graph_info['sinPsi_e'] = np.sin(np.deg2rad(graph_info['psi_e']))
    graph_info['cosPsi_e'] = np.cos(np.deg2rad(graph_info['psi_e']))

    return graph_info


def compute_edge_orientation(edges, planar_nodes_coords):
    free_nodes = list(set(np.array(edges)[:, 0]))
    planar_coords = np.array([(k, lat, lon) for k, (lat, lon) in enumerate(planar_nodes_coords)]) if len(planar_nodes_coords[0]) < 3 else planar_nodes_coords
    # print('Edges orientations...')
    p = np.vstack((planar_coords[:, 1], planar_coords[:, 2]))
    # p = np.vstack((nodes_coords[:, 1], nodes_coords[:, 2]))
    rank = np.argsort(free_nodes)

    A, B = p[:, rank[np.searchsorted(free_nodes, edges, sorter=rank)]].T  # A = tail, B = head
    V = B - A

    return planarGridDirections(V[:, 1], V[:, 0])  # planarGridDirections input order is X, Y


def check_and_shrink_graph_coords(namelist, coords, stp, use_bathy):
    # check bbox extremes type
    if not all(map(lambda x: isinstance(x, int) or isinstance(x, float), coords.values())):
        raise Exception('Error in graph bounding box. Non numerical extremes.')

    # check bbox extremes consistency: mins < maxs
    if coords.latMin >= coords.latMax or (coords.lonMin >= coords.lonMax and coords.lonMin*coords.lonMax > 0):
        raise Exception(
            'Error in graph bounding box. the following must hold:\n\t\tlatMin < latMax AND ( lonMin < lonMax OR (lonMin > lonMax AND lonMin*lonMax < 0) )')

    if not use_bathy: return coords
    # shrink graph if there's no enough space between bathy and graph
    bathy, nameVar = load_bathy(namelist)  # [DONE MS] (GM,MLS) mv down or clear

    # get bathy extremes
    lat_var = [x for x in bathy.variables if x.startswith('lat')][0]
    lon_var = [x for x in bathy.variables if x.startswith('lon')][0]
    bathyLatMin, bathyLatMax = np.min(bathy.variables[lat_var]), np.max(bathy.variables[lat_var])
    bathyLonMin, bathyLonMax = np.min(bathy.variables[lon_var]), np.max(bathy.variables[lon_var])

    # free bathy space
    del bathy, nameVar

    # check bbox min extremes < bathy max extremes
    if coords.latMin >= bathyLatMax or coords.lonMin >= bathyLonMax:
        raise Exception('Error in graph bounding box. No overlap between graph and bathymetry.')

    # check graph is completely contained in bathy bounding box
    if coords.latMin <= bathyLatMin:
        raise Exception(f'Graph bounding box not entirely contained within the bathymetry: coords.latMin <= bathy.latMin\n\t\tcoords.latMin = {coords.latMin}\n\t\tbathy.latMin = {bathyLatMin}\n\t\teither increase coords.latMin or reduce bathy.latMin')
        # myWprint('graph.latMin <= bathy.latMin  =>  setting graph.latMin = bathy.latMin + 1/invDx')
        # coords.latMin = bathyLatMin + stp

    if coords.latMax >= bathyLatMax:
        raise Exception(f'Graph bounding box not entirely contained within the bathymetry: coords.latMax >= bathy.latMax\n\t\tcoords.latMax = {coords.latMax}\n\t\tbathy.latMax = {bathyLatMax}\n\t\teither reduce coords.latMax or increase bathy.latMax')
        # myWprint('graph.latMax >= bathy.latMax  =>  setting graph.latMax = bathy.latMax - 1/invDx')
        # coords.latMax = bathyLatMax - stp

    if coords.lonMin <= bathyLonMin:
        raise Exception(f'Graph bounding box not entirely contained within the bathymetry: coords.lonMin <= bathy.LonMin\n\t\tcoords.lonMin = {coords.lonMin}\n\t\tbathy.lonMin = {bathyLonMin}\n\t\teither increase coords.lonMin or reduce bathy.LonMin')
        # myWprint('graph.lonMin <= bathy.lonMin  =>  setting graph.lonMin = bathy.lonMin + 1/invDx')
        # coords.lonMin = bathyLonMin + stp

    if coords.lonMax >= bathyLonMax:
        raise Exception(f'Graph bounding box not entirely contained within the bathymetry: coords.lonMax >= bathy.LonMax\n\t\tcoords.lonMax = {coords.lonMax}\n\t\tbathy.lonMax = {bathyLonMax}\n\t\teither reduce coords.lonMax or increase bathy.LonMax')
        # myWprint('graph.lomMax >= bathy.lonMax  =>  setting graph.lonMax = bathy.lonMax - 1/invDx')
        # coords.lonMax = bathyLonMax - stp

    # compute x/y deltas between bathy and updated graph extremes
    deltalam, deltalaM = bathyLatMin - coords.latMin, bathyLatMax - coords.latMax
    deltalom, deltaloM = bathyLonMin - coords.lonMin, bathyLonMax - coords.lonMax

    # shrink graph extremes if still too close to bathy
    if coords.latMin < bathyLatMin and np.abs(deltalam) >= stp:
        # myWprint('[WARNING] |graph.latMin - bathy.latMin| < 1\invDx  =>  setting graph.latMin += 1/invDx')
        coords.latMin += stp
    if coords.latMax > bathyLatMax and np.abs(deltalaM) >= stp:
        # myWprint('[WARNING] |graph.latMax - bathy.latMax| < 1\invDx  =>  setting graph.latMax -= 1/invDx')
        coords.latMax -= stp
    if coords.lonMin < bathyLonMin and np.abs(deltalom) >= stp:
        # myWprint('[WARNING] |graph.lonMin - bathy.lonMin| < 1\invDx  =>  setting graph.lonMin += 1/invDx')
        coords.lonMin += stp
    if coords.lonMax > bathyLonMax and np.abs(deltaloM) >= stp:
        # myWprint('[WARNING] |graph.lonMax - bathy.lonMax| < 1\invDx  =>  setting graph.lonMax -= 1/invDx')
        coords.lonMax -= stp

    return coords

inside_lat = lambda x,glatMin,glatMax : x>=glatMin and x<=glatMax
def inside_lon(x, glonMin, glonMax):

    if glonMin >= 0 >= glonMax:  # pacific/dateline case
        x = x if x <= 180 else x % 180 - 180
        return x >= glonMin or x <= glonMax

    elif glonMin >= 0 and glonMax >= 0:  # all positive
        x = x if x >= 0 else 360 + x

    elif glonMin <= 0 and glonMax <= 0:  # all negative
        x = x if x <= 180 else x % 180 - 180

    elif glonMin <= 0 <= glonMax:  # across 0
        x = x if x <= 180 else x % 180 - 180

    return glonMin <= x <= glonMax


def check_tracce_coords(sla, ala, slo, alo, glatMin, glatMax, glonMin, glonMax):
    """
    check that start and arrival coordinates are inside graph bbox.
    """

    if not inside_lat(sla, glatMin, glatMax):
        myWprint(f'Starting latitude outside the graph bounding box:\n\tgraph latitudes in [{glatMin}, {glatMax}], provided latitude {sla} ')

    if not inside_lat(ala, glatMin, glatMax):
        myWprint(f'Arrival latitude outside the graph bounding box:\n\tgraph latitudes in [{glatMin}, {glatMax}], provided latitude {ala}')

    if not inside_lon(slo, glonMin, glonMax):
        myWprint(f'Starting longitude outside the graph bounding box:\n\tgraph longitudes in [{glonMin}, {glonMax}], provided longitude {slo}')

    if not inside_lon(alo, glonMin, glonMax):
        myWprint(f'Arrival longitude outside the graph bounding box:\n\tgraph longitudes in [{glonMin}, {glonMax}], provided longitude {alo}')
