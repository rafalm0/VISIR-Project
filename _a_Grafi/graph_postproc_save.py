"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from Utilita.ProjectorClass import ProjectorClass
from Utilita.angular_utils import *
import numpy as np
import os
from Utilita.console_logger import subblock_print, block_print
from Utilita.profiling import peak_rss_MB
import networkx as nx
import time

from Utilita.pathDefinition import get_path
from Utilita.utils import geo_dist
from _a_Grafi.proc_edges import edge_center_calculation
from _a_Grafi.utils_Grafi import get_extended_graph_name_from_namelist, compute_edge_orientation

# todo make simpler functions
def graph_save(namelist, edges, nodes, t0=np.nan, disable_prints=False):
    block_print('Graph saving', disable_prints=disable_prints)
    graph_name = get_extended_graph_name_from_namelist(namelist)
    # graph_name = namelist.productName + '_nu' + str(namelist.geometry.nu).zfill(2) + '_inv' + str(
    #     int(namelist.geometry.invDx)).zfill(3) + '_T' + str(int(namelist.bathymetry.maxDraught)).zfill(2)

    outDir = get_path('graph') + graph_name + '/'
    os.makedirs(outDir, exist_ok=True)


    free_nodes = list(set(np.array(edges)[:, 0]))
    g = nx.DiGraph()
    g.add_nodes_from(free_nodes)
    g.add_edges_from(edges)

    subblock_print('Saving nodes...', disable_prints=disable_prints)
    nj = nodes.lon.size
    nodes_coords = np.array([(k, nodes.lat[k // nj], nodes.lon[k % nj]) for k in free_nodes])  # node_idx, lat, lon  # assuming regular grid
    planar_nodes_coords = np.array([(k, nodes.y[k // nj], nodes.x[k % nj]) for k in free_nodes])

    np.savez(outDir + 'node_location', node=free_nodes, lat=nodes_coords[:, 1], lon=nodes_coords[:, 2],
             y=planar_nodes_coords[:, 1], x=planar_nodes_coords[:, 2]
             )

    if namelist.profiling == 1:
        time_start = time.perf_counter()

    subblock_print('Saving edges geometry...', disable_prints=disable_prints)

    # subblock_print('Saving edges...')
    np.savez(outDir + graph_name,
             edges=edges,
             y=nodes.y, x=nodes.x,
             lat=nodes.lat, lon=nodes.lon)

    edge_center_calculation(graph_name)

    # print('Edges orientations...')
    edge_orientation = compute_edge_orientation(edges, planar_nodes_coords)

    np.savez(outDir + 'edge_orientation', edges=edges, orientation_yx=edge_orientation)

    # save graph metadata (nodes, nedges)
    with open(outDir + '_metadata', 'w', encoding='utf-8') as fout:
        fout.write(f'number of nodes: {len(free_nodes)}\nnumber of edges: {len(edge_orientation)}')

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start)
        namelist.CPUtimes = namelist.CPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("edges geometry: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)
        time_start = time.perf_counter()

    edges_lat = nodes.lat[np.array(edges) // nj]  # assuming regular grid
    edges_lon = nodes.lon[np.array(edges) % nj]
    tail_coords = zip(edges_lat[:, 0], edges_lon[:, 0])
    head_coords = zip(edges_lat[:, 1], edges_lon[:, 1])
    edges_lengths = [geo_dist(a, b) for a, b in zip(tail_coords, head_coords)]
    subblock_print('Populating and saving networkX graph...', disable_prints=disable_prints)
    g.add_weighted_edges_from(zip(np.array(edges)[:, 0], np.array(edges)[:, 1], edges_lengths))

    np.savez(outDir + 'edgeLengths', edges_lengths=edges_lengths)
    nx.write_weighted_edgelist(g, outDir + graph_name + '.weighted_edgelist')

    if namelist.profiling == 1:
        time_elapsed = (time.perf_counter() - time_start)
        namelist.CPUtimes = namelist.CPUtimes + [time_elapsed]
        memMB = peak_rss_MB()
        subblock_print("graph save: %5.1f secs %5.1f MB peak RAM" % (time_elapsed, memMB), disable_prints=disable_prints)

    return
