"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import sys
import time
import numpy as np
import networkx as nx
from tqdm import tqdm

from Utilita.console_logger import subblock_print, block_print, myWprint, get_now_time
from Utilita.pathDefinition import get_path
from _a_Grafi.utils_Grafi import get_extended_graph_name

def graph_nodes_init(graph_name, disable_prints=False):
    extended_graph_name = get_extended_graph_name(graph_name)
    g = nx.MultiDiGraph()
    file = np.load(get_path('graph') + '%s/node_location.npz' % extended_graph_name)

    node_list = list(enumerate(file['node'])) if disable_prints else tqdm(list(enumerate(file['node'])), desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout)
    for i, ID in node_list:
        g.add_node(ID, lon=file['lon'][i], lat=file['lat'][i], use=-1)
    return g


def make_nx_graph(graph_name, sh_delay, sh_CO2, disable_prints=False):
    # load graph nodes
    block_print('Populating networkX graph', disable_prints=disable_prints)
    subblock_print('init nx nodes...', disable_prints=disable_prints)
    g = graph_nodes_init(graph_name, disable_prints=disable_prints)
    extended_graph_name = get_extended_graph_name(graph_name)
    # load edge identifiers
    edges = np.load(get_path('graph') + '%s/%s.npz' % (extended_graph_name, extended_graph_name))['edges']

    # assign edge weights to graph
    subblock_print('assign edge weights to graph...', disable_prints=disable_prints)
    if np.prod(np.shape(sh_CO2)) > 1e7:
        myWprint('RAM intensive procedure. Check your RAM occupation during this phase.', disable_prints=disable_prints)

    row_list = range(np.shape(edges)[0]) if disable_prints else tqdm(range(np.shape(edges)[0]), desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout)

    if sh_CO2.any():
        try:
            for row_idx in row_list:
                g.add_edge(edges[row_idx][0], edges[row_idx][1], time=(sh_delay[row_idx][:]), CO2t=(sh_CO2[row_idx][:]))
        except Exception:
            for row_idx in row_list:
                g.add_edge(edges[row_idx][0], edges[row_idx][1], time=(sh_delay[row_idx]), CO2t=(sh_CO2[row_idx]))
    else:
        try:
            for row_idx in row_list:
                g.add_edge(edges[row_idx][0], edges[row_idx][1], time=(sh_delay[row_idx][:]))
        except Exception:
            for row_idx in row_list:
                g.add_edge(edges[row_idx][0], edges[row_idx][1], time=(sh_delay[row_idx]))
    return edges, g


def make_dist_graph(graph_name, sh_delay, dist, disable_prints=False):
    # load graph nodes
    g = graph_nodes_init(graph_name, disable_prints=disable_prints)
    extended_graph_name = get_extended_graph_name(graph_name)
    # load edge identifiers
    edges = np.load(get_path('graph') + '%s/%s.npz' % (extended_graph_name, extended_graph_name))['edges']

    # assign edge weights to graph
    try:
        for row_idx in range(np.shape(edges)[0]):
            g.add_edge(edges[row_idx][0], edges[row_idx][1], time=(sh_delay[row_idx][:]), dist=(dist[row_idx][:]))
    except Exception:
        for row_idx in range(np.shape(edges)[0]):
            g.add_edge(edges[row_idx][0], edges[row_idx][1], time=(sh_delay[row_idx]), dist=(dist[row_idx]))

    return edges, g