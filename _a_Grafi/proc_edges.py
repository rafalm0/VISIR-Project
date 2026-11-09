"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np
from Utilita.ProjectorClass import ProjectorClass
from Utilita.utils import geo_dist as e_len
from Utilita.pathDefinition import get_path


def edge_center_calculation(graph_name):
    graphDir = get_path('graph')
    graph = np.load(graphDir + '%s/%s.npz' % (graph_name, graph_name))


    if 'crt_analytic' in graph_name or 'wave_analytic' in graph_name:
        nj = len(graph['lon'])
        center_lat = np.mean(graph['lat'][graph['edges'] // nj], axis=1)  # assuming regular grid
        center_lon = np.mean(graph['lon'][graph['edges'] % nj], axis=1)
        np.savez(graphDir + '%s/edgeCenters' % graph_name, edges=graph['edges'],
                 lon=center_lon, lat=center_lat)
    else:
        nj = len(graph['x'])
        center_y = np.mean(graph['y'][graph['edges'] // nj], axis=1)  # assuming regular grid
        center_x = np.mean(graph['x'][graph['edges'] % nj], axis=1)
        np.savez(graphDir + '%s/edgeCenters' % graph_name, edges=graph['edges'],
             x=center_x, y=center_y)

    return


def edge_length_calculation(graph_name):
    graphDir = get_path('graph')
    graph = np.load(graphDir + graph_name + '.npz')
    nj = len(graph['lon'])

    edges_lat = graph['lat'][graph['edges'] // nj]  # assuming regular grid
    edges_lon = graph['lon'][graph['edges'] % nj]
    tail_coords = zip(edges_lat[:, 0], edges_lon[:, 0])
    head_coords = zip(edges_lat[:, 1], edges_lon[:, 1])
    edges_lengths = [e_len(a, b) for a, b in zip(tail_coords, head_coords)]

    np.savez(graphDir + graph_name + 'edgeLengths', edges_lengths=edges_lengths)

    return


if __name__ == "__main__":

    graph_name = 'AdriaticSea_nu04_inv024_T07'
    edge_center_calculation(graph_name)
    edge_length_calculation(graph_name)
