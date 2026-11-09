"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import networkx as nx

from Navi.MAIN_vesselModels_use import is_sailboat
from Utilita.utils import get_node_ID
from _e_Visualizzazioni.isolines import writeIsolinesTable
from Utilita.read_namelists import read_namelist
from _d_Tracce import pathInfo as pinfo


def gdt_compute(namelist, graph, startID, arrivalID, write_iso_table=True):

    # if is_sailboat(namelist.vessel) and False:
        # no more dyn gdt
        # gdt_times, distance, path, opt_t_path = pinfo.selectOpt(namelist, graph, 'dist', int(startID),
        #                                                             int(arrivalID), 'dist')
    # else:
    ## single_source_dijkstra
    distance_dic, path_dic = nx.single_source_dijkstra(graph, startID, None, weight='weight')
    if write_iso_table:
        writeIsolinesTable(namelist, distance_dic, 'dist')

    if arrivalID not in path_dic.keys():
        raise Exception('[ERROR] in gdt_compute() couldn\'t reach arrival node')

    distance = [distance_dic[x] for x in path_dic[arrivalID]]
    path = [int(x) for x in path_dic[arrivalID]]

    return path, distance


if __name__ == "__main__":

    graph_name = 'AdriaticSea_nu06_inv024_T07'
    start_coords = [41.11, 16.96]
    arrival_coords = [44.12, 15.19]
    print('Getting nodes IDs...')
    startID = str(get_node_ID(graph_name, start_coords))
    arrivalID = str(get_node_ID(graph_name, arrival_coords))
    print('Calculating geodetic track...')
    path, distance = gdt_compute(graph_name, startID, arrivalID)
    print('Visited nodes: ' + path)
    print('Total distance covered: ' + str(distance[-1]))
