"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from Utilita.console_logger import eprint
from _d_Tracce import weighted as wgt
from _d_Tracce import weighted_tdep as wtdep
from Utilita.readConstatsFile import readConstants
import time
import numpy as np
from _e_Visualizzazioni.isolines import writeIsolinesTable


def findCost(graph, path):
    cost = 0
    i = 0
    for node in path:
        if i <= len(path) - 2:
            cost = cost + graph[node][path[i+1]]['weight']
            i = i + 1
        else:
            break
    return cost


def pathLabel(g, path):
    for node in path:
        g.nodes[node]['use'] = 0


def selectOpt(file, g, optim_obj, startID, targetID, Var2=None, disable_prints=False):
    # `opt_routine` is forced to 0 by Utilita/read_namelists.py, and both shipped
    # analytic namelists set it to 0 as well, so only this branch was ever reachable.
    # The alternative solvers (bidirectional Dijkstra, Yen KSP, Bellman-Ford, A*,
    # Goldberg-Radzik, Johnson) were removed for the v7 release.
    t0 = time.time()
    if file.Tdep == 0:
        # Tdep hardcoded to 1 in production; 0 only for the cycloid wave-analytic case
        Dtau = 99999
        costDict, pathDict = wgt.single_source_dijkstra(g, startID, optim_obj, target=targetID)
    else:
        # Tdep hardcoded to 1
        # this branch is used by
        #   . sailboat gdt with optim_obj == dist (dynamic gdt)
        #   . motor/sailboat opt optim_obj == time | CO2t (dynamic gdt)
        const = readConstants()
        hrs2min = const['conversion']['hrs2min']
        Dtau = file.timeGrid.Dtau / hrs2min
        costDict, pathDict = wtdep.single_source_dijkstra_tdep(Dtau, g, startID, optim_obj, target=targetID)

    writeIsolinesTable(file, costDict, optim_obj)
    try:
        path = pathDict[targetID]
    except Exception:
        eprint('No path found.', disable_prints=disable_prints)
        return [np.nan], [np.nan], [np.nan], time.time() - t0
    pathLabel(g, path)

    cumTimes = [0]
    if Var2:
        cumVar2 = [0]
    else:
        cumVar2 = [np.nan]
    exceededT_flag = 0
    try:
        maxIdx = np.shape(g.get_edge_data(path[0], path[1])[0].get(optim_obj))[0] - 1
    except Exception:
        maxIdx = 0

    for i, j in zip(path[:-1], path[1:]):
        try:
            timeIdx = int(cumTimes[-1]/Dtau)
            if timeIdx > maxIdx:
                timeIdx = maxIdx
                exceededT_flag = 1
            cumTimes = cumTimes + [cumTimes[-1] + g.get_edge_data(i, j)[0].get('time')[timeIdx]]
        except Exception:
            cumTimes = cumTimes + [np.nan]
        if Var2:
            cumVar2 = cumVar2 + [cumVar2[-1] + g.get_edge_data(i, j)[0].get(Var2)[timeIdx]]
        else:
            cumVar2 = cumVar2 + [np.nan]

    tf = time.time() - t0

    return cumTimes, cumVar2, path, tf
