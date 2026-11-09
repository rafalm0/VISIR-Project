"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import yaml


def write_anlt_log(outLog, namelist, graph, startID, targetID, t_path, t_info, t_tot):
    if '_log.yaml' not in outLog:
        outLog = outLog + '_log.yaml'
    vessel_name = namelist.vessel
    graph_name = namelist.graph
    vmax = 21.1
    output = {'Graph': {'Name': graph_name, 'n_nodes': graph.number_of_nodes(), 'n_edges': graph.number_of_edges()},
              'Extremes': {'Start': startID, 'Target': targetID},
              'Computation_time': {'Path': t_path, 'Voyage_info': t_info, 'Total': t_tot, 'Unit': 'seconds'},
              'Vessel': {'Name': vessel_name, 'Vmax': float(vmax)}
              }

    with open(outLog, 'w', encoding='utf-8') as yaml_file:
        yaml.dump(output, yaml_file, default_flow_style=False)

    return