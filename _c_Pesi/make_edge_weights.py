"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from copy import deepcopy

from Utilita.pathDefinition import get_path
import numpy as np
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.readConstatsFile import readConstants


def edge_weight(namelist, F, omega_parall, omega_cross, CO2_rate):
    # this is done to handle VISIR1_MarkoPolo
    # see rows from 35 on
    CO2_rate_ret = deepcopy(CO2_rate)
    extended_graph_name = get_extended_graph_name(namelist.graph)
    graphDir = get_path('graph') + extended_graph_name + '/'

    e_len = np.load(graphDir + 'edgeLengths.npz')['edges_lengths']

    if namelist.forcing.current or namelist.forcing.stokes:
        # cross Flow condition, cf. Eq.18 of gmd-2023
        smallCrossFlow = np.where(np.abs(omega_cross) <= F)
        # TODO if len(smallCrossFlow)==0  exit with message 'thrust is not enough for balancing cross flow'

        SOG = np.ones_like(omega_cross) * np.nan
        # Linear superposition of STW and ocean current velocity: (cf.gmd-12, Eq.1 and 8):
        SOG[smallCrossFlow] = np.add(omega_parall[smallCrossFlow],
                                     np.sqrt(np.add(np.power(F[smallCrossFlow], 2),
                                                    - np.power(omega_cross[smallCrossFlow], 2))))
    else:
        SOG = F

    # mask edges unavailable for sailing (cf Eq.9):
    SOG[SOG < 0] = np.nan

    # Edge delay (cf.gmd-12, Eq.12):
    sh_delay = (e_len / SOG.T).T

    if namelist.vessel == 'VISIR1_MarkoPolo':
    # if namelist.vessel in ['VISIR1_MIT', 'VISIR1_MarkoPolo']:
        # CO2rate for VISIR1_MarkoPolo (can be extended for First367's leeway also)
        # sailboat case already managed by vessel response
        # code taken from
        # edge_delay_computation(...) @ Pesi/makeEdgeWeight.py - rows 158-60
        const = readConstants()
        CO2_convFactor = const['physics']['CO2_convFactor']
        CO2_rate_ret = CO2_convFactor * np.power(F, 3)

    sh_CO2t = np.multiply(CO2_rate_ret, sh_delay)

    sh_delay = sh_delay if len(np.shape(sh_delay)) > 1 else sh_delay.reshape(-1, 1)
    sh_CO2t  = sh_CO2t if len(np.shape(sh_CO2t)) > 1 else sh_CO2t.reshape(-1, 1)

    return SOG, sh_delay, sh_CO2t, CO2_rate_ret


