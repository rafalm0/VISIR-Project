"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np
from Utilita.console_logger import myWprint, eprint
from Utilita.readConstatsFile import readConstants

def inf2nan(list_in):
    return [np.nan if np.isinf(element) else element for element in list_in]

def trackMetrics(namelist, edge_idx, sh_delay, sh_CO2, optimPar):
    if namelist.Tdep == 0:
        cumtimes = np.cumsum([0] + [sh_delay[e_idx][0] for e_idx in edge_idx])
        cumCO2 =   np.cumsum([0] + [sh_CO2[e_idx][0] for e_idx in edge_idx])
        taus = np.zeros_like(cumtimes)
    if namelist.Tdep == 1:
        const = readConstants()
        hrs2min = const['conversion']['hrs2min']
        cumtimes = [0.0] + list(np.zeros_like(edge_idx))
        cumCO2   = [0.0] + list(np.zeros_like(edge_idx))
        taus = list(np.zeros_like(edge_idx))
        exceededT_flag = 0
        max_col = np.shape(sh_delay)[1] - 1
        for i, edge in enumerate(edge_idx):
            if (np.isnan(cumtimes[i])) or (np.isinf(cumtimes[i])):
                eprint('Least %s route not possible' % optimPar)
                cumtimes = [np.NaN] * len(cumtimes)
                cumCO2   = [np.NaN] * len(cumCO2)
                break
            col_idx = int((hrs2min * cumtimes[i]) // namelist.timeGrid.Dtau)
            sh_delay_col_idx = min(col_idx, np.shape(sh_delay)[1]-1)
            if col_idx > max_col:
                col_idx = max_col  # hypothesis of persistence of environmental state
                exceededT_flag = 1
            cumtimes[i + 1] = cumtimes[i] + sh_delay[edge_idx[i]][sh_delay_col_idx]
            cumCO2[i + 1]   = cumCO2[i]   + sh_CO2[edge_idx[i]][sh_delay_col_idx]
            taus[i] = col_idx * namelist.timeGrid.Dtau
        if exceededT_flag:
            taus = taus + [taus[-1]]
            myWprint("Navigation time exceed available environmental fields - assuming persisting conditions")
            with open(namelist.outDir + 'warning.txt', 'a+', encoding='utf-8') as f:
                f.write('Assuming persisting conditions during dist optimal simulation\n')
        else:
            taus = taus + [((hrs2min * cumtimes[-1]) // namelist.timeGrid.Dtau) * namelist.timeGrid.Dtau]

    if any(np.isnan(cumCO2)):
        cumCO2[0] = np.nan

    cumtimes = inf2nan(cumtimes)
    cumCO2 = inf2nan(cumCO2)
    taus = inf2nan(taus)

    return cumtimes, cumCO2, taus
