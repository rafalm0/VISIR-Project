"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from _c_Pesi.readEdgeWeight import readWeights
from _c_Pesi.MAIN_Pesi import makePesi
from Utilita.console_logger import subblock_print


def get_edge_weight(namelist, disable_prints=False):
    # readWeights(namelist)
    try:
        subblock_print('Reading edge weights.', disable_prints=disable_prints)
        # namelist.timeGrid.Ntau = namelist.timeGrid.Ntau + 4
        return readWeights(namelist, disable_prints=disable_prints)
    except Exception:
        subblock_print('Edge weights files not found.', disable_prints=disable_prints)
        subblock_print('Computing now.', disable_prints=disable_prints)
        # namelist.timeGrid.Ntau = namelist.timeGrid.Ntau + 4
        return makePesi(namelist, 1, disable_prints=disable_prints)