"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from Navi.VesselClasses.UnigeSailboatClass import UnigeSailboatClass

class UnigeSwan60FDClass(UnigeSailboatClass):
    """
    UnigeSwan60FDClass implements UnigeSailboatClass
    It also extends UnigeSailboatClass with Swan_60FD-specific variables and methods
    """

    def __init__(self, psi, wind, check=1):
        ship_id = 'unige_Swan_60FD'
        # Vw : nogo_psi dictionary
        # Vw should be decreasing
        nogo_thresh = {25: 56.6, 20: 56.68, 15: 33.87, 10: 28.39, 5: 30.01}
        # call constructor of UnigeSailboatClass
        super().__init__(ship_id, psi, wind, nogo_thresh, check=check)
