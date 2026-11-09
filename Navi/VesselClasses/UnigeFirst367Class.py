"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from Navi.VesselClasses.UnigeSailboatClass import UnigeSailboatClass


class UnigeFirst367Class(UnigeSailboatClass):
    """
    UnigeFirst367Class implements UnigeSailboatClass
    It also extends UnigeFirst367Class with First_367-specific variables and methods
    """

    def __init__(self, psi, wind, check=1):
        ship_id = 'unige_First_367'
        # Vw : nogo_psi dictionary
        # Vw should be decreasing
        nogo_thresh = {25: 55.85, 20: 56.03, 15: 34.55, 10: 27.76, 5: 29.21}
        # call constructor of UnigeSailboatClass
        super().__init__(ship_id, psi, wind, nogo_thresh, check=check)
