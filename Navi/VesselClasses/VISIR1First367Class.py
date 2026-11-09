"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from Navi.VesselClasses.VISIR1SailboatClass import VISIR1SailboatClass


class VISIR1First367Class(VISIR1SailboatClass):
    """
    VISIR1First367Class implements VISIR1SailboatClass
    """

    def __init__(self, psi, wind, check=1):
        ship_id = 'VISIR1_First367'
        # Vw : nogo_psi dictionary
        # nogo-zone not defined in VISIR1
        nogo_thresh = {0: 0}
        # call constructor of VISIR1SailboatClass
        super().__init__(ship_id, psi, wind, nogo_thresh, check=check)
