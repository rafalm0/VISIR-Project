"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from Navi.VesselClasses.UnizdMotorboatClass import UniZdMotorboatClass

class UnizdFerryClass(UniZdMotorboatClass):
    """
    UniZdFerryClass class implements UniZdMotorboatClass
    """

    def __init__(self, data_dict, check=1):
        ship_id = 'unizd_Ferry'
        # call constructor of UnizdMotorboatClass
        super().__init__(ship_id, data_dict, check=check)
