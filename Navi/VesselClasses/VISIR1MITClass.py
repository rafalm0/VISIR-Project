"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np

from Navi.VesselClasses.VISIR1MotorboatClass import VISIR1MotorboatClass


class VISIR1MITClass(VISIR1MotorboatClass):
    """
    VISIR1MIT class implements VISIR1MotorboatClass
    """

    def __init__(self, data_dict, check=1):
        # `Navi/MAIN_vesselModels_use.py:vessel_class_switch` constructs every
        # non-DFDS motorboat as `vessel_model(data_dict)`. This class still had
        # the pre-data_dict signature `(psi, Hs, EngLoad)`, so building it
        # raised "missing 2 required positional arguments: 'Hs' and 'EngLoad'"
        # — swallowed by makePesi, which is why the VISIR1b benchmark could
        # only ever run off previously-saved edge weights.
        ship_id = 'VISIR1_MIT'
        # call constructor of VISIR1MotorboatClass
        super().__init__(ship_id, data_dict['psi'], data_dict['Hs'],
                         data_dict['EngLoad'], check=check)


    def LUT_model(self):
        Power_idx = np.argmin(abs(self.ship_LUT['Plevel'] - self.EngLoad * 1e-2))
        # LUT query @ power level
        # EngLoad * 1e-2 as row index
        # Hs             as col index
        return np.squeeze(np.interp(self.Hs, self.ship_LUT['Hs'], self.ship_LUT['v'][:, Power_idx]))