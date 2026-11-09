"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np
from Navi.VesselClasses.MotorboatClass import MotorboatClass

class VISIR1MotorboatClass(MotorboatClass):
    """
    VISIR1MotorboatClass class implements MotorboatClass
    It also extends MotorboatClass with VISIR1-specific variables and methods
    """

    def __init__(self, ship_id, psi, Hs, EngLoad, check=1):
        # define available evaluation type
        eval_types = ['l']
        # call constructor of MotorboatClass
        super().__init__(ship_id, {'psi':psi, 'Hs': Hs, 'EngLoad': EngLoad}, eval_types, check=check)
        self.ship_LUT = self.load_and_return_LUT()
        # define a dictionary of functions (aka models)
        self.models_dict = {
            'all-timesteps': {
                'l': self.LUT_model,
            },
            'timestep-wise': {
                'l': self.LUT_model,
            }
        }

    def STW_model(self, eval_type='l', timestep_wise=False):
        self.check_eval_type(eval_type)
        choosen_model = self.get_model(timestep_wise, eval_type)
        if eval_type == 'l':
            return choosen_model()


    def LUT_model(self):
        Power_idx = np.argmin(abs(self.ship_LUT['Plevels'] - self.EngLoad * 1e-2))
        # LUT query @ power level
        # EngLoad * 1e-2 as row index
        # Hs             as col index
        return np.squeeze(np.interp(self.Hs, self.ship_LUT['Hs'], self.ship_LUT['v'][Power_idx]))


    def CO2rate_model(self, eval_type=None, timestep_wise=None):
        # no CO2rate for VISIR1 computed in Main_Pesi
        return np.zeros_like(self.Hs) * np.nan

    def power_model(self):
        # no power model in VISIR1
        return np.zeros_like(self.Hs) * np.nan

