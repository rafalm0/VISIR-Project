"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np

from Navi.VesselClasses.MotorboatClass import MotorboatClass
from Utilita.ai_utils import neural_network_timestepwise_model, neural_network_alltimesteps_model
from Utilita.bspline_utils import bspline_timestepwise_model, bspline_alltimesteps_model


class ExtraMotorboatClass(MotorboatClass):
    """
    ExtraMotorboat class implements MotorboatClass
    It also extends MotorboatClass with Extra-specific variables and methods
    """

    def __init__(self, ship_id, data_dict, check=1):
        # print('class creation')
        # define available evaluation type
        eval_types = ['s']
        # call constructor of MotorboatClass
        super().__init__(ship_id, data_dict, eval_types, check=check)
        # define a dictionary of functions (aka models)
        self.models_dict = {
            'all-timesteps': {
                's': bspline_alltimesteps_model
            },
            'timestep-wise': {
                's': bspline_timestepwise_model
            }
        }

    def STW_model(self, eval_type='n', timestep_wise=False):
        self.check_eval_type(eval_type)
        choosen_model = self.get_model(timestep_wise, eval_type)
        if eval_type == 's':
            return choosen_model(self.psi, self.Hs, 'STW', self.ship_id, EngLoad=self.EngLoad)
        

    def CO2rate_model(self, eval_type=None, timestep_wise=None):
        self.check_eval_type(eval_type)
        choosen_model = self.get_model(timestep_wise, eval_type)
        if eval_type == 's':
            return choosen_model(self.psi, self.Hs, 'CO2rate', self.ship_id, EngLoad=self.EngLoad)  # kg/h -> ton/h

