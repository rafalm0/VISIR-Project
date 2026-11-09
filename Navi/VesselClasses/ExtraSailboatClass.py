"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""


import numpy as np
from tqdm import tqdm

from Navi.VesselClasses.SailboatClass import SailboatClass
from Utilita.bspline_utils import bspline_alltimesteps_model, bspline_timestepwise_model

class ExtraSailboatClass(SailboatClass):
    """
    ExtraSailboatClass class implements SailboatClass
    It also extends SailboatClass with ExtraSailboat-specific variables and methods
    """

    def __init__(self, ship_id, psi, wind, nogo_thresh, check=1):
        self.ship_id = ship_id
        nogo_thresh = self.get_nogo_zone_dict()
        # define available evaluation type
        eval_types = ['s']
        # call constructor of SailboatClass
        super().__init__(ship_id, psi, wind, eval_types, nogo_thresh, check=check)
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
        return_data = []
        if eval_type == 's':
            return_data = choosen_model(self.psi, self.wind, 'STW', self.ship_id)
        return super().mask_nogo_zone(return_data)


    def leeway_model(self, timestep_wise, eval_type):
        self.check_eval_type(eval_type)
        choosen_model = self.get_model(timestep_wise, eval_type)
        return_data = []
        if eval_type == 's':
            return_data = choosen_model(self.psi, self.wind, 'leeway', self.ship_id)
        return super().mask_nogo_zone(return_data)
