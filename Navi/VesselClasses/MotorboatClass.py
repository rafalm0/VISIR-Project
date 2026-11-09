"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

# module used to create a deep copy of an object
# ref: https://www.programiz.com/python-programming/shallow-deep-copy
import copy
import numpy as np

from Navi.VesselClasses.VesselClass import VesselClass
from Utilita.read_namelists import read_namelist


class MotorboatClass(VesselClass):
    """
    Motorboat class implements VesselClass
    It also extends VesselClass with motorboat-specific variables and methods
    """

    def __init__(self, ship_id, data_dict, eval_types, check=1):
        # call constructor of VesselClass
        super().__init__(ship_id, data_dict.get('psi', 0), eval_types, remap_to_0180=check)
        # create deep-copy of inputs
        self.OLS_data_dict = data_dict.copy()
        if 'dfds' not in ship_id.lower():
            self.Hs = copy.deepcopy(data_dict['Hs'])
            # create cos_psi local variable
            self.cos_psi = np.cos(np.deg2rad(self.psi))
            self.EngLoad = copy.deepcopy(data_dict['EngLoad'])
            # define neural net input order and data dict
            self.nn_input_order = ['Hs', 'psi', 'EngLoad']
            self.nn_data_dict   = {"Hs": self.Hs, 'psi': self.psi, 'EngLoad': self.EngLoad}
            self.OLS_data_dict['alpha'] = self.OLS_data_dict.get('psi')

        self.OLS_data_dict['Load'] = np.ones_like(self.psi) * self.OLS_data_dict['EngLoad']
        self.OLS_data_dict['EngLoad'] = None
        self.OLS_data_dict['STW'] = self.OLS_data_dict.get('STW', None)
        # hull condition params (defaults to 0 for non-DFDS vessels)
        self.OLS_data_dict.setdefault('draft', data_dict.get('draft', 0))
        self.OLS_data_dict.setdefault('trim', data_dict.get('trim', 0))
        self.OLS_data_dict.setdefault('days_since_cleaning', data_dict.get('days_since_cleaning', 0))

        vessel_namelist = read_namelist(ship_id, 'Navi')
        self.is_input_scaled = vessel_namelist.symbolic_model.is_input_scaled
        self.STW_fun = vessel_namelist.symbolic_model.f
        self.CO2rate_fun = vessel_namelist.symbolic_model.g
        self.CO2rate_given_STW_fun = vessel_namelist.symbolic_model.g_given_STW
        self.Load_given_STW_fun = vessel_namelist.symbolic_model.Load_given_STW
        self.env_field_vars = ['Hs', 'alpha']

    """
    Motorboat models abstract methods
    """

    def STW_model(self, eval_type='n', timestep_wise=False):
        pass

    def CO2rate_model(self, eval_type='n', timestep_wise=False):
        pass

    def Load_model(self):
        pass

    def power_model(self):
        pass
