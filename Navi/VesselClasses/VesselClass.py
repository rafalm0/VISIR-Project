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
import os.path

import numpy as np
import pandas as pd

from Utilita.LUTScalerClass import LUTScaler
from Utilita.pathDefinition import get_path
from Utilita.utils import disable_np_warnings, enable_np_warnings


class VesselClass:
    def __init__(self, ship_id, psi, eval_types, remap_to_0180=1):
        # define empty models dictionary taht will be overwritten by subclasses
        self.models_dict = {}
        # create deep-copy of inputs
        self.ship_id = copy.deepcopy(ship_id)
        self.psi = copy.deepcopy(psi)
        if remap_to_0180:
            # check psi if asked (remap psi in [0, 180])
            self.angle_to_0180()
        self.eval_types = copy.deepcopy(eval_types)
        # load scaler for neural net
        self.scaler = LUTScaler(self.ship_id)  # scaler with hardcoded minMax mapping

    def angle_to_0180(self):
        # maps psi to [0, 180] deg
        # HP: input must be due North
        disable_np_warnings()
        self.psi = self.psi % 360
        if np.shape(self.psi):
            idx = np.where(self.psi > 180)
            if idx:
                self.psi[idx] = (self.psi[idx] - (2 * (self.psi[idx] % 180)) * (self.psi[idx] >= 180)) % 360
        else:
            self.psi = (self.psi - (2 * (self.psi % 180)) * (self.psi >= 180)) % 360
        enable_np_warnings()

    def check_eval_type(self, eval_type):
        if eval_type not in self.eval_types:
            raise Exception(f'[ERROR]: EvalType = {eval_type} does NOT exist for vessel {self.ship_id},\n\t\t' +
                  f' please select one in {self.eval_types}')

    def get_model(self, timestep_wise, eval_type):
        ts_idx = 'timestep-wise' if timestep_wise else 'all-timesteps'
        try:
            return self.models_dict[ts_idx][eval_type]
        except Exception:
            raise Exception(f'Unavailabe eval_type: {eval_type}')


    def load_and_return_LUT(self):
        navi_dir = get_path('navi_models')
        LUT_path = f'{navi_dir}/LUT/{self.ship_id}.npz'
        return np.load(LUT_path) if os.path.exists(LUT_path) else pd.read_csv(LUT_path.replace('.npz', '.csv'))