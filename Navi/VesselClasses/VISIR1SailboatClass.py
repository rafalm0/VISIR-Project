"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import sys

import numpy as np
from tqdm import tqdm

from Navi.VesselClasses.SailboatClass import SailboatClass
from Utilita.console_logger import get_now_time
from Utilita.pathDefinition import get_path
from Utilita.utils import rebuild_np_matrix, flatten_np_matrix


class VISIR1SailboatClass(SailboatClass):
    """
    VISIR1SailboatClass class implements SailboatClass
    It also extends SailboatClass with VISIR1-specific variables and methods
    """

    def __init__(self, ship_id, psi, wind, nogo_thresh, check=1):
        # define available evaluation type
        eval_types = ['l']
        # call constructor of SailboatClass
        super().__init__(ship_id, psi, wind, eval_types, nogo_thresh, check=check)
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
        return_data = []
        if eval_type == 'l':
            return choosen_model()

    def leeway_model(self, timestep_wise, eval_type):
        # no leeway in VISIR1
        return np.zeros_like(self.psi) * np.nan

    def load_and_return_LUT(self):
        navi_dir = get_path('navi_models')
        LUT_path = f'{navi_dir}/LUT/{self.ship_id}.npz'
        return np.load(LUT_path)

    def LUT_model(self):
        if len(np.shape(self.psi)) > 1:
            def apply_LUT(psi_val, wind_val):
                # same as for single value
                psi_idx = np.argmin(abs(self.ship_LUT['psi'] - psi_val))
                return np.squeeze(np.interp(wind_val, self.ship_LUT['Vw'], self.ship_LUT['F'][psi_idx]))
            # iterate over multiple values
            # define number of edges and of timesteps for further reconstruction of leeway | STW
            nedges, ntimesteps = np.shape(self.psi)

            # compute leeway | STW with neural network and free space of normalized data columns
            ret_col = []
            psi_wind_tuples = list(zip(flatten_np_matrix(self.psi), flatten_np_matrix(self.wind)))
            for psiv, windv in tqdm(psi_wind_tuples, desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout):
                ret_col.append(apply_LUT(psiv, windv))
            # ret_col = [
            #     apply_LUT(psiv, windv)
            #     for psiv, windv in zip(flatten_np_matrix(self.psi), flatten_np_matrix(self.wind))
            # ]
            # reshape ret_cole before restoring matrix structure
            ret_col = np.array(ret_col).reshape(-1, 1)
            # rebuild leeway | STW matrix here and return
            return rebuild_np_matrix(ret_col, nedges, ntimesteps)

        else:
            psi_idx = np.argmin(abs(self.ship_LUT['psi'] - self.psi))
            # LUT query @ psi level
            # psi as row index
            # Vw  as col index
            return np.squeeze(np.interp(self.wind, self.ship_LUT['Vw'], self.ship_LUT['F'][psi_idx]))