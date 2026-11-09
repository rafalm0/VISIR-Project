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
from Utilita.ai_utils import load_neural_network
from Utilita.bspline_utils import bspline_alltimesteps_model, bspline_timestepwise_model
from Utilita.console_logger import get_now_time
from Utilita.utils import rebuild_np_matrix, flatten_np_matrix

class UnigeSailboatClass(SailboatClass):
    """
    UnigeSailboatClass class implements SailboatClass
    It also extends SailboatClass with unigeSailboat-specific variables and methods
    """

    def __init__(self, ship_id, psi, wind, nogo_thresh, check=1):
        # define available evaluation type
        eval_types = ['n', 's']
        # call constructor of SailboatClass
        super().__init__(ship_id, psi, wind, eval_types, nogo_thresh, check=check)
        # define a dictionary of functions (aka models)
        self.models_dict = {
            'all-timesteps': {
                'n': self.sailboat_neural_network_alltimesteps_model,
                's': bspline_alltimesteps_model
            },
            'timestep-wise': {
                'n': self.sailboat_neural_network_timestepwise_model,
                's': bspline_timestepwise_model
            }
        }

    def STW_model(self, eval_type='n', timestep_wise=False):
        self.check_eval_type(eval_type)
        choosen_model = self.get_model(timestep_wise, eval_type)
        return_data = []
        if eval_type == 'n':
            return_data = choosen_model('STW')
        elif eval_type == 's':
            return_data = choosen_model(self.psi, self.wind, 'STW', self.ship_id)
        return super().mask_nogo_zone(return_data)
        # if timestep_wise:
            # processing one timestep at time (RAM optimized)
            # return None
            # return self.sailboat_neural_network_timestepwise_model('STW') \
            #     if eval_type == 'n' else np.nan  # currently no alternative to neural network
        # else:
            # processing all-timesteps at once (CPU optimized)
            # return self.sailboat_neural_network_alltimesteps_model('STW') \
            #     if eval_type == 'n' else np.nan  # currently no alternative to neural network

        pass

    def leeway_model(self, timestep_wise, eval_type):
        self.check_eval_type(eval_type)
        choosen_model = self.get_model(timestep_wise, eval_type)
        return_data = []
        if eval_type == 'n':
            return_data = choosen_model('leeway')
        elif eval_type == 's':
            return_data = choosen_model(self.psi, self.wind, 'leeway', self.ship_id)
        return super().mask_nogo_zone(return_data)
        # if timestep_wise:
            # processing one timestep at time (RAM optimized)
            # return None
            # return self.sailboat_neural_network_timestepwise_model('leeway') \
            #     if eval_type == 'n' else np.nan  # currently no alternative to neural network
        # else:
            # processing all-timesteps at once (CPU optimized)
            # return self.sailboat_neural_network_alltimesteps_model('leeway') \
            #     if eval_type == 'n'  else np.nan  # currently no alternative to neural network

    """
    Neural Network functions
    """

    def sailboat_neural_network_timestepwise_model(self, response_var):
        # load nn model
        neural_net = load_neural_network(response_var, self.ship_id)
        # check if single tuple in input
        if not np.shape(self.wind):
            return self.sailboat_neural_network_single_predict(neural_net, response_var)

        # use neural network to predict leeway | STW = (alpha, Vw)
        # define number of edges and of timesteps for further reconstruction of leeway | STW
        nedges, ntimesteps = np.shape(self.wind) if len(np.shape(self.wind)) > 1 else (np.shape(self.wind)[0], 1)

        # Extract values for timestep 0
        timestep = 0
        # Extract values for each timestep and normalize
        psi_col_norm = self.scaler.scale(self.psi[:, timestep].reshape(-1, 1), 'alpha')
        wind_col_norm = self.scaler.scale(self.wind[:, timestep].reshape(-1, 1), 'kts')

        # compute leeway | STW with neural network and free space of normalized data columns
        predictions = self.sailboat_neural_network_predict(neural_net, response_var, psi_col_norm, wind_col_norm,
                                                           prev_predictions=[])
        del psi_col_norm, wind_col_norm
        # print('timestep %d/%d done.' % (timestep + 1, ntimesteps))

        for timestep in tqdm(range(1, ntimesteps), desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout):
            # Extract values for each timestep and normalize
            psi_col_norm = self.scaler.scale(self.psi[:, timestep].reshape(-1, 1), 'alpha')
            wind_col_norm = self.scaler.scale(self.wind[:, timestep].reshape(-1, 1), 'kts')

            # compute CO2rate | STW with neural network and free space of normalized data columns
            predictions = self.sailboat_neural_network_predict(neural_net, response_var, psi_col_norm, wind_col_norm,
                                                               prev_predictions=predictions)
            del psi_col_norm, wind_col_norm
            # print('timestep %d/%d done.' % (timestep + 1, ntimesteps))

        return predictions

    def sailboat_neural_network_alltimesteps_model(self, response_var):
        # load nn model
        neural_net = load_neural_network(response_var, self.ship_id)
        if not np.shape(self.wind):
            # Single tuple in input
            # return None
            return self.sailboat_neural_network_single_predict(neural_net, response_var)

        data_thresh = 1e7  # hardcoded threshold on data size
        if np.prod(np.shape(self.wind)) > data_thresh:
            print(
                'WARNING: using processing type = 0, with neural network, when nedges*ntimesteps > %.0e can lead up to '
                '20GB RAM occupation increase' % data_thresh)

        # use neural network to predict CO2rate | STW = (Hs, cos_alpha, Load)
        # first preproc data for nn by flattening Hs, cos_psi matrices

        # define number of edges and of timesteps for further reconstruction of CO2rate | STW
        nedges, ntimesteps = np.shape(self.wind) if len(np.shape(self.wind)) > 1 else (np.shape(self.wind)[0], 1)

        # Extract values for all timesteps and normalize
        psi_col_norm = self.scaler.scale(flatten_np_matrix(self.psi), 'alpha')
        wind_col_norm = self.scaler.scale(flatten_np_matrix(self.wind), 'kts')

        # compute CO2rate | STW with neural network and free space of normalized data columns
        predictions = self.sailboat_neural_network_predict(neural_net, response_var, psi_col_norm, wind_col_norm,
                                                  prev_predictions=[])
        del psi_col_norm, wind_col_norm

        # rebuild CO2rate | STW matrix here
        return rebuild_np_matrix(predictions, nedges, ntimesteps)

    def sailboat_neural_network_predict(self, neural_net, yVar, alpha_col_norm, kts_col_norm, prev_predictions=[]):
        # build data for neaural net [Hs, cos_alpha, Load]
        nn_data = np.hstack((alpha_col_norm, kts_col_norm))

        # create boolean mask for nan to avoid problems with neural_net.predict()
        # this is linked with fillValues bug workaround
        nn_data_nan_idsx = np.unique(np.where(np.isnan(nn_data))[0])
        nn_data_nan_mask = np.ones(np.shape(nn_data)[0], dtype=bool)
        nn_data_nan_mask[nn_data_nan_idsx] = False
        # predict, scale back and save predictions
        predictions = self.scaler.scale_back(neural_net.predict(nn_data[nn_data_nan_mask]), yVar)
        # free neural network timestep data
        del nn_data
        # put back nans
        for nan_idx in nn_data_nan_idsx:
            predictions = np.insert(predictions, nan_idx, np.nan)
        # free mask space
        del nn_data_nan_idsx, nn_data_nan_mask

        if len(prev_predictions) > 0:
            # append timestep predictions
            return np.hstack(
                (prev_predictions,
                 predictions.reshape(-1, 1)),
            )
        else:
            return predictions.reshape(-1, 1)

    def sailboat_neural_network_single_predict(self, neural_net, response_var):
        # Single tuple in input
        psi_scaled = self.scaler.scale(self.psi, 'alpha')
        wind_scaled = self.scaler.scale(self.wind, 'kts')

        try:
            ret_val = self.scaler.scale_back(neural_net.predict(np.array([[psi_scaled, wind_scaled]]))[0], response_var)
        except Exception:
            # print('-', self.psi, psi_scaled, self.wind, wind_scaled)
            ret_val = 0
            # return np.nan
        return max(ret_val, 0)

        # return self.scaler.scale_back(neural_net.predict(np.array([[psi_scaled, wind_scaled]]))[0],
        #                               response_var)
