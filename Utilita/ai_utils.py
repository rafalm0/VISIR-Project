"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import pickle
import sys

import numpy as np
from tqdm import tqdm

from Utilita.LUTScalerClass import LUTScaler
from Utilita.console_logger import get_now_time
from Utilita.pathDefinition import get_path
from Utilita.utils import flatten_np_matrix, rebuild_np_matrix

import warnings
try:
    from sklearn.exceptions import InconsistentVersionWarning
except Exception:
    pass


"""

Neural Network functions

"""


def get_nn_data(scaler, data_dict, var_names, timestep=None):
    """
        Function that takes a list of columns/matrices and the corresponding variable names
        and returns data ready for neural network.

        Parameters:

            data_dict:
                dictionary that contains one matrix (np.array) or int/float for each input columns

            var_names:
                list of input columns names for scaler and it also provides input order for neural network

            timestep: optional
                number of the timestep to be extracted (passed only in timestep-wise execution)


        Returns:
            data ready for neural network


        Notes:
            Input examples:

                motor:
                    data_lists = {'Hs': Hs, 'psi':psi, 'EngLoad':EngLoad}
                    var_names = ['Hs', 'psi', 'EngLoad']
                sail:
                    data_lists = {'psi':psi, 'Vw':Vw}
                    var_names = ['psi', 'Vw']

        See notebooks in IO_processing/Navi_AI for complete reference.
        """

    if not np.shape(data_dict['psi']):
        # single tuple in input
        return np.array([[scaler.scale(data_dict[data_name], data_name) for data_name in var_names]])

    data_columns = {}

    if np.shape(data_dict['psi']) and timestep == None:
        # all matrices must be processed
        # so input matrices are flattened
        data_columns = {data_name: flatten_np_matrix(data_dict[data_name]) for data_name in var_names if data_name != 'EngLoad'}
    elif np.shape(data_dict['psi']) and timestep != None:
        # extract just the needed timestep
        data_columns = {data_name: data_dict[data_name][:, timestep] for data_name in var_names if data_name != 'EngLoad'}

    if 'EngLoad' in var_names:
        # EngLoad is usually passed as a single value,
        # in this case a column is created
        data_columns['EngLoad'] = np.repeat(data_dict['EngLoad'], len(data_columns['Hs']))

    # create input data for neural network from input columns
    # 1. scale all input data
    scaled_data = [scaler.scale(data_columns[col_name].reshape(-1, 1), col_name) for col_name in var_names]
    # 2. build data for neural net as list of lists
    nn_data = np.hstack(tuple(scaled_data))

    return nn_data


def load_neural_network(response_var, ship):
    try:
        warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
    except Exception:
        pass

    navi_basepath = get_path('navi_models')
    NN_PATH = f'{navi_basepath}/AI_models/%s/%s_model.sav' % (ship, response_var)
    neural_net = pickle.load(open(NN_PATH, 'rb'))
#    print('%s neural net for %s loaded from %s' % (response_var, ship, NN_PATH))
    return neural_net


def neural_network_single_predict(data_dict, var_names, scaler, neural_net, response_var):
    np.seterr(all='ignore')
    if np.nan in data_dict.values():
        return np.nan
    nn_data = get_nn_data(scaler, data_dict, var_names)
    return scaler.scale_back(neural_net.predict(nn_data)[0], response_var)


def neural_network_predict(neural_net, scaler, yVar, data_dict, var_names, timestep=None, prev_predictions=[]):
    np.seterr(all='ignore')
    # get input data for neural network from input columns
    nn_data = get_nn_data(scaler, data_dict, var_names, timestep=timestep)

    # create boolean mask for nan to avoid problems with neural_net.predict()
    # this is linked with fillValues bug workaround
    nn_data_nan_idsx = np.unique(np.where(np.isnan(nn_data))[0])
    nn_data_nan_mask = np.ones(np.shape(nn_data)[0], dtype=bool)
    nn_data_nan_mask[nn_data_nan_idsx] = False
    # predict, scale back and save predictions
    predictions = scaler.scale_back(neural_net.predict(nn_data[nn_data_nan_mask]), yVar)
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


def neural_network_alltimesteps_model(data_dict, var_names, response_var, ship):
    np.seterr(all='ignore')
    # load nn model
    neural_net = load_neural_network(response_var, ship)
    # load scaler
    scaler = LUTScaler(ship)  # scaler with hardcoded minMax mapping
    tmp_var = data_dict['psi']
    if not np.shape(tmp_var):
        # Single tuple in input
        return neural_network_single_predict(data_dict, var_names, scaler, neural_net, response_var)

    # use neural network to predict CO2rate | STW = (Hs, cos_alpha, Load)

    # define number of edges and of timesteps for further reconstruction of CO2rate | STW
    nedges, ntimesteps = np.shape(tmp_var) if len(np.shape(tmp_var)) > 1 else (np.shape(tmp_var)[0], 1)

    # compute CO2rate | STW with neural network and free space of normalized data columns
    predictions = neural_network_predict(neural_net, scaler, response_var, data_dict, var_names, timestep=None,
                                         prev_predictions=[])

    # rebuild CO2rate | STW matrix here
    return rebuild_np_matrix(predictions, nedges, ntimesteps)


def neural_network_timestepwise_model(data_dict, var_names, response_var, ship):
    # load nn model
    neural_net = load_neural_network(response_var, ship)
    # load scaler
    scaler = LUTScaler(ship)  # scaler with hardcoded minMax mapping

    tmp_var = data_dict['psi']
    # check if single tuple in input
    if not np.shape(tmp_var):
        return neural_network_single_predict(data_dict, var_names, scaler, neural_net, response_var)

    # use neural network to predict CO2rate | STW = (Hs, cos_alpha, Load)
    # define number of edges and of timesteps for further reconstruction of CO2rate | STW
    nedges, ntimesteps = np.shape(tmp_var) if len(np.shape(tmp_var)) > 1 else (np.shape(tmp_var)[0], 1)

    # Compute values for timestep 0
    timestep = 0
    predictions = neural_network_predict(neural_net, scaler, response_var, data_dict, var_names, timestep=timestep,
                                         prev_predictions=[])
    for timestep in tqdm(range(1, ntimesteps), desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout):
        # Compute values for each timestep
        predictions = neural_network_predict(neural_net, scaler, response_var, data_dict, var_names, timestep=timestep,
                                             prev_predictions=predictions)

    return predictions
