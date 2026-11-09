"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import pickle
import sys
from os import listdir
import numpy as np
from scipy.interpolate import bisplev
from tqdm import tqdm

from Utilita.console_logger import eprint, get_now_time
from Utilita.pathDefinition import get_path
from Utilita.utils import flatten_np_matrix, rebuild_np_matrix

"""

Bspline functions

"""


def get_nearest_bspline_on_load(response_var, ship, EngLoad=None):
    navi_dir = get_path('navi_models')
    bspline_dir = f'{navi_dir}/Bspline_models/{ship}/'
    # get all files in Navi/Bspline_models/ that start with <response_var> prefix
    file_names = [file for file in listdir(bspline_dir) if file.startswith(f'{response_var}')]
    if len(file_names) > 0:
        if EngLoad:
            # For motorboats search closest EngLoad
            # get loads from filename
            loads = [int(fn.split('_')[-1].split('.')[0]) for fn in file_names]
            # get nearest EngLoad model
            file_name = file_names[abs(np.array(loads) - EngLoad).argmin()]
            return f'{bspline_dir}{file_name}'
        else:
            # for non motorboat there's no Load
            # so the first (and only) filename is returned
            return f'{bspline_dir}{file_names[0]}'
    else:
        if EngLoad:
            eprint(
                f'Can\'t find bspline on {response_var} for vessel = {ship} with EngLoad = {EngLoad}.\n\t\t' +
                f'Check if some \'{bspline_dir}/{response_var}_*.bspline exists.')
        else:
            eprint(
                f'Can\'t find bspline on {response_var} for vessel = {ship}.\n\t\t' +
                f'Check if \'{bspline_dir}/{response_var}.bspline exists.')
        raise Exception()


def load_bspline_model(response_var, ship, EngLoad=None):
    BSPLINE_PATH = get_nearest_bspline_on_load(response_var, ship, EngLoad=EngLoad)
    bspline = pickle.load(open(BSPLINE_PATH, 'rb'))
    # print('%s bspline for %s loaded from %s' % (response_var, ship, BSPLINE_PATH))
    return bspline


def bspline_single_predict(x_val, y_val, bspline):
    # Single tuple in input
    try:
        ret_val = bisplev(x_val, y_val, bspline)
        return ret_val
    except Exception:
        # one of the two inputs is None
        return np.nan


def bspline_predict(bspline, x_col, y_col, prev_predictions=[]):
    # predict
    predictions = np.array([bisplev(x, y, bspline) for x, y in zip(x_col, y_col)])

    if len(prev_predictions) > 0:
        # append timestep predictions
        return np.hstack(
            (prev_predictions,
             predictions.reshape(-1, 1)),
        )
    else:
        return predictions.reshape(-1, 1)


def bspline_alltimesteps_model(x_mat, y_mat, response_var, ship, EngLoad=None):
    # load bspline model
    bspline = load_bspline_model(response_var, ship, EngLoad=EngLoad)
    if not np.shape(x_mat):
        # Single tuple in input
        return bspline_single_predict(x_mat, y_mat, bspline)

    # define number of edges and of timesteps for further reconstruction of output matrix
    nedges, ntimesteps = np.shape(x_mat) if len(np.shape(x_mat)) > 1 else (np.shape(x_mat)[0], 1)

    # Extract values for all timesteps
    x_col = flatten_np_matrix(x_mat)
    y_col = flatten_np_matrix(y_mat)

    # compute predictions with bspline
    predictions = bspline_predict(bspline, x_col, y_col, prev_predictions=[])
    del x_col, y_col

    # rebuild output matrix here
    return rebuild_np_matrix(predictions, nedges, ntimesteps)


def bspline_timestepwise_model(x_mat, y_mat, response_var, ship, EngLoad=None):
    # load model
    bspline = load_bspline_model(response_var, ship, EngLoad=EngLoad)
    # check if single tuple in input
    if not np.shape(x_mat):
        return bspline_single_predict(x_mat, y_mat, bspline)

    # define number of edges and of timesteps for further reconstruction of output matrix
    nedges, ntimesteps = np.shape(x_mat) if len(np.shape(x_mat)) > 1 else (np.shape(x_mat)[0], 1)

    # Extract values for timestep 0
    timestep = 0
    x_col = x_mat[:, timestep].reshape(-1, 1)
    y_col = y_mat[:, timestep].reshape(-1, 1)

    # compute predictions with bspline and free data columns space
    predictions = bspline_predict(bspline, x_col, y_col, prev_predictions=[])
    del x_col, y_col

    # print('bspline %s timestep %d/%d done.' % (response_var, timestep + 1, ntimesteps))
    for timestep in tqdm(range(1, ntimesteps), desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout):
        # Extract values for each timestep
        x_col = x_mat[:, timestep].reshape(-1, 1)
        y_col = y_mat[:, timestep].reshape(-1, 1)

        # compute predictions with bspline and free data columns space
        predictions = bspline_predict(bspline, x_col, y_col, prev_predictions=predictions)
        del x_col, y_col
        # print('bspline %s timestep %d/%d done.' % (response_var, timestep + 1, ntimesteps))

    return predictions
