"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import re
import sys
import numpy as np
from tqdm import tqdm

from Utilita.LUTScalerClass import LUTScaler
from Utilita.console_logger import eprint, get_now_time
from Utilita.utils import rebuild_np_matrix, get_data_dict_from_matrix

"""

Sybrolic Regressions functions

"""

def SyRegr_single_predict(fun_to_eval, y_var, data_dict, is_input_scaled=False, scaler=None):
    # Single tuple in input
    try:
        ret_val = eval_symb_regr_expr(fun_to_eval, data_dict, y_ge0=True)
        ret_val = scaler.scale_back(ret_val, y_var) if is_input_scaled else ret_val
        return ret_val
    except Exception as e :
        eprint(f'In SyRegr_single_predict: \n{str(e)}')
        return np.nan


def SyRegr_predict(fun_to_eval, y_var, data_dict, prev_predictions=[], is_input_scaled=False, scaler=None):
    # predict
    predictions = eval_symb_regr_expr(fun_to_eval, data_dict, y_ge0=True)
    predictions = scaler.scale_back(predictions, y_var) if is_input_scaled else predictions

    if len(prev_predictions) > 0:
        # append timestep predictions
        return np.hstack(
            (prev_predictions,
             predictions.reshape(-1, 1)),
        )
    else:
        return predictions.reshape(-1, 1)


def SyRegr_alltimesteps_model(data_dict, y_var, fun_to_eval, env_field_vars, is_input_scaled):
    alpha_col = [vname for vname in env_field_vars if 'alpha' in vname.lower()][0]
    in_mat = data_dict[alpha_col]
    scaler = LUTScaler()

    if not np.shape(in_mat):
        # Single tuple in input
        proc_data_dict = preproc_data_dict(data_dict, env_field_vars, is_input_scaled=is_input_scaled, scaler=scaler)
        return SyRegr_single_predict(fun_to_eval, y_var, proc_data_dict, is_input_scaled=is_input_scaled, scaler=scaler)

    # define number of edges and of timesteps for further reconstruction of output matrix
    nedges, ntimesteps = np.shape(in_mat) if len(np.shape(in_mat)) > 1 else (np.shape(in_mat)[0], 1)

    proc_data_dict = get_data_dict_from_matrix(data_dict, timestep=-1)
    proc_data_dict = preproc_data_dict(proc_data_dict, env_field_vars, is_input_scaled=is_input_scaled, scaler=scaler)

    predictions = SyRegr_predict(fun_to_eval, y_var, proc_data_dict, prev_predictions=[], is_input_scaled=is_input_scaled, scaler=scaler)

    del proc_data_dict

    # rebuild output matrix here
    return rebuild_np_matrix(predictions, nedges, ntimesteps)


def preproc_data_dict(data_dict, env_field_vars, is_input_scaled=False, scaler=None):
    return get_data_dict(u_val=data_dict['Load'],
                         E_val=data_dict.get(env_field_vars[0], None),
                         delta_val=data_dict.get(env_field_vars[1], None),
                         E_val_wave=data_dict.get("Hs", None),
                         delta_val_wave=data_dict.get("alpha_wave", None),
                         STW_val=data_dict.get('STW', None),
                         draft_val=data_dict.get('draft', 0),
                         trim_val=data_dict.get('trim', 0),
                         days_since_cleaning_val=data_dict.get('days_since_cleaning', 0),
                        env_field_vars=env_field_vars, is_input_scaled=is_input_scaled, scaler=scaler)

def SyRegr_timestepwise_model(data_dict, y_var, fun_to_eval, env_field_vars, is_input_scaled):
    alpha_col = [vname for vname in env_field_vars if 'alpha' in vname.lower()][0]
    in_mat = data_dict[alpha_col]
    scaler = LUTScaler()

    if not np.shape(in_mat):
        # Single tuple in input
        proc_data_dict = preproc_data_dict(data_dict, env_field_vars, is_input_scaled=is_input_scaled, scaler=scaler)
        return SyRegr_single_predict(fun_to_eval, y_var, proc_data_dict, is_input_scaled=is_input_scaled, scaler=scaler)


    # define number of edges and of timesteps for further reconstruction of output matrix
    nedges, ntimesteps = np.shape(in_mat) if len(np.shape(in_mat)) > 1 else (np.shape(in_mat)[0], 1)

    # Extract values for timestep 0
    ts_data_dict = get_data_dict_from_matrix(data_dict, timestep=0)
    ts_data_dict = preproc_data_dict(ts_data_dict, env_field_vars, is_input_scaled=is_input_scaled, scaler=scaler)
    # compute predictions with bspline and free data columns space
    predictions = SyRegr_predict(fun_to_eval, y_var, ts_data_dict, prev_predictions=[], is_input_scaled=is_input_scaled, scaler=scaler)
    del ts_data_dict

    # print('bspline %s timestep %d/%d done.' % (response_var, timestep + 1, ntimesteps))
    for timestep in tqdm(range(1, ntimesteps), desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout):
        # Extract values for each timestep
        ts_data_dict = get_data_dict_from_matrix(data_dict, timestep=timestep)
        ts_data_dict = preproc_data_dict(ts_data_dict, env_field_vars, is_input_scaled=is_input_scaled, scaler=scaler)
        # compute predictions with bspline and free data columns space
        predictions = SyRegr_predict(fun_to_eval, y_var, ts_data_dict, prev_predictions=predictions, is_input_scaled=is_input_scaled, scaler=scaler)
        del ts_data_dict
        # print('bspline %s timestep %d/%d done.' % (response_var, timestep + 1, ntimesteps))

    return predictions

"""
    FROM ODOC
"""

def make_data_dict(var_names, var_values):
    ret_dict = dict(zip(var_names, var_values))
    return ret_dict

def get_data_dict(use_dx_fx=False, u_val=None, lambda_val=None, E_val=None, delta_val=None,
                  E_val_wave = None, delta_val_wave=None, # only used for WASP # todo improve
                  w_perp_val=None, w_parallel_val=None,
                  E_prime_val=None, delta_prime_val=None, w_prime_perp_val=None, w_prime_parallel_val=None,
                  STW_val=None,
                  draft_val=0, trim_val=0, days_since_cleaning_val=0,
                  env_field_vars=[], is_input_scaled=False, scaler=None):

    curr_var_names = ['w_parall', 'w_perp']
    curr_var_values = [scaler.scale(w_parallel_val, 'STW'), scaler.scale(w_perp_val,'STW')] if is_input_scaled and w_perp_val is not None else [w_parallel_val, w_perp_val]
    var_names = env_field_vars + curr_var_names
    E_val_proc = scaler.scale(E_val, env_field_vars[0]) if is_input_scaled and E_val is not None else E_val
    # assumes delta_val in radians (ODOC)
    # delta_val_proc = scaler.scale(abs(np.rad2deg(angleShift180(delta_val, isDeg=False))), env_field_vars[1]) if is_input_scaled and delta_val is not None else delta_val
    delta_val_proc = scaler.scale(delta_val, env_field_vars[1]) if is_input_scaled and delta_val is not None else np.deg2rad(delta_val)
    var_values = [E_val_proc, delta_val_proc]
    # todo WASP
    if len(env_field_vars) > 2:
        # assumes [Vw, alpha_wind, Hs, alpha_wave]
        E_val_wave_proc = scaler.scale(E_val_wave, env_field_vars[2]) if is_input_scaled and E_val_wave is not None else E_val_wave
        delta_val_wave_proc = scaler.scale(delta_val_wave, env_field_vars[3]) if is_input_scaled and delta_val_wave is not None else delta_val_wave
        var_values += [E_val_wave_proc, delta_val_wave_proc]

    var_values += curr_var_values

    u_val_proc = u_val
    u_val_proc = scaler.scale(u_val_proc, 'Load') if is_input_scaled else u_val_proc
    STW_val_proc = STW_val
    STW_val_proc = scaler.scale(STW_val_proc, 'STW') if is_input_scaled else STW_val_proc

    if use_dx_fx:
        fx_names = [f'{vname}_x' for vname in var_names]
        fx_vals = var_values
        dx_names = [f'd{vname}dx' for vname in var_names]
        # keep same ordering as env_field_vars
        dx_vals = [E_prime_val, delta_prime_val, w_prime_parallel_val, w_prime_perp_val]
        var_names = fx_names + dx_names
        var_values = fx_vals + dx_vals

    var_names += ['lambda_', 'Load', 'STW', 'draft', 'trim', 'days_since_cleaning']
    var_values += [lambda_val, u_val_proc, STW_val_proc, draft_val, trim_val, days_since_cleaning_val]

    ret_dict = make_data_dict(var_names, var_values)

    # print(E_val, E_val_proc, delta_val, delta_val_proc, u_val, u_val_proc)
    # print(u_val)

    return ret_dict

def eval_symb_regr_expr(sym_expr, var_dict, y_ge0=False, use_currents=False):
    """
    Evaluate symbolic regression expression safely using numpy backend
    """

    # Map math functions to numpy (word-boundary match to avoid corrupting variable names like days_since_cleaning)
    for func in ['cos', 'sin', 'exp', 'sqrt', 'log']:
        sym_expr = re.sub(r'\b' + func + r'\b', f'np.{func}', sym_expr)

    sym_expr = sym_expr.replace('^', '**')

    # Create local evaluation scope
    local_scope = {"np": np}
    # print('vdict',var_dict)
    local_scope.update(var_dict)

    y_eval = eval(sym_expr, {}, local_scope)

    if y_ge0:
        if isinstance(y_eval, np.ndarray):
            y_eval = np.maximum(y_eval, 0)
        else:
            y_eval = max(y_eval, 0)

    return y_eval


