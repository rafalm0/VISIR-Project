"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import sys

import numpy as np
import pandas as pd
from scipy import optimize
from tqdm import tqdm

from Utilita.utils import disable_np_warnings, enable_np_warnings
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Navi.MAIN_vesselModels_use import vessel_class_switch, leeway_model_switch, STW_model_switch, Vmax_switch
from Utilita.LUTScalerClass import LUTScaler
from Utilita.ai_utils import load_neural_network
from Utilita.bspline_utils import load_bspline_model, bspline_single_predict
from Utilita.console_logger import subblock_print, get_now_time
from Utilita.pathDefinition import get_path

def compute_alphaL(STW, leeway):
    # eq 6
    disable_np_warnings()
    # compute alphaL as in gmd-2023 Eq.6
    alphaL = np.rad2deg(np.arctan(leeway/STW))
    enable_np_warnings()
    return alphaL

def nn_predict(psi, Hs, wind, scaler, neural_net, response_var, sailboat_obj=None, Load=None):
    psi_scaled = scaler.scale(psi, 'alpha')
    if sailboat_obj:
        wind_scaled = scaler.scale(wind, 'kts')
        try:
            ret_val = scaler.scale_back(neural_net.predict(np.array([[psi_scaled, wind_scaled]]))[0], response_var)

            ret_val = sailboat_obj._mask_nogo_zone_if_cascade(
                psi,
                wind,
                ret_val
            ) if sailboat_obj else ret_val
        except Exception:
            # print(psi, psi_scaled, wind, wind_scaled)
            # return 0
            return np.nan
        # return max(ret_val, 0)
        return ret_val
    else:
        hs_scaled = scaler.scale(Hs, 'Hs')
        load_scaled = scaler.scale(Load, 'EngLoad')
        try:
            # ret_val = scaler.scale_back(neural_net.predict(np.array([[psi_scaled, hs_scaled]]))[0], response_var)
            ret_val = scaler.scale_back(neural_net.predict(np.array([[hs_scaled, psi_scaled, load_scaled]]))[0], response_var)
        except Exception:
            return np.nan
        return ret_val


def load_models(vesselName, is_motor=False, engLoad=None):
    nn_STW, bspline_stw, nn_leeway, bspline_leeway, sailboat_obj = None, None, None, None, None
    # load nn
    try:
        nn_STW = load_neural_network('STW', vesselName)
        scaler = LUTScaler(vesselName)
    except Exception:
        nn_STW = None
        scaler = None
    # load bspline
    if not is_motor:
        bspline_stw = load_bspline_model('STW', vesselName)
        try:
            nn_leeway = load_neural_network('leeway', vesselName)
        except Exception:
            nn_leeway = None
        bspline_leeway = load_bspline_model('leeway', vesselName)
        sailboat_obj = vessel_class_switch(vesselName, {'psi': 0, 'Vw': 0})
    else:
        bspline_stw = load_bspline_model('STW', vesselName, engLoad)

    return nn_STW, nn_leeway, scaler, bspline_stw, bspline_leeway, sailboat_obj


def motorboat_response_deltaF(vessel_name, delta, Hs, response_var, eval_type, bspline_model, nn_model, scaler, Load=None):
    # to be used only for single point prediction (transc case)
    # eq 5a
    if Hs == 0 and response_var == 'STW':
        return Vmax_switch('vesselType', vessel_name, {'EngLoad': Load})

    ret_val = bspline_single_predict(abs(delta), Hs, bspline_model) if eval_type == 's' else nn_predict(
        abs(delta), Hs, None, scaler, nn_model, response_var, Load=Load)

    return max(ret_val, 0)


def sailboat_response_deltaF(delta, wind_magn, response_var, eval_type, bspline_model, nn_model, scaler, sailboat_obj, vessel_name=None):
    # eq 5a
    if not vessel_name:
        # transcendental case
        ret_val = sailboat_obj._mask_nogo_zone_if_cascade(
            abs(delta),
            wind_magn,
            bspline_single_predict(abs(delta), wind_magn, bspline_model)
        ) if eval_type == 's' else nn_predict(
            abs(delta),
            None,
            wind_magn,
            scaler, nn_model, response_var, sailboat_obj=sailboat_obj
        )
        return max(ret_val, 0)
    else:
        # iterative case (only call in omega_deltaF)
        return leeway_model_switch('', vessel_name, {'Vw': wind_magn, 'psi': np.abs(delta)}, eval_type=eval_type, timestep_wise=True)


def epsilon_deltaF(delta):
    # eq 4
    return np.cos(np.pi * np.floor(np.deg2rad(delta) / np.pi))


def wL_deltaF(delta, gamma, wind_magn, eval_type, bspline_model, nn_model, scaler, sailboat_obj, vessel_name=None, leeway=None, reuse_leeway=False, use_leeway=False):
    cross_angle_component = np.cos(np.deg2rad(delta))
    parall_angle_component = np.sin(np.deg2rad(delta))
    deltaF = delta - gamma

    if not use_leeway:
        leeway = np.zeros_like(gamma)
    else:
        leeway = sailboat_response_deltaF(deltaF, wind_magn, 'leeway', eval_type, bspline_model, nn_model, scaler,
                                      sailboat_obj, vessel_name=vessel_name) if not reuse_leeway else leeway
    eps = epsilon_deltaF(deltaF)
    # eq 10a & 10b
    wL_cross  = -eps * leeway * cross_angle_component
    wL_parall = -eps * leeway * parall_angle_component
    return wL_cross, wL_parall


def omega_deltaF(delta, curr_cross, curr_parall, gamma, wind_magn, eval_type, bspline_model, nn_model, scaler,
                 sailboat_obj, vessel_name=None, use_leeway=False):
    wL_cross, wL_parall = wL_deltaF(delta, gamma, wind_magn, eval_type, bspline_model, nn_model,
                                                scaler, sailboat_obj, vessel_name=vessel_name, use_leeway=use_leeway)
    # eq 11a & 11b
    omega_cross  = curr_cross + wL_cross
    omega_parall = curr_parall + wL_parall
    return omega_cross, omega_parall, wL_cross, wL_parall


def returnsol_deltaF(zerofun, init_guess=0, mystr=None):
    sol = optimize.root(zerofun, init_guess, method='hybr')
    if mystr is not None:
        print(mystr)
    if not sol.success:
        # print('####### no solution for delta  found #######')
        return np.nan
    else:
        return sol.x
    return None


def solve_delta_transcendental_eq(tracce_namelist, gamma_i_interpT, windMagn_interpT, gamma_a_interpT, Hs_interpT, w_cross_interp, w_parall_interp, engLoad, is_motorboat, disable_prints=False, draft=0, trim=0, days_since_cleaning=0):
    # todo WASP (long term)
    # simulation vars
    vessel_name = tracce_namelist.vessel
    eval_type   = tracce_namelist.VesselFunEval.EvalType
    use_leeway  = tracce_namelist.forcing.leeway
    gamma_interpT = gamma_a_interpT if tracce_namelist.forcing.wave else gamma_i_interpT

    # loading nn and spline once to speedup computations
    nn_STW, nn_leeway, scaler, bspline_stw, bspline_leeway, sailboat_obj = None, None, None, None, None, None
    if is_motorboat:
        nn_STW, _, scaler, bspline_stw, _, _ = load_models(vessel_name, is_motor=True, engLoad=engLoad)
    else:
        nn_STW, nn_leeway, scaler, bspline_stw, bspline_leeway, sailboat_obj = load_models(vessel_name)


    # init matrices
    F_interpT = np.ones_like(gamma_interpT) * np.nan
    wL_cross_interpT = np.ones_like(gamma_interpT) * np.nan
    wL_parall_interpT = np.ones_like(gamma_interpT) * np.nan
    delta = np.ones_like(gamma_interpT) * np.nan
    omega_cross = np.ones_like(gamma_interpT) * np.nan
    omega_parall = np.ones_like(gamma_interpT) * np.nan

    nedges, ntimesteps = np.shape(gamma_interpT)

    i_list = range(nedges) if disable_prints else tqdm(range(nedges), desc=get_now_time() + ' [INFO]', colour='GREEN', file=sys.stdout)
    for i in i_list:  # n edges
        for j in range(ntimesteps):  # n timesteps
            # eq 13
            def zerofun(x):
                if is_motorboat:
                    FFs = motorboat_response_deltaF(vessel_name, abs(x[0] - gamma_interpT[i][j]), Hs_interpT[i][j], 'STW', eval_type, bspline_stw, nn_STW, scaler, Load=engLoad)
                    om_cr = w_cross_interp[i][j]
                else:
                    FFs = sailboat_response_deltaF(abs(x[0] - gamma_interpT[i][j]), windMagn_interpT[i][j], 'STW', eval_type, bspline_stw, nn_STW, scaler, sailboat_obj)
                    om_cr, _, _, _ = omega_deltaF(x[0], w_cross_interp[i][j], w_parall_interp[i][j],
                                                  gamma_interpT[i][j], windMagn_interpT[i][j], eval_type,
                                                  bspline_leeway, nn_leeway, scaler, sailboat_obj,
                                                  use_leeway=use_leeway)
                # todo if F == 0 -> delta = 0 -> return 0
                disable_np_warnings()
                delta_ret = np.sin(np.deg2rad(x)) - om_cr / FFs
                enable_np_warnings()
                return delta_ret

            try:
                # compute F|omega_0 to compute delta_1
                if is_motorboat:
                    F_0 = motorboat_response_deltaF(vessel_name, abs(- gamma_interpT[i][j]), Hs_interpT[i][j], 'STW', eval_type, bspline_stw, nn_STW, scaler, Load=engLoad)
                    om_cross_0 = w_cross_interp[i][j]
                else:
                    F_0 = sailboat_response_deltaF(abs(- gamma_interpT[i][j]), windMagn_interpT[i][j], 'STW', eval_type, bspline_stw, nn_STW, scaler, sailboat_obj)
                    om_cross_0, _, _, _ = omega_deltaF(0, w_cross_interp[i][j], w_parall_interp[i][j],
                                                       gamma_interpT[i][j], windMagn_interpT[i][j], eval_type,
                                                       bspline_leeway, nn_leeway, scaler, sailboat_obj,
                                                       use_leeway=use_leeway)
                # compute delta_1 as first guess for transcendental with gmd-2023 Eq A2
                disable_np_warnings()
                delta_guess = np.rad2deg(np.arcsin(om_cross_0 / F_0))
                enable_np_warnings()
                # compute delta solving transcendental equation
                delta[i][j] = returnsol_deltaF(zerofun, init_guess=delta_guess)
                # update F and omega
                if is_motorboat:
                    F_interpT[i][j] = motorboat_response_deltaF(vessel_name, abs(delta[i][j] - gamma_interpT[i][j]), Hs_interpT[i][j], 'STW', eval_type, bspline_stw, nn_STW, scaler, Load=engLoad)
                    omega_cross[i][j], omega_parall[i][j] = w_cross_interp[i][j], w_parall_interp[i][j]
                    wL_cross_interpT[i][j], wL_parall_interpT[i][j] = w_cross_interp[i][j], w_parall_interp[i][j]
                else:
                    F_interpT[i][j] = sailboat_response_deltaF(abs(delta[i][j] - gamma_interpT[i][j]), windMagn_interpT[i][j], 'STW', eval_type, bspline_stw, nn_STW, scaler, sailboat_obj)
                    omega_cross[i][j], omega_parall[i][j], wL_cross_interpT[i][j], wL_parall_interpT[i][j] = omega_deltaF(
                        delta[i][j], w_cross_interp[i][j], w_parall_interp[i][j], gamma_interpT[i][j],
                        windMagn_interpT[i][j], eval_type, bspline_leeway, nn_leeway, scaler, sailboat_obj,
                        use_leeway=use_leeway)
                    # wL_cross_interpT[i][j], wL_parall_interpT[i][j], leeway_ij = wL_deltaF(delta[i][j], gamma_interpT[i][j], windMagn_interpT[i][j], eval_type, bspline_leeway, nn_leeway, scaler, sailboat_obj, leeway=leeway_ij, reuse_leeway=True)
            except Exception:
                # todo if F == 0 -> delta = 0 -> return 0 with another try except
                delta[i][j] = np.nan
                F_interpT[i][j] = np.nan
                omega_cross[i][j] = np.nan
                omega_parall[i][j] = np.nan
                wL_cross_interpT[i][j] = np.nan
                wL_parall_interpT[i][j] = np.nan

    return F_interpT, delta, omega_cross, omega_parall, wL_parall_interpT, wL_cross_interpT

def get_res_fun_eval(dof):
    dof_thresh = 1e6  # dof = nedge x ntimesteps, hardcoded threshold on data size
    return 0 if dof < dof_thresh else 1

def validate_delta_eq_sailboat_missing_curr(tracce_namelist, gamma_interpT, windMagn_interpT, Hs_interpT, w_cross_interp, w_parall_interp, engLoad, is_motorboat, disable_prints=False):
    # no current branch
    w_cross_interp, w_parall_interp = np.zeros_like(gamma_interpT), np.zeros_like(gamma_interpT)
    # simulation vars
    vessel_name = tracce_namelist.vessel
    eval_type = tracce_namelist.VesselFunEval.EvalType
    use_leeway = True
    res_fun_eval = get_res_fun_eval(np.prod(np.shape(gamma_interpT)))
    # delta set to zero for iteration 0 (cfr. A1 in gmd-2023)
    delta_k = np.zeros_like(gamma_interpT)

    F_km1, om_cross_km1, om_parall_km1 = None, None, None
    # iterative method gmd-2023 Eq A1, A2 with k=0
    # compute F and omega_cross with delta^k-1
    deltaF_k = abs(- gamma_interpT)
    data_dict = {'Vw': windMagn_interpT, 'psi': deltaF_k} if not is_motorboat else {'Hs': Hs_interpT,
                                                                                    'psi': deltaF_k,
                                                                                    'EngLoad': engLoad}
    # computing STW and leeway with delta=0 to compute alphaL
    F_km1 = STW_model_switch('vesselType', vessel_name, data_dict, eval_type=eval_type,
                             timestep_wise=res_fun_eval)
    L_km1 = leeway_model_switch('vesselType', vessel_name, data_dict, eval_type=eval_type,
                             timestep_wise=res_fun_eval)
    alphaL = compute_alphaL(F_km1, L_km1)

    # update delta using
    # only epsilon and alphaL
    disable_np_warnings()
    # eq 14
    delta_alpha = -epsilon_deltaF(0) * alphaL
    enable_np_warnings()

    # update delta
    delta = delta_alpha
    # use delta to update F and omega
    data_dict = {'Vw': windMagn_interpT, 'psi': abs(delta - gamma_interpT)} if not is_motorboat else {'Hs': Hs_interpT,
                                                                                                      'psi': abs(delta - gamma_interpT),
                                                                                                      'EngLoad': engLoad}

    subblock_print(f'Computing STW...', disable_prints=disable_prints)
    F_interpT = STW_model_switch('vesselType', vessel_name, data_dict, eval_type=eval_type, timestep_wise=res_fun_eval)

    if use_leeway: subblock_print(f'Computing Leeway...', disable_prints=disable_prints)
    omega_cross, omega_parall, wL_cross_interpT, wL_parall_interpT = omega_deltaF(delta, w_cross_interp,
                                                                  w_parall_interp, gamma_interpT,
                                                                  windMagn_interpT, eval_type, None,
                                                                  None, None, None,
                                                                  vessel_name=vessel_name,
                                                                  use_leeway=use_leeway)

    return F_interpT, delta, omega_cross, omega_parall, wL_parall_interpT, wL_cross_interpT, alphaL


def solve_delta_iterative_eq(tracce_namelist,  gamma_i_interpT, windMagn_interpT, gamma_a_interpT, Hs_interpT, w_cross_interp, w_parall_interp, engLoad, is_motorboat, vesselType='', disable_prints=False, draft=0, trim=0, days_since_cleaning=0):
    # simulation vars
    vessel_name  = tracce_namelist.vessel
    eval_type    = tracce_namelist.VesselFunEval.EvalType
    use_leeway   = tracce_namelist.forcing.leeway
    gamma_interpT = gamma_a_interpT if tracce_namelist.forcing.wave else gamma_i_interpT
    vc_params = {'draft': draft, 'trim': trim, 'days_since_cleaning': days_since_cleaning}

    res_fun_eval = get_res_fun_eval(np.prod(np.shape(gamma_interpT)))
    # number of iteration to be performed
    k_namelist = int(tracce_namelist.VesselFunEval.IterNumArcsin)
    # delta set to zero for iteration 0 (cfr. A1 in gmd-2023)
    delta_k = np.zeros_like(gamma_interpT)

    F_km1 = om_cross_km1 = om_parall_km1 = deltaF_k = deltaF_k_wind = deltaF_k_wave = None
    # iterative method gmd-2023 Eq A1, A2
    if k_namelist > 0:
        for k in range(1, k_namelist + 1):
            # compute F and omega_cross with delta^k-1
            deltaF_k = abs(delta_k - gamma_interpT)
            data_dict = {'Vw': windMagn_interpT, 'psi': deltaF_k, **vc_params} if not is_motorboat else {'Hs': Hs_interpT, 'psi': deltaF_k, 'EngLoad':engLoad, **vc_params}
            # todo WASP
            if vesselType == 'WASP':
                deltaF_k_wind = abs(delta_k - gamma_i_interpT)
                deltaF_k_wave = abs(delta_k - gamma_a_interpT)
                data_dict = {'Vw': windMagn_interpT, 'psi_wind': deltaF_k_wind, 'Hs': Hs_interpT, 'psi_wave': deltaF_k_wave, 'EngLoad': engLoad, **vc_params}
            elif 'DFDS' in vessel_name:
                data_dict['Vw'] = windMagn_interpT

            F_km1 = STW_model_switch('vesselType', vessel_name, data_dict, eval_type=eval_type, timestep_wise=res_fun_eval)
            if is_motorboat or vesselType == 'WASP':
                om_cross_km1, om_parall_km1 = w_cross_interp, w_parall_interp
            else:
                om_cross_km1, om_parall_km1, _, _ = omega_deltaF(delta_k, w_cross_interp, w_parall_interp,
                                                                 gamma_interpT, windMagn_interpT, eval_type, None, None,
                                                                 None, None, vessel_name=vessel_name,
                                                                 use_leeway=use_leeway)
            # update delta using
            # h function from gmd-2023 Eq A2
            disable_np_warnings()
            delta_k = np.rad2deg(np.arcsin(om_cross_km1 / F_km1))
            enable_np_warnings()
            subblock_print(f'Iteration #{k} done.', disable_prints=disable_prints)

    # update delta
    delta = delta_k
    del F_km1, delta_k, deltaF_k, deltaF_k_wind, deltaF_k_wave, om_cross_km1, om_parall_km1
    # use delta to update F and omega
    data_dict = {'Vw': windMagn_interpT, 'psi': abs(delta - gamma_interpT), **vc_params} if not is_motorboat else {'Hs': Hs_interpT, 'psi': abs(delta - gamma_interpT), 'EngLoad': engLoad, **vc_params}

    # todo WASP
    if vesselType == 'WASP':
        deltaF_k_wind = abs(delta - gamma_i_interpT)
        deltaF_k_wave = abs(delta - gamma_a_interpT)
        data_dict = {'Vw': windMagn_interpT, 'psi_wind': deltaF_k_wind, 'Hs': Hs_interpT, 'psi_wave': deltaF_k_wave, 'EngLoad': engLoad, **vc_params}
    elif 'DFDS' in vessel_name:
        data_dict['Vw'] = windMagn_interpT

    subblock_print(f'Computing STW...', disable_prints=disable_prints)
    F_interpT = STW_model_switch('vesselType', vessel_name, data_dict, eval_type=eval_type, timestep_wise=res_fun_eval)
    if is_motorboat or vesselType == 'WASP':
        omega_cross, omega_parall, wL_cross_interpT, wL_parall_interpT = w_cross_interp, w_parall_interp, w_cross_interp, w_parall_interp
    else:
        if use_leeway: subblock_print(f'Computing Leeway...', disable_prints=disable_prints)
        omega_cross, omega_parall, wL_cross_interpT, wL_parall_interpT = omega_deltaF(delta, w_cross_interp,
                                                                                      w_parall_interp, gamma_interpT,
                                                                                      windMagn_interpT, eval_type, None,
                                                                                      None, None, None,
                                                                                      vessel_name=vessel_name,
                                                                                      use_leeway=use_leeway)
        # wL_cross_interpT, wL_parall_interpT, leeway = wL_deltaF(delta, gamma_interpT, windMagn_interpT, eval_type, None, None, None, None, vessel_name=vessel_name, leeway=leeway, reuse_leeway=True)

    return F_interpT, delta, omega_cross, omega_parall, wL_parall_interpT, wL_cross_interpT


def save_delta_comparison_as_csv(tracce_namelist, delta, delta_iter, gamma_interpT, Hs_interpT,
                                 windMagn_interpT, w_cross_interp, omega_cross, om_cross_iter,
                                 omega_parall, om_parall_iter, F_interpT, F_interpT_iter,
                                 F_interpT_aL, delta_aL, omega_cross_aL, omega_parall_aL, alphaL):
    # print('saving delta csv')
    df = pd.DataFrame()
    df['delta_transc'] = delta.flatten()
    df['delta_iter'] = delta_iter.flatten()
    df['delta_alphaL'] = delta_aL.flatten()

    df['delta_diff'] = df['delta_transc'] - df['delta_iter']
    df['delta_diff_alphaL'] = df['delta_transc'] - df['delta_alphaL']

    df['gamma'] = gamma_interpT.flatten()
    df['alphaL'] = alphaL.flatten()

    e_len = np.load(get_path('graph') + get_extended_graph_name(tracce_namelist.graph) + '/edgeLengths.npz')[
        'edges_lengths']


    df['w_cross'] = w_cross_interp.flatten()

    df['om_cross_iter'] = om_cross_iter.flatten()
    df['om_cross_alphaL'] = omega_cross_aL.flatten()
    df['om_cross_transc'] = omega_cross.flatten()

    df['F_transc'] = F_interpT.flatten()
    df['F_iter'] = F_interpT_iter.flatten()
    df['F_alphaL'] = F_interpT_aL.flatten()

    if np.shape(windMagn_interpT):
        # sailboat only
        df['wind_magn'] = windMagn_interpT.flatten()
    else:
        # motorboat only
        df['Hs'] = Hs_interpT.flatten()

    if tracce_namelist.forcing.current or tracce_namelist.forcing.stokes:
        # cross Flow condition, cf. Eq.16 of gmd-2023
        smallCrossFlow_transc = np.where(np.abs(omega_cross) <= F_interpT)
        SOG_transc = np.ones_like(omega_cross) * np.nan
        # Linear superposition of STW and ocean current velocity: (cf.gmd-12, Eq.1 and 8):
        SOG_transc[smallCrossFlow_transc] = np.add(omega_parall[smallCrossFlow_transc],
                                                 np.sqrt(np.add(np.power(F_interpT[smallCrossFlow_transc], 2),
                                                                - np.power(omega_cross[smallCrossFlow_transc], 2))))

        smallCrossFlow_iter = np.where(np.abs(om_cross_iter) <= F_interpT_iter)
        SOG_iter = np.ones_like(om_cross_iter) * np.nan
        # Linear superposition of STW and ocean current velocity: (cf.gmd-12, Eq.1 and 8):
        SOG_iter[smallCrossFlow_iter] = np.add(om_parall_iter[smallCrossFlow_iter],
                                                   np.sqrt(np.add(np.power(F_interpT_iter[smallCrossFlow_iter], 2),
                                                                  - np.power(om_cross_iter[smallCrossFlow_iter],
                                                                             2))))

        smallCrossFlow_aL = np.where(np.abs(omega_cross_aL) <= F_interpT_aL)
        SOG_alphaL = np.ones_like(omega_cross_aL) * np.nan
        # Linear superposition of STW and ocean current velocity: (cf.gmd-12, Eq.1 and 8):
        SOG_alphaL[smallCrossFlow_aL] = np.add(omega_parall_aL[smallCrossFlow_aL],
                                               np.sqrt(np.add(np.power(F_interpT_aL[smallCrossFlow_aL], 2),
                                                              - np.power(omega_cross_aL[smallCrossFlow_aL],
                                                                         2))))
    else:
        SOG_transc = F_interpT
        SOG_iter = F_interpT_iter
        SOG_alphaL = F_interpT_aL

    df['T_transc'] = ((e_len / SOG_transc.T).T).flatten()
    df['T_iter'] = ((e_len / SOG_iter.T).T).flatten()
    df['T_alphaL'] = ((e_len / SOG_alphaL.T).T).flatten()

    df['T_diff'] = df['T_transc'] - df['T_iter']
    df['T_diff_alphaL'] = df['T_transc'] - df['T_alphaL']

    df.to_csv(tracce_namelist.outDir + '/delta_compare.csv', index=False)

def unify_env_field_dimensions(envF1, envF2):
    good_format = lambda x: not isinstance(x, int) and np.prod(np.shape(x)) > 0
    envF1_m = np.shape(envF1)[0] if good_format(envF1) else np.inf
    envF1_M = np.shape(envF1)[1] if good_format(envF1) else np.inf
    envF2_m = np.shape(envF2)[0] if good_format(envF2) else np.inf
    envF2_M = np.shape(envF2)[1] if good_format(envF2) else np.inf

    dims = (min(envF1_m, envF2_m), min(envF1_M, envF2_M))

    return envF1[:dims[0], :dims[1]] if good_format(envF1) else envF1,\
           envF2[:dims[0], :dims[1]] if good_format(envF2) else envF2
