"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from Utilita.console_logger import subblock_print
from Utilita.read_namelists import read_namelist, get_vessel_condition
from Navi.MAIN_vesselModels_use import *
import numpy as np
from _c_Pesi.velocity_balance_utils import solve_delta_transcendental_eq, solve_delta_iterative_eq, \
    save_delta_comparison_as_csv, get_res_fun_eval, validate_delta_eq_sailboat_missing_curr, unify_env_field_dimensions


def vessel_response(namelist, wave, curr, wind, stokes, delta_method='it', disable_prints=False):
    # init variables
    delta, omega_cross, omega_parall, F_interpT, wL_parall_interpT, wL_cross_interpT, \
    delta_iter, omega_cross_iter, omega_parall_iter, F_interpT_iter, wL_parall_interpT_iter, wL_cross_interpT_iter = None, None, None, None, None, None, None, None, None, None, None, None
    Hs_interpT, gamma_a_interpT, windMagn_interpT, gamma_i_interpT, CO2_rate, engLoad = None, None, None, None, None, None
    # flags
    save_delta_compare = 'tr' in delta_method.lower()
    save_delta_compare = False
    try:
        vesselType = read_namelist(namelist.vessel, 'Navi').model.type
    except Exception as e:
        raise Exception(f'\t\tError reading vessel namelist:\n{str(e)}')

    is_motorboat = 'sail' not in vesselType.casefold()

    # Hull condition params (draft, trim, fouling); defaults to 0 when the
    # namelist doesn't set them. Resolved for EVERY vessel type: they are
    # passed to solve_delta_*_eq below on both the motorboat and the sailboat
    # path, so scoping them inside the motorboat branch left them unbound and
    # crashed every sailboat run with
    #   UnboundLocalError: local variable 'draft' referenced before assignment
    vc_params = get_vessel_condition(namelist)
    draft = vc_params['draft']
    trim = vc_params['trim']
    days_since_cleaning = vc_params['days_since_cleaning']

    # todo WASP
    # init input env fields
    if is_motorboat or vesselType == 'WASP':
        # init engLoad only for motor
        engLoad = namelist.power_levels.chi_values * 1e2
        # unify env field dimensions
        f = unify_env_field_dimensions if 'DFDS' not in namelist.vessel else lambda x, y: (x, y)
        Hs_interpT, curr_parall   = f(wave['Hs'], curr['curr_parall'])
        gamma_a_interpT, curr_cross = f(wave['gamma_a'], curr['curr_cross'])
        if 'DFDS' in namelist.vessel or vesselType == 'WASP':
            # motorboat trained with winds..
            windMagn_interpT, curr_parall = unify_env_field_dimensions(wind['wind_magn'], curr['curr_parall'])
            gamma_i_interpT, curr_cross    = unify_env_field_dimensions(wind['psi_rel'], curr['curr_cross'])
            if vesselType == 'WASP':
                # further check for WASP with no currents
                windMagn_interpT, Hs_interpT = unify_env_field_dimensions(wind['wind_magn'], wave['Hs'])
                gamma_i_interpT, gamma_a_interpT = unify_env_field_dimensions(wind['psi_rel'], wave['gamma_a'])
    else:
        # gamma_interpT = wind['psi_rel']
        # windMagn_interpT = wind['wind_magn']
        # unify env field dimensions
        windMagn_interpT, curr_parall = unify_env_field_dimensions(wind['wind_magn'], curr['curr_parall'])
        gamma_i_interpT, curr_cross = unify_env_field_dimensions(wind['psi_rel'], curr['curr_cross'])

    w_cross_interp = np.add(curr_cross, stokes['stokes_cross'])
    w_parall_interp = np.add(curr_parall, stokes['stokes_parall'])

    gamma_interpT = gamma_a_interpT if namelist.forcing.wave else gamma_i_interpT

    if not (namelist.forcing.current or namelist.forcing.stokes):

        w_cross_interp = np.zeros_like(gamma_interpT)
        w_parall_interp = np.zeros_like(gamma_interpT)

    try:
        # compute delta angle
        if delta_method == 'tr':
            # todo implement for DFDS also here
            subblock_print(f'Exactly solving the delta equation (slow)', disable_prints=disable_prints)
            F_interpT, delta, omega_cross, omega_parall, \
            wL_parall_interpT, wL_cross_interpT = solve_delta_transcendental_eq(namelist, gamma_i_interpT, windMagn_interpT, gamma_a_interpT, Hs_interpT, w_cross_interp, w_parall_interp, engLoad, is_motorboat, disable_prints=disable_prints, draft=draft, trim=trim, days_since_cleaning=days_since_cleaning)
        if delta_method == 'it' or save_delta_compare:
            subblock_print(f'Solving delta equation iteratively with k={namelist.VesselFunEval.IterNumArcsin}', disable_prints=disable_prints)
            F_interpT_iter, delta_iter, omega_cross_iter, omega_parall_iter, \
            wL_parall_interpT_iter, wL_cross_interpT_iter = solve_delta_iterative_eq(namelist,  gamma_i_interpT, windMagn_interpT, gamma_a_interpT, Hs_interpT, w_cross_interp, w_parall_interp, engLoad, is_motorboat, vesselType=vesselType, disable_prints=disable_prints, draft=draft, trim=trim, days_since_cleaning=days_since_cleaning)
    except Exception as e:
        raise Exception(f'\t\tError computing delta angle:\n{str(e)}')
    # save result for further comparison
    if save_delta_compare:
        F_interpT_iter_aL, delta_iter_aL, omega_cross_iter_aL, omega_parall_iter_aL, \
        wL_parall_interpT_iter_aL, wL_cross_interpT_iter_aL = np.ones_like(gamma_interpT)*np.nan, np.ones_like(gamma_interpT)*np.nan, np.ones_like(gamma_interpT)*np.nan, np.ones_like(gamma_interpT)*np.nan, np.ones_like(gamma_interpT)*np.nan, np.ones_like(gamma_interpT)*np.nan

        if not is_motorboat:
            F_interpT_iter_aL, delta_iter_aL, omega_cross_iter_aL, omega_parall_iter_aL, \
            wL_parall_interpT_iter_aL, wL_cross_interpT_iter_aL, alphaL = \
                validate_delta_eq_sailboat_missing_curr(namelist, gamma_interpT, windMagn_interpT, Hs_interpT, w_cross_interp,
                                                    w_parall_interp, engLoad, is_motorboat, disable_prints=disable_prints)

        save_delta_comparison_as_csv(namelist, delta, delta_iter, gamma_interpT, Hs_interpT, windMagn_interpT,
                                     w_cross_interp, omega_cross, omega_cross_iter, omega_parall, omega_parall_iter,
                                     F_interpT, F_interpT_iter,
                                     # alphaL variables
                                     F_interpT_iter_aL, delta_iter_aL, omega_cross_iter_aL, omega_parall_iter_aL, alphaL)

    try:
        # compute CO2_rate
        # `vesselType`, not `namelist.model.type`: `namelist` here is the Pesi
        # namelist, which has no `model` key — that lives in the Navi namelist
        # and was already resolved into `vesselType` above. For a motorboat
        # `is_motorboat` short-circuits, so the broken attribute access was
        # only ever reached on the sailboat path, where it raised
        # `AttributeError: model` into the caller's swallow.
        if is_motorboat or vesselType == 'WASP':
            subblock_print(f'Computing CO2rate...', disable_prints=disable_prints)
            vc_params = {'draft': draft, 'trim': trim, 'days_since_cleaning': days_since_cleaning}
            data_dict = {'Hs': Hs_interpT, 'psi': abs(gamma_interpT), 'EngLoad': engLoad, **vc_params}
            res_fun_eval = get_res_fun_eval(np.prod(np.shape(Hs_interpT)))
            # todo WASP
            if vesselType == 'WASP':
                data_dict = {'Vw': windMagn_interpT, 'psi_wind': abs(gamma_i_interpT), 'Hs': Hs_interpT, 'psi_wave': abs(gamma_a_interpT), 'EngLoad': engLoad, **vc_params}
                res_fun_eval = get_res_fun_eval(np.prod(np.shape(windMagn_interpT)))
            elif 'DFDS' in namelist.vessel:
                data_dict = {'Vw': windMagn_interpT, 'psi': abs(gamma_interpT), 'EngLoad': engLoad, **vc_params}
                res_fun_eval = get_res_fun_eval(np.prod(np.shape(windMagn_interpT)))
            const_speed = read_const_speed()
            if const_speed > 0:
                psi_vname = [vname for vname in data_dict.keys() if 'psi' in vname.lower()][0]
                data_dict['STW'] = const_speed * np.ones_like(data_dict[psi_vname])
            CO2_rate = CO2rate_model_switch(vesselType, namelist.vessel, data_dict, eval_type=namelist.VesselFunEval.EvalType, timestep_wise=res_fun_eval)
        else:
            CO2_rate = np.zeros_like(gamma_interpT)
    except Exception as e:
        raise Exception(f'\t\tError computing CO2rate:\n{str(e)}')

    # returning outcomes
    if delta_method == 'tr':
        return F_interpT, omega_parall, omega_cross, CO2_rate, delta
    else:
        return F_interpT_iter, omega_parall_iter, omega_cross_iter, CO2_rate, delta_iter


