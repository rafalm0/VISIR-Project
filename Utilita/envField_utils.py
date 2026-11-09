"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import warnings
from Utilita.utils import remove_values_from_list
import numpy as np
from Utilita.angular_utils import *

def compute_wgt_mean(value_list, wgt_list, abs_val=False):
    if len(value_list) == 0: return np.nan
    val_list = abs(value_list) if abs_val else value_list
    wgt_mean = np.sum(np.prod((val_list, np.diff(wgt_list)), axis=0)) / wgt_list[-1]
    return wgt_mean

def compute_wgt_circular_mean(value_list, wgt_list):
    """
        Leg-duration weighted circular mean of a compass bearing [deg], in [0, 360).

        compute_wgt_mean is meaningless for a bearing: a route alternating between
        359 and 1 deg averages to 180, i.e. due south. Bearings are therefore
        averaged as unit vectors, with the same np.diff(wgt_list) leg durations
        compute_wgt_mean uses. arctan2 is scale invariant, so no division by
        wgt_list[-1] is needed.

        A voyage of zero total duration has no mean direction and returns NaN,
        as compute_wgt_mean does by dividing by wgt_list[-1] == 0. The other
        null resultant - legs that cancel exactly, e.g. equal time due north and
        due south - is NOT detected: sin(pi) is 1.2e-16 rather than 0, so there
        is no exact test, and scipy's circmean behind circular_mean below is
        equally silent about it. Such a mean is undefined, not wrong.
    """
    if len(value_list) == 0: return np.nan
    wgt = np.diff(wgt_list)
    if np.sum(wgt) == 0: return np.nan
    theta = np.deg2rad(value_list)
    res_sin, res_cos = np.sum(np.sin(theta) * wgt), np.sum(np.cos(theta) * wgt)
    circ_mean = np.rad2deg(np.arctan2(res_sin, res_cos)) % 360
    # a resultant a hair clockwise of north gives -1e-14, and (-1e-14) % 360
    # rounds up to exactly 360.0 -- outside the half-open range promised above
    return 0.0 if circ_mean >= 360 else circ_mean

def get_envFieldStats(env_fields_info):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        # unpack inputs and remove NaNs
        SOG = np.array(remove_values_from_list(env_fields_info['SOG'], 'NaN'))
        COG = np.array(remove_values_from_list(env_fields_info['COG'], 'NaN'))
        HDG = np.array(remove_values_from_list(env_fields_info['HDG'], 'NaN'))
        delta = np.array(remove_values_from_list(env_fields_info['delta'], 'NaN'))

        # curr
        w_cross = np.array(remove_values_from_list(env_fields_info['w_cross'], 'NaN'))
        w_parall = np.array(remove_values_from_list(env_fields_info['w_parall'], 'NaN'))
        crtMagn = np.array(remove_values_from_list(env_fields_info['crtMagn'], 'NaN'))
        psi_w = np.array(remove_values_from_list(env_fields_info['psi_w'], 'NaN'))
        gamma_w = np.array(remove_values_from_list(env_fields_info['gamma_w'], 'NaN'))
        delta_w = np.array(remove_values_from_list(env_fields_info['delta_w'], 'NaN'))

        #wave
        Hs = np.array(remove_values_from_list(env_fields_info['Hs'], 'NaN'))
        psi_a = np.array(remove_values_from_list(env_fields_info['psi_a'], 'NaN'))
        gamma_a = np.array(remove_values_from_list(env_fields_info['gamma_a'], 'NaN'))
        delta_a = np.array(remove_values_from_list(env_fields_info['delta_a'], 'NaN'))

        # wind
        wind_magn = np.array(remove_values_from_list(env_fields_info['wind_magn'], 'NaN'))
        psi_i = np.array(remove_values_from_list(env_fields_info['psi_i'], 'NaN'))
        gamma_i = np.array(remove_values_from_list(env_fields_info['gamma_i'], 'NaN'))
        delta_i = np.array(remove_values_from_list(env_fields_info['delta_i'], 'NaN'))

        # evaluate average
        # envFieldStats = {
        #     'SOGAvg': np.nanmean(SOG), 'COGAvg': np.nanmean(COG), 'HDGAvg': np.nanmean(HDG),
        #                 'waveMagnAvg': np.nanmean(Hs), 'waveDirAvg': circular_mean(psi_a), 'rel_waveDirAvg': np.nanmean(gamma_a),
                         # todo maybe circular mean is useless for gamma since is in [-180, 180].
                         # circular mean only make sense in [0, 360], that is only for psi_*
                         # 'gammaaAvg': np.nanmean(gamma_a), 'absGammaaAvg': np.abs(np.nanmean(gamma_a)), 'deltaaAvg': np.nanmean(delta_a), 'absDeltaaAvg': np.abs(np.nanmean(delta_a)),
                         # 'crtMagnAvg': np.nanmean(crtMagn), 'crtDirAvg': circular_mean(psi_w), 'rel_crtDirAvg': np.nanmean(gamma_w),  'deltaAvg': np.nanmean(delta), 'absDeltaAvg': np.abs(np.nanmean(delta)),
                         # 'gammawAvg': np.nanmean(gamma_w), 'absGammawAvg': np.abs(np.nanmean(gamma_w)), 'deltawAvg': np.nanmean(delta_w), 'absDeltawAvg': np.abs(np.nanmean(delta_w)),
                         # 'windMagnAvg': np.nanmean(wind_magn), 'windDirAvg': circular_mean(psi_i), 'rel_windDirAvg': np.nanmean(gamma_i),
                         # 'gammaiAvg': np.nanmean(gamma_i), 'absGammaiAvg': np.abs(np.nanmean(gamma_i)), 'deltaiAvg': np.nanmean(delta_i), 'absDeltaiAvg': np.abs(np.nanmean(delta_i))}

    wgt_list = env_fields_info['cumTime']
    envFieldStats = {
        # COG and HDG are bearings on [0, 360): they need a circular mean, as psi_* below do
        'SOGAvg': compute_wgt_mean(SOG, wgt_list), 'COGAvg': compute_wgt_circular_mean(COG, wgt_list), 'HDGAvg': compute_wgt_circular_mean(HDG, wgt_list),
        'waveMagnAvg': compute_wgt_mean(Hs, wgt_list), 'waveDirAvg': circular_mean(psi_a),
        'rel_waveDirAvg': compute_wgt_mean(gamma_a, wgt_list),
        'gammaaAvg': compute_wgt_mean(gamma_a, wgt_list), 'absGammaaAvg': compute_wgt_mean(gamma_a, wgt_list, abs_val=True),
        'deltaaAvg': compute_wgt_mean(delta_a, wgt_list), 'absDeltaaAvg': compute_wgt_mean(delta_a, wgt_list, abs_val=True),
        'crtMagnAvg': compute_wgt_mean(crtMagn, wgt_list), 'crtDirAvg': circular_mean(psi_w),
        'w_crossAvg': compute_wgt_mean(w_cross, wgt_list), 'w_parallAvg': compute_wgt_mean(w_parall, wgt_list),
        'rel_crtDirAvg': compute_wgt_mean(gamma_w, wgt_list), 'deltaAvg': compute_wgt_mean(delta, wgt_list),
        'absDeltaAvg': compute_wgt_mean(delta, wgt_list, abs_val=True),
        'gammawAvg': compute_wgt_mean(gamma_w, wgt_list), 'absGammawAvg': compute_wgt_mean(gamma_w, wgt_list, abs_val=True),
        'deltawAvg': compute_wgt_mean(delta_w, wgt_list), 'absDeltawAvg': compute_wgt_mean(delta_w, wgt_list, abs_val=True),
        'windMagnAvg': compute_wgt_mean(wind_magn, wgt_list), 'windDirAvg': circular_mean(psi_i),
        'rel_windDirAvg': compute_wgt_mean(gamma_i, wgt_list),
        'gammaiAvg': compute_wgt_mean(gamma_i, wgt_list), 'absGammaiAvg': compute_wgt_mean(gamma_i, wgt_list, abs_val=True),
        'deltaiAvg': compute_wgt_mean(delta_i, wgt_list), 'absDeltaiAvg': compute_wgt_mean(delta_i, wgt_list, abs_val=True)
    }

    return envFieldStats