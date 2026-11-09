"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import scipy.interpolate as interp
import numpy as np

from Utilita.angular_utils import planarGridDirections, angleSwapToFrom, angleShift180


def trackEnvFields(namelist, edge_idx, taus, hs_in, crt, wind, COG):

    # waves:
    if namelist.forcing.wave == 1 and not isinstance(hs_in, str) and hs_in is not None:
        angle_var = 'psiTrue' if 'psiTrue' in hs_in else 'Th_w'

        hs =      [hs_in['Hs'][edge_idx[k]][int(tau/namelist.timeGrid.Dtau)] for k, tau in enumerate(taus[:-1])] + ['NaN']
        Th_wave = [hs_in[angle_var][edge_idx[k]][int(tau/namelist.timeGrid.Dtau)] for k, tau in enumerate(taus[:-1])] + ['NaN']
        gamma_a = [hs_in['gamma_a'][edge_idx[k]][int(tau/namelist.timeGrid.Dtau)] for k, tau in enumerate(taus[:-1])] + ['NaN']
    else:
        hs      = ['NaN'] * len(taus)
        Th_wave = ['NaN'] * len(taus)
        gamma_a = ['NaN'] * len(taus)

    """
    
    
        # get current magnitude and direction starting from cross and parallel components
        # todo unify with waves and wind
        psi_w, gamma_w, crtMagn, delta_w  = np.zeros_like(COG) * np.nan, np.zeros_like(COG) * np.nan, np.zeros_like(COG) * np.nan, np.zeros_like(COG) * np.nan

        try:
            psi_w = Cartesian_composition(np.array(w_parall), np.array(w_cross))
            # psi_i_edges must be 'to' for subtraction
            gamma_w_tmp = (psi_w - COG) % 360
            gamma_w_tmp = angleSwapToFrom(gamma_w_tmp)
            # back to FROM convention
            gamma_w = angleShift180(gamma_w_tmp)  # change range from [0; 360) to (-180; 180]
            crtMagn = np.sqrt(w_cross ** 2 + w_parall ** 2)
            delta_w = delta - gamma_w
        except Exception:
            pass
    
    """


    # currents:
    if namelist.forcing.current == 1 and not isinstance(crt, str) and crt is not None:

        wPar = [crt['curr_parall'][edge_idx[k]][int(tau/namelist.timeGrid.Dtau)] for k, tau in enumerate(taus[:-1])] + ['NaN']
        wCro = [crt['curr_cross'] [edge_idx[k]][int(tau/namelist.timeGrid.Dtau)] for k, tau in enumerate(taus[:-1])] + ['NaN']
        # todo unify with wave and wind (in Pesi, but more space needed for saving pesi product)
        psi_w = planarGridDirections(np.array(wPar[:-1]), np.array(wCro[:-1]))
        # psi_i_edges must be 'to' for subtraction
        gamma_w_tmp = (psi_w - np.array(COG[:-1])) % 360
        gamma_w_tmp = angleSwapToFrom(gamma_w_tmp)
        # back to FROM convention
        gamma_w = angleShift180(gamma_w_tmp)  # change range from [0; 360) to (-180; 180]
        crtMagn = np.sqrt(np.array(wCro[:-1]) ** 2 + np.array(wPar[:-1]) ** 2)

        psi_w = list(psi_w) + ['NaN']
        gamma_w = list(gamma_w) + ['NaN']
        crtMagn = list(crtMagn) + ['NaN']
    else:
        wCro = ['NaN'] * len(taus)
        wPar = ['NaN'] * len(taus)
        psi_w = ['NaN'] * len(taus)
        gamma_w = ['NaN'] * len(taus)
        crtMagn = ['NaN'] * len(taus)

    # wind
    if namelist.forcing.wind and not isinstance(wind, str) and wind is not None:
        windDir  = [wind['wind_dir']  [edge_idx[k]][int(tau/namelist.timeGrid.Dtau)] for k, tau in enumerate(taus[:-1])] + ['NaN']
        windMagn = [wind['wind_magn'][edge_idx[k]][int(tau/namelist.timeGrid.Dtau)] for k, tau in enumerate(taus[:-1])] + ['NaN']
        gamma_i  = [wind['psi_rel'][edge_idx[k]][int(tau/namelist.timeGrid.Dtau)] for k, tau in enumerate(taus[:-1])] + ['NaN']

    else:
        windDir = ['NaN'] * len(taus)
        windMagn = ['NaN'] * len(taus)
        gamma_i = ['NaN'] * len(taus)

    return hs, Th_wave, gamma_a, wCro, wPar, crtMagn, psi_w, gamma_w, windDir, gamma_i, windMagn#, wind_parall, wind_cross
