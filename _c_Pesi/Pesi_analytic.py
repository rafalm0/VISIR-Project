"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np
from Utilita.read_namelists import read_namelist


def analytic_response(namelist, wave, curr, wind, stokes):
    try:
        ship_namelist = read_namelist(namelist.vessel, 'Navi')
    except Exception as e:
        raise Exception(f'\t\tError reading vessel namelist:\n{str(e)}')

    #todo add wave
    try:
        if namelist.forcing.wind:
            vessel_namelist = read_namelist(namelist.vessel, 'Navi')
            Vmax = vessel_namelist.engine.Vmax_kts
            F = np.nan#wind_analytic_response(wind['wind_magn'], wind['psi_rel'], Vmax)
            omega_parall = np.zeros_like(F)
            omega_cross = np.zeros_like(F)

        elif namelist.forcing.current:  # Techy
            omega_parall = curr['curr_parall']
            omega_cross = curr['curr_cross']
            F = ship_namelist.engine.Vmax_kts * np.ones_like(omega_parall)
    except Exception as e:
        raise Exception(f'\t\tError computing analytic response:\n{str(e)}')

    CO2_rate = np.nan
    delta = np.zeros_like(F)

    return F, omega_parall, omega_cross, CO2_rate, delta

