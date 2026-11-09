"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
import numpy as np
import yaml
import datetime

from Utilita.console_logger import subblock_print, eprint
from Utilita.logging_utils import save_console_out
from Utilita.pathDefinition import get_path
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.read_namelists import read_namelist, get_vessel_suff


def pesi_output_paths(namelist, timeStamps, make_dirs=True):
    """The `(outDir, fileName)` this Pesi run writes its edge weights to.

    Extracted so `save_namelist` can be called from `makePesi` -- as soon as
    the namelists exist, well before the weights are computed -- without
    rebuilding this path a second time. Pesi WRITES this directory name and
    Tracce READS it back, so a second copy of the logic would be one more
    place for the two to drift apart.
    """
    extended_graph_name = get_extended_graph_name(namelist.graph)
    rDir = get_path('pesi', extended_graph_name)

    # Hull-condition suffix (D<draft>_T<trim>_F<days_since_cleaning>),
    # withheld while no shipped vessel model reads those values. Uncomment
    # TOGETHER with _c_Pesi/readEdgeWeight.py and _d_Tracce/MAIN_Tracce.py:
    # Pesi WRITES this directory name and Tracce READS it back, so one of
    # the three alone silently means 'edge weights not found'.
    # vessel_str = namelist.vessel + '_' + get_vessel_suff(namelist)
    vessel_str = namelist.vessel

    if 'sail' in read_namelist(namelist.vessel, 'Navi').model.type:  # vessel type
        outDir = rDir + '/%s/' % vessel_str
    else:
        outDir = rDir + '/'.join((vessel_str, str(int(namelist.power_levels.chi_values*100)))) + '/'

    if make_dirs:
        os.makedirs(outDir, exist_ok=True)
    # add delta solver level
    use_delta_transc = 'tr' in namelist.VesselFunEval.deltaMethod.lower()
    num_iteration = int(namelist.VesselFunEval.IterNumArcsin)
    outDir += 'transc/' if use_delta_transc else f'k{num_iteration}/'
    if make_dirs:
        os.makedirs(outDir, exist_ok=True)

    t_start = timeStamps[0].replace('-', '').replace(':', '').replace('Z', '')
    t_end = timeStamps[-1].replace('-', '').replace(':', '').replace('Z', '')

    fileName = '%s_%s_%s_%s_Sint%s' % (namelist.forcing.string, t_start, t_end, int(namelist.timeGrid.Dtau), namelist.Sint)

    return outDir, fileName


def save_edgeWeight(namelist, sh_delay, sh_CO2t, edges, timeStamps, wave, curr, wind, stokes, delta, campi_namelist, jobName='', is_MAIN_Pesi=False, disable_prints=False):

    subblock_print('Saving...', disable_prints=disable_prints)
    extended_graph_name = get_extended_graph_name(namelist.graph)

    outDir, fileName = pesi_output_paths(namelist, timeStamps)
    outFile = outDir + fileName

    np.savez(outFile, sh_delay=sh_delay, sh_CO2t=sh_CO2t, edges=edges, times=timeStamps, delta=delta,
             Hs=wave['Hs'], wave_psiTrue=wave['psiTrue'], gamma_a=wave['gamma_a'], wave_relTime=wave['TS'],
             curr_parall=curr['curr_parall'], curr_cross=curr['curr_cross'], curr_relTime=curr['TS'],
             wind_dir=wind['wind_dir'], wind_psiRel=wind['psi_rel'], wind_magn=wind['wind_magn'],
             wind_parall=wind['wind_parall'], wind_cross=wind['wind_cross'], wind_relTime=wind['TS'],
             stokes_parall=stokes['stokes_parall'], stokes_cross=stokes['stokes_cross'], stokes_relTime=stokes['TS'])
             # pesi_namelist=[namelist], campi_namelist=[campi_namelist])

    now = datetime.datetime.now()
    r_date = now.strftime("%Y-%m-%d") + 'T' + now.strftime("%X") + 'Z'

    dates = {'wave_b_date': wave['b_date'], 'crt_b_date': curr['b_date'], 'wind_b_date': wind['b_date'],
             'stokes_b_date': stokes['b_date'], 'r_date': r_date}
    with open(outFile + '_bdates.yaml', 'w', encoding='utf-8') as yaml_file:
        yaml.dump(dates, yaml_file, default_flow_style=False)

    # The namelists were logged by `makePesi` before the weights were computed.
    # move_log=False when Pesi runs nested inside Tracce: the tmp log stays put
    # so the outer Tracce call can file it away.
    try:
        save_console_out(
            {'Grafi': namelist.graph, 'Pesi': jobName}, extended_graph_name,
            pesi_outdir=outDir, move_log=is_MAIN_Pesi)
    except Exception as e:
        eprint(f'Error logging Pesi:\n{str(e)}', disable_prints=disable_prints)

    return
