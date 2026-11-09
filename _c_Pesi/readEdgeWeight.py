"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from _c_Pesi.makeWeightedGraph import make_nx_graph
from Utilita.utils import check_input_time
import numpy as np
from Utilita.readConstatsFile import readConstants
from Utilita.pathDefinition import get_path
from _c_Pesi.MAIN_Pesi import makePesi
import datetime
import munch
import yaml
from _b_Campi.readEnvFields import *
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.read_namelists import read_namelist, get_vessel_suff
from Utilita.console_logger import log_input_file, subblock_print


def readWeights(namelist, disable_prints=False):

    const = readConstants()
    extended_graph_name = get_extended_graph_name(namelist.graph)
    # Hull-condition suffix (D<draft>_T<trim>_F<days_since_cleaning>),
    # withheld while no shipped vessel model reads those values. Uncomment
    # TOGETHER with _c_Pesi/saveEdgeWeight.py and _d_Tracce/MAIN_Tracce.py:
    # Pesi WRITES this directory name and Tracce READS it back, so one of
    # the three alone silently means 'edge weights not found'.
    # vessel_str = namelist.vessel + '_' + get_vessel_suff(namelist)
    vessel_str = namelist.vessel
    inDir = get_path('pesi', extended_graph_name) + '/' + vessel_str + '/'
    if 'sail' in read_namelist(namelist.vessel, 'Navi').model.type:
        pass
    else:
        inDir = inDir + '/%s' % int(namelist.power_levels.chi_values * 100) + '/'

    # add delta solver level
    use_delta_transc = 'tr' in namelist.VesselFunEval.deltaMethod.lower()
    num_iteration = int(namelist.VesselFunEval.IterNumArcsin)
    inDir += 'transc/' if use_delta_transc else f'k{num_iteration}/'
    # inDir += namelist.VesselFunEval.EvalType+'/'
    hrs2min = const['conversion']['hrs2min']
    n_hours = namelist.timeGrid.Ntau * namelist.timeGrid.Dtau / hrs2min

    weightFileName = check_input_time(inDir, namelist.ATD, n_hours, namelist.forcing.string,
                                  'Sint'+str(namelist.Sint), namelist.timeGrid.Dtau)

    if weightFileName is None:
        subblock_print('Computing now.', disable_prints=disable_prints)
        return makePesi(namelist, 1)

    dates = munch.munchify(yaml.load(open(weightFileName.replace('.npz', '_bdates.yaml'), encoding='utf-8').read(), Loader=yaml.BaseLoader))
    updateFlag = False  # checkUpdates(dates, namelist)  # todo: possible use in operations

    if updateFlag:
        raise Exception('Computing weights using more recent data...')
        # namelist.timeGrid.Ntau = namelist.timeGrid.Ntau + 4
        # return makePesi(namelist, 1)

    weightFile = np.load(weightFileName, allow_pickle=True)

    try:
        campi_namelist = munch.munchify(yaml.load(open(weightFileName.replace('.npz', '_Campi.yaml'), encoding='utf-8').read(), Loader=yaml.BaseLoader))
        pesi_namelist = munch.munchify(yaml.load(open(weightFileName.replace('.npz', '_Pesi.yaml'), encoding='utf-8').read(), Loader=yaml.BaseLoader))
    except Exception:
        myWprint('Can\'t read logged namelists, continue.')
        campi_namelist, pesi_namelist = {}, {}

    timeStamps = weightFile['times']
    isofmt = "%Y-%m-%dT%H:%M:%SZ"
    t_start = datetime.datetime.strftime(namelist.ATD, isofmt)
    start_idx = np.searchsorted(timeStamps, t_start) - 1 + (np.in1d(timeStamps, t_start).any())

    timeStamps = timeStamps[start_idx:]
    sh_delay = weightFile['sh_delay'][:, start_idx:]
    sh_CO2t = weightFile['sh_CO2t'][:, start_idx:]
    edges = weightFile['edges']
    delta = weightFile['delta'][:, start_idx:]

    # The edge weights were already on disk and are being reused rather than
    # recomputed -- previously indistinguishable in the log from a fresh run.
    log_input_file('edge weights', weightFileName, timeStamps,
                   disable_prints=disable_prints)
    subblock_print('Weight file read. Populating nx graph', disable_prints=disable_prints)

    if namelist.forcing.wave:
        wave = {'TS': weightFile['wave_relTime'][start_idx:], 'Hs': weightFile['Hs'][:, start_idx:],
                'psiTrue': weightFile['wave_psiTrue'][:, start_idx:], 'gamma_a': weightFile['gamma_a'][:, start_idx:]}
        wave_b_date = dates['wave_b_date']
    else:
        wave = 'None'
        wave_b_date = 'None'
    if namelist.forcing.current:
        curr = {'TS': weightFile['curr_relTime'][start_idx:], 'curr_cross': weightFile['curr_cross'][:, start_idx:],
                'curr_parall': weightFile['curr_parall'][:, start_idx:]}
        crt_b_date = dates['crt_b_date']
    else:
        curr = 'None'
        crt_b_date = 'None'
    if namelist.forcing.wind:
        wind = {'TS': weightFile['wind_relTime'][start_idx:], 'wind_cross': weightFile['wind_cross'][:, start_idx:],
                'wind_parall': weightFile['wind_parall'][:, start_idx:], 'wind_magn': weightFile['wind_magn'][:, start_idx:],
                'psi_rel': weightFile['wind_psiRel'][:, start_idx:], 'wind_dir': weightFile['wind_dir'][:, start_idx:]}
        wind_b_date = dates['wind_b_date']
    else:
        wind = 'None'
        wind_b_date = 'None'
    if namelist.forcing.stokes:
        stokes = {'TS': weightFile['stokes_relTime'][start_idx:], 'stokes_cross': weightFile['stokes_cross'][:, start_idx:],
                        'stokes_parall': weightFile['stokes_parall'][:, start_idx:]}
        stokes_b_date = dates['stokes_b_date']
    else:
        stokes = 'None'
        stokes_b_date = 'None'

    _, g = make_nx_graph(namelist.graph, sh_delay, sh_CO2t, disable_prints=disable_prints)

    return g, sh_delay, sh_CO2t, edges, timeStamps, wave, curr, wind, stokes, delta, wave_b_date, crt_b_date, wind_b_date, stokes_b_date, campi_namelist, pesi_namelist


def getFieldsDates(field, startTime):
    if type(startTime) == str:
        startTime = int(startTime[:10].replace('-', ''))
    env_field_dir = get_path(field)
    folder = selectDir(startTime, env_field_dir)
    if folder is None:
        raise Exception("Input environmental fields (%s) not found" % field)
        # return None
    file_time = datetime.datetime.strptime(str(startTime), '%Y%m%d') + datetime.timedelta(days=1)
    if field == 'current':
        netCDF_path, b_date = getCrtFile(file_time.strftime('%Y%m%d'), env_field_dir + folder, 1)
    elif field == 'wave':
        netCDF_path, b_date = getWaveFile(file_time.strftime('%Y%m%d%H'), env_field_dir + folder, 1)
    elif field == 'wind':
        netCDF_path, b_date = getWindFile(file_time.strftime('%Y%m%d%H'), env_field_dir + folder, 1)
    return b_date
