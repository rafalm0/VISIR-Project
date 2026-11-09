"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np

from Navi.MAIN_vesselModels_use import Load_model_switch
from Utilita.angular_utils import *
from Utilita.console_logger import myWprint
from Utilita.readConstatsFile import read_const_speed
from Utilita.read_namelists import read_namelist
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.utils import save_json
import datetime
import json
from Utilita.utils import save_xml
from Utilita.pathDefinition import get_path


# gmd-2023 relative angles
# compute psi_* from gamma_* and COG
def compute_psi_from_gamma_and_cog(gamma_, cog): return angleSwapToFrom(angleSwapToFrom(gamma_) + cog)

# compute both gamma_* and delta_*
# psi_* must be in from convertion, reference in to or v.v.
def compute_deltaF(psi, reference):
    return angleShift180(
    # reset to initial convention (from due north)
    angleSwapToFrom(  # come back to from-direction (meteo)
        # flipAngle changes angle convention
        # psi_ wave/wind from due north, while cog/hdg to due north
        reference - angleSwapToFrom(psi))  # both terms are in to-direction (nautical)
    )


def compute_delta(HDG, COG, nan_idx):
    """
        HDG and COG are in to-direction (nautical)
        returns a delta in [-180, 180].
        delta positive if HDG is to the right of COG
    """
    return angleShift180(np.array(HDG[:nan_idx]) - np.array(COG[:nan_idx]))


def compute_delta_and_delta_a(HDG, COG, th_wave, windDir, psi_w):
    """
        HDG and COG are in to-direction (nautical)
        th_wave, windDir, psi_w in from-direction (meteo)
    """

    try:
        nan_idx = HDG.index('NaN') # should be only the last el
    except ValueError:
        # item not in list
        nan_idx = len(HDG)


    # delta = np.array(HDG[:nan_idx]) - np.array(COG[:nan_idx])
    delta = compute_delta(HDG, COG, nan_idx)

    try:
        delta_a = compute_deltaF(np.array(th_wave[:nan_idx]), np.array(HDG[:nan_idx]))
    except Exception:
        delta_a = np.zeros_like(delta) * np.nan

    try:
        delta_i = compute_deltaF(np.array(windDir[:nan_idx]), np.array(HDG[:nan_idx]))
    except Exception:
        delta_i = np.zeros_like(delta) * np.nan


    try:
        delta_w = compute_deltaF(np.array(psi_w[:nan_idx]), np.array(HDG[:nan_idx]))
    except Exception:
        delta_w = np.zeros_like(delta) * np.nan

    if nan_idx == len(HDG)-1:
        # append 'NaN'
        delta, delta_a, delta_i, delta_w = list(delta)+['NaN'], list(delta_a)+['NaN'], list(delta_i)+['NaN'], list(delta_w)+['NaN']

    return delta, delta_a, delta_i, delta_w


def write_voyageplan(namelist, outFile, path, time, distance, hs, th_wave, gamma_a, delta, delta_a, delta_i, delta_w, SOG, wParallel, wCross, crtMagn, psi_w, gamma_w, windDir, gamma_i, windMagn, HDG, COG, CO2t, EngLoad=0):  # , wind_parall, wind_cross):
    if '_voyageplan' not in outFile:
        outFile = outFile + '_voyageplan'

    extended_graph_name = get_extended_graph_name(namelist.graph)
    graphDir = get_path('graph') + extended_graph_name
    nodes_loc = np.load(graphDir + '/node_location.npz')
    ATD = namelist.ATD
    isofmt = "%Y-%m-%dT%H:%M:%SZ"
    idxs = [list(nodes_loc['node']).index(wp) for wp in path]

    CO2rate = np.append(np.divide(np.diff(CO2t), np.diff(time)), np.nan)
    # compute Load
    const_speed = read_const_speed()
    nave = read_namelist(namelist.vessel, 'Navi')
    vesselType = nave.model.type
    is_motorboat = 'sail' not in vesselType.casefold()
    delta_list = delta_a if is_motorboat else delta_i
    delta_list = delta_list[:-1]  # exclude last item that is 'NaN'

    npa_m1 = lambda x: np.array(list(map(float,x[:-1]))) # exclude last item that is 'NaN'
    data_dict_Load = {'Vw': npa_m1(windMagn), 'psi': npa_m1(delta_i)} if not is_motorboat else {'Hs': npa_m1(hs), 'psi': npa_m1(delta_a)}
    if vesselType == 'WASP':
        data_dict_Load = {'Vw': npa_m1(windMagn), 'psi_wind': npa_m1(delta_i), 'Hs': npa_m1(hs), 'psi_wave': npa_m1(delta_a)}
    elif 'DFDS' in namelist.vessel:
        data_dict_Load['Vw'] = npa_m1(windMagn)
        data_dict_Load['psi'] = npa_m1(delta_i)

    data_dict_Load['STW'] = const_speed * np.ones_like(delta_list)
    data_dict_Load['EngLoad'] = 0

    Load = EngLoad * 1e2 * np.ones_like(delta_list) if const_speed == 0 else Load_model_switch(vesselType, namelist.vessel, data_dict_Load)
    Load = list(Load) + ['NaN']
    voyageplan = []

    for wpID, idx in enumerate(idxs):
        timeFromDep = float(time[wpID])
        try:
            ISO_date = (ATD + datetime.timedelta(hours=timeFromDep)).strftime(isofmt)
        except Exception:
            ISO_date = np.nan

        # psi_a_ = th_wave[wpID]
        # psi_i_ = windDir[wpID]
        # psi_w_ = psi_w[wpID]
        # gamma_a_ = gamma_a[wpID]
        # gamma_i_ = gamma_i[wpID]
        # gamma_w_ = gamma_w[wpID]
        # delta_ = delta[wpID]
        # delta_a_ = delta_a[wpID]
        # delta_i_ = delta_i[wpID]
        # delta_w_ = delta_w[wpID]

        voyageplan.append({
            'node_ID': int(nodes_loc['node'][idx]),
            'cumDist': float(distance[wpID]),
            'lon': float(nodes_loc['lon'][idx]),
            'lat': float(nodes_loc['lat'][idx]),
            'cumTime': timeFromDep,
            'ISO_date': ISO_date,
            'waypoint_ID': wpID,
            'SOG': float(SOG[wpID]),
            'HDG': float(HDG[wpID]),
            'COG': float(COG[wpID]),
            'Load': float(Load[wpID]),
            'cumCO2': float(CO2t[wpID]),
            'CO2rate': float(CO2rate[wpID]),
            'delta': float(delta[wpID]),
            # waves
            'Hs': float(hs[wpID]),
            # todo rename into psi_a or remove
            'Th_wave': float(th_wave[wpID]),
            'psi_a': float(th_wave[wpID]),
            'delta_a': float(delta_a[wpID]),
            'gamma_a': float(gamma_a[wpID]),
            # curr
            'w_parallel': float(wParallel[wpID]),
            'w_cross': float(wCross[wpID]),
            'crtMagn': float(crtMagn[wpID]),
            'psi_w': float(psi_w[wpID]),
            'gamma_w': float(gamma_w[wpID]),
            'delta_w': float(delta_w[wpID]),
            # wind
            # todo rename into psi_i or remove
            'wind_dir': float(windDir[wpID]),
            'psi_i': float(windDir[wpID]),
            'gamma_i': float(gamma_i[wpID]),
            'delta_i': float(delta_i[wpID]),
            'wind_magn': float(windMagn[wpID]),
        })
        # print('%s: %s' % (wpID, ISO_date))
    save_json(voyageplan, outFile + '.json')
    save_xml(voyageplan, outFile + '.xml')

    return


def read_voyageplan(fileName):
    if not fileName.endswith('_voyageplan.json'):
        fileName = fileName + '_voyageplan.json'

    with open(fileName, encoding='utf-8') as json_file:
        data = json.load(json_file)

    output = {}
    read_waypoints_data = lambda waypoint_list, variable_name: [
        wp[variable_name] if wp[variable_name] is not None else np.nan for wp in waypoint_list]

    output['waypoint_ID'] = read_waypoints_data(data, 'waypoint_ID')
    output['ISO_date'] = read_waypoints_data(data, 'ISO_date')
    output['lat'] = read_waypoints_data(data, 'lat')
    output['lon'] = read_waypoints_data(data, 'lon')
    output['SOG'] = read_waypoints_data(data, 'SOG')
    output['HDG'] = read_waypoints_data(data, 'HDG')
    output['COG'] = read_waypoints_data(data, 'COG')
    try:
        output['Load'] = read_waypoints_data(data, 'Load')
    except Exception:
        myWprint(f'Error loading Load from voyageplan in: {fileName}')
    output['cumDist'] = read_waypoints_data(data, 'cumDist')
    output['cumTime'] = read_waypoints_data(data, 'cumTime')
    output['cumCO2'] = read_waypoints_data(data, 'cumCO2')
    output['CO2rate'] = read_waypoints_data(data, 'CO2rate')
    output['delta'] = read_waypoints_data(data, 'delta')

    # waves
    output['Hs'] = read_waypoints_data(data, 'Hs')
    # todo rename into gamma_a (wave angle from wrt cog) cfr gmd-2023
    output['Th_wave'] = read_waypoints_data(data, 'Th_wave')
    output['psi_a'] = read_waypoints_data(data, 'psi_a')
    output['gamma_a'] = read_waypoints_data(data, 'gamma_a')
    output['delta_a'] = read_waypoints_data(data, 'delta_a')

    # wind
    # todo check if wind_dir is psi_i or gamma_i
    output['windDir'] = read_waypoints_data(data, 'wind_dir')
    output['psi_i'] = read_waypoints_data(data, 'psi_i')
    output['gamma_i'] = read_waypoints_data(data, 'gamma_i')
    output['delta_i'] = read_waypoints_data(data, 'delta_i')
    output['wind_magn'] = read_waypoints_data(data, 'wind_magn')
    # output['windParallel'] = read_waypoints_data(data, 'wind_parall')
    # output['windCross'] = read_waypoints_data(data, 'wind_cross')

    # curr
    output['w_parallel'] = read_waypoints_data(data, 'w_parallel')
    output['w_cross'] = read_waypoints_data(data, 'w_cross')
    output['crtMagn'] = read_waypoints_data(data, 'crtMagn')
    output['psi_w'] = read_waypoints_data(data, 'psi_w')
    output['gamma_w'] = read_waypoints_data(data, 'gamma_w')
    output['delta_w'] = read_waypoints_data(data, 'delta_w')

    return output


if __name__ == "__main__":
    pass
