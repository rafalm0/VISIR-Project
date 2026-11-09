"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np
import pandas as pd

from Utilita.readConstatsFile import read_const_speed
from Utilita.read_namelists import read_namelist
from Utilita.utils import get_path

"""
OOP import
"""
# User-defined
from Navi.VesselClasses.ExtraMotorboatClass import ExtraMotorboatClass
from Navi.VesselClasses.ExtraSailboatClass import ExtraSailboatClass
# Unizd
from Navi.VesselClasses.UnizdFerryClass import UnizdFerryClass
# UniGe
from Navi.VesselClasses.UnigeJ24Class import UnigeJ24Class
from Navi.VesselClasses.UnigeFirst367Class import UnigeFirst367Class
from Navi.VesselClasses.UnigeSwan60FDClass import UnigeSwan60FDClass
# VISIR1 (validation purposes)
from Navi.VesselClasses.VISIR1MarkoPoloClass import VISIR1MarkoPoloClass
from Navi.VesselClasses.VISIR1First367Class import VISIR1First367Class
from Navi.VesselClasses.VISIR1MITClass import VISIR1MITClass


# models dictionary that maps vessel names to the corresponding classes
models_dict = {
    # user-def
    'extra_motor': ExtraMotorboatClass,
    'extra_sail': ExtraSailboatClass,
    # motorboats
    'unizd_Ferry': UnizdFerryClass,
    'VISIR1_MarkoPolo': VISIR1MarkoPoloClass,
    'VISIR1_MIT': VISIR1MITClass,
    # sailboats
    'unige_J24': UnigeJ24Class,
    'unige_First_367': UnigeFirst367Class,
    'unige_Swan_60FD': UnigeSwan60FDClass,
    'VISIR1_First367': VISIR1First367Class
}


def is_sailboat(ship_id):
    try:
        return 'sail' in read_namelist(ship_id, 'Navi').model.type.casefold()
    except Exception as e:
        raise Exception(f'Error reading vessel namelist:\n{str(e)}')

def vessel_class_switch(vessel_name, data_dict):
    """
    returns the correct class instance given vessel name and a data dictionary.
    """
    # check if vessel is motorboat to choose right parameters
    is_motor = not is_sailboat(vessel_name)
    # get requested vessel model class
    if 'extra' in vessel_name:
        vessel_model = models_dict['extra_' + ('motor' if is_motor else 'sail')]
        return vessel_model(vessel_name, data_dict) if is_motor else vessel_model(
            vessel_name, data_dict['psi'], data_dict['Vw'])
    else:
        vessel_model = models_dict[vessel_name]
        # return instance of the correct object
        if 'DFDS' in vessel_name:
            return vessel_model(data_dict)

        return vessel_model(data_dict) if is_motor else vessel_model(
            data_dict['psi'], data_dict['Vw'])


def STW_model_switch(vesselType, vessel_name, data_dict, eval_type='n', timestep_wise=False):
    const_speed = read_const_speed()
    psi_vname = [vname for vname in data_dict.keys() if 'psi' in vname][0]
    vessel_obj = vessel_class_switch(vessel_name, data_dict)
    ret_STW = const_speed * np.ones_like(data_dict[psi_vname]) if const_speed > 0 else vessel_obj.STW_model(eval_type=eval_type, timestep_wise=timestep_wise)
    if const_speed <= 0 and 'Hs' in data_dict and not isinstance(data_dict['Hs'], str):
        # check only for motor/WASP
        data_dict_vmax = {'psi': 0, 'Hs': 0, 'psi_wave': 0, 'Vw': 0, 'psi_wind': 0, 'EngLoad': data_dict['EngLoad']}
        if isinstance(data_dict['Hs'], float) or isinstance(data_dict['Hs'], int):
            # single data point
            if data_dict['Hs'] == 0:
                return Vmax_switch(vesselType, vessel_name, data_dict_vmax, eval_type=eval_type)
        else:
            ret_STW[data_dict['Hs'] == 0] = Vmax_switch(vesselType, vessel_name, data_dict_vmax, eval_type=eval_type)
        # used only for motorboat because of no-go zone in sailboats
        minSpeed = .5  # [kn]
        if isinstance(ret_STW, float) or isinstance(ret_STW, int):
            # allow 0 for sailboats nogo zone
            # ret_STW = ret_STW if ret_STW > minSpeed or ret_STW == 0 else minSpeed
            ret_STW = ret_STW if ret_STW > minSpeed else minSpeed
        else:
            # ret_STW[(ret_STW <= minSpeed) & (ret_STW != 0)] = minSpeed
            ret_STW[ret_STW <= minSpeed] = minSpeed
    return ret_STW

def leeway_model_switch(vesselType, vessel_name, data_dict, eval_type='n', timestep_wise=False):
    vessel_obj = vessel_class_switch(vessel_name, data_dict)
    return vessel_obj.leeway_model(eval_type=eval_type, timestep_wise=timestep_wise)


def CO2rate_model_switch(vesselType, vessel_name, data_dict, eval_type='n', timestep_wise=False):
    vessel_obj = vessel_class_switch(vessel_name, data_dict)
    return vessel_obj.CO2rate_model(eval_type=eval_type, timestep_wise=timestep_wise)

def Load_model_switch(vesselType, vessel_name, data_dict):
    vessel_obj = vessel_class_switch(vessel_name, data_dict)
    return vessel_obj.Load_model()


def Vmax_switch(vesselType, vessel_name, data_dict, eval_type='n'):
    # data_dict = {'Hs': 0, 'Vw': 25, 'psi': 180, 'EngLoad': data_dict['EngLoad'] if 'EngLoad' in data_dict else 0}
    const_speed = read_const_speed()
    if const_speed > 0:
        return const_speed
    vessel_obj = vessel_class_switch(vessel_name, data_dict)
    return vessel_obj.STW_model(eval_type=eval_type)

def get_nominal_Vmax(evalType, vesselName, engLoad):
    if evalType == 'l':
        LUT_folder = get_path('LUT')
        if 'VISIR1' in vesselName:
            LUT = np.load(LUT_folder + '%s.npz' % vesselName)
            if 'Plevel' in list(LUT):
                return np.nanmax(LUT['v'][np.argmin(np.abs(LUT['Plevel'] - engLoad))])
            else:
                return np.nanmax(np.nanmax(LUT['F']))
        else:
            LUT = pd.read_csv(LUT_folder + '%s.csv' % vesselName)
            if 'Load' in LUT.columns:
                loads = LUT['Load'].unique()
                idx = (np.abs(loads - engLoad)).argmin()
                LUT = LUT[LUT['Load'] == loads[idx]]
            return np.nanmax(LUT['STW'])
    else:
        psi = np.arange(0, 181, 5)
        data_dict_vmax = {'psi': psi,
                     'Hs': np.zeros_like(psi),
                     'EngLoad': engLoad,
                     'Vw': 25 * np.ones_like(psi)}
        return np.nanmax(Vmax_switch(None, vesselName, data_dict_vmax, eval_type=evalType))


if __name__ == '__main__':
    vtype, vname, data_dict, eval_type = 'vesselType', 'unige_First_367', {'Vw': 5, 'psi': 25}, 'n'
    print('vessel:',vname, 'data:', data_dict)
    print('STW', STW_model_switch(vtype, vname, data_dict, eval_type=eval_type))
    print('leeway', leeway_model_switch(vtype, vname, data_dict, eval_type=eval_type))
    print('========')
    print('vessel:',vname, 'data:', data_dict)
    vtype, vname, data_dict, eval_type = 'vesselType', 'unizd_Ferry', {'Hs': 5, 'psi': 25, 'STW':8, 'EngLoad':70}, 'r'
    print('STW', STW_model_switch(vtype, vname, data_dict, eval_type=eval_type))
    print('CO2rate', CO2rate_model_switch(vtype, vname, data_dict, eval_type=eval_type))