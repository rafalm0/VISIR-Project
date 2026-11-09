"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import yaml
import pandas as pd
import os
import numpy as np
from datetime import datetime
from Navi.MAIN_vesselModels_use import Vmax_switch
from Utilita.read_namelists import read_namelist, get_vessel_condition
from Utilita.pathDefinition import get_path
from _a_Grafi.utils_Grafi import get_graph_parameters
from Navi.MAIN_vesselModels_use import get_nominal_Vmax


def write_log(outLog, namelist, graph, startID, targetID, t_path, t_info, t_tot, metrics, metrics_deltas, wave_b_date, crt_b_date, wind_b_date):
    if '_log.yaml' not in outLog:
        outLog = outLog + '_log.yaml'
    graph_name = namelist.graph
    power = namelist.power_levels.chi_values
    vessel_name = namelist.vessel
    naveOption = read_namelist(namelist.vessel, 'Navi').model
    if naveOption.method.casefold() == 'lut':
        Nave = np.load(get_path('navi_models') + 'LUT/%s.npz' % vessel_name)
        if naveOption.type.casefold() == 'sailboat':
            vmax = np.nanmax(Nave['F'])
        else:
            Plevels = Nave['Plevels'] if 'Plevels' in list(Nave) else Nave['Plevel']
            vmax = Nave['v'][:, 0][np.where(Plevels == power)]
    else:
        data_dict_vmax = {'psi': 0, 'Hs': 0, 'psi_wave': 0, 'Vw': 0, 'psi_wind': 0, 'EngLoad': 100 * power}
        vmax = Vmax_switch(naveOption.type, namelist.vessel, data_dict_vmax, eval_type=namelist.VesselFunEval.EvalType)
    if namelist.forcing.wave:
        b_date_wave = datetime.strptime(wave_b_date, '%Y%m%d%H').strftime('%Y-%m-%d %H:%M')
    else:
        b_date_wave = np.nan
    if namelist.forcing.current:
        b_date_current = datetime.strptime(crt_b_date, '%Y%m%d%H').strftime('%Y-%m-%d %H:%M')
    else:
        b_date_current = np.nan
    if namelist.forcing.wind:
        b_date_wind = datetime.strptime(wind_b_date, '%Y%m%d%H').strftime('%Y-%m-%d %H:%M')
    else:
        b_date_wind = np.nan

    # Hull condition params (draft/trim/days_since_cleaning) are withheld from
    # the logged output while no shipped vessel model reads them. Uncomment the
    # `vc = ...` line and the fields below together -- in write_solutionsTable
    # the row and `col_names` are two parallel lists and must move as one.
    # vc = get_vessel_condition(namelist)

    output = {'Graph': {'Name': graph_name, 'n_nodes': graph.number_of_nodes(), 'n_edges': graph.number_of_edges()},
              'Extremes': {'Start': startID, 'Target': targetID},
              'Computation_time': {'Path': t_path, 'Voyage_info': t_info, 'Total': t_tot, 'Unit': 'seconds'},
              'Vessel': {'Name': vessel_name, 'Vmax': float(vmax), 'Engine_power': float(power),
                         # 'Draft': vc['draft'], 'Trim': vc['trim'],
                         # 'Days_since_cleaning': vc['days_since_cleaning'],
                         },
              'Metrics': {'Distance [nmi]': float(metrics['Distance']), 'Duration [hrs]': float(metrics['Duration']),
                          'CO2 [t]': float(metrics['CO2']), 'EEOI [gCO2/tCargo*nmi]': float(metrics['EEOI'])},
              'Relative_delta': {'dDistance [%]': float(metrics_deltas['dDistance']), 'dDuration [%]': float(metrics_deltas['dDuration']),
                                 'dCO2 [%]': float(metrics_deltas['dCO2']), 'dCII [%]': float(metrics_deltas['dEEOI'])},
              'refDatetimes': {'r-time': datetime.now().strftime('%Y-%m-%d %H:%M'), 'b-time-wave': b_date_wave,
                               'b-time-crt': b_date_current, 'b-time-wind': b_date_wind}
              }

    with open(outLog, 'w', encoding='utf-8') as yaml_file:
        yaml.dump(output, yaml_file, default_flow_style=False)

    return


def write_solutionsTable(outFile, namelist, runName, departure, arrival, graph, runType, forcing,
                         runMetrics, metricsDeltas, nWP, waveBDate, crtBDate, windBDate, envFieldStats, gdt_envFieldStats):
    n_decimals = 4
    nu, invDx = get_graph_parameters(graph)

    if waveBDate != 'None':
        b_date_wave = datetime.strptime(waveBDate, '%Y%m%d%H').strftime('%Y-%m-%d %H:%M')
    else:
        b_date_wave = np.nan
    if crtBDate != 'None':
        b_date_current = datetime.strptime(crtBDate, '%Y%m%d%H').strftime('%Y-%m-%d %H:%M')
    else:
        b_date_current = np.nan
    if windBDate != 'None':
        b_date_wind = datetime.strptime(windBDate, '%Y%m%d%H').strftime('%Y-%m-%d %H:%M')
    else:
        b_date_wind = np.nan

    try:
        eval_type = namelist.VesselFunEval.EvalType
        Vmax = get_nominal_Vmax(namelist.VesselFunEval.EvalType, namelist.vessel, namelist.power_levels.chi_values)
    except Exception:
        # analytic
        eval_type = ''
        Vmax = np.nan

    dates = [b_date_wave, b_date_current, b_date_wind, datetime.now().strftime('%Y-%m-%d %H:%M:%S')]

    # Hull condition params (draft/trim/days_since_cleaning) are withheld from
    # the logged output while no shipped vessel model reads them. Uncomment the
    # `vc = ...` line and the fields below together -- in write_solutionsTable
    # the row and `col_names` are two parallel lists and must move as one.
    # vc = get_vessel_condition(namelist)

    general = [departure, arrival, namelist.ATD.strftime('%Y%m%d_%H%M'), nu, invDx, runType, forcing, namelist.vessel,
               namelist.power_levels.chi_values,
               # vc['draft'], vc['trim'], vc['days_since_cleaning'],
               eval_type, Vmax]

    metrics = [np.round(runMetrics['Distance'], n_decimals), np.round(runMetrics['Duration'], n_decimals), np.round(runMetrics['CO2'], n_decimals)]

    dMetrics = [np.round(metricsDeltas['dDistance'], n_decimals), np.round(metricsDeltas['dDuration'], n_decimals),
                np.round(metricsDeltas['dCO2'], n_decimals), np.round(metricsDeltas['dEEOI'], n_decimals)]

    envField = [np.round(envFieldStats['SOGAvg'], n_decimals), np.round(envFieldStats['COGAvg'], n_decimals), np.round(envFieldStats['HDGAvg'], n_decimals),
                np.round(envFieldStats['waveMagnAvg'], n_decimals), np.round(envFieldStats['waveDirAvg'], n_decimals), np.round(envFieldStats['rel_waveDirAvg'], n_decimals),
                np.round(envFieldStats['gammaaAvg'], n_decimals), np.round(envFieldStats['absGammaaAvg'], n_decimals),
                np.round(envFieldStats['deltaaAvg'], n_decimals), np.round(envFieldStats['absDeltaaAvg'], n_decimals),
                np.round(envFieldStats['crtMagnAvg'], n_decimals), np.round(envFieldStats['crtDirAvg'], n_decimals),
                np.round(envFieldStats['w_crossAvg'], n_decimals), np.round(envFieldStats['w_parallAvg'], n_decimals),
                np.round(envFieldStats['rel_crtDirAvg'], n_decimals),
                np.round(envFieldStats['gammawAvg'], n_decimals), np.round(envFieldStats['absGammawAvg'], n_decimals),
                np.round(envFieldStats['deltawAvg'], n_decimals), np.round(envFieldStats['absDeltawAvg'], n_decimals),
                np.round(envFieldStats['deltaAvg'], n_decimals),  np.round(envFieldStats['absDeltaAvg'], n_decimals),
                np.round(envFieldStats['windMagnAvg'], n_decimals), np.round(envFieldStats['windDirAvg'], n_decimals),
                np.round(envFieldStats['rel_windDirAvg'], n_decimals), np.round(envFieldStats['gammaiAvg'], n_decimals),  np.round(envFieldStats['absGammaiAvg'], n_decimals),
                np.round(envFieldStats['deltaiAvg'], n_decimals), np.round(envFieldStats['absDeltaiAvg'], n_decimals)]

    gdt_envField = [np.round(gdt_envFieldStats['SOGAvg'], n_decimals), np.round(gdt_envFieldStats['COGAvg'], n_decimals), np.round(gdt_envFieldStats['HDGAvg'], n_decimals),
                    np.round(gdt_envFieldStats['waveMagnAvg'], n_decimals),  np.round(gdt_envFieldStats['waveDirAvg'], n_decimals), np.round(gdt_envFieldStats['rel_waveDirAvg'], n_decimals),
                    np.round(gdt_envFieldStats['gammaaAvg'], n_decimals),  np.round(gdt_envFieldStats['absGammaaAvg'], n_decimals),
                    np.round(gdt_envFieldStats['deltaaAvg'], n_decimals), np.round(gdt_envFieldStats['absDeltaaAvg'], n_decimals),
                    np.round(gdt_envFieldStats['crtMagnAvg'], n_decimals),  np.round(gdt_envFieldStats['crtDirAvg'], n_decimals),
                    np.round(gdt_envFieldStats['w_crossAvg'], n_decimals), np.round(gdt_envFieldStats['w_parallAvg'], n_decimals),
                    np.round(gdt_envFieldStats['rel_crtDirAvg'], n_decimals),
                    np.round(gdt_envFieldStats['gammawAvg'], n_decimals), np.round(gdt_envFieldStats['absGammawAvg'], n_decimals),
                    np.round(gdt_envFieldStats['deltawAvg'], n_decimals), np.round(gdt_envFieldStats['absDeltawAvg'], n_decimals),
                    np.round(gdt_envFieldStats['deltaAvg'], n_decimals),  np.round(gdt_envFieldStats['absDeltaAvg'], n_decimals),
                    np.round(gdt_envFieldStats['windMagnAvg'], n_decimals),  np.round(gdt_envFieldStats['windDirAvg'], n_decimals),
                    np.round(gdt_envFieldStats['rel_windDirAvg'], n_decimals),
                    np.round(gdt_envFieldStats['gammaiAvg'], n_decimals), np.round(gdt_envFieldStats['absGammaiAvg'], n_decimals),
                    np.round(gdt_envFieldStats['deltaiAvg'], n_decimals), np.round(gdt_envFieldStats['absDeltaiAvg'], n_decimals)]

    extra = [int(nWP)]

    results = [runName] + dates + general + metrics + dMetrics + envField + gdt_envField + extra

    col_names = ['Name', 'b-time-wave', 'b-time-crt', 'b-time-wind', 'r-time',
                 'Departure', 'Arrival', 'depDateTime', 'nu', 'invDx', 'Type', 'Forcing', 'Vessel', 'Power',
                 # 'Draft', 'Trim', 'DaysSinceCleaning',
                 'eval_type', 'Vmax',
                 'Distance', 'Duration', 'CO2t', 'dDistance', 'dDuration', 'dCO2t', 'dCII',
                 'SOGAvg', 'COGAvg', 'HDGAvg',
                 'waveMagnAvg', 'waveDirAvg', 'rel_waveDirAvg', 'gammaaAvg', 'absGammaaAvg', 'deltaaAvg', 'absDeltaaAvg',
                 'crtMagnAvg', 'crtDirAvg',
                 'w_crossAvg', 'w_parallAvg',
                 'rel_crtDirAvg', 'gammawAvg', 'absGammawAvg', 'deltawAvg', 'absDeltawAvg',
                 'deltaAvg', 'absDeltaAvg', 'windMagnAvg', 'windDirAvg', 'rel_windDirAvg', 'gammaiAvg', 'absGammaiAvg', 'deltaiAvg', 'absDeltaiAvg',
                 'gdt_SOGAvg', 'gdt_COGAvg', 'gdt_HDGAvg',
                 'gdt_waveMagnAvg', 'gdt_waveDirAvg', 'gdt_rel_waveDirAvg', 'gdt_gammaaAvg', 'gdt_absGammaaAvg', 'gdt_deltaaAvg', 'gdt_absDeltaaAvg',
                 'gdt_crtMagnAvg', 'gdt_crtDirAvg',
                 'gdt_w_crossAvg', 'gdt_w_parallAvg',
                 'gdt_rel_crtDirAvg', 'gdt_gammawAvg', 'gdt_absGammawAvg', 'gdt_deltawAvg', 'gdt_absDeltawAvg',
                 'gdt_deltaAvg', 'gdt_absDeltaAvg', 'gdt_windMagnAvg', 'gdt_windDirAvg', 'gdt_rel_windDirAvg', 'gdt_gammaiAvg', 'gdt_absGammaiAvg', 'gdt_deltaiAvg', 'gdt_absDeltaiAvg',
                 'nWP']

    if os.path.isfile(outFile):
        solutions = pd.read_csv(outFile)
        solutions = solutions[solutions['Name'] != runName]

        # solutions = solutions.append(pd.DataFrame([results], columns=col_names), ignore_index=True)
        solutions = pd.concat([solutions, pd.DataFrame([results], columns=col_names)], ignore_index=True)
    else:
        solutions = pd.DataFrame([results], columns=col_names)

    solutions.to_csv(outFile, header=col_names, index=False)
    solutions.to_json(outFile.replace('.csv', '.json'), orient='records')
    return

