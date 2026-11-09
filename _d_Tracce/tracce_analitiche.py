"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import glob
import os
from Utilita.pathDefinition import get_path
import munch
import yaml
from Navi.MAIN_vesselModels_use import is_sailboat
from _c_Pesi.MAIN_Pesi import makePesi as ed
import networkx as nx
from _d_Tracce.MAIN_Tracce import track_computation
import datetime
from _c_Pesi.makeWeightedGraph import make_nx_graph
import numpy as np

from Utilita.console_logger import myprint, myWprint, block_print, eprint
from Utilita.logging_utils import initialize_logging, save_namelist, save_console_out
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.read_namelists import report_namelist_error
from Validazioni.read_analiticheNamelist import read_namelist as read_analitiche_namelist
from Utilita.utils import prompt_jobNames

def MAIN_Analitiche(jobName='', disable_prints=False):
    initialize_logging()
    try:
        if jobName == '':
            user_choice, sorted_namelists = prompt_jobNames('Analitiche')

            if user_choice == -1:
                return

            jobName = sorted_namelists[user_choice]

        myprint(f'Starting Analitiche job: {jobName}...', disable_prints=disable_prints)
        namelist = read_analitiche_namelist(jobName)
    except Exception as e:
        return report_namelist_error(e, jobName, 'Analitiche')

    extended_graph_name = get_extended_graph_name(namelist.graph)

    namelist.ATD = datetime.datetime.fromisoformat(namelist.depDate.replace('Z', ''))

    namelist.subDir = namelist.run + '/'

    namelist.outDir = get_path('tracce', extended_graph_name) + namelist.subDir

    # namelist.outDir = get_path('tracce') + namelist.run + '/'
    os.makedirs(namelist.outDir, exist_ok=True)

    block_print('Analitiche preprocessing', disable_prints=disable_prints)

    campi_namelist = None

    if namelist.forcing.wave == 1:  # Cycloid
        try:
            analytic_path = glob.glob(get_path('campi', extended_graph_name) + '2000010100/*.*ml')[0]
            campi_namelist = munch.munchify(
                yaml.load(open(analytic_path, 'r', encoding='utf-8'), Loader=yaml.BaseLoader))
        except Exception:
            campi_namelist = {}

        if namelist.Sint == 0:
            weight = np.load(get_path('campi', extended_graph_name) + '2000010100/weight_lin.npz')['edgeDelay_lin']

        else:
            # todo maybe remove this
            weight = np.load(get_path('campi', extended_graph_name) + '2000010100/weight.npz')['edgeDelay']

        sh_delay = [[s] for s in weight]
        sh_CO2 = np.nan * np.zeros_like(sh_delay)
        refEdges, time_graph = make_nx_graph(namelist.graph, sh_delay, sh_CO2, disable_prints=disable_prints)
        hs = 'None'
        crt = 'None'
        wind = 'None'
        delta = np.array(0)
        wave_b_date = '2000010100'
        crt_b_date = 'None'
        wind_b_date = 'None'

    else:  # Techy or Wind
        try:
            # time_graph, sh_delay, sh_CO2, refEdges, _, hs, crt, wind, stokes, delta, wave_b_date, crt_b_date, wind_b_date, stokes_b_date = ed(namelist)
            time_graph, sh_delay, sh_CO2, refEdges, _, hs, crt, wind, stokes, delta, wave_b_date, crt_b_date, wind_b_date, stokes_b_date, campi_namelist, namelist = ed(namelist, disable_prints=disable_prints)
        except Exception as e:
            eprint(f'Error in edge weight:\n\t\t\t{str(e)}')
            return

    # Logged BEFORE the route is computed: a run that dies in track_computation
    # still leaves behind the namelists it was configured with. Guarded because
    # it no longer sits at the end of the function: an unguarded failure here
    # would now skip the route entirely and leave the benchmark with no verdict.
    try:
        save_namelist({'Grafi': namelist.graph, 'Tracce': jobName, 'Analitiche': jobName},
                      extended_graph_name,
                      tracce_outdir=namelist.outDir,
                      campi_namelist=campi_namelist)
    except Exception as e:
        myWprint(f'Error saving namelist:\n\t\t\t{str(e)}')

    # if is_sailboat(namelist.vessel):
    #     e_len = np.load(get_path('graph') + extended_graph_name + '/edgeLengths.npz')[
    #         'edges_lengths']
    #     e_len = np.tile(np.array(e_len), (np.shape(sh_delay)[1], 1)).T
    #     mask = sh_delay / sh_delay
    #     len_matrix = e_len * mask
    #
    #     from _c_Pesi.makeWeightedGraph import make_dist_graph
    #
    #     _, dist_graph = make_dist_graph(namelist.graph, sh_delay, len_matrix, disable_prints=disable_prints)
    # else:
    dist_graph = nx.read_weighted_edgelist(
            get_path('graph') + '%s/%s.weighted_edgelist' % (extended_graph_name, extended_graph_name))

    track_computation(namelist, time_graph, dist_graph, sh_delay, sh_CO2, refEdges, hs, crt, wind, delta, wave_b_date, crt_b_date, wind_b_date, disable_prints=disable_prints)

    save_console_out({'Grafi': namelist.graph, 'Tracce': jobName, 'Analitiche': jobName},
                     extended_graph_name,
                     tracce_outdir=namelist.outDir)

    return