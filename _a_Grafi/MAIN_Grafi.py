"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import time
import numpy as np
import os
import sys

if os.getenv('PYTHONPATH') is None:
    print(f'[ERROR] PYTHONPATH variable is not set. See Docs/Manual/VISIR-2_userManual.html for further details.')
    exit(-1)

from Utilita.logging_utils import save_namelist, save_console_out, initialize_logging
from Utilita.product_log import job_epilogue, log_job_start, record_product_dir
from Utilita.read_namelists import read_namelist, report_namelist_error
from Utilita.profiling import peak_rss_MB, save_performance_row
from _a_Grafi.gen_edge import edges_definition
from Utilita.utils import prompt_jobNames, parse_job_arg
from Utilita.console_logger import myprint, myWprint, eprint
from Utilita.pathDefinition import get_path
from _a_Grafi.graph_postproc_save import graph_save
from _a_Grafi.utils_Grafi import get_extended_graph_name_from_namelist


@job_epilogue
def Main(jobName='', disable_prints=False):

    initialize_logging()
    try:
        if jobName == '':
            user_choice, sorted_namelists = prompt_jobNames('Grafi')

            if user_choice == -1:
                return

            jobName = sorted_namelists[user_choice]

        log_job_start('Grafi', jobName, disable_prints=disable_prints)
        t0 = time.time()
        namelist = read_namelist(jobName, 'Grafi')
    except Exception as e:
        return report_namelist_error(e, jobName, 'Grafi')

    extended_graph_name = get_extended_graph_name_from_namelist(namelist)
    outDir = get_path('graph') + extended_graph_name
    os.makedirs(outDir, exist_ok=True)
    record_product_dir(outDir)

    # Logged BEFORE the graph is built: a run that dies in edges_definition
    # still leaves behind the namelist it was configured with. A failure here
    # is a bookkeeping failure and must not abort the run.
    try:
        save_namelist({'Grafi': jobName}, extended_graph_name)
    except Exception as e:
        myWprint(f'Error saving namelist:\n\t\t\t\t{str(e)}', disable_prints=disable_prints)

    try:
        edges, nodes = edges_definition(namelist, disable_prints=disable_prints)
    except Exception as e:
        eprint(f'Error in edges_definition() function.\n{str(e)}')
        return

    try:
        graph_save(namelist, edges, nodes, t0, disable_prints=disable_prints)
    except Exception as e:
        eprint(f'Error saving graph:\n\t\t\t\t{str(e)}')
        return

    try:
        save_console_out({'Grafi': jobName}, extended_graph_name)
    except Exception as e:
        eprint(f'Error in logging:\n\t\t\t\t{str(e)}', disable_prints=disable_prints)
        return

    if namelist.profiling == 1:
        col_names = ['n_nodes', 'n_edges', 'nu', 'invDist', 'hops_def', 'bathy_proc',
                     'openSea_edges', 'coast_intersec', 'edges_geometry', 'saving', 'peak_RSS_MB']
        perf_data = ([len(set(np.array(edges)[:, 0])), len(edges), namelist.geometry.nu,
                      namelist.geometry.invDx] + namelist.CPUtimes + [peak_rss_MB()])
        save_performance_row('Grafi', outDir + '/Performance.csv', col_names, perf_data,
                             disable_prints=disable_prints)

    return


if __name__ == "__main__":
    # D.2: --job NAMELIST  → run that namelist non-interactively
    #       (no flag)       → fall back to prompt_jobNames (legacy flow)
    job, _ = parse_job_arg('Grafi')
    sys.exit(Main(jobName=job) or 0)
