"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import sys
import time
import numpy as np
import pandas as pd
from Utilita.pathDefinition import get_path
from Utilita.console_logger import block_print, pretty_print_dataframe, subblock_print, eprint
from Validazioni.verdicts import record_verdict
from _a_Grafi.utils_Grafi import get_graph_parameters

# 3% tolerance threshold
analytic_thresh = 3
passed     = '\u2705'
not_passed = '\u274C'

def show_analytic_results(namelist, metrics):
    ndigits = 3
    nu, invDx = get_graph_parameters(namelist.graph)
    Sint = namelist.Sint
    metricsDB, subDB = pd.DataFrame(), pd.DataFrame()

    forcing_str = 'wave' if namelist.forcing.wave else ('curr' if namelist.forcing.current else 'wind')
    forcing_str += '' if not namelist.forcing.wind else ('NS' if namelist.start_coords[0] > namelist.arrival_coords[0] else 'SN')

    metricsDB = pd.read_csv(f'{get_path("data")}Validazioni/Analitiche_{forcing_str}.csv')
    float_to_int = lambda x: int(x) if not np.isnan(x) else ''

    metricsDB.nu      =  metricsDB.nu.apply(float_to_int)
    metricsDB.invDx = metricsDB.invDx.apply(float_to_int)
    metricsDB.Sint = metricsDB.Sint.apply(float_to_int)

    # get benchmark with equal nu and invDx to compare
    subDB = metricsDB[((metricsDB.nu == nu) & (metricsDB.invDx == invDx)) | (metricsDB.version == 'analytic')]
    metricsDB = subDB if len(subDB) > 0 else metricsDB


    # compute delta metrics for user's run and make dataframe
    a_L = metricsDB[metricsDB.version == 'analytic']['L'].values[0]
    deltaL = 100 * (metrics['Distance'] - a_L) / a_L
    a_Tstar = metricsDB[metricsDB.version == 'analytic']['T*'].values[0]
    deltaTstar = 100 * (metrics['Duration'] - a_Tstar) / a_Tstar

    runDB = pd.DataFrame(columns=metricsDB.columns,
                         data=[[
                             '-------> THIS RUN <-------', nu, invDx, metrics['Distance'],
                             deltaL, metrics['Duration'], deltaTstar, Sint
                         ]])
    # concat metricsDB with DB of metrics from the user's run
    metricsDB = pd.concat([metricsDB, runDB])
    # round and 0-pad all float columns. Whole-column assignment (not
    # `.loc[:, c] =`) so writing formatted strings into a float64 column
    # replaces it instead of raising pandas' incompatible-dtype FutureWarning.
    # NaN renders blank rather than as the meaningless 'nan00'.
    for c in ['L', 'deltaL', 'T*', 'deltaT*']:
        metricsDB[c] = metricsDB[c].apply(
            lambda x: str(np.round(x, ndigits)).ljust(5, '0') if not pd.isna(x) else '')

    # highlight closer analytic runs in terms of nu, invDx and Sint
    # metricsDB = metricsDB.apply(mark_closest_runs, axis=1)
    # reorder columns
    metricsDB = metricsDB[['version', 'nu', 'invDx', 'Sint', 'L', 'deltaL', 'T*', 'deltaT*']]
    rename_dict = {
        'invDx': 'invDx [deg^-1]', 'L': 'L [L0]', 'deltaL': 'deltaL [%]', 'T*': 'T* [T0]', 'deltaT*': 'deltaT* [%]'
    }
    metricsDB = metricsDB.rename(rename_dict, axis=1)
    # print
    block_print(f'Metrics for {forcing_str} analytic run')

    forcing_str = forcing_str[:4].capitalize()

    pretty_print_dataframe(metricsDB, subblock=True)
    # sleep to avoid errors in print order
    sys.stderr.flush()
    sys.stdout.flush()
    time.sleep(.5)

    msg_substr = f'{forcing_str} analytic'

    # One finiteness-guarded decision per metric. The three independent `if`s
    # this replaces were all False when a delta was NaN, so a run with no
    # valid metrics printed NEITHER 'PASSED' NOR 'NOT PASSED' -- it fell
    # silently through and the caller had no way to notice.
    for metric, delta in (('deltaL', deltaL), ('deltaT*', deltaTstar)):
        if not np.isfinite(delta):
            record_verdict('analytic', forcing_str, metric, delta, analytic_thresh, False,
                           f'{metric} is not finite -- the route produced no valid metrics')
            eprint(f' {metric} is not finite')
            try:
                eprint(f'{msg_substr} NOT PASSED {not_passed}')
            except Exception:
                pass
        elif abs(delta) > analytic_thresh:
            record_verdict('analytic', forcing_str, metric, delta, analytic_thresh, False,
                           f'|{metric}| > {analytic_thresh}%')
            eprint(f' |{metric}| > {int(analytic_thresh)}%')
            try:
                eprint(f'{msg_substr} NOT PASSED {not_passed}')
            except Exception:
                pass
        else:
            record_verdict('analytic', forcing_str, metric, delta, analytic_thresh, True)

    if np.isfinite(deltaL) and np.isfinite(deltaTstar) \
            and abs(deltaL) <= analytic_thresh and abs(deltaTstar) <= analytic_thresh:
        subblock_print(f'|deltaL| <= {analytic_thresh}% AND |deltaT*| <= {analytic_thresh}%')
        try:
            subblock_print(f'{msg_substr} PASSED {passed}')
        except Exception:
            pass

    return