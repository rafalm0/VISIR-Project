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
from Utilita.read_namelists import read_namelist
from Utilita.pathDefinition import get_path
from Utilita.console_logger import block_print, pretty_print_dataframe, subblock_print, eprint
from Validazioni.verdicts import record_verdict
from _a_Grafi.utils_Grafi import get_graph_parameters

benchmark_thresh = 1.5
passed     = '\u2705'
not_passed = '\u274C'


def get_benchmarks_id_from_tracce_namelist(namelist):
    if 'VISIR1_MIT' in namelist.vessel and 'sicily' in namelist.graph.lower():
        return 'VISIR1b'
    else:
        forcing_substr     = '_current_wind' if namelist.forcing.current == 1 else '_wind'
        orientation_substr = '_R' if namelist.run == 'alboran_benchmarkR' else ''
        return f'VISIR2{forcing_substr}{orientation_substr}'

def show_benchmark_results(namelist, metrics):
    ndigits = 3
    nu, invDx = get_graph_parameters(namelist.graph)
    Sint = namelist.Sint
    metricsDB, subDB = pd.DataFrame(), pd.DataFrame()

    benchmark_id = get_benchmarks_id_from_tracce_namelist(namelist)
    metricsDB = pd.read_csv(f'{get_path("data")}Validazioni/Benchmark_{benchmark_id}.csv')
    float_to_int = lambda x: int(x) if not np.isnan(x) else ''

    metricsDB.nu = metricsDB.nu.apply(float_to_int)
    metricsDB.invDx = metricsDB.invDx.apply(float_to_int)
    metricsDB.Sint = metricsDB.Sint.apply(float_to_int)

    # def mark_closest_runs(record):
    #     out_rec = record
    #     if 'THIS' in record.version:
    #         return out_rec
    #     if out_rec.nu == nu and out_rec.invDx == invDx and out_rec.Sint == Sint:
    #         for c in metricsDB.columns:
    #             out_rec[c] = f'* {out_rec[c]} *'
    #     return out_rec

    # compute delta metrics for user's run and make dataframe
    # a_L = metricsDB[(metricsDB.nu == nu) & (metricsDB.invDx == invDx)]['L'].values[0]
    # deltaL = 100 * (metrics['Distance'] - a_L) / a_L

    # get benchmark with equal nu and invDx to compare
    subDB = metricsDB[(metricsDB.nu == nu) & (metricsDB.invDx == invDx)]
    metricsDB = subDB if len(subDB) > 0 else metricsDB

    # `no_reference` means the CSV has no row for this (nu, invDx) pair, so
    # there is nothing to compare against. That used to leave deltaTstar as
    # the empty string, and the `abs(deltaTstar)` check below then raised a
    # TypeError which the caller silently swallowed -- the benchmark simply
    # vanished. It is now an explicit failed verdict.
    no_reference = len(subDB) == 0
    a_Tstar = subDB['T*'].values[0] if not no_reference else np.nan
    deltaTstar = 100 * (metrics['Duration'] - a_Tstar) / a_Tstar if not no_reference else np.nan

    runDB = pd.DataFrame(columns=metricsDB.columns,
                         data=[[
                             '-------> THIS RUN <-------', nu, invDx,
                             metrics['Duration'], deltaTstar, Sint
                             # '-------> THIS RUN <-------', nu, invDx, metrics['Distance'],
                             # deltaL, metrics['Duration'], deltaTstar, Sint
                         ]])
    # concat metricsDB with DB of metrics from the user's run
    metricsDB = pd.concat([metricsDB, runDB])
    # round and 0-pad all float columns
    # for c in ['L', 'deltaL', 'T*', 'deltaT*']:
    # Whole-column assignment (not `.loc[:, c] =`) so writing formatted
    # strings into a float64 column replaces it rather than raising pandas'
    # incompatible-dtype FutureWarning.
    for c in ['T*', 'deltaT*']:
        metricsDB[c] = metricsDB[c].apply(
            lambda x: str(np.round(x, ndigits)).ljust(5, '0') if not pd.isna(x) else '')

    # highlight closer analytic runs in terms of nu, invDx and Sint
    # metricsDB = metricsDB.apply(mark_closest_runs, axis=1)

    # reorder columns
    # metricsDB = metricsDB[['version', 'nu', 'invDx', 'Sint', 'L', 'deltaL', 'T*', 'deltaT*']]
    metricsDB = metricsDB[['version', 'nu', 'invDx', 'Sint', 'T*', 'deltaT*']]
    rename_dict = {
        'invDx': 'invDx [deg^-1]', 'T*': 'T* [h]', 'deltaT*': 'deltaT* [%]'
    }
    metricsDB = metricsDB.rename(rename_dict, axis=1)
    block_print(f'Metrics for {benchmark_id} benchmark run')

    pretty_print_dataframe(metricsDB, subblock=True)
    # sleep to avoid errors in print order
    sys.stderr.flush()
    sys.stdout.flush()
    time.sleep(.5)

    msg_substr = f'{benchmark_id} benchmark'

    # if abs(deltaL) > benchmark_thresh:
    #     eprint(f' |deltaL| > {int(benchmark_thresh)}%')
    #     eprint(f'{msg_substr} NOT PASSED {not_passed}')

    # A single, finiteness-guarded decision. The old form was
    #   if abs(deltaTstar) > thresh: NOT PASSED   else: PASSED
    # and `abs(nan) > thresh` is False, so a NaN deltaT* -- exactly what a
    # failed or missing route produces -- fell into the `else` and was
    # announced as PASSED. Not being able to compare is a failure, not a pass.
    if no_reference:
        is_passed = False
        reason = (f'no reference row for nu={nu}, invDx={invDx} in '
                  f'Benchmark_{benchmark_id}.csv -- nothing to compare against')
    elif not np.isfinite(deltaTstar):
        is_passed = False
        reason = ('deltaT* is not finite -- the route produced no valid '
                  'duration (check for an upstream route failure)')
    else:
        is_passed = abs(deltaTstar) <= benchmark_thresh
        reason = '' if is_passed else f'|deltaT*| > {benchmark_thresh}%'

    record_verdict('benchmark', benchmark_id, 'deltaT*', deltaTstar,
                   benchmark_thresh, is_passed, reason)

    if not is_passed:
        eprint(f' {reason}')
        try:
            eprint(f'{msg_substr} NOT PASSED {not_passed}')
        except Exception:
            pass
    # if abs(deltaL) <= benchmark_thresh: and abs(deltaTstar) <= benchmark_thresh:
    #     subblock_print(f'|deltaL| <= {benchmark_thresh}% AND |deltaT*| <= {benchmark_thresh}%')
    else:
        subblock_print(f'|deltaT*| <= {benchmark_thresh}%')
        try:
            subblock_print(f'{msg_substr} PASSED {passed}')
        except Exception:
            pass
