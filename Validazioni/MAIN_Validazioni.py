"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import warnings
import sys
import os


if os.getenv('PYTHONPATH') is None:
    print(f'[ERROR] PYTHONPATH variable is not set. See Docs/Manual/VISIR-2_userManual.html for further details.')
    exit(-1)


from Utilita.console_logger import (block_print, myprint, eprint,
                                    flush_warning_summary, subblock_print)
from Utilita.exceptions import BenchmarkNotPassed, NamelistParseError
from Utilita.logging_utils import initialize_logging
from Utilita.read_namelists import read_namelist, report_namelist_error
from Utilita.utils import prompt_jobNames, parse_job_arg
from Validazioni.utils_Validazioni import run_Analitiche, run_Benchmarks
from Validazioni.verdicts import (clear_verdicts, format_verdicts,
                                  peek_verdicts, summarize_verdicts)

warnings.filterwarnings('ignore')


def Main(jobName=''):
    initialize_logging()
    disable_prints = True

    if jobName == '':
        user_choice, sorted_namelists = prompt_jobNames('Validazioni')

        if user_choice == -1:
            return

        jobName = sorted_namelists[user_choice]

    myprint(f'Starting Validazioni job: {jobName}...', disable_prints=disable_prints)

    # A.3: split the namelist-load error path. A missing or unparsable
    # namelist is a user error — report_namelist_error prints the path (plus
    # line:col for a parse error) and returns a non-zero exit code. Anything
    # else is a real bug and must propagate so the user sees the traceback
    # instead of a silent "DONE" later in the run.
    try:
        namelist = read_namelist(jobName, 'Validazioni')
    except (FileNotFoundError, NamelistParseError) as e:
        return report_namelist_error(e, jobName, 'Validazioni')

    short_run = not namelist.all_graphs

    clear_verdicts()

    if any(namelist.Analytical.values()):
        block_print(f'|| Starting Analytical benchmarks ||')
        run_Analitiche(namelist, short_run=short_run, disable_prints=disable_prints)
        block_print('|| Analytical benchmarks DONE ||')

    if any(namelist.Numerical.values()):
        block_print(f'|| Starting Numerical benchmarks ||')
        run_Benchmarks(namelist, short_run=short_run, disable_prints=disable_prints)
        block_print('|| Numerical benchmarks DONE ||')

    # 'DONE' above only means the loops finished. Report what the benchmarks
    # actually decided, and make a regression a non-zero exit rather than a
    # reassuring banner.
    report_verdict_summary()


def report_verdict_summary():
    """Print the benchmark tally and raise if anything did not pass."""
    verdicts = peek_verdicts()
    n_passed, n_failed = summarize_verdicts(verdicts)

    block_print('|| Benchmark results ||')
    if not verdicts:
        subblock_print('No benchmark verdict was produced. Either no benchmark '
                       'stage ran, or every comparison was skipped after an '
                       'upstream failure.')
    else:
        subblock_print(format_verdicts(verdicts))
        subblock_print(f'{n_passed} passed, {n_failed} failed '
                       f'out of {len(verdicts)} comparisons')

    # Surface the warn_once counters (swallowed MAIN_* failures, unknown
    # namelist keys, ...) collected during the run.
    flush_warning_summary()

    if n_failed:
        raise BenchmarkNotPassed(
            f'{n_failed} of {len(verdicts)} benchmark comparisons did not pass:\n'
            f'{format_verdicts([v for v in verdicts if not v.passed])}'
        )


if __name__ == '__main__':
    # D.2: --job NAMELIST  → run that namelist non-interactively
    #       (no flag)       → fall back to prompt_jobNames (legacy flow)
    job, _ = parse_job_arg('Validazioni')
    try:
        sys.exit(Main(jobName=job) or 0)
    except BenchmarkNotPassed as e:
        eprint(str(e))
        sys.exit(1)
