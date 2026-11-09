"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


D.2 — unit tests for Utilita/utils.py:parse_job_arg.

Pin the contract every `MAIN_*.py` entry point relies on:

  * no --job              → returns ('', namespace) so the legacy
                            `prompt_jobNames` interactive flow still
                            fires.
  * --job NAMELIST        → returns ('NAMELIST', namespace).
  * extra_args            → callers can register additional flags
                            (e.g. --date, --vessel for MAIN_Tracce) and
                            read them off the namespace.
  * -h / --help           → exits without raising for the caller (well-
                            formed CLI).
"""

from Utilita.utils import parse_job_arg


def test_parse_job_arg_default_empty_when_no_flag():
    job, ns = parse_job_arg('Grafi', argv=[])
    assert job == ''
    assert ns.job == ''


def test_parse_job_arg_long_flag():
    job, ns = parse_job_arg('Grafi', argv=['--job', 'Tyrrhenian'])
    assert job == 'Tyrrhenian'
    assert ns.job == 'Tyrrhenian'


def test_parse_job_arg_extra_args_registered():
    job, ns = parse_job_arg(
        'Tracce',
        extra_args=[
            {'flags': ['--date'], 'default': None},
            {'flags': ['--vessel'], 'default': None},
        ],
        argv=['--job', 'Tyrrhenian', '--date', '20240101', '--vessel', 'unizd_Ferry'],
    )
    assert job == 'Tyrrhenian'
    assert ns.date == '20240101'
    assert ns.vessel == 'unizd_Ferry'


def test_parse_job_arg_dest_override():
    # --in-dir → ns.inDir via the 'dest' argparse kwarg
    job, ns = parse_job_arg(
        'Visualizzazioni',
        extra_args=[{'flags': ['--in-dir'], 'dest': 'inDir', 'default': None}],
        argv=['--in-dir', '/tmp/x'],
    )
    assert job == ''
    assert ns.inDir == '/tmp/x'
