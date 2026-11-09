"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.


B.1 — Pytest IS the canonical Validazioni entry point.

This module replaces `Validazioni/MAIN_Validazioni.py` for normal use.
The legacy entry point `python Validazioni/MAIN_Validazioni.py` still
works but is no longer the recommended way to drive the benchmark suite.

What pytest now does:

  * **Structural tests (always run, no data needed)** — sanity checks on
    `job_dictionaries.short_jobNames_msg_dict`, `full_jobNames_msg_dict`,
    `zenodo_files_dict`, `benchmark_extended_id_dict`, and the
    importability of `Validazioni.MAIN_Validazioni.Main`.

  * **Integration tests (marker `integration`+`slow`)** — for each
    short-run job listed in `short_jobNames_msg_dict`, one pytest case is
    generated. The pipeline stage (Grafi / Campi / Pesi / Tracce /
    Analitiche) is invoked directly. Required Zenodo data is downloaded
    on demand and cached for the session; downloaded namelists are
    cleaned up at session end (mirroring
    `Validazioni/utils_Validazioni.py:download_and_unzip_job_data` and
    `clean_downloaded_namelists`).

Skip the heavy integration suite when iterating on unit tests:

    pytest -m "not integration"

Run the full benchmark replacement for MAIN_Validazioni:

    pytest                                # everything
    pytest -m integration                 # only the benchmarks
    pytest -k VISIR2                      # only the VISIR2 benchmark
    pytest -k Analytical                  # only the analytical benchmarks
"""
import glob
import os
import threading
import time

import pytest

from Validazioni.job_dictionaries import (
    benchmark_extended_id_dict,
    full_jobNames_msg_dict,
    short_jobNames_msg_dict,
    zenodo_files_dict,
)
from Validazioni.utils_Validazioni import (
    clean_downloaded_namelists,
    download_and_unzip_job_data,
)
from Validazioni.verdicts import clear_verdicts, format_verdicts, pop_verdicts
from Utilita.console_logger import block_print, subblock_print


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

# Stages that end in a comparison against reference values. The rest
# (Grafi / Campi / Pesi) only prepare inputs, so they are judged on whether
# they actually wrote something instead.
_VERDICT_STAGES = ('Analitiche', 'Tracce')

# Stages that only prepare inputs and write into a known product directory.
_PREP_STAGES = ('Grafi', 'Campi', 'Pesi')

# Files every stage rewrites even when the real work failed — the console log
# for a job that produced nothing still gets a fresh timestamp, which is
# exactly how a silently-empty Campi run used to look successful. The list
# itself lives with the scan that applies it.
from Utilita.product_log import BOOKKEEPING_PREFIXES as _BOOKKEEPING_PREFIXES


# Short run only — equivalent to `all_graphs: 0` in the legacy
# `__namelist/Validazioni/val.yaml`. This is the canonical setting when
# driving Validazioni via pytest (the long `all_graphs: 1` run is too
# slow to ever be useful as a regression gate).
SHORT_RUN = True


# --------------------------------------------------------------------------- #
# Structural tests — no data required, run always
# --------------------------------------------------------------------------- #

def test_main_validazioni_importable():
    """Legacy entry point must remain importable and callable."""
    from Validazioni.MAIN_Validazioni import Main
    assert callable(Main)


def test_full_dict_is_superset_of_short_dict():
    for section, forcings in short_jobNames_msg_dict.items():
        assert section in full_jobNames_msg_dict
        for forcing, runs in forcings.items():
            assert forcing in full_jobNames_msg_dict[section]
            for run_key, jobs in runs.items():
                short_names = {j[0] for j in jobs}
                full_names = {j[0] for j in full_jobNames_msg_dict[section][forcing][run_key]}
                missing = short_names - full_names
                assert not missing, (
                    f'{section}/{forcing}/{run_key} short jobs missing in full: {missing}'
                )


def test_benchmark_extended_id_covers_all_benchmarks():
    keys = set()
    for section in short_jobNames_msg_dict.values():
        keys.update(section.keys())
    missing = keys - set(benchmark_extended_id_dict.keys())
    assert not missing, f'Missing extended IDs for: {missing}'


def test_zenodo_files_dict_covers_short_run_benchmarks():
    """Every short-run group (Analytical AND Numerical) declares a Zenodo archive."""
    for section, forcings in short_jobNames_msg_dict.items():
        for forcing_id in forcings:
            assert section in zenodo_files_dict, f'missing section {section}'
            assert forcing_id in zenodo_files_dict[section], (
                f'missing zenodo entry for {section}/{forcing_id}'
            )
            assert 'short' in zenodo_files_dict[section][forcing_id]


# --------------------------------------------------------------------------- #
# Integration tests — replace MAIN_Validazioni.
# Data is downloaded on demand per group, cleaned at session end.
# --------------------------------------------------------------------------- #

# Per-group download state. Each (run_type, run_id) is fetched at most once
# per pytest session via `_ensure_group_data_downloaded`.
_DOWNLOADED_GROUPS: set = set()
_DOWNLOAD_LOCK = threading.Lock()


def _group_zenodo_entry(run_type: str, run_id: str) -> dict:
    return zenodo_files_dict[run_type][run_id]['short' if SHORT_RUN else 'full']


def _missing_group_files(run_type: str, run_id: str) -> list:
    """Declared archive contents that are not on disk under the repo root."""
    entry = _group_zenodo_entry(run_type, run_id)
    return [f for f in entry['files']
            if not os.path.exists(os.path.join(REPO_ROOT, f))]


def _ensure_group_data_downloaded(run_type: str, run_id: str) -> None:
    """Idempotently bring the Zenodo archive for (run_type, run_id) on-disk.

    Calls `Validazioni.utils_Validazioni.download_and_unzip_job_data`, which:
      * downloads the short-run archive (if not already present),
      * unzips it,
      * moves namelists/data into place under `__namelist/` and `__data/`.

    If the archive is already cached locally, no network call is made.
    Raises on hard download/unpack failure — the test then FAILS rather
    than silently skipping, which is the whole point of replacing
    MAIN_Validazioni's swallow-and-pass error handling.
    """
    key = (run_type, run_id)
    with _DOWNLOAD_LOCK:
        if key in _DOWNLOADED_GROUPS:
            return
        block_print(f'| Validazioni: preparing {run_type}/{run_id} data... |')
        download_and_unzip_job_data(run_type, run_id, short_run=SHORT_RUN, print_msg='')

        # `download_and_unzip_job_data` verifies its own work and raises if the
        # archive did not install (it used to skip unzipping whenever the
        # extraction directory merely existed, then swallow every failed move,
        # so the setup could silently no-op). Re-check here anyway: this is the
        # invariant every test in the group depends on, and asserting it names
        # the group instead of failing 8 tests with "namelist not found".
        missing = _missing_group_files(run_type, run_id)
        assert not missing, (
            f'{run_type}/{run_id}: the Zenodo archive did not install these files:\n  '
            + '\n  '.join(missing)
        )

        _DOWNLOADED_GROUPS.add(key)
        subblock_print(f'Validazioni: {run_type}/{run_id} data ready.')


@pytest.fixture(scope='session', autouse=True)
def _validazioni_session_cleanup():
    """Mirror `clean_downloaded_namelists` for every group we set up."""
    yield
    for run_type, run_id in list(_DOWNLOADED_GROUPS):
        try:
            clean_downloaded_namelists(run_type, run_id, short_run=SHORT_RUN)
        except Exception:
            # cleanup is best-effort, never fail the suite on teardown
            pass


def _enumerate_short_jobs():
    """Yield (section, forcing_or_benchmark, run_key, jobname, human_msg).

    Order matches `short_jobNames_msg_dict` iteration order (insertion
    order in Python 3.7+), which is also the dependency order:
    Grafi → Campi → Pesi → Tracce → Analitiche for each group.

    `human_msg` is the second element of the `(jobname, msg)` tuple in
    the dictionary — it includes any ETA hints (e.g. "Campi (ETA ~5min)")
    that the legacy MAIN_Validazioni printed at the top of each job.
    Surfacing it makes the live pytest progress identical in content to
    what users saw under the legacy runner.
    """
    for section, forcings in short_jobNames_msg_dict.items():
        for forcing_id, runs in forcings.items():
            for run_key, jobs in runs.items():
                for jobname, human_msg in jobs:
                    yield section, forcing_id, run_key, jobname, human_msg


SHORT_JOBS = list(_enumerate_short_jobs())


# lazy import of the MAIN_* functions: importing them at module load
# pulls heavy graph/netCDF/scipy machinery and would slow `pytest --collect-only`
_MAIN_FUN_LOOKUP = None


def _get_main_fun(run_key):
    global _MAIN_FUN_LOOKUP
    if _MAIN_FUN_LOOKUP is None:
        from _a_Grafi.MAIN_Grafi import Main as MAIN_Grafi
        from _b_Campi.MAIN_Campi import MAIN as MAIN_Campi
        from _c_Pesi.MAIN_Pesi import Main as MAIN_Pesi
        from _d_Tracce.MAIN_Tracce import Main as MAIN_Tracce
        from _d_Tracce.tracce_analitiche import MAIN_Analitiche
        _MAIN_FUN_LOOKUP = {
            'Grafi': MAIN_Grafi,
            'Campi': MAIN_Campi,
            'Pesi': MAIN_Pesi,
            'Analitiche': MAIN_Analitiche,
            'Tracce': MAIN_Tracce,
        }
    return _MAIN_FUN_LOOKUP[run_key]


def _stage_output_dir(run_key, jobname):
    """Directory a prep stage is expected to write into, resolved with the
    same helpers the pipeline itself uses (no duplicated path logic)."""
    from Utilita.pathDefinition import get_path
    from Utilita.read_namelists import read_namelist
    from _a_Grafi.utils_Grafi import get_extended_graph_name

    if run_key == 'Grafi':
        # For Grafi the job namelist *is* the graph namelist.
        return get_path('graph') + get_extended_graph_name(jobname)

    module = {'Campi': 'Campi', 'Pesi': 'Pesi'}[run_key]
    graph_name = read_namelist(jobname, module).graph
    return get_path(module, get_extended_graph_name(graph_name))


# Non-empty files under a directory written at or after a timestamp, excluding
# logs/namelists that are rewritten regardless of success. Lives in Utilita so
# the console epilogue (`product_log.log_job_done`) and this harness decide
# "did the stage produce anything" by the same rule.
from Utilita.product_log import fresh_output_files as _fresh_output_files


def _assert_stage_produced_output(run_key, jobname, started, job_id):
    """Fail unless the stage wrote at least one new, non-empty output file.

    Without this a stage can fail completely and still be reported as
    PASSED, while downstream stages silently consume artifacts left over
    from an earlier run — which is exactly what happened to the VISIR2
    benchmark when _b_Campi could not find its input netCDFs.
    """
    directory = _stage_output_dir(run_key, jobname)
    assert os.path.isdir(directory), (
        f'{job_id}: expected output directory does not exist: {directory}'
    )
    fresh = _fresh_output_files(directory, started)
    assert fresh, (
        f'{job_id}: the stage produced no new output in {directory}. Files are '
        f'present but all predate this run, so any downstream stage would be '
        f'consuming stale data. Check the job console log for missing inputs.'
    )


def _read_simulation_status(jobname, started):
    """Aggregate the SimulationStatus.csv files MAIN_Tracce wrote in this run.

    `namelist.run` gets a suffix appended inside MAIN_Tracce, so the exact
    output path cannot be reconstructed here; instead every status file
    written at or after `started` is collected. A job may legitimately write
    several (one per Plevel / departure date).
    """
    import pandas as pd
    from Utilita.pathDefinition import get_path
    from Utilita.read_namelists import read_namelist
    from _a_Grafi.utils_Grafi import get_extended_graph_name

    namelist = read_namelist(jobname, 'Tracce')
    root = get_path('tracce', get_extended_graph_name(namelist.graph))

    totals = {'Done': 0, 'Failed': 0, 'Tot': 0}
    found = 0
    for path in glob.glob(os.path.join(root, '**', 'SimulationStatus.csv'), recursive=True):
        if os.stat(path).st_mtime < started - 1:
            continue  # left over from an earlier run
        found += 1
        row = pd.read_csv(path).iloc[0]
        for key in totals:
            totals[key] += int(row[key])

    assert found, (
        f'{jobname}: MAIN_Tracce wrote no SimulationStatus.csv under {root} during '
        f'this run — it returned before finishing its simulation loop.'
    )
    return totals


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    'section, forcing_id, run_key, jobname, human_msg',
    SHORT_JOBS,
    ids=[f'{s}-{f}-{r}-{j}' for s, f, r, j, _m in SHORT_JOBS],
)
def test_validazioni_short_job_runs(section, forcing_id, run_key, jobname, human_msg):
    """Run one stage of one Validazioni short-run job.

    `section` is either 'Analytical' or 'Numerical' (which is also the
    `run_type` expected by `download_and_unzip_job_data`).

    Progress reporting: a `subblock_print` is emitted via the `visir`
    logger before the heavy lifting starts. With `pytest -s` (or with
    `--log-cli-level=INFO`, which `pytest.ini` enables by default) this
    line streams live so users see what the suite is doing during a
    long run. The line also lands in `_tmp_console_log.txt`.
    """
    _ensure_group_data_downloaded(section, forcing_id)

    # Live progress — visible without -v when log_cli is on (see pytest.ini).
    subblock_print(
        f'Running {section}/{forcing_id}/{run_key}/{jobname}  ({human_msg})'
    )

    job_id = f'{section}/{forcing_id}/{run_key}/{jobname}'

    # Verdicts are process-global; start from a clean slate so this case can
    # only ever see its own.
    clear_verdicts()
    started = time.time()

    main_fun = _get_main_fun(run_key)
    if run_key == 'Tracce':
        # MAIN_Tracce takes an extra is_benchmark argument
        main_fun(jobname, disable_prints=True, is_benchmark=True)
    else:
        main_fun(jobname, disable_prints=True)

    # ----------------------------------------------------------------- #
    # A stage that merely returned proves nothing: MAIN_* swallows its own
    # failures (see _d_Tracce/MAIN_Tracce.py and _b_Campi/MAIN_Campi.py) and
    # returns None either way. Check what it actually produced.
    # ----------------------------------------------------------------- #
    if run_key in _VERDICT_STAGES:
        verdicts = pop_verdicts()
        assert verdicts, (
            f'{job_id}: no benchmark verdict was recorded. The comparison against '
            f'the reference values never ran -- typically an upstream route failure '
            f'swallowed inside MAIN_Tracce/opt_simulation.'
        )
        failed = [v for v in verdicts if not v.passed]
        assert not failed, (
            f'{job_id}: benchmark did NOT pass\n{format_verdicts(failed)}'
        )

    if run_key == 'Tracce':
        status = _read_simulation_status(jobname, started)
        # `Failed == 0` alone is satisfied by a run in which nothing happened:
        # SimulationStatus.csv rows of `0,0,0` exist in __product/ from jobs
        # whose every iteration hit an early `continue`.
        assert status['Tot'] > 0, (
            f'{job_id}: SimulationStatus.csv reports Tot=0 -- no simulation was '
            f'attempted at all ({status})'
        )
        assert status['Failed'] == 0, (
            f'{job_id}: {status["Failed"]} of {status["Tot"]} simulations failed '
            f'({status})'
        )
    elif run_key in _PREP_STAGES:
        # Analitiche is judged purely on its verdict above; the prep stages
        # have no verdict, so they are judged on having written something.
        _assert_stage_produced_output(run_key, jobname, started, job_id)
