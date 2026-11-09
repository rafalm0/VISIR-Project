"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.

Where a run's products landed, and whether it produced any.

Every pipeline `MAIN_*.py` opened with `Starting <Module> job: <job>...` and
closed on whatever its last stage happened to print -- a `** Completed run with
Plevel = 1.0 **` banner, a plot error, or nothing at all. Nothing said the run
was over, and nothing said where the output went; the product tree is deep
enough (`__product/_d_Tracce/<graph>/<route>/<vessel>/<harbours>/<date>/`) that
finding it meant reconstructing the path from the namelist.

`log_job_start` and `log_job_done` are the two ends of that sentence: the run
closes on a rule, `Generated products can be found in:` and the folder itself.
The closing lines are emitted from a `finally` (see `job_epilogue`) because
every entry function has four or more early `return`s -- prompt cancelled,
namelist error, `--date` rejected, stage failed -- and a line appended before
the last `return` would be skipped on exactly the runs that most need it.

Those rows are not printed on trust: every MAIN swallows its own failures and
returns normally either way, so `log_job_done` checks that the job's product
folder actually gained a non-empty file during this run, by the same rule the
benchmark harness uses (`has_fresh_output`), and says NO PRODUCTS WRITTEN when
it did not.
"""

import functools
import glob
import inspect
import os
import time

from Utilita.console_logger import block_print, myprint, myWprint, subblock_print

# --------------------------------------------------------------------------- #
# Run-scoped registry
#
# Same shape as the time-coverage registry in `console_logger`, and reset from
# the same place (`logging_utils.initialize_logging`): Validazioni calls the
# MAINs repeatedly inside one pytest session, so a job name left over from the
# previous run would be reported as this one's.
#
# A registry rather than arguments because the job name is only RESOLVED inside
# the entry function -- `jobName=''` means "ask the user" -- so the decorator
# wrapping that function cannot know it from its own arguments.
# --------------------------------------------------------------------------- #

_job: dict = {}
_product_dirs: list = []
_run_started: float = 0.0


def reset_job_log() -> None:
    """Forget this run's job and product folders, and restart the clock.

    Called per RUN, not per process. The timestamp is what
    `has_fresh_output` compares mtimes against, so it must be taken before the
    stage writes anything.
    """
    global _run_started
    _job.clear()
    _product_dirs.clear()
    _run_started = time.time()


def record_job(module, jobName) -> None:
    """Remember which module is running which job. Never raises."""
    try:
        _job['module'] = str(module)
        _job['jobName'] = str(jobName)
    except Exception:
        return


def record_product_dir(path) -> None:
    """Remember a folder this job writes its products under. Never raises.

    Callers pass the JOB-level folder -- `get_path('tracce', graph)`, not the
    per-departure leaf -- so the reported path is the same depth whatever the
    job did. Several records collapse to their common ancestor.
    """
    try:
        if path:
            _product_dirs.append(str(path))
    except Exception:
        return


def get_job():
    """`{'module': ..., 'jobName': ...}` for this run, or {} before the banner."""
    return dict(_job)


def get_product_dirs():
    """The folders recorded so far, in the order they were recorded."""
    return list(_product_dirs)


def get_run_start() -> float:
    """When `reset_job_log` last ran, as a `time.time()` stamp."""
    return _run_started


# --------------------------------------------------------------------------- #
# "Did this stage actually write anything?"
#
# Lifted from `Validazioni/test_validazioni_jobs.py`, which imports it back so
# the console and the benchmark harness answer the question by ONE rule. The
# harness needed it because a stage can fail completely and still return
# normally, leaving downstream stages to consume artifacts from an earlier run;
# the console needs it for exactly the same reason.
# --------------------------------------------------------------------------- #

#: Files rewritten whether or not the stage produced anything, so they prove nothing.
BOOKKEEPING_PREFIXES = ('_console_log', '_namelist_', '_metadata', '.')


def iter_fresh_output_files(directory, since):
    """Yield non-empty files under `directory` written at or after `since`.

    A generator so `has_fresh_output` can stop at the first hit: a warm Tracce
    product tree holds thousands of files and the question only needs one.
    """
    for path in glob.glob(os.path.join(directory, '**', '*'), recursive=True):
        if not os.path.isfile(path):
            continue
        if os.path.basename(path).startswith(BOOKKEEPING_PREFIXES):
            continue
        try:
            st = os.stat(path)
        except OSError:                 # vanished between glob and stat
            continue
        # 1 s of slack: some filesystems store mtime at second granularity.
        if st.st_size > 0 and st.st_mtime >= since - 1:
            yield path


def fresh_output_files(directory, since):
    """`iter_fresh_output_files` as a list. Used by the benchmark harness,
    which reports which files it found."""
    return list(iter_fresh_output_files(directory, since))


def has_fresh_output(directory, since) -> bool:
    """Whether at least one new, non-empty output file exists. Never raises."""
    try:
        return next(iter_fresh_output_files(directory, since), None) is not None
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# The two ends of a run
# --------------------------------------------------------------------------- #

def log_job_start(module, jobName, disable_prints=False) -> None:
    """`Starting <module> job: <jobName>...`, and remember both.

    Byte-identical to the `myprint` line it replaces in each MAIN; the only
    addition is the registry entry, which is what lets `log_job_done` name the
    job the interactive picker chose.
    """
    record_job(module, jobName)
    myprint(f'Starting {module} job: {jobName}...', disable_prints=disable_prints)


def _common_product_dir():
    """The deepest folder containing every recorded product dir, absolute.

    Returns None when nothing was recorded, or when the records share no
    ancestor (different drives on Windows -- `commonpath` raises there).
    """
    dirs = [d for d in _product_dirs if d]
    if not dirs:
        return None
    try:
        common = dirs[0] if len(dirs) == 1 else os.path.commonpath(dirs)
        return os.path.abspath(common)
    except ValueError:
        return None


def log_job_done(disable_prints=False) -> bool:
    """The last rows of a run: that it is over, and where the products are.

        ------------------------------------------------------------
        Generated products can be found in:
                /abs/path/to/__product/_d_Tracce/Tyrrhenian_nu04_inv012_T06

    and, when the stage wrote nothing this run, one WARNING instead:

        Tracce job: tyrr_cuwa -- NO PRODUCTS WRITTEN

    Silent when no job was recorded -- the interactive picker was cancelled
    before the run began, and there is nothing to close. Returns whether it
    reported success, so a test can assert on it rather than parsing the rows.

    Never raises: this runs from a `finally`, where an exception would replace
    whatever the run was actually reporting.
    """
    try:
        job = get_job()
        if not job:
            return False
        outdir = _common_product_dir()
        produced = bool(outdir) and has_fresh_output(outdir, _run_started)

        if not produced:
            myWprint(f'{job["module"]} job: {job["jobName"]} -- NO PRODUCTS WRITTEN',
                     disable_prints=disable_prints)
            return False

        block_print('', disable_prints=disable_prints)
        myprint('Generated products can be found in:', disable_prints=disable_prints)
        subblock_print(outdir, disable_prints=disable_prints)
        return True
    except Exception:
        return False


def job_epilogue(fun):
    """Make `fun` close with `log_job_done`, whichever way it returns.

    A decorator rather than a line before the final `return` because every
    entry function has four or more early `return`s after the banner, and a
    line at the end would be skipped on precisely the failing runs. The
    `finally` also fires when the function raises, before the exception
    propagates.

    `disable_prints` is read off the call, not hard-coded:
    `Validazioni/utils_Validazioni.run_main_and_print_info` drives the MAINs
    with `disable_prints=True` and a benchmark run must stay as quiet as it was.
    `MAIN_Visualizzazioni.MAIN` has no such parameter, hence the False default.
    """
    @functools.wraps(fun)
    def wrapper(*args, **kwargs):
        try:
            return fun(*args, **kwargs)
        finally:
            log_job_done(disable_prints=_wants_silence(fun, args, kwargs))
    return wrapper


def _wants_silence(fun, args, kwargs) -> bool:
    """`disable_prints` as this call passes it, False when it has no such
    parameter. Never raises -- a bad signature must not lose the epilogue."""
    try:
        bound = inspect.signature(fun).bind(*args, **kwargs)
        bound.apply_defaults()
        return bool(bound.arguments.get('disable_prints', False))
    except Exception:
        return False
