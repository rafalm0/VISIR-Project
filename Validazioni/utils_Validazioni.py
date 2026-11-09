"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import glob
import os
import shutil
import time
import zipfile

import numpy as np
import requests

from Utilita.pathDefinition import get_path
from _a_Grafi.MAIN_Grafi import Main as MAIN_Grafi
from _b_Campi.MAIN_Campi import MAIN as MAIN_Campi
from _c_Pesi.MAIN_Pesi import Main as MAIN_Pesi
from _d_Tracce.MAIN_Tracce import Main as MAIN_Tracce
from _d_Tracce.tracce_analitiche import MAIN_Analitiche

from Utilita.console_logger import block_print, subblock_print, eprint, myWprint, warn_once
from Validazioni.verdicts import peek_verdicts, record_verdict

from Validazioni.job_dictionaries import *

# Stages that end in a comparison against reference values, i.e. the stages
# that are supposed to leave a verdict behind.
VERDICT_STAGES = ('Analitiche', 'Tracce')


def _record_missing_verdict(kind, run_key, jobname):
    """Turn "this job left no verdict" into an explicit failed verdict.

    A MAIN_* that fails before reaching the comparison returns normally --
    several of them catch their own errors and `return` rather than raising,
    so the caller's `except` never fires either. Without this the run-end
    summary counts only the comparisons that did happen and cheerfully
    reports "N passed, 0 failed" while most of the suite never executed.
    """
    record_verdict(kind, f'{run_key}/{jobname}', 'verdict', float('nan'), 0, False,
                   'the job produced no benchmark verdict — it failed before the '
                   'comparison ran (see the errors above)')

main_fun_dict = {
    'Grafi': MAIN_Grafi,
    'Campi': MAIN_Campi,
    'Pesi': MAIN_Pesi,
    'Analitiche': MAIN_Analitiche,
    'Tracce': MAIN_Tracce
}

def run_main_and_print_info(main_fun, jobName, print_msg, jobNum, jobList, disable_prints=True, is_benchmark=False):
    """
        Function to run a VISIR-2 MAIN encapsulating it between subblock_print
    """
    if len(jobList) == 1 or 'wind analytic' in print_msg:
        subblock_print(f'Running {print_msg}...')
    else:
        subblock_print(f'Running {print_msg} job {jobNum+1}/{len(jobList)}...')
    if is_benchmark:
        # only for MAIN_Tracce
        main_fun(jobName, disable_prints=disable_prints, is_benchmark=is_benchmark)
    else:
        main_fun(jobName, disable_prints=disable_prints)
    # subblock_print(f'{print_msg} DONE')


def run_forcing_analitiche_jobs(forcing, short_run=True, disable_prints=True):
    """
        Function that, given a forcing (curr, wave, wind), runs the corresponding VISIR-2 analitiche pipeline.
        short_run is a flag to choose between the short or full VISIR-2 analitiche pipelines.
    """
    jobnames_msg_dict = short_jobNames_msg_dict if short_run else full_jobNames_msg_dict
    forcing_jobnames_dict = jobnames_msg_dict['Analytical'][forcing]

    analitica_extended_id = benchmark_extended_id_dict[forcing]

    block_print(f'| {analitica_extended_id} |')

    for run_key in ['Grafi', 'Campi', 'Analitiche']:
    # for run_key in ['Analitiche']:
        for jobNum, (jobname, msg) in enumerate(forcing_jobnames_dict[run_key]):
            n_verdicts_before = len(peek_verdicts())
            try:
                run_main_and_print_info(main_fun_dict[run_key], jobname, msg, jobNum,
                                        forcing_jobnames_dict[run_key], disable_prints=disable_prints)
            except Exception as e:
                eprint(f'Error during MAIN_{run_key} (job {jobname!r}):\n{str(e)}')
                # A.2: aggregate the swallow so a benchmark run that lost N jobs
                # surfaces a non-zero count in the warning summary instead of
                # printing 'DONE' as if everything was fine.
                warn_once(f'validazioni_swallowed_MAIN_{run_key}',
                          f'Validazioni continued past a failure in MAIN_{run_key} '
                          f'(see eprint above for details)')
            if run_key in VERDICT_STAGES and len(peek_verdicts()) == n_verdicts_before:
                _record_missing_verdict('analytic', run_key, jobname)

    block_print(f'| {analitica_extended_id} DONE |')


def run_benchmarks_jobs(benchmark_id, short_run=True, disable_prints=True, run_grafi=False):
    """
        Function that, given a benchmark_id (VISIR1b, VISIR2), runs the corresponding VISIR-2 analitiche pipeline.
        short_run is a flag to choose between the short or full benchmark pipelines.
    """
    jobnames_msg_dict = short_jobNames_msg_dict if short_run else full_jobNames_msg_dict
    benchmark_jobnames_dict = jobnames_msg_dict['Numerical'][benchmark_id]

    benchmark_extended_id = benchmark_extended_id_dict[benchmark_id]

    block_print(f'| {benchmark_extended_id} benchmark |')

    modules_to_run = ['Campi', 'Pesi', 'Tracce']
    modules_to_run = modules_to_run if not run_grafi else ['Grafi'] + modules_to_run
    # modules_to_run = ['Pesi', 'Tracce']

    for run_key in modules_to_run:
        for jobNum, (jobname, msg) in enumerate(benchmark_jobnames_dict[run_key]):
            n_verdicts_before = len(peek_verdicts())
            try:
                is_benchmark = run_key == 'Tracce'
                run_main_and_print_info(main_fun_dict[run_key], jobname, msg, jobNum,
                                        benchmark_jobnames_dict[run_key], disable_prints=disable_prints, is_benchmark=is_benchmark)
            except Exception as e:
                eprint(f'Error during MAIN_{run_key} (job {jobname!r}):\n{str(e)}')
                # A.2: same aggregation as in the analitiche loop above.
                warn_once(f'validazioni_swallowed_MAIN_{run_key}',
                          f'Validazioni continued past a failure in MAIN_{run_key} '
                          f'(see eprint above for details)')
            if run_key in VERDICT_STAGES and len(peek_verdicts()) == n_verdicts_before:
                _record_missing_verdict('benchmark', run_key, jobname)

    block_print(f'| {benchmark_extended_id} benchmark DONE |')


# Sent on every Zenodo request: an anonymous client is refused (403).
_HTTP_HEADERS = {'User-Agent': 'VISIR-2 (+https://github.com/CMCC-Foundation)'}


def unzip_file(in_dir, in_fname, out_dir=''):
    """
    Function that unzips a file in <in_dir>/<in_fname> and saves it in <out_dir>.
    If out_dir is None or empty, out_dir = in_dir.
    """
    out_dir = in_dir if out_dir == None or len(out_dir) == 0 else out_dir
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(f"{in_dir}/{in_fname}", "r") as zip_ref:
        zip_ref.extractall(f"{out_dir}")

    try:
        shutil.rmtree(f'{out_dir}/__MACOSX')
    except Exception:
        pass


def download_file(url, filename, out_dir):
    """
    Function that downloads a file from <url><filename> and saves it in <outdir>/<filename>
    """
    os.makedirs(out_dir, exist_ok=True)
    out_path = f'{out_dir}/' + filename
    # add try except to handle restarts/errors
    # Zenodo's bot protection answers the default python-requests User-Agent
    # (and a bare 'Mozilla/5.0') with a 403 HTML page. Without the explicit UA
    # and the status check below, that 763-byte page was written to disk under
    # the .zip name and only surfaced later as a confusing BadZipFile.
    response = requests.get(url + filename, stream=True, headers=_HTTP_HEADERS)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024  # 1 Kibibyte
    max_retries = 5
    # progress_bar = ""

    subblock_print(f"Downloading {filename} {np.round(total_size/1024**2, 3)} [MB]...")


    for i in range(max_retries):
        try:
            with open(out_path, 'wb') as f:
                for data in response.iter_content(block_size):
                    f.write(data)
                    f.flush()
            break
        except Exception as e:
            eprint(f'Error while downloading file: {e}')
            if i < max_retries - 1:  # if not on last attempt
                subblock_print(f'Retrying in 5 seconds... (attempt {i + 1}/{max_retries})')
                time.sleep(5)  # wait 5 seconds before retrying
            else:
                exc_msg = f'Max retries reached. File could not be downloaded.\n{e}'
                raise Exception(exc_msg)

            # downloaded_size = len(progress_bar) * block_size
            # progress_bar = f"[{'=' * int(downloaded_size / total_size * 20)}{' ' * (20 - int(downloaded_size / total_size * 20))}]"
            # print(
            #     f"\rDownloading {filename}: {progress_bar} {int(downloaded_size / 1024)} KiB/{int(total_size / 1024)} KiB",
            #     end="")

    subblock_print(f"Download {filename} DONE")

    # for files_dict_key in files_dict.keys():
    #     out_dir_ext = out_dir + f'{files_dict_key}/'
    #     os.makedirs(out_dir_ext, exist_ok=True)
    #     files = files_dict[files_dict_key]
    #     for file in files:
    #         file = f'{file}.yaml'
    #         print(f"Downloading {file}...")
            ## add try except to handle restarts/errors
            # response = requests.get(zenodo_url + file, stream=True)
            # with open(f'./{out_dir_ext}/' + file, 'wb') as f:
            #     f.write(response.content)
            #     f.flush()
                # for chunk in response.iter_content(chunk_size=1024):
                # if chunk:
                # f.write(chunk)
                # f.flush()

    return out_path


def move_files_for_run(base_path, zip_out_dir, run_type, run_id, short_run=True):

    # files = os.listdir(zip_out_dir + '/' + filename.replace('.zip', ''))

    # src_dir = zip_out_dir + '/' + filename.replace('.zip', '') + '/'
    src_dir = zip_out_dir + '/'

    # files to be copied
    files = zenodo_files_dict[run_type][run_id]['short' if short_run else 'full']['files']

    # mv files from zenodo download to correct folders:
    for file in files:
        # remove old files if present
        # todo do this also when analitiche/benchmark is finished
        try:
            os.remove(f'{base_path}/{file}')
        except Exception as e1:
            try:
                shutil.rmtree(f'{base_path}/{file}')
            except Exception as e2:
                # print(str(e1) + '\n' + str(e2))
                pass


        if '__namelist' in file or '__data' in file:
            try:
                namelist_file = glob.glob(f'{src_dir}/{file}*')[0]
                os.makedirs(f'{base_path}{"/".join(file.split("/")[:-1])}', exist_ok=True)
                shutil.move(namelist_file, base_path+f'/{file}')
            except Exception as e:
                # myWprint(f'Error copying __namelist file:\n{e}')
                pass

        if '__product' in file:
            try:
                product_dir = f'{src_dir}/{file}/'
                os.makedirs(f'{product_dir}', exist_ok=True)
                shutil.copytree(product_dir, base_path + f'/{file}')
            except Exception as e:
                # myWprint(f'Error copying __product file:\n{e}')
                pass

    # delete download folder
    shutil.rmtree(f'{zip_out_dir}')

    return


def run_VISIR1b_benchmark(namelist, short_run=True, disable_prints=True):
    if not namelist.Numerical.VISIR1b: return

    run_type, run_id = 'Numerical', 'VISIR1b'

    download_and_unzip_job_data(run_type, run_id, short_run, print_msg=run_id+' benchmark')

    run_benchmarks_jobs(run_id, short_run=short_run, disable_prints=disable_prints)

    clean_downloaded_namelists(run_type, run_id, short_run)


def download_and_unzip_job_data(run_type, run_id, short_run, print_msg=''):

    if len(print_msg) > 0:
        block_print(f'| {print_msg.capitalize() if "benchmark" not in print_msg else print_msg } |')
        # print_msg = print_msg.replace('analytic', 'benchmark').capitalize() if 'analytic' not in print_msg.lower() else print_msg.capitalize()
        subblock_print(f'Downloading and unzipping {print_msg} files... ')

    base_path = get_path('namelist').replace('__namelist/', '')
    out_dir = f'{base_path}zenodo_download/'
    os.makedirs(out_dir, exist_ok=True)

    dict_entry = zenodo_files_dict[run_type][run_id]['short' if short_run else 'full']
    url, filename = dict_entry['url'], dict_entry['filename']
    zip_out_dir = out_dir + filename.replace('.zip', '')

    # download from zenodo. `exists` is not enough: a previous run that was
    # served an error page left a file of the right name and the wrong content,
    # and every later run then reused it instead of re-fetching.
    if not zipfile.is_zipfile(out_dir + filename):
        download_file(url, filename, out_dir)
    else:
        # subblock_print(f"{filename} already downloaded")
        pass

    # Unpack and install, then VERIFY. `os.path.exists(zip_out_dir)` is not
    # proof the archive was unpacked: move_files_for_run removes that
    # directory when it finishes, and an empty shell can survive (or be
    # re-created by a syncing filesystem such as Dropbox). Whenever one does,
    # the unzip is skipped and every move inside move_files_for_run fails into
    # a bare `except: pass`, so this function printed "DONE" having installed
    # nothing and every job in the group then died with "namelist not found".
    missing = []
    for attempt in (1, 2):
        if not os.path.isdir(zip_out_dir) or not os.listdir(zip_out_dir):
            shutil.rmtree(zip_out_dir, ignore_errors=True)
            unzip_file(out_dir, filename)

        move_files_for_run(base_path, zip_out_dir, run_type, run_id, short_run=short_run)

        missing = [f for f in dict_entry['files']
                   if not os.path.exists(os.path.join(base_path, f))]
        if not missing:
            break
        if attempt == 1:
            myWprint(f'{run_type}/{run_id}: {len(missing)} file(s) missing after unpacking '
                     f'{filename}; clearing the extraction directory and retrying once.')
            shutil.rmtree(zip_out_dir, ignore_errors=True)

    if missing:
        raise FileNotFoundError(
            f'{run_type}/{run_id}: unpacking {filename} did not install these files:\n  '
            + '\n  '.join(missing)
            + f'\nCheck {out_dir} and the zenodo_files_dict entry for this group.')

    if len(print_msg) > 0: subblock_print(f'Downloading and unzipping {print_msg} files DONE')


def clean_downloaded_namelists(run_type, run_id, short_run):
    base_path = get_path('namelist').replace('__namelist', '')
    # files to be removed
    files = zenodo_files_dict[run_type][run_id]['short' if short_run else 'full']['files']
    files = [file for file in files if '__namelist' in file]
    # remove only namelists
    for file in files:
        try:
            os.remove(f'{base_path}/{file}')
        except Exception as e1:
            try:
                shutil.rmtree(f'{base_path}/{file}')
            except Exception as e2:
                # print(str(e1) + '\n' + str(e2))
                pass


def run_VISIR2_benchmark(namelist, short_run=True, disable_prints=True):
    if not namelist.Numerical.VISIR2: return

    run_type, run_id = 'Numerical', 'VISIR2'

    download_and_unzip_job_data(run_type, run_id, short_run, print_msg=run_id + ' benchmark')

    run_benchmarks_jobs(run_id, short_run=short_run, disable_prints=disable_prints, run_grafi=True)

    clean_downloaded_namelists(run_type, run_id, short_run)


def run_Analitiche(namelist, short_run=True, disable_prints=True):
    run_type, run_id = 'Analytical', ''
    for forcing in namelist.Analytical.keys():
        if namelist.Analytical[forcing]:
            run_id = forcing
            download_and_unzip_job_data(run_type, run_id, short_run, print_msg=forcing+' analytic')
            run_forcing_analitiche_jobs(forcing, short_run=short_run, disable_prints=disable_prints)
            clean_downloaded_namelists(run_type, run_id, short_run)


def run_Benchmarks(namelist, short_run, disable_prints=True):
    if namelist.Numerical.VISIR1b:
        run_VISIR1b_benchmark(namelist, short_run=short_run, disable_prints=disable_prints)
    if namelist.Numerical.VISIR2:
        run_VISIR2_benchmark(namelist, short_run=short_run, disable_prints=disable_prints)

