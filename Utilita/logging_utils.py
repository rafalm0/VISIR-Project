"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import glob
import shutil
from Utilita.console_logger import (tmp_console_log_fname, myWprint, reset_time_coverage,
                                    subblock_print)
from Utilita.pathDefinition import get_path
from Utilita.product_log import reset_job_log
import os
import yaml

from Utilita.read_namelists import get_namelist_with_extension


def find_logged_tracce_namelist(folder):
    """Path of the Tracce namelist logged in `folder`.

    `save_namelist` below copies it under its job name
    (`_namelist_Tracce_<job>.yaml`), so the bare `_namelist_Tracce` prefix this
    used to build never exists on disk: `os.path.exists` was always False and
    every run silently fell through to the dumped `_namelist_Pesi.yaml`.

    Returns the bare prefix when nothing matches, so the caller's existence
    check and its "not found" message still work — unlike `glob.glob(...)[0]`,
    which raises IndexError.
    """
    matches = sorted(glob.glob('/'.join((folder, '_namelist_Tracce*.y*'))))
    return matches[0] if matches else '/'.join((folder, '_namelist_Tracce'))


def log_forcing_sources(campi_namelist, idx_folder, nfolders):
    """Say which forcing file each field will be read from, once per route folder.

    An empty `forcing_fileNames.<field>` is not a missing value: it selects the
    operational daily feed under `__data/envFields/<field>/<YYYYMMDD>/` instead of
    a user-supplied netCDF, and that branch choice is what decides which files the
    run opens. The resolved filenames themselves are announced by
    `readEnvFields.log_input_file` as each is read.
    """
    try:
        fileNames = campi_namelist.get('forcing_fileNames', {}) or {}
    except AttributeError:
        return
    if not fileNames:
        return
    sources = ', '.join(f'{field}={name if name else "<operational feed>"}'
                        for field, name in fileNames.items() if field != 'stokes')
    prefix = f'folder {idx_folder}/{nfolders} ' if nfolders > 1 else ''
    subblock_print(f'  {prefix}forcing: {sources}')


def initialize_logging():
    # Per RUN, not per process: Validazioni calls the MAINs repeatedly inside one
    # pytest session, so a registry left over from the previous job would make
    # this run's time-budget rows report the previous run's coverage.
    reset_time_coverage()
    # Same reason, and the same per-run scope: this also restarts the clock
    # `log_job_done` measures "did this run write anything" against.
    reset_job_log()
    visir_base_path = get_path('Docs').replace('Docs/', '')
    tmp_log_path = f'{visir_base_path}/{tmp_console_log_fname}'
    # check if a tmp log file exists (means error/exception in the last run)
    # if True, delete it
    if os.path.exists(tmp_log_path):
        try:
            os.remove(tmp_log_path)
        except Exception:
            pass


def _make_dest_dir(dest):
    """`os.makedirs` for `dest`'s folder, tolerating a bare filename.

    `os.path.dirname` returns '' for a destination with no directory part --
    which `os.makedirs('')` turns into FileNotFoundError. That shape reaches
    here from the Campi analytic branch when `campi_outdir` is None because no
    forcing flag was set; the old code wrote a junk file into the cwd instead
    of raising, and neither is worth crashing a run over.
    """
    folder = os.path.dirname(dest)
    if folder:
        os.makedirs(folder, exist_ok=True)


def _copy_namelist_file(src, dest):
    """`shutil.copy(src, dest)` after making sure `dest`'s folder exists.

    `save_namelist` is called EARLY -- before the stage has written anything --
    so the product folder it copies into may not have been created yet. The
    stage creates it later anyway; doing it here as well costs nothing and is
    what lets the namelist be on disk before the expensive step rather than
    after it.
    """
    _make_dest_dir(dest)
    shutil.copy(src, dest)


def _dump_namelist(namelist, dest):
    """`yaml.dump` a namelist object, creating `dest`'s folder first."""
    _make_dest_dir(dest)
    with open(dest, 'w', encoding='utf-8') as fout:
        yaml.dump(namelist, fout)


def save_namelist(jobNames_dict, extended_graph_name, visualizzazioni_outdir='', tracce_outdir='',
                  tracce_namelist_path='', pesi_outdir='', pesi_namelist_path='',
                  pesi_namelist=None, pesi_outname=None, campi_namelist=None,
                  campi_namelist_path=None, campi_outdir=None, is_analytic=False):
    """Copy the namelists that configured this run into its product folder.

    Called as soon as the namelists are in hand and the destination is known --
    early enough that a stage which dies in its heavy step still leaves behind
    the configuration needed to reproduce the failure. The console output is
    filed separately, at the end of the stage, by `save_console_out`.
    """
    namelist_path = get_path('namelist')

    if 'Visualizzazioni' in jobNames_dict:
        if 'Grafi' not in jobNames_dict:
            # Run-level call: the Visualizzazioni namelist itself. The per-route
            # call below passes a Grafi job name too, which is what tells the
            # two apart (it used to be the `save_log` flag).
            viz_namelist_path, viz_namelist_ext = get_namelist_with_extension(namelist_path, 'Visualizzazioni',
                                                                              jobNames_dict["Visualizzazioni"])
            _copy_namelist_file(viz_namelist_path,
                                f'{visualizzazioni_outdir}/_namelist_Visualizzazioni_{jobNames_dict["Visualizzazioni"]}.yaml')
            return
        # save grafi namelist into __product/Visualizzazioni folder
        grafi_namelist_path, grafi_namelist_ext = get_namelist_with_extension(namelist_path, 'Grafi',
                                                                              jobNames_dict["Grafi"])
        _copy_namelist_file(grafi_namelist_path,
                            f'{visualizzazioni_outdir}/_namelist_Grafi_{jobNames_dict["Grafi"]}.yaml')
        try:
            # save pesi namelist into __product/Visualizzazioni folder
            _copy_namelist_file(pesi_namelist_path,
                                f'{visualizzazioni_outdir}/_namelist_Pesi.yaml')
        except Exception:
            # myWprint("Can't log Pesi namelist")
            pass
        try:
            # save campi namelist into __product/Visualizzazioni folder
            _copy_namelist_file(campi_namelist_path,
                                f'{visualizzazioni_outdir}/_namelist_Campi.yaml')
        except Exception:
            # myWprint("Can't log Campi namelist")
            pass
        try:
            # save tracce namelist into __product/Visualizzazioni folder
            _copy_namelist_file(tracce_namelist_path,
                                f'{visualizzazioni_outdir}/_namelist_Tracce.yaml')
        except Exception:
            # myWprint("Can't log Tracce namelist")
            pass

    elif 'Tracce' in jobNames_dict:
        # save grafi namelist into __product/Tracce folder
        grafi_namelist_path, grafi_namelist_ext = get_namelist_with_extension(namelist_path, 'Grafi',
                                                                              jobNames_dict["Grafi"])
        tracce_product_folder = get_path('tracce')
        _copy_namelist_file(grafi_namelist_path,
                            f'{tracce_product_folder}/{extended_graph_name}/_namelist_Grafi_{jobNames_dict["Grafi"]}.yaml')
        try:
            # save pesi namelist into __product/Tracce folder
            _dump_namelist(pesi_namelist, f'{tracce_outdir}/_namelist_Pesi.yaml')
        except Exception:
            pass
        try:
            # save campi namelist into __product/Tracce folder
            _dump_namelist(campi_namelist, f'{tracce_outdir}/_namelist_Campi.yaml')
        except Exception:
            pass
        substr = 'Tracce' if 'Analitiche' not in jobNames_dict else 'Analitiche'
        # save tracce namelist into __product/Tracce folder
        tracce_namelist_path, tracce_namelist_ext = get_namelist_with_extension(namelist_path, substr,
                                                                                jobNames_dict[substr])
        _copy_namelist_file(tracce_namelist_path,
                            f'{tracce_outdir}/_namelist_{substr}_{jobNames_dict["Tracce"]}.yaml')

    elif 'Pesi' in jobNames_dict:
        pesi_product_dir = get_path('pesi')
        # save grafi namelist into __product/Pesi folder
        grafi_namelist_path, grafi_namelist_ext = get_namelist_with_extension(namelist_path, 'Grafi',
                                                                              jobNames_dict["Grafi"])
        _copy_namelist_file(grafi_namelist_path,
                            f'{pesi_product_dir}/{extended_graph_name}/_namelist_Grafi_{jobNames_dict["Grafi"]}.yaml')
        # Save Campi namelist in the correct product/Pesi folder
        _dump_namelist(campi_namelist, f'{pesi_outdir}/{pesi_outname}_Campi.yaml')

        # save Pesi namelist in the correct product/Pesi folder
        if len(jobNames_dict["Pesi"]) > 0:
            pesi_namelist_path, pesi_namelist_ext = get_namelist_with_extension(namelist_path, 'Pesi',
                                                                                jobNames_dict["Pesi"])
            _copy_namelist_file(pesi_namelist_path,
                                f'{pesi_outdir}/{pesi_outname}_Pesi.yaml')
        else:
            _dump_namelist(pesi_namelist, f'{pesi_outdir}/{pesi_outname}_Pesi.yaml')

    elif 'Campi' in jobNames_dict:
        campi_product_dir = get_path('campi')
        # save grafi namelist into __product/Campi folder
        grafi_namelist_path, grafi_namelist_ext = get_namelist_with_extension(namelist_path, 'Grafi',
                                                                              jobNames_dict["Grafi"])
        _copy_namelist_file(grafi_namelist_path,
                            f'{campi_product_dir}/{extended_graph_name}/_namelist_Grafi_{jobNames_dict["Grafi"]}.yaml')
        # save Campi namelist
        campi_namelist_path, campi_namelist_ext = get_namelist_with_extension(namelist_path, 'Campi',
                                                                              jobNames_dict["Campi"])

        _copy_namelist_file(campi_namelist_path,
                            f'{campi_outdir}{jobNames_dict["Campi"] if is_analytic else ""}.yaml')  # outDir also contains right filename in this case

    elif 'Grafi' in jobNames_dict:
        grafi_product_dir = get_path('graph')
        # save grafi namelist into __product/_a_Grafi folder
        grafi_namelist_path, grafi_namelist_ext = get_namelist_with_extension(namelist_path, 'Grafi',
                                                                              jobNames_dict["Grafi"])
        _copy_namelist_file(grafi_namelist_path,
                            f'{grafi_product_dir}/{extended_graph_name}/_namelist_Grafi_{jobNames_dict["Grafi"]}.yaml')
    return


def save_console_out(jobNames_dict, extended_graph_name, visualizzazioni_outdir='', tracce_outdir='',
                     pesi_outdir='', move_log=True):
    """Move the console log of this run into its product folder.

    Called at the very end of a stage, where the combined
    `copy_namelist_and_save_console_out` used to sit. The namelists are copied
    separately, and earlier, by `save_namelist`.

    `move_log=False` COPIES instead of moving, leaving `_tmp_console_log.txt` in
    place: that is what a Pesi run nested inside Tracce does, so the outer
    Tracce call still finds the log to file away.
    """
    visir_base_path = get_path('docs').replace('Docs/', '')
    tmp_log = f'{visir_base_path}/{tmp_console_log_fname}'

    if 'Visualizzazioni' in jobNames_dict:
        dest = f'{visualizzazioni_outdir}/_console_log_{jobNames_dict["Visualizzazioni"]}.txt'
    elif 'Tracce' in jobNames_dict:
        dest = f'{tracce_outdir}/_console_log_{jobNames_dict["Tracce"]}.txt'
    elif 'Pesi' in jobNames_dict:
        dest = f'{pesi_outdir}/_console_log_{jobNames_dict["Pesi"]}.txt'
    elif 'Campi' in jobNames_dict:
        dest = (f'{get_path("campi")}/{extended_graph_name}/'
                f'_console_log_{jobNames_dict["Campi"]}.txt')
    elif 'Grafi' in jobNames_dict:
        dest = (f'{get_path("graph")}/{extended_graph_name}/'
                f'_console_log_{jobNames_dict["Grafi"]}.txt')
    else:
        return

    try:
        _fun = shutil.move if move_log else shutil.copy
        _fun(tmp_log, dest)
    except Exception:
        pass
    return
