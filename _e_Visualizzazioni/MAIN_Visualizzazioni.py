"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import os
import sys

if os.getenv('PYTHONPATH') is None:
    print(f'[ERROR] PYTHONPATH variable is not set. See Docs/Manual/VISIR-2_userManual.html for further details.')
    exit(-1)


import warnings
from matplotlib import MatplotlibDeprecationWarning
import munch
import numpy as np
import yaml

from Utilita.ProjectorClass import ProjectorClass


try:
    from Utilita.PlotProjectorClass import PlotProjectorClass
except ModuleNotFoundError as e:
    print(f'[ERROR] {str(e)}. Check that visir-venv is set as your virtual environment.')
    exit(-1)

from Utilita.console_logger import block_print, myprint, subblock_print
from Utilita.logging_utils import (initialize_logging, save_namelist, save_console_out,
                                  find_logged_tracce_namelist, log_forcing_sources)
from Utilita.product_log import job_epilogue, log_job_start, record_product_dir
from Utilita.read_namelists import read_namelist, report_namelist_error
from Utilita.utils import prompt_jobNames, parse_job_arg, str2datetime
from _e_Visualizzazioni.netCDF_generator import makeNetCDF, forcing_was_used
from _e_Visualizzazioni.Profile import profilePlot
from _e_Visualizzazioni.mapPlot import *
from _e_Visualizzazioni.mapBase import (init_Mercator_ax, plot_map, plot_domain_hatch,
                                        local_shoreline, forbidden_area_geometries,
                                        plot_forbidden_area, forbidden_legend_handle)
from _e_Visualizzazioni.envFieldGif import make_env_field_gif
from _e_Visualizzazioni.envFieldCore import parse_gif_times
from _e_Visualizzazioni.bundles import MAIN as months_bundle
from _e_Visualizzazioni.selectTracks import filterSolutions
from Utilita.pathDefinition import get_path
from _d_Tracce.voyageplan import read_voyageplan
from _e_Visualizzazioni.isolines import get_isoline_step, plot_isolines
from _e_Visualizzazioni.horizons import compute_horizons, draw_horizon_box
import glob
from Utilita.GraphicUtils import *


@job_epilogue
def MAIN(jobName='', inDir=None):
    initialize_logging()
    # ignore MatplotlibDeprecationWarning caused by matplotlib inner function
    warnings.filterwarnings('ignore')
    # warnings.filterwarnings(action='ignore', category=MatplotlibDeprecationWarning, module='matplotlib')
    try:
        if jobName == '':
            user_choice, sorted_namelists = prompt_jobNames('Visualizzazioni')

            if user_choice == -1:
                return

            jobName = sorted_namelists[user_choice]

        log_job_start('Visualizzazioni', jobName)

        namelist = read_namelist(jobName, 'Visualizzazioni')
    except Exception as e:
        return report_namelist_error(e, jobName, 'Visualizzazioni')

    if inDir is not None:
        namelist.inputFolder = inDir

    rDir = get_path('Tracce', namelist.inputFolder)

    voyageplan_list = []
    voyageplan_folders = []
    solutions_list = []

    get_optim_obj = lambda x: 'time' if 'time_' in x else ('CO2t' if 'CO2t_' in x else 'dist')

    for root, dirs, files in os.walk(rDir):
        for file in files:
            if 'voyageplan.json' in file:
                voyageplan_list = voyageplan_list + ['/'.join((root, file))]
                voyageplan_folders = voyageplan_folders + [root]
            elif 'Solutions.csv' in file:
                solutions_list = solutions_list + ['/'.join((root, file))]

    voyageplan_folders = list(dict.fromkeys(voyageplan_folders))

    if len(voyageplan_folders) == 0:
        eprint(f'No voyageplan found in {rDir}*')
        return

    nfolders = len(voyageplan_folders)

    # repo-relative: the absolute path is a Dropbox-rooted mouthful and the part
    # that identifies the run starts at __product/
    rDir_short = rDir.split('__product/')[-1] if '__product/' in rDir else rDir
    subblock_print(f'Reading Tracce products from __product/{rDir_short}')
    subblock_print(f'  {nfolders} route folder(s), {len(voyageplan_list)} voyageplan(s), '
                   f'{len(solutions_list)} Solutions.csv')

    outDir = rDir.replace('/_d_Tracce/', '/_e_Visualizzazioni/')
    # create Visualizzazioni folder
    os.makedirs(outDir, exist_ok=True)
    record_product_dir(outDir)

    campi_namelist_dict, tracce_namelist_dict = {}, {}
    extended_graph_name, graph_limits = '', []
    # The Grafi namelist's own job name, captured alongside `extended_graph_name` below.
    # `gname` inside the loop is per-folder; this is the one the whole run is drawn from.
    graph_job_name = ''

    # log namelists
    for idx_folder, folder in enumerate(voyageplan_folders):
        try:
            campi_namelist_path = '/'.join((folder, '_namelist_Campi.yaml'))
            pesi_namelist_path = '/'.join((folder, '_namelist_Pesi.yaml'))
            tracce_namelist_path = find_logged_tracce_namelist(folder)

            campi_namelist, tracce_namelist = None, None

            if os.path.exists(campi_namelist_path):
                cnamelist = munch.munchify(yaml.load(open(campi_namelist_path, encoding='utf-8').read(), Loader=yaml.BaseLoader))
                campi_namelist = read_namelist(None, 'Campi', logged_namelist=cnamelist)
            else:
                myWprint(f'Error reading campi namelist, not found: {campi_namelist_path}')

            if os.path.exists(tracce_namelist_path):
                tnamelist = munch.munchify(yaml.load(open(tracce_namelist_path, encoding='utf-8').read(), Loader=yaml.BaseLoader))
                tracce_namelist = read_namelist(None, 'Tracce', logged_namelist=tnamelist)
            elif os.path.exists(pesi_namelist_path):
                tnamelist = munch.munchify(yaml.load(open(pesi_namelist_path, encoding='utf-8').read(), Loader=yaml.BaseLoader))
                tracce_namelist = read_namelist(None, 'Pesi', logged_namelist=tnamelist)
            else:
                myWprint(f'Error reading tracce namelist, not found: {tracce_namelist_path}')

            campi_namelist_dict[folder] = campi_namelist
            tracce_namelist_dict[folder] = tracce_namelist
            log_forcing_sources(campi_namelist, idx_folder + 1, nfolders)
            gname = campi_namelist.get('graph', '')
            gname = gname if len(gname) > 0 else tracce_namelist.get('graph', '')

            if len(gname) == 0:
                raise Exception('Unable to read graph name from logged namelists. Exit.')

            graph_job_name = gname if len(graph_job_name) == 0 else graph_job_name
            extended_graph_name, graph_limits, _ = get_extended_graph_name(gname, return_graph_limits=True) if len(extended_graph_name) == 0 else (extended_graph_name, graph_limits, '')
            outFolder = folder.replace('/_d_Tracce/', '/_e_Visualizzazioni/')
            os.makedirs(outFolder, exist_ok=True)
            save_namelist({'Grafi': campi_namelist.graph, 'Visualizzazioni': jobName},
                          extended_graph_name, visualizzazioni_outdir=outFolder,
                          tracce_namelist_path=tracce_namelist_path, pesi_namelist_path=pesi_namelist_path,
                          campi_namelist_path=campi_namelist_path)
        except Exception as e:
            myWprint(f'Error logging namelists for folder: {folder}\n{str(e)}')#\n\t\t\t{str(e)}')
            continue

    # The run's own namelist, logged before any figure is drawn.
    try:
        save_namelist({'Visualizzazioni': jobName}, extended_graph_name, visualizzazioni_outdir=outDir)
    except Exception as e:
        myWprint(f'Error saving namelist:\n{str(e)}')

    # todo change in x/ylims and provide via namelist as mandatory with maps
    xlm_graph, ylm_graph = (110, 260), (13.9, 62.1)
    xlm_graph, ylm_graph = (169, -170), (29, 41)  # zoomed in dateline
    xlm_graph = (graph_limits[0]-1, graph_limits[1]+1)
    ylm_graph = (graph_limits[2]-1, graph_limits[3]+1)
    # print('X')
    # print(xlm_graph)
    # print('Y')
    # print(ylm_graph)
    # xlm_graph, ylm_graph = (5, 10), (40, 45) # tyrr
    # xlm_graph, ylm_graph = (21, 29), (35, 39) # aegean
    # xlm_graph, ylm_graph = (-7, 4), (33, 40) # aegean

    xlm_graph = list(xlm_graph)
    if xlm_graph[0] > xlm_graph[1] and np.prod(xlm_graph) < 0:
        xlm_graph[1] = xlm_graph[1] % 180 + 180

    plot_proj = PlotProjectorClass(clon=xlm_graph[0]-1)

    proj_in = plot_proj.get_projection_in()
    proj_out = plot_proj.get_projection_out()
    proj_param = dict(transform=proj_in)

    projector = ProjectorClass(lon_0=xlm_graph[0] - 1)

    colors = {'CO2t': 'g', 'time': 'r', 'dist': 'DodgerBlue'}
    linestyle_dict = {'CO2t': 'solid', 'time': 'dashed', 'dist': 'dotted'}

    # Current-field renderer/style, shared by the gif-like frames and the shell map so the
    # two look alike (see _e_Visualizzazioni/envFieldStyle.py for the presets and knobs).
    # shell_style, when given, overrides it for the shell map only.
    current_style = namelist.mapOptions.get('current_style', '') or 'particles-long'
    shell_style = namelist.mapOptions.get('shell_style', '') or current_style

    if any(namelist.mapOptions.values()):
        bbox = (xlm_graph[0], xlm_graph[1], ylm_graph[0], ylm_graph[1])
        shoreline = load_shoreline_shapefile(namelist.mapOptions.shoreline_path, as_shape=True, projection_in=proj_in,
                                   other_params=dict(fc='antiquewhite', ec='k', zorder=5))
        # Clip the (global, 10m) shoreline to the map extent ONCE. Cartopy projects a
        # feature's geometry in full at first draw, so the unclipped shapefile costs ~35 s on
        # whichever figure happens to be drawn first -- which is why the bundle plot looked
        # so much slower than the isolines that followed it. See mapBase.local_shoreline.
        shoreline = local_shoreline(shoreline, bbox)

        # Forbidden areas, resolved ONCE for the whole run, exactly like the shoreline above.
        # The polygons are why a route bends or a bundle has a hole in it, so every map has to
        # show them -- and reading them here rather than per figure is what makes a
        # declared-but-missing shapefile warn once instead of once per figure and once per gif
        # frame per worker. An empty list (key blank or absent, e.g. Tyrrhenian.yaml) draws
        # nothing and says nothing.
        # Read from __namelist/_a_Grafi/, the same source `plot_graph_utils.graph_show` uses --
        # NOT the logged copy in the product folder. A namelist edited after the graph was
        # built therefore shows the new polygon over the old pruning; the logged copy is
        # per-folder while this resolution is per-run, and diverging from the graph plot would
        # be the worse trade.
        forbidden_geoms = []
        # An empty name means every logging iteration above failed; asking read_namelist for
        # '' raises NamelistNotFoundError with a 'did you mean' list of every graph on disk --
        # a warning about a forbidden area the user never declared.
        if graph_job_name:
            try:
                forbidden_geoms = forbidden_area_geometries(read_namelist(graph_job_name, 'Grafi'))
            except Exception as e:
                # The run already needs this file (logging_utils copies it above), but losing
                # every figure over an optional layer would be the wrong trade.
                myWprint(f'Could not read the Grafi namelist {graph_job_name!r}, so no forbidden '
                         f'area can be drawn:\n\t\t\t{str(e)}')
        if forbidden_geoms:
            subblock_print(f'{len(forbidden_geoms)} forbidden area polygon(s) will be drawn '
                           f'on every map')

        if namelist.mapOptions.bundle_flag:
            block_print('Bundle plot')
            fig, ax, gl = init_Mercator_ax(*bbox, figsize=(7, 9))

            for idx_folder, folder in enumerate(voyageplan_folders):
                try:
                    if nfolders > 1:
                        subblock_print(f'Plotting route {idx_folder + 1}/{nfolders}...')
                    voyageplans = glob.glob(folder + '/*voyageplan.json')
                    for voyageplan in voyageplans:
                        voyageInfos = read_voyageplan(voyageplan)
                        # optim_obj = voyageplan.split('/')[-1].split('_')[0]
                        optim_obj = get_optim_obj(voyageplan)

                        # zorder 5 is the layer mapPlot.py:41-46 assigns to routes; explicit
                        # here so the forbidden-area wash (4) cannot cover them.
                        ax.plot(voyageInfos['lon'], voyageInfos['lat'], c=colors[optim_obj],
                                linestyle=linestyle_dict[optim_obj], zorder=5, transform=proj_in)
                        ax.scatter(voyageInfos['lon'][0], voyageInfos['lat'][0], color='yellow', edgecolor='k',
                                   marker='*', s=500, zorder=10, transform=proj_in)
                except Exception as e:
                    eprint(f'Error adding to Bundle plot routes in folder: {folder}\n\t\t\t{str(e)}')
                    pass

            xmin, xmax, ymin, ymax = xlm_graph[0], xlm_graph[1], ylm_graph[0], ylm_graph[1]
            try:
                plot_map(bbox, ax=ax, shoreline=shoreline)
            except Exception as e:
                eprint(f'Error plotting land in bundle plot:\n\t\t\t{str(e)}')
                pass

            forbidden_drawn = plot_forbidden_area(forbidden_geoms, ax)

            plt_title = namelist.title+' ' if len(namelist.title) > 0 else ''
            plt_title = f'{plt_title}({len(voyageplan_folders)} routes)'

            plt.title(plt_title, fontsize=26)

            # set_equirect_proj(ax, (ymin, ymax))

            # legend what was DRAWN: a swatch for a shapefile that turned out to be missing
            # would be worse than no swatch at all.
            handles = route_legend_handles(colors, linestyle_dict)
            if forbidden_drawn:
                handles = handles + [forbidden_legend_handle()]
            ax.legend(handles=handles, fontsize=16, loc='upper right')

            plt.tight_layout()

            plt.savefig(outDir + '/bundle.png')
            plt.close()

            try:
                # try:
                months_bundle(voyageplan_folders, namelist.title, shoreline, plot_limits=[xmin, xmax, ymin, ymax], outDir=outDir, proj_param_dict=proj_param, projection=proj_out, projector=projector, forbidden=forbidden_geoms)
                # except:
                months_bundle(voyageplan_folders, namelist.title, shoreline, plot_limits=[xmin, xmax, ymin, ymax], outDir=outDir, opt_obj='time', proj_param_dict=proj_param, projection=proj_out, projector=projector, forbidden=forbidden_geoms)

            except Exception as e:
                eprint(f'Error in Bundle plot with months:\n\t\t\t{str(e)}')
                plt.close()
            pass

        if namelist.mapOptions.isolines:
            block_print('Isoline plot')
            for idx_folder, folder in enumerate(voyageplan_folders):
                try:
                    if nfolders > 1:
                        subblock_print(f'Isoline plot {idx_folder + 1}/{nfolders}...')
                    fig, ax, gl = init_Mercator_ax(*bbox, figsize=(7, 9))
                    optim_objs = []
                    voyageplans = glob.glob(folder + '/*voyageplan.json')
                    for voyageplan in voyageplans:
                        try:
                            voyageInfos = read_voyageplan(voyageplan)
                            # optim_objs = optim_objs + [voyageplan.split('/')[-1].split('_')[0]]
                            optim_objs = optim_objs + [get_optim_obj(voyageplan)]

                            # zorder 5, as in the bundle and shell maps, so the
                            # forbidden-area wash (4) stays behind the routes.
                            ax.plot(voyageInfos['lon'], voyageInfos['lat'], c=colors[optim_objs[-1]],
                                    linestyle=linestyle_dict[optim_objs[-1]], zorder=5, transform=proj_in)
                            ax.scatter(voyageInfos['lon'][0], voyageInfos['lat'][0], color='yellow', edgecolor='k',
                                       marker='*', s=500, zorder=10, transform=proj_in)
                        except Exception as e:
                            eprint(f'Error plotting voyageplan in isoline plot: voyageplan_path = {voyageplan}\n\t\t\tError: {str(e)}')
                        pass

                    try:
                        isoTable = pd.read_csv(folder.replace('/_e_Visualizzazioni/', '/_d_Tracce/') + '/IsolinesTable.csv')
                        for optim_obj in optim_objs:
                            iso_step = get_isoline_step(isoTable, optim_obj)
                            plot_isolines(ax, isoTable, optim_obj, step=iso_step, transform=proj_in)
                    except Exception as e:
                        raise Exception(f'Error plotting isolines in isoline plot:\n\t\t\t{str(e)}')

                    try:
                        plot_map(bbox, ax=ax, shoreline=shoreline)
                    except Exception as e:
                        eprint(f'Error plotting land in isoline plot:\n\t\t\t{str(e)}')
                        pass

                    handles = route_legend_handles(colors, linestyle_dict)
                    if plot_forbidden_area(forbidden_geoms, ax):
                        handles = handles + [forbidden_legend_handle()]
                    ax.legend(handles=handles, fontsize=16, loc='upper right')

                    # The isochrone labels are hours from departure, so a horizon quoted the
                    # same way is directly comparable with them. Only drawn when the route
                    # really outlived a horizon -- see horizons.compute_horizons.
                    iso_horizons = compute_horizons(folder, campi_namelist_dict.get(folder),
                                                    tracce_namelist_dict.get(folder))
                    if iso_horizons is not None and iso_horizons.exceeded:
                        draw_horizon_box(ax, iso_horizons)

                    plt.title(namelist.title, fontsize=26)
                    plt.tight_layout()

                    out_isolines = folder.replace('/_d_Tracce/', '/_e_Visualizzazioni/')
                    os.makedirs(out_isolines, exist_ok=True)

                    plt.savefig(out_isolines + '/Isolines.png')
                    plt.close()
                except Exception as e:
                    eprint(f'Error in Isoline plot for routes in folder: {folder}\n\t\t\t{str(e)}')
                    plt.close()
                    continue

        for envF in ['current', 'wave', 'wind']:
            mapPlot_dict = {
                'current': {'current': 1, 'wave': 0, 'wind': 0},
                'wave': {'current': 0, 'wave': 1, 'wind': 0},
                'wind': {'current': 0, 'wave': 0, 'wind': 1}
            }

            if namelist.mapOptions[envF]:
                block_print(f'Map plot {envF}')
                for idx_folder, folder in enumerate(voyageplan_folders):
                    try:
                        if nfolders > 1:
                            subblock_print(f'Map plot {envF} {idx_folder+1}/{nfolders}...')
                        # campi_namelist_path = '/'.join((folder, '_namelist_Campi.yaml'))
                        #
                        # cnamelist = munch.munchify(yaml.load(open(campi_namelist_path).read(), Loader=yaml.BaseLoader))
                        # campi_namelist = read_namelist(None, 'Campi', logged_namelist=cnamelist)
                        # A route computed without this forcing has no b-time-<field> in
                        # Solutions.csv, so makeNetCDF declines to build its shell. Asking
                        # for the map anyway used to yield an [Errno 2] on the .nc that was
                        # never written plus a field-less, misleading <field>_map.png.
                        if not forcing_was_used(folder, envF):
                            subblock_print(f'route was computed without {envF} forcing '
                                           f'-- skipping its map and gif.')
                            continue

                        campi_namelist = campi_namelist_dict[folder]

                        wave_file = campi_namelist.forcing_fileNames.wave
                        curr_file = campi_namelist.forcing_fileNames.current
                        wind_file = campi_namelist.forcing_fileNames.wind
                        # The forcing this field is drawn from, for BOTH the shell and the
                        # gif: they must be handed the same file or they would disagree.
                        env_files = {'current': curr_file, 'wave': wave_file, 'wind': wind_file}
                        var_names = campi_namelist.forcing_varNames

                        # shell-like plot (skips netCDF creation if the .nc already exists)
                        makeNetCDF(folder, wave_flag=mapPlot_dict[envF]['wave'], curr_flag=mapPlot_dict[envF]['current'],
                                wind_flag=mapPlot_dict[envF]['wind'],
                                wave_file=wave_file, curr_file=curr_file, wind_file=wind_file, proj_param_dict=proj_param,
                                coord_converter=projector.wgs2mercator, var_names=var_names)
                        fig, ax, gl = init_Mercator_ax(*bbox, figsize=(10, 7))

                        plot_domain_hatch(bbox, ax, hatch='//', edgecolor='lightgray', facecolor='none', linewidth=0.0, alpha=1, zorder=2)

                        envFieldPlot(folder, ax=ax, wave=mapPlot_dict[envF]['wave'], curr=mapPlot_dict[envF]['current'],
                                        wind=mapPlot_dict[envF]['wind'], transform=proj_in,
                                        shell_style=shell_style)

                        voyageplans = glob.glob(folder + '/*voyageplan.json')
                        for voyageplan in voyageplans:
                            voyageInfos = read_voyageplan(voyageplan)
                            # optim_obj = voyageplan.split('/')[-1].split('_')[0]
                            optim_obj = get_optim_obj(voyageplan)
                            ax.plot(voyageInfos['lon'], voyageInfos['lat'], c=colors[optim_obj],
                                    linestyle=linestyle_dict[optim_obj], zorder=5, transform=proj_in)
                            ax.scatter(voyageInfos['lon'][0], voyageInfos['lat'][0], color='yellow', edgecolor='k',
                                    marker='*', s=500, zorder=10, transform=proj_in)

                        plot_map(bbox, ax=ax, shoreline=shoreline)

                        handles = route_legend_handles(colors, linestyle_dict)
                        if plot_forbidden_area(forbidden_geoms, ax):
                            handles = handles + [forbidden_legend_handle()]
                        ax.legend(handles=handles, fontsize=16, loc='upper right')

                        # This field's own coverage against Ntau x Dtau, shared with its gif
                        # below so the two figures cannot state different horizons.
                        field_horizons = compute_horizons(folder, campi_namelist,
                                                          tracce_namelist_dict.get(folder),
                                                          field=envF)
                        if field_horizons is not None and field_horizons.exceeded:
                            draw_horizon_box(ax, field_horizons)

                        plt.title(namelist.title, fontsize=26)
                        # set_equirect_proj(ax, (ymin, ymax))
                        plt.tight_layout()

                        out_map = folder.replace('/_d_Tracce/', '/_e_Visualizzazioni/')
                        os.makedirs(out_map, exist_ok=True)

                        plt.savefig(out_map + '/shell_%s_map.png' % envF)
                        plt.close()

                        # gif-like plots: raw env field at successive times along the route
                        # (least-CO2 as reference clock). Additive, runs after the shell plot.
                        if int(namelist.mapOptions.get('gif', 0)):
                            try:
                                gif_times = parse_gif_times(namelist.mapOptions.get('gif_times', ''))
                                make_env_field_gif(folder, envF, bbox, shoreline, colors=colors,
                                                   linestyle_dict=linestyle_dict, transform=proj_in,
                                                   times=gif_times, title=namelist.title,
                                                   stream_kw=current_style,
                                                   src_file=env_files[envF], var_names=var_names,
                                                   forbidden=forbidden_geoms,
                                                   horizons=field_horizons)
                            except Exception as e:
                                eprint(f'Error in {envF} gif-like plot for folder: {folder}\n\t\t\t{str(e)}')
                                plt.close()
                    except Exception as e:
                        eprint(f'Error in Map plot for routes in folder: {folder}\n\t\t\t{str(e)}')
                        plt.close()
                        continue

    if any(namelist.linechartOptions.values()):
        block_print('Linechart')
        xVar, xVarString = namelist.linechartOptions.xVar, namelist.linechartOptions.xVar


        for folder in voyageplan_folders:
            yVar_list = namelist.linechartOptions.yVar
            yVar_list = yVar_list if isinstance(yVar_list, list) else [yVar_list]
            vessel = tracce_namelist_dict[folder].vessel if folder in tracce_namelist_dict else None
            # todo if logged namelist do not exists maybe read vessel from dist_log.yaml['Vessel']['name']
            for yVar in yVar_list:
                try:
                    voyageplans = glob.glob(folder + '/*voyageplan.json')

                    fig, ax = plt.subplots(figsize=(10, 7))
                    # plt.figure(figsize=(10, 7))
                    ax.grid(':')

                    for voyage in voyageplans:
                        voyageInfos = read_voyageplan(voyage)
                        try:
                            profilePlot(voyageInfos[xVar], voyageInfos[yVar], yVar, xVarString, yVar,
                                    optim_obj=get_optim_obj(voyage), vessel=vessel)
                        except Exception:
                            pass

                    # Horizons, drawn only when the route really outlived one: the same
                    # text box the maps carry, on either x axis. Kept outside the
                    # `except Exception: pass` around profilePlot above, so a fault here is
                    # not swallowed.
                    lc_horizons = compute_horizons(folder, campi_namelist_dict.get(folder),
                                                   tracce_namelist_dict.get(folder))
                    if lc_horizons is not None and lc_horizons.exceeded:
                        draw_horizon_box(fig.axes[0], lc_horizons)

                    # legend ordered: least distance, least time, least CO2 (on the top panel)
                    fig.axes[0].legend(handles=route_legend_handles(), fontsize=16, loc='best')

                    ax.set_title(namelist.title, fontsize=26)
                    plt.tight_layout()

                    out_lineChart = folder.replace('/_d_Tracce/', '/_e_Visualizzazioni/')
                    os.makedirs(out_lineChart, exist_ok=True)

                    plt.savefig(out_lineChart + '/linechart_%s_%s.png' % (yVar, xVar))
                    plt.close()
                except Exception as e:
                    eprint(f'Error in Linechart for routes in folder: {folder}\n\t\t\t{str(e)}')
                    plt.close()
                    continue

    if any(namelist.scatterOptions.values()):
        block_print('Scatter plot')

        if len(solutions_list) == 0:
            eprint(f'No Solutions.csv file found in {rDir}*')
        else:
            xVar, yVar, cVar = namelist.scatterOptions.xVar, namelist.scatterOptions.yVar, namelist.scatterOptions.cVar
            df = pd.DataFrame()
            try:
                for solution in solutions_list:
                    df = pd.concat((df,pd.read_csv(solution)))

                df = filterSolutions(df, namelist.filters)
                if xVar == 'depDateTime' or yVar == 'depDateTime' or cVar == 'depDateTime':
                    try:
                        df.loc[:, 'depDateTime'] = df.depDateTime.apply(lambda x: str2datetime(x.replace('_', '')+'0000'))
                    except Exception:
                        df.loc[:, 'depDateTime'] = df.depDateTime.apply(lambda x: str2datetime(x))

                try:
                    fig, ax = plt.subplots(figsize=(10, 7))
                    clim = get_scatter_clim(cVar)
                    extra_params = dict(vmin=clim[0], vmax=clim[1], ax=ax) if clim is not None else dict(ax=ax)
                    for col in [xVar, yVar, cVar]:
                        # dCO2t -> -dCO2t and dDuration -> -dDuration
                        tmp_col = df.loc[:, col]
                        df.loc[:, col] = -tmp_col if col in ['dCO2t', 'dDuration'] else tmp_col

                    df.plot.scatter(x=xVar, y=yVar, c=cVar, cmap=get_scatter_cmap(cVar), edgecolor='lightgray', **extra_params)
                except ValueError:
                    plt.close()
                    fig, ax = plt.subplots(figsize=(13, 7))
                    c_values = df[cVar].unique().tolist()
                    c_values.sort()
                    c_values = c_values if len(c_values) > 1 else np.round([c_values[0] * .5] + c_values + [c_values[0] * 1.5], 1).tolist()
                    c_map = color_range(len(c_values))
                    color = [c_map[c_values.index(x)] for x in df[cVar]]
                    x = df[xVar].values
                    y = df[yVar].values
                    plt.scatter(x, y, c=color)
                    plt.xlabel(get_scatter_label(xVar)).set_size(22)
                    plt.ylabel(get_scatter_label(yVar)).set_size(22)
                    add_colorbar(c_map, c_values, get_scatter_label(cVar))
                    ax.tick_params(axis='both', labelsize=18)

                f = plt.gcf()
                # get colorbar axis
                cax = list(filter(lambda x: 'colorbar' in x._label, f.get_axes()))[0]
                cax.set_ylabel(get_scatter_label(cVar), fontsize=21, rotation=-90, labelpad=26)
                ax.set_xlabel(get_scatter_label(xVar), fontsize=22)
                ax.set_ylabel(get_scatter_label(yVar), fontsize=22)
                ax.grid(':')

                plt_title = namelist.title + ' ' if len(namelist.title) > 0 else ''
                plt_title = f'{plt_title}({len(df)} routes)'

                plt.title(plt_title, fontsize=26)
                ax.tick_params(axis='both', labelsize=18)
                plt.savefig(outDir + '/scatter_%s_%s_%s.png' % (xVar, yVar, cVar))
                plt.close()
            except Exception as e:
                eprint(f'Error in Scatter plot:\n\t\t\t{str(e)}')
                plt.close()

    try:
        save_console_out({'Visualizzazioni': jobName}, extended_graph_name, visualizzazioni_outdir=outDir)
    except Exception as e:
        myWprint(f'Error during logging:\n{str(e)}')

    return


if __name__ == '__main__':
    # D.2: --job NAMELIST   → run that namelist non-interactively
    #       --in-dir PATH   → optional inDir override (MAIN already accepts it)
    #       (no flag)       → fall back to prompt_jobNames (legacy flow)
    job, ns = parse_job_arg(
        'Visualizzazioni',
        extra_args=[{'flags': ['--in-dir'], 'dest': 'inDir', 'default': None,
                     'help': 'override the inDir parameter (passes through to MAIN).'}],
    )
    sys.exit(MAIN(jobName=job, inDir=ns.inDir) or 0)