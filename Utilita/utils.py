"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import dicttoxml
from xml.dom.minidom import parseString
import json
import numpy as np
import os
import datetime

import yaml

from Utilita.console_logger import eprint
from Utilita.read_namelists import list_jobNames, namelist_dir_for
from _a_Grafi.utils_Grafi import get_extended_graph_name
from Utilita.pathDefinition import get_path

from shapely.geometry import Polygon, MultiPolygon



def project_polygon_coords(polygon, project_function):

    # null/empty geometries (e.g. an empty feature left over in a shapefile) are left untouched
    if polygon is None or polygon.is_empty:
        return polygon

    if polygon.geom_type == "Polygon":
        new_exterior = [project_function(x, y) for x, y in polygon.exterior.coords]
        new_interiors = [
            [project_function(x, y) for x, y in interior.coords]
            for interior in polygon.interiors
        ]
        return Polygon(new_exterior, new_interiors)

    # Handle MultiPolygons
    elif polygon.geom_type == "MultiPolygon":
        return MultiPolygon([project_polygon_coords(part, project_function) for part in polygon.geoms])

    else:
        return polygon  # leave untouched if not polygon


def get_graph_geometry_from_route_orientation(mean_lat, invDP, nu, route_orientation):
    """
        route_orientation = 'WE' | 'NS'

        from gdrive file:
            "nu_invDx (evoluted from TITS paper).xlsx"
    """

    if route_orientation not in ['WE', 'NS']:
        raise Exception(f'[ERROR] Parameter route_orientation must be in ["WE", "NS"]. Provided value is: "{route_orientation}"')

    cossq = np.cos(np.pi/180 * mean_lat)**2

    DPfracDx = np.sqrt(1 + cossq * nu**2) if route_orientation == 'WE' else np.sqrt(cossq + nu**2)
    invDx = invDP * DPfracDx
    invDx_label = int(np.round(invDx, 0))
    return nu, invDx, invDx_label


# mean_lat = 24
# invDp = .5
# nu = 2
# namelist_path = '/Users/msalinas/Dropbox (CMCC)/myData/code/visir2_readonly_test/__namelist/_a_Grafi/pacificN.yaml'


def replace_nan(in_list, val_to_put=0):
    """
    replace nans in `in_list` with `value_to_put`

    Params:
        in_list: array-like
            Can be a list, list of lists, np.array...

        val_to_put: float (optional)
            value that will replace nans. Default is 0
    used for remaining nans after SOL.
    """
    npinl = np.array(in_list)
    npinl[np.isnan(npinl)] = val_to_put
    return npinl


def prompt_jobNames(module_name):

    namelist_dir_path = namelist_dir_for(module_name) + '/'
    # Single source of truth with the "did you mean" hint in
    # Utilita/read_namelists.py, so the picker and the error message can never
    # disagree about what counts as an available job.
    namelists = list_jobNames(module_name)
    if len(namelists) == 0:
        print(f'No namelist in\n{namelist_dir_path}\nQuit.')
        return -1, []

    max_idx_namelists = len(namelists) - 1
    # Print as list
    print(f'Choose an option from the list below\nor type Q to quit.')
    print('======================================')
    print(f'n.\t| {module_name} namelist')
    print('--------------------')
    for i, fname in enumerate(namelists):
        print(f'{i}.\t| {fname}')
    print('======================================')

    # Wait for user choice
    user_input = ''
    choosen = False
    while str(user_input).lower() != 'q' and not choosen:
        user_input = input(f"Type a number in [0, {max_idx_namelists}], or Q to quit: ")
        try:
            user_input = int(user_input)
            choosen = 0 <= user_input <= max_idx_namelists
        except Exception:
            #user input is not an int
            pass

    # Return the (choosen option, namelist list). choosen option is -1 to quit
    user_input = user_input if str(user_input).lower() != 'q' else -1
    return user_input, namelists


def parse_job_arg(module_name, extra_args=None, argv=None):
    """Parse the `--job` CLI flag for a `MAIN_<module>.py` entry point (D.2).

    Returns
    -------
    (job_name, ns)
        `job_name` — the value of `--job` (or `-j`) or the empty string if
        the flag wasn't passed. The empty string preserves the historical
        behaviour: `Main(jobName='')` falls back to the `prompt_jobNames`
        interactive picker.
        `ns` — the full `argparse.Namespace`, so callers that register
        extra options (e.g. `--vessel`, `--date` for MAIN_Tracce) can
        still read them.

    Parameters
    ----------
    module_name : str
        VISIR module label, e.g. `'Grafi'`, `'Pesi'`, used only in the
        argparse description so `--help` is self-documenting.
    extra_args : list[dict] | None
        Optional list of additional argparse arguments to register, each
        a dict of `add_argument` kwargs that also includes a key
        `'flags'` listing the option strings. Example::

            extra_args=[{'flags': ['--vessel'], 'default': None,
                         'help': 'override the vessel namelist'}]

    argv : list[str] | None
        Override argv (used by tests). If None, argparse reads `sys.argv`.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog=f'MAIN_{module_name}',
        description=(f'VISIR-2 {module_name} pipeline entry point. '
                     f'If --job is omitted, the interactive prompt is shown.'),
    )
    parser.add_argument(
        '-j', '--job',
        default='',
        help=(f'Namelist job name (basename, no .yaml extension) under '
              f'__namelist/<{module_name}>/. Default: prompt interactively.'),
    )
    for spec in extra_args or []:
        flags = list(spec['flags'])
        kwargs = {k: v for k, v in spec.items() if k != 'flags'}
        parser.add_argument(*flags, **kwargs)

    ns = parser.parse_args(argv)
    return ns.job, ns


def rebuild_np_matrix(np_column, nedges, ntimesteps):
    r"""
        Utility function for preprocessing neural network data.
        Parameters
            np_column: np column representing the weight graph (nedges*ntimesteps, 1)
            nedges: number of edges in the graph (number of rows in output)
            ntimesteps: number of timesteps in the graph (number of columns in output)
        Returns
            out_matrix: (nedges, ntimesteps) np nested array representing the weight graph

        Notes
        out_matrix is such that

        \forall ts \in [0, ntimesteps - 1]
            out_matrix[:, ts]
                ==
            np_column[nedges * ts : nedges * (ts + 1)]
                ==
            graph at timestep = ts

        e.g.
        nedges     = 2
        ntimesteps = 3
        np_column = np.array([
         [1],
         [4],
         [2],
         [5],
         [3],
         [6]
         ])

        out_matrix = flatten_np_matrix(np_column)

        print(out_matrix)
        > np.array([
        >     np.array([1, 2, 3]),
        >     np.array([4, 5, 6])
        > ])
        """

    if ntimesteps > 1:
        out_matrix = np_column[:nedges]

        for ts in range(1, ntimesteps):
            out_matrix = np.hstack(
                (out_matrix, np_column[nedges * ts: nedges * (ts + 1)])
            )
        return out_matrix
    else:
        return np_column


def flatten_np_matrix(np_matrix):
    r"""
    Utility function for preprocessing neural network data.
    This function takes in input a nested np array representing the graph weight matrix (nedges, ntimesteps),
    then flattens it to became a column (nedges*ntimesteps, 1),
    where, if out_column is the final output:

    \forall ts \in [0, ntimesteps - 1]
        out_column[nedges * ts : nedges * (ts + 1)]
            ==
        np_matrix[:, ts]
            ==
        graph at timestep = ts

    e.g.

    np_matrix = np.array([
        np.array([1, 2, 3]),
        np.array([4, 5, 6])
    ])

    out_column = flatten_np_matrix(np_matrix)

    print(out_column)

    > np.array([
    > [1],
    > [4],
    > [2],
    > [5],
    > [3],
    > [6]
    > ])
    """
    nedges, ntimesteps = np.shape(np_matrix) if len(np.shape(np_matrix)) > 1 else (np.shape(np_matrix)[0], 0)

    if ntimesteps > 1:
        out_column = np.vstack(
            (np_matrix[:, 0].reshape(-1, 1), np_matrix[:, 1].reshape(-1, 1))
        )
        for ts in range(2, ntimesteps):
            out_column = np.vstack(
                (out_column, np_matrix[:, ts].reshape(-1, 1))
            )
        return out_column
    else:
        return np_matrix.flatten().reshape(-1, 1)

def get_data_dict_from_matrix(data_dict, timestep=-1):
    flatten_mat_dict = {}
    for col in data_dict.keys():
        val = data_dict[col]
        if val is None:
            continue
        # Behaviour-equivalent rewrite of the legacy
        #   np.array(val != 'None').all()
        # guard, which raised a FutureWarning when val was a numeric ndarray
        # (comparing float array to string scalar). Only the string / object
        # dtype path can legitimately contain the sentinel 'None'; numeric
        # data always passes through.
        arr = np.asarray(val)
        if arr.dtype.kind in ('U', 'S', 'O') and (arr == 'None').any():
            continue
        # pass scalar values through unchanged (e.g. draft, trim, days_since_cleaning)
        if np.ndim(val) == 0:
            flatten_mat_dict[col] = val
        else:
            flatten_mat_dict[col] = flatten_np_matrix(val if timestep == -1 else val[:, timestep].reshape(-1, 1)).flatten()
    return flatten_mat_dict


def save_json(data, fileName):
    # https://jsonformatter.curiousconcept.com/
    import simplejson
    with open(fileName, 'w', encoding='utf-8') as outfile:
        simplejson.dump(data, outfile, indent=4, sort_keys=True, ignore_nan=True)

    return


def save_xml(data, fileName):
    # https://codebeautify.org/xmlviewer

    xml_string = dicttoxml.dicttoxml(data)
    dom = parseString(xml_string)
    text_file = open(fileName, "w", encoding='utf-8')
    text_file.write(dom.toprettyxml())
    text_file.close()

    return


def geo_dist(tail_coords, head_coords):  # coords = [lat, lon]

    earth_radius = 3444  # [nmi]
    ya = np.deg2rad(tail_coords[0])
    xa = np.deg2rad(tail_coords[1])
    yb = np.deg2rad(head_coords[0])
    xb = np.deg2rad(head_coords[1])

    myArg = np.cos(ya) * np.cos(yb) * np.cos(xa - xb) + np.sin(ya) * np.sin(yb)

    if abs(myArg) > 1:
        myArg = np.sign(myArg)

    return earth_radius * np.arccos(myArg)


def get_node_ID(graph_name, coords, return_coords=False):  # coords = [lat, lon]
    extended_graph_name = get_extended_graph_name(graph_name)
    graphDir = get_path('graph')
    nodes_coords = np.load(graphDir + '%s/node_location.npz' % extended_graph_name)
    dist_from_nodes = [geo_dist(coords, k) for k in zip(nodes_coords['lat'], nodes_coords['lon'])]

    nid = np.argmin(dist_from_nodes)
    node_id = nodes_coords['node'][nid]
    node_lat, node_lon = nodes_coords['lat'][nid], nodes_coords['lon'][nid]

    if return_coords:
        return node_id, node_lat, node_lon
    else:
        return node_id



def sorted_ls(path):
    mtime = lambda f: os.stat(os.path.join(path, f)).st_mtime

    return list(sorted(os.listdir(path), key=mtime))[::-1]


def str2datetime(timeStr):
    if type(timeStr) == datetime.datetime:
        return timeStr
    timeStr = timeStr.replace('-', '').replace(':', '').replace('Z', '').replace('T', '').replace('H', '')
    indices = [0, 4, 6, 8, 10, 12]
    year, month, day, hour, minute, second = [int(timeStr[i:j]) for i, j in zip(indices, indices[1:] + [None])]

    return datetime.datetime(year, month, day, hour, minute, second)


def check_input_time(folder, dep_date, n_hours, forcing, Sinterp, Dtau_run=1):
    files = [file for file in sorted_ls(folder) if file.endswith('.npz')]
    for file in files:
        try:
            if Dtau_run:
                field, t_start, t_end, Dtau, Sint = file.replace('.npz', '').split('_')
            else:
                field, t_start, t_end, Sint = file.replace('.npz', '').split('_')
                Dtau = 0
        except Exception:
            field = 'None'
        if field == forcing:
            if float(Dtau) - float(Dtau_run) == 0:
                # if Sint == Sinterp:
                if int(Sint.replace('Sint', '')) == int(Sinterp.replace('Sint', '')):
                    if str2datetime(t_start) <= dep_date <= dep_date + datetime.timedelta(
                            hours=n_hours) <= str2datetime(t_end):
                        return '/'.join((folder, file))
    # eprint('No matching file found in %s' % folder)
    return None


def enable_np_warnings():
    np.seterr(all='warn')


def disable_np_warnings():
    np.seterr(all='ignore')


def relative_delta(data, reference):
    disable_np_warnings()

    output = {}
    for key in data.keys():
        if key in reference.keys():
            output['d' + key] = 100 * (data[key] / reference[key] - 1)
        else:
            print('Missing reference value!')
            output[key] = np.nan

    enable_np_warnings()
    return output


def remove_values_from_list(the_list, val):
    return [value for value in the_list if value != val]
