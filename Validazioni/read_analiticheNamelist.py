"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

from Utilita.pathDefinition import get_path
from Utilita.read_namelists import (_load_yaml_with_helpful_errors,
                                    check_ISO8601,
                                    get_namelist_with_extension,
                                    makeForcingString)


def read_namelist(file_name):
    # Route through the shared helpers so a missing/broken Analitiche namelist
    # gets the same NamelistNotFoundError / NamelistParseError as every other
    # module instead of a raw open() traceback.
    namelist_path, _ = get_namelist_with_extension(get_path('namelist'),
                                                   'Analitiche', file_name)
    namelist = _load_yaml_with_helpful_errors(namelist_path)
    namelist.run = str(namelist.run)
    namelist.graph = str(namelist.graph)
    namelist.vessel = str(namelist.vessel)
    namelist.timeGrid.Dtau = float(namelist.timeGrid.Dtau)
    namelist.start_coords = [float(namelist.coords.start_lat)] + [float(namelist.coords.start_lon)]
    namelist.arrival_coords = [float(namelist.coords.end_lat)] + [float(namelist.coords.end_lon)]
    # The slice below blindly drops the last character assuming it is 'Z',
    # so a malformed depDate would silently corrupt the analytic benchmark.
    check_ISO8601(namelist.depDate, 'depDate')
    namelist.depDate = namelist.depDate[0:-1]
    namelist.Sint = int(namelist.Sint)
    namelist.Tdep = int(namelist.Tdep)
    namelist.forcing.current = int(namelist.forcing.current)
    namelist.forcing.wave = int(namelist.forcing.wave)
    namelist.forcing.stokes = 0
    namelist.forcing.wind = int(namelist.forcing.wind)
    namelist.forcing.leeway = 0
    namelist.forcing.string = makeForcingString(namelist.forcing)
    namelist.timeGrid.Ntau = int(namelist.timeGrid.Ntau)
    namelist.opt_routine = int(namelist.opt_routine)
    namelist.anlt_flag = int(namelist.anlt_flag)
    namelist.profiling = int(namelist.profiling)
    namelist.power_levels.chi_values = 1
    namelist.delay = 0
    namelist.EST = float(namelist.EST) if 'EST' in namelist else 1

    return namelist
