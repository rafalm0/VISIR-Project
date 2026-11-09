"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

try:
    from Utilita.PlotProjectorClass import PlotProjectorClass
except ModuleNotFoundError as e:
    print(f'[ERROR] {str(e)}. Check that visir-venv is set as your virtual environment.')
    exit(-1)

from _e_Visualizzazioni.plot_graph_utils import graph_show

if __name__ == "__main__":

    graph_show('adri_mCd_TKIT_lowres',
               plot_bathy=False,
               plot_coast=True,
               plot_nodes=True,
               plot_edges=False,
               plot_forbidden=True,  # drawn whenever the Grafi namelist declares one
               plot_least_distance=False,  # first dist_*_voyageplan.json found under
               # __product/_d_Tracce/<extended_graph_name>/, warns if there is none
               legend=True,  # one entry per layer actually drawn
               save_plot=False)
