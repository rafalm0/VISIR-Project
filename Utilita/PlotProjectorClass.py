"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import cartopy.crs as ccrs

class PlotProjectorClass:
    # Class used only in _e_Visualizzazioni module
    projection_in = None
    projection_out = None

    def __init__(self, clon=0):
        self.projection_in = ccrs.PlateCarree()  # lat,lon in input
        self.projection_out = ccrs.Mercator(central_longitude=clon)  # y,x in output

    def get_projection_in(self):
        return self.projection_in

    def get_projection_out(self):
        return self.projection_out