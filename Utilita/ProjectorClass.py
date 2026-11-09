"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import pyproj
import numpy as np


class ProjectorClass:

    wgs84         = pyproj.CRS("EPSG:4326")
    mercator_proj = None
    projector     = None

    def __init__(self, lon_0=0):
        self.mercator_proj = pyproj.CRS.from_proj4(f"+proj=merc +lon_0={lon_0} +ellps=WGS84")
        self.projector = pyproj.Transformer.from_crs(self.wgs84, self.mercator_proj, always_xy=True)

    def project(self, y, x):
        return self.projector.transform(x, y)[::-1]

    def wgs2mercator(self, lat_list, lon_ist):
        f = lambda y, x: self.project(y, x)
        cy = np.array([f(lat, lon) for lat, lon in zip(lat_list, [0]*len(lat_list))])[:, 0]
        cx = np.array([f(lat, lon) for lat, lon in zip([0]*len(lon_ist), lon_ist)])[:, 1]
        return cy, cx

