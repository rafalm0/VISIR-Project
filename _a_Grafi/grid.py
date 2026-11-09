"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np
from Utilita.ProjectorClass import ProjectorClass

class Grid:  # togliere classe, usare funzioni
    def __init__(self, lat, lon, step=1.0, lon_0=0):  # assuming regular grid
        ni = int((lat[1] - lat[0])/step)
        # nj = int((lon[1] - lon[0])/step)
        self.lat = np.linspace(lat[0], lat[0] + ni * step, ni + 1)
        self.lon = self.gen_lon_grid(lon, step=step)
        projector = ProjectorClass(lon_0=lon_0)
        y, x = projector.wgs2mercator(self.lat, self.lon)
        self.y = y
        self.x = x

    def gen_lon_grid(self, lon_extremes, step=1.0):
        lon_left, lon_right = lon_extremes
        lon_grid = []
        if lon_left <= lon_right:
            nj = int((lon_right - lon_left) / step)
            lon_grid = np.linspace(lon_left, lon_left + nj * step, nj + 1)
        else:
            # handle change date line
            east_grid = np.arange(
                lon_left,
                180+step/2,
                step)
            east_grid[east_grid > 180] = east_grid[east_grid > 180] % 180 - 180
            west_start = (180 - east_grid[-1]) - 180 if east_grid[-1] > 0 else east_grid[-1]
            west_grid = np.arange(
                west_start + step,
                lon_right+step/2,
                step)
            if west_grid[-1] + step == lon_right:
                west_grid = np.concatenate(west_grid, np.array([lon_right]))
            lon_grid = np.concatenate((east_grid,west_grid))

        return lon_grid


    def __len__(self):
        return len(self.lat)*len(self.lon)


def main():
    a = Grid([37.7, 46.0], [11.8, 22.0], 1 / 36)
    lons, lats = np.meshgrid(a.lon, a.lat)

    LonLat = (list(zip(lons.ravel(), lats.ravel())))

    # np.savetxt('__product/_a_Grafi/fname.csv', LonLat, fmt='%f', delimiter=',')


if '__main__' == __name__:
    main()
