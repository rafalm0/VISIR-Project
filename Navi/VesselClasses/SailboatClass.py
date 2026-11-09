"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

# module used to create a deep copy of an object
# ref: https://www.programiz.com/python-programming/shallow-deep-copy
import copy

import numpy as np
import pandas as pd

from Navi.VesselClasses.VesselClass import VesselClass
from Utilita.utils import flatten_np_matrix, rebuild_np_matrix


class SailboatClass(VesselClass):
    """
    Sailboat class implements VesselClass
    SailboatClass also extends VesselClass with sailboat-specific variables and methods
    """

    def __init__(self, ship_id, psi, wind, eval_types, nogo_thresh, check=1):
        # call constructor of VesselClass
        super().__init__(ship_id, psi, eval_types, remap_to_0180=check)
        # create deep-copy of inputs
        self.wind = copy.deepcopy(wind)
        # define neural net input order and data dict
        self.nn_input_order = ['psi', 'Vw']
        self.nn_data_dict   = {'psi': self.psi, 'Vw': self.wind}
        # nogo-zone handling
        self.nogo_thresh = copy.deepcopy(nogo_thresh)
        # OLD CODE
        # define nogo-zone as a polygon in psi, wind space
        # self.nogo_poly = Polygon(np.array(
        #     [[0, 0], [0, 30], [self.nogo_thresh[list(self.nogo_thresh.keys())[0]], 30]] +
        #     [[psi, wind] for wind, psi in self.nogo_thresh.items()] +
        #     [[self.nogo_thresh[list(self.nogo_thresh.keys())[-1]], 0], [0, 0]]))
        # self.set_nogo_mask()

    def get_nogo_zone_dict(self):
        """
        automated nogo-zone detection
        todo test
        """
        df_LUT = self.load_and_return_LUT()
        vw_list = sorted(list(df_LUT.Vw.unique()))[::-1]
        # get min alpha for each wind speed in descending order
        nogo_dict = {vw_: df_LUT[df_LUT.Vw == vw_].alpha.min() for vw_ in vw_list}
        return nogo_dict


    def _mask_nogo_zone_if_cascade(self, psi, wind, value):
        """
        returns 0 if the point (`psi`, `wind`) is in nogo_zone else returns `value`

        NB: assuming psi is in [0, 180]

        https://stackoverflow.com/questions/56913408/shapely-contains-method-but-including-boundaries

        Parameters
        ---
            psi:
                Th_wave - COG

            wind:
                wind speed

            value:
                STW or leeway

        """
        if value <= 0: return 0

        for idx, (k, v) in enumerate(self.nogo_thresh.items()):
            if wind >= k and psi <= v:
                return 0
            if idx == len(self.nogo_thresh) - 1:
                if psi <= v:
                    return 0

        if wind == 0:
            return 0

        return value

    def mask_nogo_zone(self, data_to_mask):
        #use vectorization:
        #  0. single tuple handled separately
        #  1. flatten input matrix and create df(input_var1,.., output_var)
        #  2. use vectorization (list+map) to assign 0 to nogo zone entries
        #     https://stackoverflow.com/questions/52673285/performance-of-pandas-apply-vs-np-vectorize-to-create-new-column-from-existing-c
        #  3. rebuild output matrix from output_var column
        """
        mask all values in no-go zone with 0
        used for both STW and leeway
        """
        if not np.shape(self.psi):
            # Single tuple in input
            return self._mask_nogo_zone_if_cascade(self.psi, self.wind, data_to_mask)

        nedges, ntimesteps = np.shape(self.psi) if len(np.shape(self.psi)) > 1 else (np.shape(self.psi)[0], 1)
        # print('masking nogozone')
        # Extract values for all timesteps
        psi_col = flatten_np_matrix(self.psi).reshape(nedges * ntimesteps)
        wind_col = flatten_np_matrix(self.wind).reshape(nedges * ntimesteps)
        # build dataframe of (psi, wind, STW|leeway) tuples
        in_data = pd.DataFrame(dict(psi=psi_col, wind=wind_col), index=list(range(nedges * ntimesteps)))
        in_data.loc[:, 'out'] = flatten_np_matrix(data_to_mask)
        # mask nogo-zone points
        # todo: problem with big matrices in input
        in_data.loc[:, 'out_maksed'] = list(map(self._mask_nogo_zone_if_cascade, psi_col, wind_col, in_data.out.values))
        # print('nogozone masked')
        # rebuild output matrix here
        return rebuild_np_matrix(in_data.out_maksed.values.reshape(-1, 1), nedges, ntimesteps)

    def plot_nogo_zone(self):
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon

        # y = np.array(
        #     [[0, 0], [0, 30], [self.nogo_thresh[self.nogo_thresh.keys()[0]], 30]] +
        #     [[psi, wind] for wind, psi in self.nogo_thresh.items()] +
        #     [[self.nogo_thresh[self.nogo_thresh.keys()[-1]], 0],  [0, 0]])
            # for J24
             #[0, 0], [0, 30], [53.29, 30],
             #[53.29, 25], [53.82, 20], [31.63, 15], [24.98, 10], [26.87, 5],
             #[26.87, 0]



        # p = Polygon(y, facecolor='k')
        p = Polygon(self.nogo_poly, facecolor='k')

        fig, ax = plt.subplots()
        ax.set_xlim(0, 180)
        ax.set_ylim(0, 30)
        ax.add_patch(p)
        plt.show()

        # check if point is in nogozone
        # from shapely.geometry import Point
        # from shapely.geometry.polygon import Polygon

        # point = Point(0, 29)
        # polygon = Polygon(np.array(
        #     [[0, 0], [0, 30], [self.nogo_thresh[list(self.nogo_thresh.keys())[0]], 30]] +
        #     [[psi, wind] for wind, psi in self.nogo_thresh.items()] +
        #     [[self.nogo_thresh[list(self.nogo_thresh.keys())[-1]], 0], [0, 0]]))
        # print(polygon.contains(point) or polygon.intersects(point))


    # slower and errors in windows
    # from shapely.geometry import Point
    # from shapely.geometry.polygon import Polygon
    # def _mask_nogo_zone_polygons(self, psi, wind, value):
    #     """
    #     returns 0 if the point (`psi`, `wind`) is in nogo_zone else returns `value`
    #
    #     https://stackoverflow.com/questions/56913408/shapely-contains-method-but-including-boundaries
    #
    #     Parameters
    #     ---
    #         psi:
    #             Th_wave - COG
    #
    #         wind:
    #             wind speed
    #
    #         value:
    #             STW or leeway
    #
    #     """
    #     if wind == 0:
    #         return 0
    #     return 0 if self.nogo_poly.contains(Point(psi, wind)) or self.nogo_poly.intersects(Point(psi, wind)) else value

