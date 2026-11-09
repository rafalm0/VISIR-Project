"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

class LUTScaler:
    """
    A class used to scales the LUT values to be between 0 and 1. Also, scales_back the LUT values to default.
    Used for neural network in/out pre/post-processing
    """

    # A dictionary that contains the min and max values for each feature.
    minMax = {}

    def __init__(self, ship=None):
        """
        The __init__ function is called when an instance of the class is created.
        It is used to initialize the attributes of the class.
        This constructor nitialize the scaler object with a dictionary
        that, for each possible varaible name, stores a list with the min and max value
        for further scaling and scaling back
        """

        self.minMax = {
            'Hs':        [0, 8],     # m
            'Vw':       [0, 30],    # kts
            'kts':       [0, 30],    # kts
            'EngLoad':   [70, 100],  # %
            'Load':   [0, 100],  # %
            'alpha':     [0, 180],   # deg
            'psi':       [0, 180],   # deg
            'CO2rate':   [0, 3],     # tonCO2/hour (for coupled_UniZd only)
            'STW':       [0, 30],    # kts
            'leeway':    [0, 1],     # kts
            'cos_alpha': [-1, 1]
        }


    def scale(self, X, nameX):
        """
        Given an np.array|float (X) and a feature name (nameX),
        return the scaled dataframe according to the min/max of the feature name

        :param X: the input data, can be an np.array or a single float
        :param nameX: the name of the feature to be normalized
        :return: the scaled data.
        """
        m, M = self.minMax[nameX]
        X_scaled = (X - m) / (M - m)
        return X_scaled

    def scale_back(self, X, nameX):
        """
        Given an np.array|float (X), and a feature name scale the values back to their original values

        :param X: the input data, can be an np.array or a single float
        :param nameX: the name of feature that you want to scale back to original values
        :return: the scaled data.
        """
        m, M = self.minMax[nameX]
        X_scaled = X * (M - m) + m
        return X_scaled
