"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np
from scipy.stats import circmean
import matplotlib.pyplot as plt


def dueN2dueE(psi_in, isDeg=1):
    """
        Change angle reference from due North-clockwise to due East-counterclockwise (default is deg)
    """
    np.seterr(all='ignore')
    if isDeg:
        psi_in_1 = np.deg2rad(psi_in)
    else:
        psi_in_1 = psi_in
    if not np.shape(psi_in):
        psi_in_1 = np.array([psi_in_1])
    psi_in_1[psi_in_1 < 0] = psi_in_1[psi_in_1 < 0] + 2 * np.pi
    psi_in_2 = psi_in_1 - np.pi / 2
    psi_in_2[psi_in_2 < 0] = psi_in_2[psi_in_2 < 0] + 2 * np.pi
    psi_out = (2 * np.pi - psi_in_2) % (2 * np.pi)
    if not np.shape(psi_in):
        psi_out = psi_out[0]
    if isDeg:
        return np.rad2deg(psi_out)
    return psi_out


def dueE2dueN(psi_in, isDeg=1):
    """
        Change angle reference from due East-counterclockwise to due North-clockwise (default is deg)
        Output in [0, 360)
    """
    np.seterr(all='ignore')
    if isDeg:
        psi_in_1 = np.deg2rad(psi_in)
    else:
        psi_in_1 = psi_in
    if not np.shape(psi_in):
        psi_in_1 = np.array([psi_in_1])
    psi_in_2 = np.pi/2 - psi_in_1
    psi_out = psi_in_2 % (2 * np.pi)
    if not np.shape(psi_in):
        psi_out = psi_out[0]
    if isDeg:
        return np.rad2deg(psi_out)
    return psi_out


def angleShift180(theta, isDeg=1):
    """
        Shifts the angle theta in (-180, 180]
        Default units are degrees, radians assumed if isDeg = 0
    """
    np.seterr(all='ignore')
    if not isDeg:
        theta = np.rad2deg(theta)
    # map theta in [0, 360)
    # disable_np_warnings()
    theta = theta % 360
    # enable_np_warnings()

    # map theta in (-180, 180]
    try:
        # np.array in input
        theta[theta > 180] = theta[theta > 180] - 360
    except Exception:
        # single element in input
        theta = theta - 360 if theta > 180 else theta

    if isDeg:
        return theta
    return np.deg2rad(theta)


def angleSwapToFrom(theta, isDeg=1):
    """
        Swaps orientation of theta angle
        Default units are degrees, radians assumed if isDeg = 0
    """
    np.seterr(all='ignore')
    theta = np.array(theta) if isinstance(theta, list) else theta

    # swap angle orientation
    dd = 180 if isDeg else np.pi
    # disable_np_warnings()
    np.seterr(all='ignore')
    ret_val = (theta + dd) % (2*dd)
    np.seterr(all='warn')
    # enable_np_warnings()
    return ret_val


def flipComponents(theta_u, theta_v):
    """
        Swaps signs of a tuple
    """
    return - theta_u, - theta_v


def Cartesian_decomposition(theta):
    """
        Given the angle theta due North [deg], returns U & V components (positive East and North respectively)
    """
    np.seterr(all='ignore')
    theta_u = np.sin(np.deg2rad(theta))
    theta_v = np.cos(np.deg2rad(theta))
    return theta_u, theta_v


def planarGridDirections(theta_u, theta_v):
    """
        Given the U & V components (positive EastWard and NorthWard respectively),
        returns the angle theta due North [deg] in [0-360) range in clockwise, TO convention.

        Input order is U, V to have the result due North (clock-wise).
    """
    np.seterr(all='ignore')
    theta = np.rad2deg(np.arctan2(theta_u, theta_v)) % 360
    return theta


def circular_mean(angles, isDeg=1):
    """
        Given an array of angles, returns the circular mean.
        Default units are degrees, if input/output in radians, set isDeg = 0
        NaN values are ignored.
    """

    if isDeg:
        angles = np.deg2rad(angles)
    circ_mean = circmean(angles, nan_policy='omit')
    if isDeg:
        circ_mean = np.rad2deg(circ_mean)

    return circ_mean


if __name__ == "__main__":
    theta = np.linspace(0, 360, 720)

    theta_u, theta_v = Cartesian_decomposition(theta)

    theta_new = planarGridDirections(theta_u, theta_v)

    plt.scatter(theta, theta_new)
    plt.grid()
    plt.show()

