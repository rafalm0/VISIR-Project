"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np

def line(x, a, b):
    return np.polyval([a, b], x)


def parabola(x, a, b, c):
    return np.polyval([a, b, c], x)


def exponential(x, a, b, c):
    return a * np.exp(b * x) + c


def logistic_up(x, y0, yInf, m, w):
    # m is the value of x that makes y = (y0+yInf)/2
    z = (x - m) / w
    return (yInf-y0) * 1/(1+np.exp(-z)) + y0


def logistic_dn(x, y0, yInf, m, w):
    # m is the value of x that makes y = (y0+yInf)/2
    z = (x-m)/w
    return y0 - (y0-yInf) * 1/(1+np.exp(-z))


def exp_a(x, a0, alpha):
    return a0 * np.exp(-alpha * x)


def exp_b(x, b0, beta):
    return b0 * (1 - np.exp(-beta * x))


def gauss(x, a, sigma):
    return a*np.exp(-x**2/(2*sigma**2))


def powerLaw(x, a, b, c):
    return a + b * x**c


def tanh_up(x, amp, offset, m, w):
    z = (x - m) / w
    return np.tanh(z) * amp + offset


def test(x, delta, magn, offset):
    y = x + delta
    return (y/(np.sqrt(1+y**2)))*magn+offset