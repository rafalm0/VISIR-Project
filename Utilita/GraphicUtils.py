"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import pandas as pd
import os
import matplotlib
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
from colour import Color
from matplotlib.colors import Normalize
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable


def get_scatter_label(variable):
    label_dict = {
        'gdt_waveMagnAvg': '<Hs gdt> [m]',
        'gdt_gammaaAvg': r'<$\gamma_a$ gdt> [deg]',
        'gdt_deltaaAvg': r'<$\delta_a$ gdt> [deg]',
        'gdt_absGammaaAvg': r'|<$\gamma_a$ gdt>| [deg]',
        'gdt_absDeltaaAvg': r'|<$\delta_a$ gdt>| [deg]',
        'gdt_gammaiAvg': r'<$\gamma_i$ gdt> [deg]',
        'gdt_deltaiAvg': r'<$\delta_i$ gdt> [deg]',
        'gdt_absGammaiAvg': r'|<$\gamma_i$ gdt>| [deg]',
        'gdt_absDeltaiAvg': r'|<$\delta_i$ gdt>| [deg]',
        'gdt_crtMagnAvg': r'|<$\omega_{\perp}$ gdt>| [kn]',
        'gdt_windMagnAvg': r'<$V_w$ gdt> [kn]',

        'waveMagnAvg': '<Hs> [m]',
        'gammaaAvg': r'<$\gamma_a$> [deg]',
        'deltaaAvg': r'<$\delta_a$> [deg]',
        'absGammaaAvg': r'|<$\gamma_a$>| [deg]',
        'absDeltaaAvg': r'|<$\delta_a$>| [deg]',
        'gammaiAvg': r'<$\gamma_i$> [deg]',
        'deltaiAvg': r'<$\delta_i$> [deg]',
        'absGammaiAvg': r'|<$\gamma_i$>| [deg]',
        'absDeltaiAvg': r'|<$\delta_i$>| [deg]',
        'crtMagnAvg': r'|<$\omega_{\perp}$>| [kn]',
        'windMagnAvg': r'<$V_w$> [kn]',

        'CO2t': 'CO2 [t]',
        'Distance': 'Distance [nmi]',
        'Duration': 'Duration [hrs]',
        'dDistance': 'dDistance [%]',
        'dDuration': '-dDuration [%]',
        'dCO2t': '-dCO2 [%]',
    }

    return label_dict[variable] if variable in label_dict else variable


def get_scatter_cmap(variable):
    clim_dict = {
        'Power': 'OrRd',
        'Duration': 'jet',
        'gdt_waveMagnAvg': 'jet',
        'gdt_rel_waveDirAvg': 'jet',
        'gdt_gammaaAvg': 'jet',
        'gdt_absGammaaAvg': 'jet',
        'gdt_gammaiAvg': 'jet',
        'gdt_absGammaiAvg': 'jet',
        'gdt_crtMagnAvg': 'jet',
        'gdt_rel_crtDirAvg': 'jet',
        'gdt_windMagnAvg': 'jet',
        'gdt_rel_windDirAvg': 'jet',
    }
    # duplicate gdt clim also for opt routes
    clim_keys = list(clim_dict.keys())
    for k in clim_keys:
        clim_dict[k.replace('gdt_', '')] = clim_dict[k]

    return clim_dict[variable] if variable in clim_dict else None


def get_scatter_clim(variable):
    clim_dict = {
        'Power': (.7, 1),
        'gdt_waveMagnAvg': (0, 6),
        'gdt_rel_waveDirAvg': (0, 360),
        'gdt_gammaaAvg': (-180, 180),
        'gdt_absGammaaAvg': (0, 180),
        'gdt_gammaiAvg': (-180, 180),
        'gdt_absGammaiAvg': (0, 180),
        'gdt_crtMagnAvg': (-3, 3),
        'gdt_rel_crtDirAvg': (0, 360),
        'gdt_windMagnAvg': (0, 30),
        'gdt_rel_windDirAvg': (0, 360)
    }
    # duplicate gdt clim also for opt routes
    clim_keys = list(clim_dict.keys())
    for k in clim_keys:
        clim_dict[k.replace('gdt_', '')] = clim_dict[k]

    return clim_dict[variable] if variable in clim_dict else None


# todo add this in vi maps (bundle, mapplot)
def set_equirect_proj(ax, ylm):
    """
    given an axis and y extemes provided as a list [ymin, ymax]
    sets the aspect ratio to be equirectangular
    """
    mean_lat = np.sum(ylm)/2
    # equirectangular proj
    ax.set_aspect(1/np.cos(np.deg2rad(mean_lat)))


def rgb_to_hex(color):
    return matplotlib.colors.to_hex(color)


def add_gray_norm_colorbar(minmax_values):
    from matplotlib.cm import ScalarMappable
    mm, MM = minmax_values
    color_list = [(i / 10, i / 10, i / 10) for i in np.linspace(0, 10, 100)][::-1]
    cmap = mcolors.LinearSegmentedColormap.from_list("my_colormap", color_list)
    cmappable = ScalarMappable(norm=Normalize(mm, MM), cmap=cmap)

    return cmap, cmappable

def generate_color_steps(start_color, end_color, nstep):
    """
    start/end color should be RGB value list

    start_color = [200, 255, 180]
    end =         [40, 155, 0]
    """
    start = np.array(start_color)
    end = np.array(end_color)
    steps = (start - end) / nstep

    return np.array([start - steps * i for i in range(nstep)]) /255

def create_and_get_cbar(im, ax, clabel, divider=None, pad=.01):

    if divider == None:
        divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=pad)  # , aspect=6)

    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label(clabel, size=18, labelpad=20, rotation=270)
    cbar.ax.tick_params(labelsize=13)
    return cbar


def add_colorbar(colors, labels, cmap_label, labelpad=30, size='3%', position='right', fontsize_base=21, ax=None):
    if len(labels) >= 30:
        # labels = labels[::2]
        labels = [str(i) if i % 5 == 0 else '' for i in range(len(labels)+1)]

    labels = ['1', '', '', '', '5', '', '', '', '', '10', '', '', '', '', '15', '', '', '', '', '20', '', '', '', '', '25', '', '', '', '', '30']
    labels = ['1'] + [str(i) if i%5==0 else '' for i in range(1, 31)]

    # labels = list(range(2, 30, 2))
    # labels[0] =
    # print(labels)

    cm = LinearSegmentedColormap.from_list('test', colors, N=len(colors))
    sm = plt.cm.ScalarMappable(cmap=cm)
    sm._A = []

    # if ax is not None:
    divider = make_axes_locatable(ax)
    cax = divider.append_axes(position, size=size, pad=.1)#, aspect=6)

    # cbar = plt.colorbar(sm, cax=cax, ticks=list(np.linspace(1 / (2 * len(labels)), 1 - 1 / (2 * len(labels)), len(labels))))
    cbar = plt.colorbar(sm, cax=cax, ticks=list(np.linspace(1 / (2 * len(labels)), 1 - 1 / (2 * len(labels)), len(labels))))
    cbar.ax.set_yticklabels([tick for tick in labels])
    cbar.ax.tick_params(labelsize=fontsize_base+2)  # , rotation=90
    cbar.set_label(cmap_label, labelpad=20, size=18, rotation=270)
    return




def color_range(n, color_from='blue', color_to='red'):
    start_color = Color(color_from)
    colorscale = [color.get_rgb() for color in list(start_color.range_to(Color(color_to), n))]
    return colorscale


if __name__ == '__main__':
    # # wind colorbar
    # plt.plot(0, 0)
    # colors = ['greenyellow', 'lime', 'limegreen', 'forestgreen', 'darkgreen']
    # add_colorbar(colors, [5, 10, 15, 20, 25], 'Wind magn [kts]')
    # plt.show()
    #
    # # engLoad colorbar
    # plt.plot(0, 0)
    # colors = ['gold', 'orange', 'red', 'firebrick']
    # add_colorbar(colors, [70, 80, 90, 100], 'Engine load [%]')
    # plt.show()

    # Hs colorbar
    plt.plot(0, 0)
    colors = ['powderblue', 'aquamarine', 'turquoise', 'aqua', 'deepskyblue',
              'dodgerblue', 'lightskyblue', 'cornflowerblue', 'royalblue', 'blue',
              'mediumblue', 'darkblue', 'midnightblue']

    add_colorbar(colors, [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6], 'Hs [m]')
    plt.show()
