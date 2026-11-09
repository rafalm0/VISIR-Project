"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import matplotlib.pyplot as plt
import numpy as np

from Navi.MAIN_vesselModels_use import vessel_class_switch
from _d_Tracce.voyageplan import read_voyageplan

label_dict = {
    'Load': 'Load [%]',
    'COG': 'COG [deg]',
    'HDG': 'HDG [deg]',
    'SOG': 'SOG [kn]',
    'cumCO2': 'cumCO2 [t]',
    'cumTime': 'cumTime [hr]',
    'cumDist': 'cumDist [nmi]',
    'Hs': 'Hs [m]',
    'alpha': r'$\psi_a$ [deg]',
    'delta': r'$\delta$ [deg]',
    'delta_a': r'$\delta_a$ [deg]',
    'gamma_a': r'$\gamma_a$ [deg]',
    'psi_a': r'$\psi_a$ [deg]',
    'delta_i': r'$\delta_i$ [deg]',
    'gamma_i': r'$\gamma_i$ [deg]',
    'psi_i': r'$\psi_i$ [deg]',
    'w_parallel': r'$\omega_{\parallel} [kn]$',
    'w_cross': r'$\omega_{\perp}$ [kn]',
    'crtMagn': r'$\omega_{magn}$ [kn]',
    'psi_w': r'$\psi_{\omega}$ [deg]',
    'gamma_w': r'$\gamma_{\omega}$ [deg]',
    'delta_w': r'$\delta_{\omega}$ [deg]',
    'wind_magn': r'$V_w$ [kn]',
    'wind_dir': 'wind_dir [deg]'
}

ylim_dict = {
    # 'SOG': (),
    # 'Hs':  (0, 6),
    # 'Load':  (0, 100),
    # 'delta': (-180, 180),
    # 'delta': (-10, 10),
    # HDG and COG are compass bearings, on the same 0-360 as psi_*. They were
    # the only two angles left autoscaling, so a heading panel and a psi panel
    # of the same voyage could not be read against each other.
    'HDG': (0, 360),
    'COG': (0, 360),
    'delta_a': (-180, 180),
    'gamma_a': (-180, 180),
    'psi_a': (0, 360),
    'psi_i': (0, 360),
    'delta_i': (-180, 180),
    'gamma_i': (-180, 180),
    'w_parallel': (-3, 3),
    'w_cross': (-3, 3),
    'crtMagn': (0, 3),
    'psi_w': (0, 360),
    'gamma_w': (-180, 180),
    'delta_w': (-180, 180),
    # 'wind_magn': (0, 30),
    'wind_dir': (0, 360)
}

def plot_nogo_zone(ax, vessel, xlim=None):
    # since nogo depends on Vw, psi_i
    # plot min angle of nogozone
    vessel_obj = vessel_class_switch(vessel, {'Vw': 0, 'psi': 0})
    gamma_nogo = np.min(list(vessel_obj.nogo_thresh.values()))
    xm, xM = ax.get_xlim()
    ax.fill_between([xm, xM], [-gamma_nogo] * 2, [gamma_nogo] * 2, color='lightgray', zorder=10)
    # ax.text((xM + xm)/2, 0, f'{vessel} nogo zone', color='dimgray', zorder=15,
    #         ha='center', va='center', style='italic', fontsize=12)

    # print('nogo')
    pass


def profilePlot(x, y, label, xLabel, yLabel_in, optim_obj=None, Vmax=None, EESH=None, vessel=None):
    xLabel = label_dict[xLabel] if xLabel in label_dict else xLabel
    if len(np.shape(y)) == 1:

        y = [y]

        try:
            # look for label with latex for rendering
            yLabel = [label_dict[yLabel_in]]
        except Exception:
            yLabel = [yLabel_in]

        yLabel_in = [yLabel_in]

    for i, yi in enumerate(y):

        try:
            fig = plt.gcf()
            axs = fig.axes
            plt.sca(axs[i])
            xMax = max(max(x), plt.xlim()[1])
        except Exception:
            plt.subplot(len(y), 1, i+1)
            xMax = max(x)
            if Vmax:
                plt.plot([0, 2*xMax], [Vmax, Vmax], ls='--', c=[0.4] * 3, label='_nolabel_', zorder=20)
                plt.text(xMax * 0.015, Vmax - (plt.ylim()[1] - plt.ylim()[0]) * 0.2, r'$V_{s}$', fontsize=27, zorder=25)

        if optim_obj:
            optim_objs = ['CO2t', 'time', 'dist']
            color = ['g', 'r', 'DodgerBlue'][optim_objs.index(optim_obj)]
            lstyle = ['solid', 'dashed', 'dotted'][optim_objs.index(optim_obj)]
            yi[-1] = yi[-2]
            plt.plot(x, yi, '.', markersize=15, label='_nolabel_', c=color, zorder=20)
            plt.plot(x, yi, linewidth=3, linestyle=lstyle, drawstyle='steps-post', label=optim_obj, c=color, zorder=20)
            # plt.plot(x, yi, linewidth=3, label=optim_obj, c=['g', 'r', 'DodgerBlue'][optim_objs.index(optim_obj)])
            if EESH:
                plt.plot([0, 2 * xMax], [EESH, EESH], ls='--', c=color, label='_nolabel_', zorder=20)
        else:
            # plt.plot(x, yi, drawstyle='steps-post', label=label, linewidth=3, c='r')
            plt.plot(x, yi, label=label, linewidth=3, c='r', zorder=20)

        if vessel is not None and yLabel_in[i] in ['gamma_i', 'delta_i']:
            try:
                plot_nogo_zone(axs[i], vessel)
            except Exception:
                pass

        ylbl   = yLabel[i] # label with latex for rendering
        ylbl_in = yLabel_in[i]

        plt.ylabel(ylbl).set_size(32)
        plt.gca().tick_params(labelsize=24)
        plt.xlim(0, xMax)

        # if 'delta' in yi or 'gamma' in yi or 'alpha' in yi or 'Dir' in yi:
        #     plt.ylim(-180, 180)

        if ylbl_in in ylim_dict:
            ylm = list(ylim_dict[ylbl_in])
            if ylbl_in == 'Load' and vessel is not None and 'swopp' in vessel.lower():
                # scale to account for kW (in 0, 10K)
                ylm[1] *= 100
            plt.ylim(ylm)

        if ylbl_in == 'Load' and vessel is not None and 'swopp' in vessel.lower():
            plt.ylabel('Power [kW]').set_size(32)

        plt.xlim(0, xMax)
        if i+1 == len(y):
            plt.xlabel(xLabel).set_size(32)

            #if EESH:
            #    plt.text(xMax * 0.015, np.mean(EESH), 'EESH', fontsize=20)
        plt.tight_layout()
    return


def MAIN(filePath):
    outDir = '/'.join((filePath.replace('/_d_Tracce/', '/_e_Visualizzazioni/').split('/')[:-1])) + '/'
    plt.figure(figsize=(8, 3))
    for optimObj in ['time', 'dist', 'CO2t']:
        waypoint_ID, ISO_date, time, lat, lon, distance, Hs, waveDir, SOG, wParallel, wCross, CO2t, windMagn, windDir = read_voyageplan(filePath.replace('time_', optimObj + '_'))
        profilePlot(time, SOG, filePath.split('/')[-2], 'cumTime [hr]', 'SOG [kt]', optim_obj=optimObj)
    plt.savefig(outDir + 'SOG.png')
    plt.show()
    plt.figure(figsize=(8, 6))
    for optimObj in ['time', 'dist', 'CO2t']:
        waypoint_ID, ISO_date, time, lat, lon, distance, Hs, waveDir, SOG, wParallel, wCross, CO2t, windMagn, windDir = read_voyageplan(
            filePath.replace('time_', optimObj + '_'))

        profilePlot(time, [wParallel, wCross], filePath.split('/')[-2], 'cumTime [hr]', ['wParallel [kt]', 'wCross [kt]'], optim_obj=optimObj)
    plt.savefig(outDir + 'Crt.png')
    plt.show()
    plt.figure(figsize=(8, 6))
    for optimObj in ['time', 'dist', 'CO2t']:
        waypoint_ID, ISO_date, time, lat, lon, distance, Hs, waveDir, SOG, wParallel, wCross, CO2t, windMagn, windDir = read_voyageplan(
            filePath.replace('time_', optimObj + '_'))

        profilePlot(time, [windMagn, windDir], filePath.split('/')[-2], 'cumTime [hr]', ['windMagn [kt]', 'windRelDirTo [deg]'], optim_obj=optimObj)
    plt.savefig(outDir + 'Wind.png')
    plt.show()
    plt.figure(figsize=(8, 6))
    for optimObj in ['time', 'dist', 'CO2t']:
        waypoint_ID, ISO_date, time, lat, lon, distance, Hs, waveDir, SOG, wParallel, wCross, CO2t, windMagn, windDir = read_voyageplan(
            filePath.replace('time_', optimObj + '_'))

        profilePlot(time, [Hs, waveDir], filePath.split('/')[-2], 'cumTime [hr]',
                    ['Wave height [m]', 'WaveDir [deg]'], optim_obj=optimObj)
    plt.savefig(outDir + 'Wave.png')
    plt.show()
    return