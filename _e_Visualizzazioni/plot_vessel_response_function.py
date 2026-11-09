"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from Navi.MAIN_vesselModels_use import STW_model_switch, CO2rate_model_switch, leeway_model_switch
from Utilita.GraphicUtils import generate_color_steps, add_colorbar, add_gray_norm_colorbar, create_and_get_cbar
from _c_Pesi.velocity_balance_utils import sailboat_response_deltaF, load_models, motorboat_response_deltaF, \
    compute_alphaL
from Utilita.pathDefinition import get_path

fontsize_base = 21

nn_lines_params = dict(linestyle=':')
sp_lines_params = dict(linestyle='-')


def CO2rate_t2kg(ship_id, yData, yVar, predictions_sp, predictions_nn):
    if yVar == 'CO2rate':  # convert t to kg
        if 'unizd' in ship_id or 'bateau' in ship_id:
            yData = yData * 1000
        predictions_sp = np.array(predictions_sp) * 1000
        predictions_nn = np.array(predictions_nn) * 1000

    return yData, predictions_sp, predictions_nn

def sub_radial_plot(ax, df, fitted_bspline, sailboat_obj, ship_id, xVar, yVar, cVar, xrange, yticks, legend=False):
    unit_dict = {
        'STW'   : ' [kt]',
        'leeway': ' [kt]',
    }

    c_list = list(df[cVar].unique())
    # colors = ['blue', 'deepskyblue', 'lime', 'orange', 'red']
    colors = ['greenyellow', 'lime', 'limegreen', 'forestgreen', 'darkgreen']
    # print(c_list)
    for cval in c_list:
        clr = colors[c_list.index(cval)]

        dftmp = df.loc[df[cVar] == cval, (xVar, yVar)].copy()
        dftmp = dftmp.sort_values(by=[xVar, yVar])

        theta, r = np.deg2rad(dftmp[xVar]), dftmp[yVar]

        ax.scatter(theta, r, label=r'$V_w =$ %d [kt]' % cval, s=40, c=clr)
        alpha_list = np.linspace(0, 180, 1000)

        # predictions = np.array([sailboat_response_deltaF(alpha, cval, yVar, 's', fitted_bspline, 'nn_model', 'scaler', sailboat_obj) for alpha in alpha_list])
        data_dict = {'Vw':np.repeat(cval, len(alpha_list)), 'psi': alpha_list}
        pred_f = STW_model_switch if yVar == 'STW' else leeway_model_switch
        predictions_sp = pred_f('vesselType', ship_id, data_dict, eval_type='s')
        predictions_nn = pred_f('vesselType', ship_id, data_dict, eval_type='n')

        # mask nogozone for plots
        # predictions[predictions == 0] = np.nan
        predictions_sp[predictions_sp == 0] = np.nan
        predictions_nn[predictions_nn == 0] = np.nan
        ax.plot(np.deg2rad(alpha_list), predictions_sp, linewidth=1.1, c=clr, **sp_lines_params)
        ax.plot(np.deg2rad(alpha_list), predictions_nn, linewidth=1.1, c=clr, **nn_lines_params)

    # ax.set_rmax(2)
    ax.set_rticks(yticks)  # Less radial ticks
    ax.tick_params(axis='both', which='major', labelsize=fontsize_base + 2)
    ax.set_rlabel_position(0)  # Move radial labels away from plotted line
    ax.grid(linestyle=":")

    ax.set_theta_direction('clockwise')
    ax.set_theta_zero_location('N')
    ax.set_xlim(xrange)
    # ax.set_ylabel(yVar + unit_dict[yVar], fontsize=fontsize_base + 2)
    ax.set_xticks(np.deg2rad([0, 45, 90, 135, 180]))
    ax.set_xticks(np.deg2rad([15, 30, 60, 75, 105, 120, 150, 165]), minor=True)
    ax.tick_params(axis='x', which='major', pad=15)
    ax.yaxis.set_label_coords(.05, .75)
    ax.grid(which='major', axis='both', linestyle='-')
    ax.grid(which='minor', axis='x', linestyle=':')

    # if legend: ax.legend(ncol=3, loc=(-.9, 1.15), fontsize=fontsize_base-2)


def radial_plot(ship_id, xrange=(0, 180), ylim_left=(0, 11)):
    """
    Method that shows a unige-report-like radial plot for sailboats. See default values for optional parameters for details.
    """

    xVar = 'alpha'
    yVar1 = 'STW'
    yVar2 = 'leeway'
    ylim_right = (0, 1)
    cVar = 'Vw'

    # load data
    LUT_basepath = get_path('namelist').replace('__namelist', 'Navi/LUT')
    data = pd.read_csv(f'{LUT_basepath}{ship_id}.csv')

    # load bsplines
    nn_STW, nn_leeway, scaler, bspline_stw, bspline_leeway, sailboat_obj = load_models(ship_id, is_motor=False)

    fitted_bspline1 = bspline_stw
    fitted_bspline2 = bspline_leeway

    yticksl = [0, 3, 6, 9, 12]  # list(map(int, np.linspace(ylim_left[0], ylim_left[1], 5)))
    yticksr = [0, 0.25, 0.5, 0.75]  # list(map(float, np.linspace(ylim_right[0], ylim_right[1], 5)))
    xrange = np.deg2rad(xrange)

    fig, (ax, ax1) = plt.subplots(1, 2, subplot_kw={'projection': 'polar'}, figsize=(10, 7))

    plt.suptitle(ship_id, fontsize=fontsize_base+8)
    sub_radial_plot(ax,  data, fitted_bspline1, sailboat_obj, ship_id, xVar, yVar1, cVar, xrange, yticksl)
    sub_radial_plot(ax1, data, fitted_bspline2, sailboat_obj, ship_id, xVar, yVar2, cVar, xrange, yticksr, legend=True)

    plt.tight_layout()
    # plt.savefig(f'/Users/......./Desktop/radial_{ship_id}.pdf', fmt='pdf')
    # plt.savefig(f'/Users/......./Desktop/radial_{ship_id}.png', fmt='png')

    plt.show()


def motorboat_profile_plot_all_loads(ship_id, yVar, ylim=(0, 25)):
    # load data
    LUT_basepath = get_path('namelist').replace('__namelist', 'Navi/LUT')
    data = pd.read_csv(f'{LUT_basepath}{ship_id}.csv')

    cVar = 'Hs'
    xVar = 'alpha'

    tab20cmap = matplotlib.cm.get_cmap('tab20')

    fig, ((ax11, ax12), (ax21, ax22)) = plt.subplots(
        2, 2, figsize=(15, 12), sharex=True, sharey=(yVar == 'STW')
        # only STW has comparable values across Load, independent axies for CO2rate
    )

    unique_loads = data.Load.unique()
    unique_loads = unique_loads if len(unique_loads) == 4 else [70, 80, 90, 100]

    plt.suptitle(ship_id, fontsize=fontsize_base + 8)

    for ax_idx, ax in enumerate([ax11, ax12, ax21, ax22]):
        ld = unique_loads[ax_idx]
        # load bspline
        nn_STW, nn_co2, scaler, bspline_stw, bspline_co2, _ = load_models(ship_id, is_motor=True, engLoad=int(ld))
        fitted_bspline = bspline_stw if response_var == 'STW' else bspline_co2

        plot_sub_df = data.loc[data.Load == ld]

        # get color values list (Hs values)
        cVals = list(plot_sub_df[cVar].unique())
        cVals.sort()

        for ic, cval in enumerate(cVals):
            # chose color
            clr = tab20cmap(ic)
            dftmp = plot_sub_df.loc[plot_sub_df[cVar] == cval, (xVar, yVar)].copy()
            dftmp = dftmp.sort_values(by=[xVar, yVar])

            xData, yData = dftmp[xVar], dftmp[yVar]

            # plot obs
            ax.scatter(xData, yData, label='Hs = %.2f [m]' % cval, color=clr)
            # plot pred
            alpha_list = np.linspace(0, 180, 1000)
            predictions = [motorboat_response_deltaF(alpha, cval, response_var, 's', fitted_bspline, 'nn_model', 'scaler') for alpha in alpha_list]

            ax.plot(alpha_list, predictions, color=clr)
            ax.grid(linestyle=":")

            ax.set_xlim(0, 180)
            ax.set_ylim(ylim)

            ax.set_title(f"Load = {ld} %", fontsize=fontsize_base+6)

    # legend
    # ax.legend(loc=(1.05, .8), ncol=2, fontsize=fontsize_base-2)
    ax.legend(loc='lower center', ncol=2, fontsize=fontsize_base-2)
    # labels and ticks
    ax11.set_ylabel(f'{yVar}', fontsize=fontsize_base+4)
    ax21.set_ylabel(f'{yVar}', fontsize=fontsize_base+4)
    ax21.set_xlabel(xVar, fontsize=fontsize_base+4)
    ax21.set_xticks(range(0, 181, 30))
    ax21.tick_params(axis='both', which='major', labelsize=fontsize_base + 2)
    ax22.set_xlabel(xVar, fontsize=fontsize_base+4)
    ax22.set_xticks(range(0, 181, 30))
    ax22.tick_params(axis='both', which='major', labelsize=fontsize_base + 2)

    plt.show()
    # if SAVE_PLOTS:
        # save in _products/visualizzazioni/ship_id/resp_var.png | pdf
        # img_plot = f'/VISIR/_products/Visualizzazioni/{ship_id}/{resp_var}.png'
        # plt.savefig(img_plot)
        # print('imge saved in', img_plot)


def motorboat_profile_plot_single_load(ship_id, yVar, EngLoad=70, ylim=None):
    cVar = 'Hs'
    xVar = 'alpha'

    # load data
    LUT_basepath = get_path('namelist').replace('__namelist', 'Navi/LUT')
    data = pd.read_csv(f'{LUT_basepath}{ship_id}.csv')

    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    # get subset of data to plot
    plot_sub_df = data.loc[data.Load == EngLoad]
    # get color values list (Hs values)
    cVals = list(plot_sub_df[cVar].unique())

    cVals  = cVals if len(cVals) <= 13 else list(set(map(int, cVals)))
    cVals.sort()

    if len(cVals) == 13:
        c_list = ['powderblue', 'aquamarine', 'turquoise', 'aqua', 'deepskyblue',
                  'dodgerblue', 'lightskyblue', 'cornflowerblue', 'royalblue', 'blue',
                  'mediumblue', 'darkblue', 'midnightblue']
    elif len(cVals) == 11:
        c_list = ['powderblue', 'turquoise',  'aqua', 'deepskyblue',
                  'dodgerblue', 'lightskyblue', 'royalblue', 'blue',
                  'mediumblue', 'darkblue', 'midnightblue']
    elif len(cVals) == 9:
        c_list = ['powderblue', 'aqua', 'deepskyblue',
                  'dodgerblue', 'royalblue', 'blue',
                  'mediumblue', 'darkblue', 'midnightblue']
    elif len(cVals) == 8:
        c_list = ['powderblue', 'aqua', 'deepskyblue',
                  'dodgerblue', 'royalblue', 'blue',
                  'mediumblue', 'midnightblue']

    for ic, cval in enumerate(cVals):
        # chose color
        clr = c_list[ic]
        dftmp = plot_sub_df.loc[plot_sub_df[cVar] == cval, (xVar, yVar)].copy()
        dftmp = dftmp.sort_values(by=[xVar, yVar])
        xData, yData = dftmp[xVar], dftmp[yVar]

        alpha_list = np.linspace(0, 180, 1000)
        # predictions_sp = [motorboat_response_deltaF(alpha, cval, response_var, 's', fitted_bspline, 'nn_model', 'scaler') for alpha in alpha_list]

        data_dict = {'Hs': np.repeat(cval, len(alpha_list)), 'psi': alpha_list, 'EngLoad': EngLoad}
        pred_f = STW_model_switch if yVar == 'STW' else CO2rate_model_switch
        predictions_nn = pred_f('vt', ship_id, data_dict, 'n')
        predictions_sp = pred_f('vt', ship_id, data_dict, 's')

        yData, predictions_sp, predictions_nn = CO2rate_t2kg(ship_id, yData, yVar, predictions_sp, predictions_nn)

        # plot obs
        # ax.scatter(xData, yData, label='Hs = %.2f [m]' % cval, color=clr)
        ax.scatter(xData, yData, color=clr)

        # plot pred
        ax.plot(alpha_list, predictions_sp, color=clr, **sp_lines_params)
        ax.plot(alpha_list, predictions_nn, color=clr, **nn_lines_params)


        ax.grid(linestyle=":")

        ax.set_xlim(0, 180)
        if ylim != None:
            ax.set_ylim(ylim)

        # ax.set_title(f"χ = {EngLoad} [%]", fontsize=fontsize_base+8)

    # legend
    # add legend labels
    ax.plot([-3, -2], [-3, -2], color='k', linestyle=':', label='Bspline')
    ax.plot([-3, -2], [-3, -2], color='k', linestyle='-', label='NeuralNet')
    # ax.legend(loc=(1.01, .8), ncol=2, fontsize=fontsize_base)
    # ax.legend(fontsize=fontsize_base-2)
    # labels and ticks
    if yVar == 'STW':
        ax.set_ylabel(f'{yVar} [kts]', fontsize=fontsize_base + 4)
        figName = '%s_b' % ship_id
    else:
        ax.set_ylabel(f'{yVar} [kg/hr]', fontsize=fontsize_base + 4)
        figName = '%s_d' % ship_id

    ax.tick_params(axis='both', which='major', labelsize=fontsize_base + 2)
    ax.set_xticks(range(0, 181, 30))

    # [plt.savefig('/Users/......./Desktop/%s.%s' % (figName, fmt), fmt=fmt) for fmt in ['pdf', 'png']]
    # ax.legend(loc='lower right', fontsize=fontsize_base)



    plt.tight_layout()
    #
    # if save_plot:
    #     save in _products/visualizzazioni/ship_id/resp_var.png | pdf
        # img_plot = f'/Users/......./Desktop/{ship_id}_{yVar}_load{EngLoad}.pdf'
        # plt.savefig(img_plot)
        # print('imge saved in', img_plot)

    plt.show()


def motorboat_profile_plot_single_angle(ship_id, yVar, ylim=None):
    cVar = 'Load'
    xVar = 'Hs'

    # nn_STW, _, scaler, bspline_stw, _, _ = load_models(ship_id, is_motor=True, engLoad=EngLoad)

    # load data
    LUT_basepath = get_path('namelist').replace('__namelist', 'Navi/LUT')
    data = pd.read_csv(f'{LUT_basepath}{ship_id}.csv')

    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    # get color values list (Load values)
    cVals = list(data.Load.unique())
    cVals.sort()

    if len(cVals) == 4:
        c_list = ['gold', 'orange', 'red', 'firebrick']
    elif len(cVals) == 7:
        c_list = ['gold', 'orange', 'tomato', 'orangered', 'red', 'firebrick', 'darkred']

    alpha = 0
    plot_sub_df = data.loc[data.alpha == alpha]

    for ic, cval in enumerate(cVals):

        # chose color
        clr = c_list[ic]
        dftmp = plot_sub_df.loc[plot_sub_df[cVar] == cval, (xVar, yVar)].copy()
        dftmp = dftmp.sort_values(by=[xVar, yVar])
        xData, yData = dftmp[xVar], dftmp[yVar]

        Hs_list = np.linspace(0, 5, 1000)
        Hs_list = np.linspace(0, 10, 1000)

        # predictions_sp = [motorboat_response_deltaF(alpha, Hs, response_var, 's', fitted_bspline, 'nn_model', 'scaler') for
        #                Hs in Hs_list]


        data_dict = {'Hs': Hs_list, 'psi': np.repeat(alpha, len(Hs_list)), 'EngLoad': cval}
        pred_f = STW_model_switch if yVar == 'STW' else CO2rate_model_switch
        predictions_nn = pred_f('vt', ship_id, data_dict, 'n')
        predictions_sp = pred_f('vt', ship_id, data_dict, 's')

        yData, predictions_sp, predictions_nn = CO2rate_t2kg(ship_id, yData, yVar, predictions_sp, predictions_nn)

        # plot obs
        ax.scatter(xData, yData, color=clr)
        # plot pred
        ax.plot(Hs_list, predictions_sp, color=clr, **sp_lines_params)
        ax.plot(Hs_list, predictions_nn, color=clr, **nn_lines_params)

        ax.grid(linestyle=":")



        # ax.set_title(f"γa = {alpha} [deg]", fontsize=fontsize_base+8)

    # legend
    # add legend labels
    ax.plot([-3, -2], [-3, -2], color='k', linestyle=':', label='Bspline')
    ax.plot([-3, -2], [-3, -2], color='k', linestyle='-', label='NeuralNet')
    # ax.legend(loc=(1.01, .8), ncol=2, fontsize=fontsize_base)
    # ax.legend(loc ='upper right', fontsize=fontsize_base-2)
    # labels and ticks
    if yVar == 'STW':
        ax.set_ylabel(f'{yVar} [kts]', fontsize=fontsize_base + 4)
        figName = '%s_a' % ship_id
    else:
        ax.set_ylabel(f'{yVar} [kg/hr]', fontsize=fontsize_base + 4)
        figName = '%s_c' % ship_id
    ax.set_xlabel(xVar + ' [m]', fontsize=fontsize_base + 4)
    ax.tick_params(axis='both', which='major', labelsize=fontsize_base + 2)
    ax.set_xticks(list(np.arange(0, max(xData) + 0.5, 0.5)))


    # [plt.savefig('/Users/......./Desktop/%s.%s' % (figName, fmt), fmt=fmt) for fmt in ['pdf', 'png']]

    ax.set_xlim(0, max(xData))
    if ylim is not None:
        ax.set_ylim(ylim)

    plt.tight_layout()

    # if save_plot:
        # save in _products/visualizzazioni/ship_id/resp_var.png | pdf
        # img_plot = f'/Users/......./Desktop/{ship_id}_{yVar}_deltai{alpha}.pdf'
        # plt.savefig(img_plot)
        # print('imge saved in', img_plot)

    plt.show()



def sailboat_cartesian_plot(ship_id, ylims, plot_alphaL=False):
    """
       Method that shows a cartesian plot for sailboats.
    """
    xVar = 'alpha'
    yVar1 = 'STW'
    yVar2 = 'leeway'
    ylim_stw = ylims[0]
    ylim_leeway = ylims[1]
    cVar = 'Vw'

    # load data
    LUT_basepath = get_path('namelist').replace('__namelist', 'Navi/LUT')
    data = pd.read_csv(f'{LUT_basepath}{ship_id}.csv')

    # load bsplines
    nn_STW, nn_leeway, scaler, bspline_stw, bspline_leeway, sailboat_obj = load_models(ship_id, is_motor=False)

    fitted_bspline1 = bspline_stw
    fitted_bspline2 = bspline_leeway

    yticksl = [0, 3, 6, 9, 12]  # stw first367
    # yticksl = range(0, 15, 2)  # stw swan
    yticksr = [0, 0.25, 0.5, 0.75]  # leeway swan
    # extrapolation ticks
    yticksr = [0, 0.3, 0.6]  # leeway first367
    yticks_aL = list(range(0, 8, 2))

    if plot_alphaL:
        # fig, (ax, ax1, ax2) = plt.subplots(3, 1, figsize=(3.5, 8), sharex=True)
        fig, (ax, ax1, ax2) = plt.subplots(1, 3, figsize=(14, 5))
    else:
        fig, (ax, ax1) = plt.subplots(1, 2, figsize=(16, 9))

    # plt.suptitle(ship_id, fontsize=fontsize_base + 8)
    plot_cbar_ = not plot_alphaL  # variable for plot without alphaL
    sub_cart_sail_plot(ax, data, fitted_bspline1, sailboat_obj, ship_id, xVar, yVar1, cVar, yticksl, plot_cbar=plot_cbar_)
    sub_cart_sail_plot(ax1, data, fitted_bspline2, sailboat_obj, ship_id, xVar, yVar2, cVar, yticksr, legend=True, plot_cbar=plot_cbar_)

    if plot_alphaL:
        sub_cart_sail_plot(ax2, data, fitted_bspline2, sailboat_obj, ship_id, xVar, yVar2, cVar, yticks_aL, legend=True,
                           plot_alphaL=plot_alphaL, leeway_bspline=fitted_bspline2, plot_cbar=True)
    plt.tight_layout()
    # plt.savefig(f'/Users/......./Desktop/cartesian_{ship_id}.pdf')
    # plt.savefig(f'/Users/......./Desktop/cartesian_{ship_id}.png')
    plt.show()
    pass



def sub_cart_sail_plot(ax, df, fitted_bspline, sailboat_obj, ship_id, xVar, yVar, cVar, yticks, plot_cbar=False, legend=False, plot_alphaL=False, leeway_bspline=None):
    unit_dict = {
        'STW'   : r'Forward speed $F$ [kts]',
        # 'STW'   : r'$F$ [kts]',
        # 'leeway': r'$L$ [kts]',
        'leeway': r'Leeway velocity $L$ [kts]',
        'alphaL': r'Leeway angle $\alpha_L$ [deg]'
    }

    if plot_alphaL:
        yVar='alphaL'

    if yVar == 'leeway':
        print('s')

    ax.grid(linestyle=":")
    c_list = list(df[cVar].unique())
    # c_list = list(np.arange(0, 30.1,.5))
    c_list = list(np.arange(1, 31, 1))
    # colors = ['blue', 'deepskyblue', 'lime', 'orange', 'red']
    colors = ['greenyellow', 'lime', 'limegreen', 'forestgreen', 'darkgreen']
    # colors = ['gray']*len(c_list)
    # print(c_list)
    start_color = [200, 255, 180] # green1
    start_color = [0, 0, 255] # pure blue
    end_color =   [40, 155, 0] # green2
    end_color =   [255, 0, 0] # pure red
    colors = generate_color_steps(start_color, end_color, len(c_list))
    # print(colors)

    if len(c_list) != len(colors):
        print('ERROR: length mismatch between colors and wind speeds in data')
        return -1


    for cval in c_list:
        clr = colors[c_list.index(cval)]
        dftmp = df.loc[df[cVar] == cval, (xVar, 'STW', 'leeway')].copy()


        if plot_alphaL:
            dftmp.loc[:, 'alphaL'] = compute_alphaL(dftmp.STW, dftmp.leeway)

        dftmp = dftmp.sort_values(by=[xVar, yVar])

        xscatter, yscatter = dftmp[xVar], dftmp[yVar]

        ax.scatter(xscatter, yscatter, label=r'$V_w =$ %d [kt]' % cval, s=40, c=[clr])
        alpha_list = np.linspace(0, 180, 1000)

        # predictions = np.array([sailboat_response_deltaF(alpha, cval, yVar, 's', fitted_bspline, 'nn_model', 'scaler', sailboat_obj) for alpha in alpha_list])
        data_dict = {'Vw': np.repeat(cval, len(alpha_list)), 'psi': alpha_list}
        predictions_sp, predictions_nn = [], []

        if plot_alphaL:
            L_sp = leeway_model_switch('vesselType', ship_id, data_dict, eval_type='s').astype(float)
            F_sp = STW_model_switch('vesselType', ship_id, data_dict, eval_type='s').astype(float)
            predictions_sp = compute_alphaL(F_sp, L_sp)
            try:
                L_nn = leeway_model_switch('vesselType', ship_id, data_dict, eval_type='n').astype(float)
                F_nn = STW_model_switch('vesselType', ship_id, data_dict, eval_type='n').astype(float)
                predictions_nn = compute_alphaL(F_nn, L_nn)
            except Exception:
                predictions_nn = np.ones_like(predictions_sp) * np.nan
        else:
            pred_f = STW_model_switch if yVar == 'STW' else leeway_model_switch
            predictions_sp = pred_f('vesselType', ship_id, data_dict, eval_type='s').astype(float)
            try:
                predictions_nn = pred_f('vesselType', ship_id, data_dict, eval_type='n').astype(float)
            except Exception:
                predictions_nn = np.ones_like(predictions_sp) * np.nan
            # print('=================')
        # print('===================================================')
        # mask nogozone for plots
        # predictions[predictions == 0] = np.nan
        predictions_sp[predictions_sp == 0] = np.nan
        predictions_nn[predictions_nn == 0] = np.nan
        ax.plot(alpha_list, predictions_sp, linewidth=1.1, c=clr, **sp_lines_params)
        ax.plot(alpha_list, predictions_nn, linewidth=1.1, c=clr, **nn_lines_params)

    if plot_cbar:
        add_colorbar(colors, c_list, 'Wind magnitude [kts]', position='right', size='7%', labelpad=30, ax=ax, fontsize_base=fontsize_base)

    ax.set_yticks(yticks)
    ax.set_ylim(yticks[0]-np.abs(yticks[1])*.1, yticks[-1]+yticks[-2]*.1)

    ax.set_ylabel(unit_dict[yVar], fontsize = fontsize_base + 4)
    ax.set_xlabel(r'$\delta_i$ [deg]', fontsize = fontsize_base + 4)
    ax.tick_params(axis='both', which='major', labelsize=fontsize_base + 2)


    # ax.set_theta_direction('clockwise')
    # ax.set_theta_zero_location('N')
    ax.set_xlim(0, 180)
    # ax.set_ylabel(yVar + unit_dict[yVar], fontsize=fontsize_base + 2)

    # ax.set_xticks([0, 45, 90, 135, 180])
    # ax.set_xticks([15, 30, 60, 75, 105, 120, 150, 165], minor=True)
    ax.set_xticks([0, 90, 180])
    ax.set_xticks(list(range(0,181, 30)), minor=True)

    ax.tick_params(axis='x', which='major', pad=15)
    ax.grid(which='major', axis='both', linestyle='-', linewidth=.6)
    ax.grid(which='minor', axis='x', linestyle=':')

    # if legend: ax.legend(ncol=3, loc=(-.9, 1.15), fontsize=fontsize_base-2)



def sailboat_2dhist(ship_id, yVar, eval_type='n', wind_mM=(0, 31), alpha_mM=(0, 181)):

    class nf(float):
        def __repr__(self):
            s = f'{self:.3f}'
            return f'{self:.3f}' if s[-1] == '0' else s

    use_nn = True
    if eval_type == 'n':
        print('using neural net on', yVar)
    else:
        print('using spline on', yVar)
        use_nn = False

    al = np.linspace(alpha_mM[0], alpha_mM[1], 100)
    # wind speed (sailboat)
    ws = np.linspace(wind_mM[0], wind_mM[1], 100)

    X, Y = np.meshgrid(al, ws)

    pred_f = STW_model_switch if yVar == 'STW' else leeway_model_switch
    # predictions_sp = pred_f('vesselType', ship_id, data_dict, eval_type='s')
    # predictions_nn = pred_f('vesselType', ship_id, data_dict, eval_type='n')

    Z = [[pred_f('vesselType', ship_id, {'Vw':yel, 'psi':xel}, eval_type=eval_type) for xel, yel in zip(xrow, yrow)] for xrow, yrow in zip(X, Y)]



    stw_max = 18
    vmax = stw_max if 'STW' in yVar else (.6 if yVar == 'leeway' else 340)
    vmin = 0 if 'CO2' not in yVar else 320

    levels = np.linspace(vmin, vmax, 10).round(3)
    # plt.imshow(Z, extent=(0,180,0,30 if 's' in ship_id else 4), origin='lower', cmap='Greys', aspect='auto')
    fig, ax = plt.subplots(figsize=(11, 9))

    cmap, cmappable = add_gray_norm_colorbar((0, stw_max))

    CF = ax.contourf(
        Z, extent=(0,181,0,ws.max()),
        origin='lower', cmap=cmap, levels=levels, zorder=10)

    # if False:
    CS = ax.contour(
        Z, extent=(0,181,0,ws.max()),
        origin='lower', colors='k', levels=levels, zorder=20)

    # Recast levels to new class
    CS.levels = [nf(val) for val in CS.levels]

    plt.gcf().set_size_inches(11,9)
    plt.xlabel('alpha')
    plt.ylabel('Vw')
    title_suff = f' {"neuralnet" if use_nn else "spline"}'
    plt.title(ship_id + title_suff)
    # cbar = plt.colorbar(CF, location="bottom", label=yVar)
    # plt.colorbar(cmappable, location="bottom", label=yVar)
    cbar = create_and_get_cbar(cmappable, ax, yVar, pad=.1)
    # plt.clim((-5, 20) if dep_var =='STW' else (0, 1))
    # cbar.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.clabel(CS, CS.levels, inline=True, fontsize=10)

    # plot lut as scatter
    navi_dir = get_path('navi_models')
    LUT_path = f'{navi_dir}/LUT/{ship_id}.csv'
    lut_df = pd.read_csv(LUT_path)
    sc = ax.scatter(lut_df.alpha, lut_df.Vw, c=lut_df.STW, cmap=cmap, zorder=25)
    # add_colorbar(['gray']*15, range(1, 15), range(1, 15), ax=ax)


    plt.show()

    # if save_plot:
    # img_plot = f'/Users/......./Desktop/imgs/{ship_id.upper()}{vsuff}_{interp_type[:3]}_2d.png'
    # plt.savefig(img_plot)
    # print('imge saved in', img_plot)



if __name__ == '__main__':

    #########################
    # sailboat profile plot #
    #########################

    ship_id = 'unige_J24'
    ship_id = 'unige_First_367'
    # ship_id = 'unige_Swan_60FD'

    ylims_dict = {
        'unige_J24'      : [(0, 12), (0, 75)],
        'unige_Swan_60FD': [(0, 14), (0, 75)],
        'unige_First_367': [(0, 12), (0, 75)]
    }
    # radial_plot(ship_id)
    # sailboat_cartesian_plot(ship_id, ylims=ylims_dict[ship_id], plot_alphaL=True)
    # exit(0)


    ##########################
    # motorboat profile plot #
    ##########################

    ship_id = 'unizd_Ferry'

    save_plot = True
    save_plot = False
    response_var = 'STW'
    motorboat_profile_plot_single_angle(ship_id, response_var, ylim=(2.5, 22.5), plot_labels=False, save_plot=save_plot)
    motorboat_profile_plot_single_load(ship_id, response_var, EngLoad=70, ylim=(2, 12), plot_labels=False, save_plot=save_plot)

    response_var = 'CO2rate'
    motorboat_profile_plot_single_angle(ship_id, response_var, ylim=(650, 2400), plot_labels=False, save_plot=save_plot)
    motorboat_profile_plot_single_load(ship_id, response_var, EngLoad=70, ylim=(700, 900), plot_labels=False, save_plot=save_plot)

    exit(0)




